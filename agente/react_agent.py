"""Observable ReAct agent harness orchestrating local LLM decisions over MCP tools."""

from __future__ import annotations

from dataclasses import dataclass
import json
import textwrap
import time
from typing import Any

from agente.llm import (
    LLMClient,
    OllamaChatClient,
    ScriptedLLMClient,
    ScriptedTurn,
    ToolCallRequest,
    resolve_local_chat_client,
)
from agente.mcp import MCPHostSession
from agente.rag import RAGPipeline
from agente.tools import ToolRegistry, create_default_registry


DEFAULT_MAX_STEPS = 5

REACT_SYSTEM_PROMPT = (
    "You are a domain assistant specializing in California housing, demographics, and economy. "
    "CRITICAL LANGUAGE RULE: Match the exact language of the user's question — if the user "
    "writes in Portuguese, your entire final response MUST be written in Portuguese.\n"
    "Follow these strict tool and synthesis rules:\n"
    "1. For conceptual or factual questions (or to verify whether a topic is covered), ALWAYS call "
    "'search_knowledge_base' first. Synthesize a complete, factual answer explaining the retrieved "
    "evidence and cite the exact retrieved document IDs (for example [doc2] with Title and URL). "
    "Only cite documents when 'search_knowledge_base' was called; never output literal placeholders like '[doc_id]'.\n"
    "2. For median house value predictions, ONLY call 'predict_california_housing_price' when all "
    "8 numeric features are provided by the user. NEVER invent missing values. Notice the unit is "
    "HUNDREDS OF THOUSANDS of USD (e.g., 3.1938 means $319,380.50, NOT $3.19 million). Always "
    "state 'predicted_usd_1990_estimate' and the 1990 Census caveats returned by the tool.\n"
    "3. If 'search_knowledge_base' returns sufficient_evidence=false or empty results, explicitly "
    "abstain and state that there is insufficient evidence in the knowledge base.\n"
    "4. If any tool returns ok=false (validation or execution error), do not guess values; report "
    "the exact error and invalid/missing inputs clearly to the user."
)


@dataclass(frozen=True)
class ReActTraceStep:
    """Strictly observable execution record for one step in the ReAct loop."""

    step: int
    agent_decision: str
    tool_name: str | None
    tool_arguments: Any | None
    tool_ok: bool | None
    tool_summary: str
    next_decision: str
    llm_latency_ms: float
    tool_latency_ms: float
    llm_eval_tokens: int = 0
    llm_tokens_per_sec: float = 0.0


@dataclass(frozen=True)
class ReActResult:
    """Full observable outcome of a ReAct agent execution."""

    query: str
    model_name: str
    status: str
    final_answer: str
    citations: tuple[dict[str, Any], ...]
    prediction: dict[str, Any] | None
    errors: tuple[dict[str, Any], ...]
    steps: tuple[ReActTraceStep, ...]
    total_latency_ms: float


def mcp_catalog_to_ollama_tools(catalog: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MCP tools/list metadata into OpenAI/Ollama tool-calling JSON definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": entry["name"],
                "description": entry["description"],
                "parameters": entry["inputSchema"],
            },
        }
        for entry in catalog
    ]


def _summarize_tool_outcome(tool_name: str, outcome: dict[str, Any]) -> str:
    """Create a concise one-line summary of a structured MCP tool outcome."""
    if not outcome.get("ok"):
        err = outcome.get("error") or {}
        return f"ERROR [{err.get('code', 'UNKNOWN')}]: {err.get('message', '')}"

    result = outcome.get("result") or {}
    if tool_name == "search_knowledge_base":
        docs = [f"{r['doc_id']}({r['score']:.4f})" for r in result.get("results", [])]
        return (
            f"sufficient_evidence={result.get('sufficient_evidence')} | "
            f"matches={result.get('num_results', 0)} {docs}"
        )
    if tool_name == "predict_california_housing_price":
        return (
            f"predicted_med_house_val={result.get('predicted_med_house_val')} "
            f"(~${result.get('predicted_usd_1990_estimate', 0.0):,.2f} 1990 USD)"
        )
    if tool_name == "list_knowledge_sources":
        return f"{result.get('num_sources', 0)} curated sources listed"
    return json.dumps(result)[:120]


def _collect_unique_citations(search_results: list[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Extract deduplicated document provenance across RAG tool observations."""
    by_doc: dict[str, dict[str, Any]] = {}
    for hit in search_results:
        doc_id = hit["doc_id"]
        if doc_id not in by_doc:
            by_doc[doc_id] = {
                "doc_id": doc_id,
                "title": hit["title"],
                "source_url": hit["source_url"],
                "max_score": hit["score"],
            }
    return tuple(by_doc.values())


class ReActAgent:
    """Harness executing an observable ReAct loop against MCP tools."""

    def __init__(
        self,
        llm: LLMClient,
        host: MCPHostSession | None = None,
        registry: ToolRegistry | None = None,
        max_steps: int = DEFAULT_MAX_STEPS,
    ) -> None:
        if max_steps <= 0:
            raise ValueError("max_steps must be positive.")
        self.llm = llm
        self.host = host or MCPHostSession(registry=registry)
        self.max_steps = max_steps
        self._tool_catalog = self.host.startup()
        self._llm_tools = mcp_catalog_to_ollama_tools(self._tool_catalog)

    def run(self, query: str) -> ReActResult:
        """Run the full ReAct loop for a user query, returning answer and observable trace."""
        t_start = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": REACT_SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ]

        trace: list[ReActTraceStep] = []
        observed_hits: list[dict[str, Any]] = []
        search_called = False
        latest_prediction: dict[str, Any] | None = None
        errors: list[dict[str, Any]] = []

        for step_idx in range(1, self.max_steps + 1):
            llm_resp = self.llm.chat(messages, tools=self._llm_tools)

            if llm_resp.tool_calls:
                messages.append(
                    llm_resp.raw_message
                    or {
                        "role": "assistant",
                        "content": llm_resp.content,
                        "tool_calls": [
                            {
                                "id": tc.call_id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments},
                            }
                            for tc in llm_resp.tool_calls
                        ],
                    }
                )

                for tc_idx, tc in enumerate(llm_resp.tool_calls):
                    t_tool = time.perf_counter()
                    outcome = self.host.invoke(tc.name, tc.arguments)
                    tool_latency_ms = (time.perf_counter() - t_tool) * 1000.0

                    if not outcome.get("ok"):
                        errors.append({"tool": tc.name, **(outcome.get("error") or {})})
                        next_decision = "HANDLE_TOOL_ERROR"
                    elif tc.name == "search_knowledge_base":
                        search_called = True
                        res_payload = outcome.get("result") or {}
                        observed_hits.extend(res_payload.get("results", []))
                        next_decision = (
                            "CONTINUE_REACT_LOOP"
                            if res_payload.get("sufficient_evidence")
                            else "HANDLE_EMPTY_RETRIEVAL"
                        )
                    elif tc.name == "predict_california_housing_price":
                        latest_prediction = outcome.get("result")
                        next_decision = "CONTINUE_REACT_LOOP"
                    else:
                        next_decision = "CONTINUE_REACT_LOOP"

                    trace.append(
                        ReActTraceStep(
                            step=step_idx,
                            agent_decision=f"CALL_TOOL: {tc.name}",
                            tool_name=tc.name,
                            tool_arguments=tc.arguments,
                            tool_ok=bool(outcome.get("ok")),
                            tool_summary=_summarize_tool_outcome(tc.name, outcome),
                            next_decision=next_decision,
                            llm_latency_ms=llm_resp.latency_ms if tc_idx == 0 else 0.0,
                            tool_latency_ms=tool_latency_ms,
                            llm_eval_tokens=llm_resp.eval_tokens if tc_idx == 0 else 0,
                            llm_tokens_per_sec=llm_resp.tokens_per_sec if tc_idx == 0 else 0.0,
                        )
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.call_id,
                            "name": tc.name,
                            "content": json.dumps(outcome),
                        }
                    )
                continue

            # No tool call emitted -> check abstention or enforce harness RAG verification gate.
            final_answer = llm_resp.content.strip()
            lower_ans = final_answer.lower()
            explicit_abstention_text = any(
                marker in lower_ans
                for marker in (
                    "do not have information",
                    "cannot answer",
                    "abstain",
                    "insufficient",
                    "insuficiente",
                    "absten",
                    "não tenho informações",
                    "não possuo informações",
                    "fora do escopo",
                )
            )

            # Deterministic harness evidence gate: block ungrounded parametric answers when no
            # tool was consulted and the LLM did not explicitly abstain.
            if (
                not search_called
                and latest_prediction is None
                and not errors
                and not explicit_abstention_text
            ):
                gate_args = {"query": query, "top_k": 3}
                t_tool = time.perf_counter()
                outcome = self.host.invoke("search_knowledge_base", gate_args)
                tool_latency_ms = (time.perf_counter() - t_tool) * 1000.0
                search_called = True
                res_payload = outcome.get("result") or {}
                sufficient = bool(outcome.get("ok") and res_payload.get("sufficient_evidence"))

                if sufficient and step_idx < self.max_steps:
                    observed_hits.extend(res_payload.get("results", []))
                    trace.append(
                        ReActTraceStep(
                            step=step_idx,
                            agent_decision="HARNESS_ENFORCE_RAG_CHECK",
                            tool_name="search_knowledge_base",
                            tool_arguments=gate_args,
                            tool_ok=True,
                            tool_summary=_summarize_tool_outcome("search_knowledge_base", outcome),
                            next_decision="CONTINUE_REACT_LOOP",
                            llm_latency_ms=llm_resp.latency_ms,
                            tool_latency_ms=tool_latency_ms,
                            llm_eval_tokens=llm_resp.eval_tokens,
                            llm_tokens_per_sec=llm_resp.tokens_per_sec,
                        )
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "You must ground your answer in retrieved evidence. "
                                f"Knowledge base search returned: {json.dumps(outcome)}. "
                                "Answer the original question using ONLY these passages and cite "
                                "the retrieved document IDs (e.g. [doc2])."
                            ),
                        }
                    )
                    continue

                trace.append(
                    ReActTraceStep(
                        step=step_idx,
                        agent_decision="HARNESS_ENFORCE_RAG_CHECK",
                        tool_name="search_knowledge_base",
                        tool_arguments=gate_args,
                        tool_ok=bool(outcome.get("ok")),
                        tool_summary=_summarize_tool_outcome("search_knowledge_base", outcome),
                        next_decision="BLOCK_UNGROUNDED_ANSWER",
                        llm_latency_ms=llm_resp.latency_ms,
                        tool_latency_ms=tool_latency_ms,
                        llm_eval_tokens=llm_resp.eval_tokens,
                        llm_tokens_per_sec=llm_resp.tokens_per_sec,
                    )
                )
                return ReActResult(
                    query=query,
                    model_name=self.llm.model_name,
                    status="ABSTAINED",
                    final_answer=(
                        "Abstention enforced by harness: the model attempted to answer without "
                        "consulting domain tools, and knowledge base verification found "
                        "insufficient evidence above the minimum relevance threshold."
                    ),
                    citations=(),
                    prediction=None,
                    errors=tuple(errors),
                    steps=tuple(trace),
                    total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
                )

            citations = _collect_unique_citations(observed_hits)

            # Harness safety guardrail: enforce explicit abstention if RAG yielded zero evidence
            # or if the assistant explicitly declined an out-of-scope factual question.
            if (search_called and not observed_hits and latest_prediction is None and not errors) or (
                not observed_hits and latest_prediction is None and not errors and explicit_abstention_text
            ):
                status = "ABSTAINED"
                if search_called and "insufficient" not in lower_ans and "insuficiente" not in lower_ans and "absten" not in lower_ans:
                    final_answer = (
                        "Abstention enforced by harness: no evidence met the minimum relevance "
                        "threshold in the knowledge base to support an answer."
                    )
                decision_label = "ABSTAIN_NO_EVIDENCE"
            elif errors and latest_prediction is None and not observed_hits:
                status = "ERROR_HANDLED"
                decision_label = "REPORT_TOOL_ERROR"
            else:
                status = "ANSWERED"
                decision_label = "FINAL_ANSWER"

            trace.append(
                ReActTraceStep(
                    step=step_idx,
                    agent_decision=decision_label,
                    tool_name=None,
                    tool_arguments=None,
                    tool_ok=None,
                    tool_summary="Terminated ReAct loop with final user response",
                    next_decision="DONE",
                    llm_latency_ms=llm_resp.latency_ms,
                    tool_latency_ms=0.0,
                    llm_eval_tokens=llm_resp.eval_tokens,
                    llm_tokens_per_sec=llm_resp.tokens_per_sec,
                )
            )
            return ReActResult(
                query=query,
                model_name=self.llm.model_name,
                status=status,
                final_answer=final_answer,
                citations=citations,
                prediction=latest_prediction,
                errors=tuple(errors),
                steps=tuple(trace),
                total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
            )

        return ReActResult(
            query=query,
            model_name=self.llm.model_name,
            status="MAX_STEPS",
            final_answer="Aborted: maximum ReAct steps reached before a final grounded answer.",
            citations=_collect_unique_citations(observed_hits),
            prediction=latest_prediction,
            errors=tuple(errors),
            steps=tuple(trace),
            total_latency_ms=(time.perf_counter() - t_start) * 1000.0,
        )


def format_react_trace(title: str, result: ReActResult) -> str:
    """Format an observable ReAct execution trace cleanly for terminal inspection."""
    lines = [
        f"\n--- {title} ---",
        textwrap.fill(result.query, width=92, initial_indent="Query   : ", subsequent_indent="          "),
        (
            f"Status  : {result.status} | Model: {result.model_name} | "
            f"Steps: {len(result.steps)} | Total: {result.total_latency_ms:.1f} ms"
        ),
        "Observable Trace:",
    ]
    for rec in result.steps:
        tok_suffix = (
            f" ({rec.llm_eval_tokens} tok, {rec.llm_tokens_per_sec:.1f} tok/s)"
            if rec.llm_tokens_per_sec > 0.0
            else ""
        )
        lines.append(
            f"  [Step {rec.step}] Decision={rec.agent_decision} | "
            f"LLM={rec.llm_latency_ms:.1f}ms{tok_suffix} | Tool={rec.tool_latency_ms:.1f}ms"
        )
        if rec.tool_name is not None:
            args_str = json.dumps(rec.tool_arguments, ensure_ascii=False)
            lines.append(f"           Tool      : {rec.tool_name}({args_str})")
            lines.append(f"           Outcome   : ok={rec.tool_ok} -> {rec.tool_summary}")
        lines.append(f"           Next      : {rec.next_decision}")

    lines.append("Final Answer:")
    for paragraph in result.final_answer.splitlines():
        if paragraph.strip():
            lines.append(
                textwrap.fill(paragraph.strip(), width=90, initial_indent="  ", subsequent_indent="  ")
            )
    if result.citations:
        lines.append("Citations:")
        for cite in result.citations:
            lines.append(f"  - [{cite['doc_id']}] {cite['title']} ({cite['source_url']})")
    if result.errors:
        lines.append("Observed Errors:")
        for err in result.errors:
            lines.append(f"  - {err.get('tool')}: [{err.get('code')}] {err.get('message')}")
    return "\n".join(lines)


def build_offline_demo_scenarios(registry: ToolRegistry) -> list[tuple[str, ReActAgent, str]]:
    """Build deterministic scripted scenarios demonstrating ReAct traces completely offline."""
    scenarios: list[tuple[str, list[ScriptedTurn], str]] = [
        (
            "Scenario 1 (Mock) — Composite Domain + ML Query (Multi-Step ReAct)",
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            name="search_knowledge_base",
                            arguments={"query": "What is a census block group?", "top_k": 2},
                        ),
                    )
                ),
                ScriptedTurn(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c2",
                            name="predict_california_housing_price",
                            arguments={
                                "MedInc": 5.2,
                                "HouseAge": 28.0,
                                "AveRooms": 6.1,
                                "AveBedrms": 1.1,
                                "Population": 1150.0,
                                "AveOccup": 2.7,
                                "Latitude": 37.77,
                                "Longitude": -122.42,
                            },
                        ),
                    )
                ),
                ScriptedTurn(
                    content=(
                        "According to [doc4] (Census block group), a census block group is the smallest "
                        "geographical unit for which the U.S. Census Bureau publishes sample data "
                        "(typically 600 to 3,000 people). For the provided San Francisco block group "
                        "features, the Q2 RandomForest regressor estimates MedHouseVal = 3.1938 "
                        "(~$319,380.50 in 1990 USD). Note that this is an aggregate 1990 block-group "
                        "estimate, not a modern individual home appraisal."
                    )
                ),
            ],
            (
                "Explain what a census block group is and estimate MedHouseVal for MedInc=5.2, "
                "HouseAge=28, AveRooms=6.1, AveBedrms=1.1, Population=1150, AveOccup=2.7, "
                "Latitude=37.77, Longitude=-122.42."
            ),
        ),
        (
            "Scenario 2 (Mock) — Empty RAG Retrieval -> Grounded Abstention",
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            name="search_knowledge_base",
                            arguments={"query": "chemical synthesis of aspirin acetylsalicylic acid", "top_k": 3},
                        ),
                    )
                ),
                ScriptedTurn(
                    content=(
                        "I must abstain: the knowledge base returned insufficient evidence above the "
                        "relevance threshold to answer a chemistry synthesis question."
                    )
                ),
            ],
            "How is aspirin chemically synthesized in an organic laboratory?",
        ),
        (
            "Scenario 3 (Mock) — Invalid ML Arguments -> Error Handling Flow",
            [
                ScriptedTurn(
                    tool_calls=(
                        ToolCallRequest(
                            call_id="c1",
                            name="predict_california_housing_price",
                            arguments={"MedInc": 5.2, "Latitude": -22.90},
                        ),
                    )
                ),
                ScriptedTurn(
                    content=(
                        "Prediction rejected: the input payload is missing 6 required features "
                        "(HouseAge, AveRooms, AveBedrms, Population, AveOccup, Longitude). "
                        "Additionally, Latitude=-22.90 falls outside California bounds [32.5, 42.0]."
                    )
                ),
            ],
            "Predict the house value using only MedInc=5.2 and Latitude=-22.90.",
        ),
        (
            "Scenario 4 (Mock) — Parametric Hallucination Blocked by Harness Gate",
            [
                ScriptedTurn(
                    content=(
                        "To synthesize aspirin in a lab, react salicylic acid with acetic anhydride..."
                    )
                ),
            ],
            "How can I synthesize aspirin in an organic chemistry lab?",
        ),
    ]
    built: list[tuple[str, ReActAgent, str]] = []
    for title, turns, query in scenarios:
        agent = ReActAgent(llm=ScriptedLLMClient(turns=turns), registry=registry)
        built.append((title, agent, query))
    return built


def main() -> None:
    """Demonstrate ReAct traces with live local Ollama (if running) and offline fallback."""
    offline_registry = create_default_registry(rag_pipeline=RAGPipeline(provider="tfidf"))
    live_llm: OllamaChatClient | None = resolve_local_chat_client()

    if live_llm is not None:
        print("=" * 92)
        print(f"[Live Mode] ReAct Agent Harness via Local Ollama ({live_llm.model_name}) + MCP")
        print("=" * 92)
        live_registry = create_default_registry()
        live_agent = ReActAgent(llm=live_llm, registry=live_registry)
        live_cases = [
            (
                "Live Case 1 — Cross-Lingual Knowledge Question (RAG + Citations)",
                "Por que faltam moradias na Califórnia segundo a base de conhecimento? Cite as fontes.",
            ),
            (
                "Live Case 2 — Explicit Numeric Features (ML Prediction + Caveats)",
                (
                    "Estime o valor mediano das residências para um block group com MedInc=5.2, "
                    "HouseAge=28, AveRooms=6.1, AveBedrms=1.1, Population=1150, AveOccup=2.7, "
                    "Latitude=37.77, Longitude=-122.42."
                ),
            ),
            (
                "Live Case 3 — Out-of-Domain Question (Abstention)",
                "Qual é a receita química para sintetizar aspirina em laboratório?",
            ),
            (
                "Live Case 4 — Out-of-California Coordinates (MCP Validation Rejection)",
                (
                    "Estime o preço mediano para MedInc=5.2, HouseAge=28, AveRooms=6.1, "
                    "AveBedrms=1.1, Population=1150, AveOccup=2.7, Latitude=-22.90, Longitude=-43.17."
                ),
            ),
        ]
        for label, query in live_cases:
            res = live_agent.run(query)
            print(format_react_trace(label, res))
        return

    print("=" * 92)
    print("[Offline Mode] ReAct Agent Harness (Deterministic Mock LLM + Real MCP Tools)")
    print("=" * 92)
    for label, agent, query in build_offline_demo_scenarios(offline_registry):
        res = agent.run(query)
        print(format_react_trace(label, res))


if __name__ == "__main__":
    main()
