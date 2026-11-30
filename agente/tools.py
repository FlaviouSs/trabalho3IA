"""Contract-validated domain tools for the Q4/Q5 California housing agent."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from agente.rag import DEFAULT_TOP_K, RAGPipeline
from linguagem.corpus import KNOWLEDGE_DIR, load_metadata


DEFAULT_MODEL_PATH = Path("ml/best_model.joblib")
MAX_QUERY_LENGTH = 500
MIN_QUERY_LENGTH = 3
MAX_TOP_K = 10


@dataclass(frozen=True)
class NumericFeatureSpec:
    """Documented numeric schema and Census domain bounds for a model feature."""

    name: str
    description: str
    unit: str
    min_value: float
    max_value: float
    dataset_min: float
    dataset_max: float


# Bounds cover 100% of the 20,640 California Housing block groups while rejecting impossible values.
CALIFORNIA_FEATURE_SPECS: tuple[NumericFeatureSpec, ...] = (
    NumericFeatureSpec(
        name="MedInc",
        description="Median household income in the census block group.",
        unit="tens of thousands of USD",
        min_value=0.49,
        max_value=15.01,
        dataset_min=0.4999,
        dataset_max=15.0001,
    ),
    NumericFeatureSpec(
        name="HouseAge",
        description="Median age of residential houses in the block group.",
        unit="years",
        min_value=1.0,
        max_value=52.0,
        dataset_min=1.0,
        dataset_max=52.0,
    ),
    NumericFeatureSpec(
        name="AveRooms",
        description="Average number of rooms per household.",
        unit="rooms/household",
        min_value=0.80,
        max_value=142.0,
        dataset_min=0.8462,
        dataset_max=141.9091,
    ),
    NumericFeatureSpec(
        name="AveBedrms",
        description="Average number of bedrooms per household.",
        unit="bedrooms/household",
        min_value=0.30,
        max_value=35.0,
        dataset_min=0.3333,
        dataset_max=34.0667,
    ),
    NumericFeatureSpec(
        name="Population",
        description="Total population residing in the block group.",
        unit="inhabitants",
        min_value=3.0,
        max_value=35700.0,
        dataset_min=3.0,
        dataset_max=35682.0,
    ),
    NumericFeatureSpec(
        name="AveOccup",
        description="Average number of residents per household.",
        unit="residents/household",
        min_value=0.65,
        max_value=1245.0,
        dataset_min=0.6923,
        dataset_max=1243.3333,
    ),
    NumericFeatureSpec(
        name="Latitude",
        description="Geographic latitude of the block group inside California.",
        unit="degrees north",
        min_value=32.50,
        max_value=42.00,
        dataset_min=32.54,
        dataset_max=41.95,
    ),
    NumericFeatureSpec(
        name="Longitude",
        description="Geographic longitude of the block group inside California.",
        unit="degrees west (negative)",
        min_value=-124.40,
        max_value=-114.30,
        dataset_min=-124.35,
        dataset_max=-114.31,
    ),
)

FEATURE_SPEC_MAP: dict[str, NumericFeatureSpec] = {
    spec.name: spec for spec in CALIFORNIA_FEATURE_SPECS
}
FEATURE_ORDER: tuple[str, ...] = tuple(spec.name for spec in CALIFORNIA_FEATURE_SPECS)


class ToolValidationError(ValueError):
    """Raised when tool arguments fail strict schema, type, or domain bounds validation."""

    def __init__(self, code: str, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


@dataclass(frozen=True)
class ToolDefinition:
    """Explicit contract and callable handler for a single sandboxed domain tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    returns_description: str
    validations: tuple[str, ...]
    error_policy: str
    handler: Callable[[dict[str, Any]], dict[str, Any]]

    def to_contract_metadata(self) -> dict[str, Any]:
        """Return clean metadata suitable for documentation and protocol inspection."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.input_schema,
            "returns": self.returns_description,
            "validations": list(self.validations),
            "errorPolicy": self.error_policy,
        }


def _require_mapping(arguments: Any) -> dict[str, Any]:
    """Validate that tool arguments arrive as a JSON-object-like dictionary."""
    if not isinstance(arguments, Mapping):
        raise ToolValidationError(
            code="INVALID_ARGUMENT_CONTAINER",
            message=f"Arguments must be a JSON object/dict, got {type(arguments).__name__}.",
        )
    return dict(arguments)


def _reject_unexpected_keys(args: Mapping[str, Any], allowed: Sequence[str]) -> None:
    """Reject unknown keys so undeclared inputs cannot bypass schema checks."""
    unexpected = sorted(set(args.keys()) - set(allowed))
    if unexpected:
        raise ToolValidationError(
            code="UNEXPECTED_ARGUMENTS",
            message=f"Unexpected argument(s): {', '.join(unexpected)}.",
            details={"unexpected": unexpected, "allowed": list(allowed)},
        )


def _validate_int(value: Any, field: str, min_val: int, max_val: int) -> int:
    """Validate strict integer type (excluding bool/float) within inclusive bounds."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolValidationError(
            code="INVALID_TYPE",
            message=f"Parameter '{field}' must be an integer, got {type(value).__name__}.",
            details={"field": field, "expected": "integer", "received": type(value).__name__},
        )
    if value < min_val or value > max_val:
        raise ToolValidationError(
            code="OUT_OF_RANGE",
            message=f"Parameter '{field}'={value} is outside allowed range [{min_val}, {max_val}].",
            details={"field": field, "value": value, "min": min_val, "max": max_val},
        )
    return int(value)


def _validate_finite_float(value: Any, spec: NumericFeatureSpec) -> float:
    """Validate finite real number (excluding bool/str/NaN/Inf) within feature bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ToolValidationError(
            code="INVALID_TYPE",
            message=f"Feature '{spec.name}' must be a finite number, got {type(value).__name__}.",
            details={"field": spec.name, "expected": "number", "received": type(value).__name__},
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ToolValidationError(
            code="NON_FINITE_NUMBER",
            message=f"Feature '{spec.name}' must be finite (no NaN or Inf).",
            details={"field": spec.name, "value": str(value)},
        )
    if numeric < spec.min_value or numeric > spec.max_value:
        raise ToolValidationError(
            code="OUT_OF_RANGE",
            message=(
                f"Feature '{spec.name}'={numeric} is outside documented bounds "
                f"[{spec.min_value}, {spec.max_value}] ({spec.unit})."
            ),
            details={
                "field": spec.name,
                "value": numeric,
                "min": spec.min_value,
                "max": spec.max_value,
            },
        )
    return numeric


def validate_housing_features(arguments: Any) -> dict[str, float]:
    """Validate all 8 required California Housing features and cross-field constraints."""
    args = _require_mapping(arguments)
    _reject_unexpected_keys(args, FEATURE_ORDER)

    missing = [name for name in FEATURE_ORDER if name not in args]
    if missing:
        raise ToolValidationError(
            code="MISSING_ARGUMENTS",
            message=f"Missing required feature(s): {', '.join(missing)}.",
            details={"missing": missing},
        )

    validated = {
        spec.name: _validate_finite_float(args[spec.name], spec)
        for spec in CALIFORNIA_FEATURE_SPECS
    }

    if validated["AveBedrms"] > validated["AveRooms"]:
        raise ToolValidationError(
            code="INCONSISTENT_FEATURES",
            message=(
                f"Inconsistent features: AveBedrms ({validated['AveBedrms']}) cannot exceed "
                f"AveRooms ({validated['AveRooms']})."
            ),
            details={
                "AveBedrms": validated["AveBedrms"],
                "AveRooms": validated["AveRooms"],
            },
        )
    return validated


def validate_search_arguments(arguments: Any) -> tuple[str, int]:
    """Validate query string and top_k parameter for RAG knowledge search."""
    args = _require_mapping(arguments)
    _reject_unexpected_keys(args, ("query", "top_k"))

    if "query" not in args:
        raise ToolValidationError(
            code="MISSING_ARGUMENTS",
            message="Missing required parameter 'query'.",
            details={"missing": ["query"]},
        )
    raw_query = args["query"]
    if not isinstance(raw_query, str):
        raise ToolValidationError(
            code="INVALID_TYPE",
            message=f"Parameter 'query' must be a string, got {type(raw_query).__name__}.",
            details={"field": "query", "expected": "string"},
        )
    cleaned_query = " ".join(raw_query.split())
    if len(cleaned_query) < MIN_QUERY_LENGTH or len(cleaned_query) > MAX_QUERY_LENGTH:
        raise ToolValidationError(
            code="OUT_OF_RANGE",
            message=(
                f"Parameter 'query' length ({len(cleaned_query)}) must be between "
                f"{MIN_QUERY_LENGTH} and {MAX_QUERY_LENGTH} characters."
            ),
            details={"field": "query", "length": len(cleaned_query)},
        )

    top_k = DEFAULT_TOP_K
    if "top_k" in args:
        top_k = _validate_int(args["top_k"], field="top_k", min_val=1, max_val=MAX_TOP_K)
    return cleaned_query, top_k


class CaliforniaHousingPredictor:
    """Lazy loader and strict predictor wrapping Q2's trained scikit-learn pipeline."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        self._model: Any = None

    def _load_model(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Trained Q2 model artifact not found at '{self.model_path}'. "
                    "Run 'python -m ml.models' first."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    def predict(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate 8 inputs and return California block-group median house value prediction."""
        validated = validate_housing_features(arguments)
        model = self._load_model()
        frame = pd.DataFrame([validated], columns=list(FEATURE_ORDER))
        prediction = float(model.predict(frame)[0])

        return {
            "predicted_med_house_val": round(prediction, 4),
            "predicted_usd_1990_estimate": round(prediction * 100_000.0, 2),
            "unit": "hundreds of thousands of USD (1990 Census block-group median)",
            "model_artifact": str(self.model_path),
            "model_type": type(model.named_steps["regressor"]).__name__
            if hasattr(model, "named_steps") and "regressor" in model.named_steps
            else type(model).__name__,
            "validated_inputs": validated,
            "caveats": [
                "Aggregate census block-group estimate, not an individual property appraisal.",
                "Trained on 1990 US Census data; prices are not adjusted for current inflation.",
            ],
        }


class ToolRegistry:
    """Strict allowlist registry preventing arbitrary Python, shell, or raw DB execution."""

    def __init__(self, tools: Sequence[ToolDefinition] = ()) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolDefinition) -> None:
        """Register a contract-validated tool under its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Duplicate tool registration: '{tool.name}'.")
        self._tools[tool.name] = tool

    def list_definitions(self) -> list[ToolDefinition]:
        """Return registered tool definitions in registration order."""
        return list(self._tools.values())

    def get(self, name: str) -> ToolDefinition | None:
        """Look up a tool by exact name."""
        return self._tools.get(name)

    def execute(self, name: str, arguments: Any) -> dict[str, Any]:
        """Execute an allowlisted tool cleanly, mapping all failures to structured errors."""
        if not isinstance(name, str) or not name.strip():
            return {
                "ok": False,
                "tool": str(name),
                "result": None,
                "error": {
                    "code": "INVALID_TOOL_NAME",
                    "message": "Tool name must be a non-empty string.",
                    "details": None,
                },
            }

        tool = self._tools.get(name)
        if tool is None:
            return {
                "ok": False,
                "tool": name,
                "result": None,
                "error": {
                    "code": "UNKNOWN_OR_FORBIDDEN_TOOL",
                    "message": (
                        f"Tool '{name}' is not in the allowlist. "
                        "Arbitrary code, shell commands, and raw DB queries are forbidden."
                    ),
                    "details": {"allowed_tools": list(self._tools.keys())},
                },
            }

        try:
            payload = tool.handler(arguments)
        except ToolValidationError as exc:
            return {
                "ok": False,
                "tool": name,
                "result": None,
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "details": exc.details,
                },
            }
        except FileNotFoundError as exc:
            return {
                "ok": False,
                "tool": name,
                "result": None,
                "error": {
                    "code": "RESOURCE_UNAVAILABLE",
                    "message": str(exc),
                    "details": None,
                },
            }
        except Exception as exc:  # Defensive boundary inside harness tool dispatch
            return {
                "ok": False,
                "tool": name,
                "result": None,
                "error": {
                    "code": "TOOL_EXECUTION_ERROR",
                    "message": str(exc),
                    "details": {"exception_type": type(exc).__name__},
                },
            }

        return {
            "ok": True,
            "tool": name,
            "result": payload,
            "error": None,
        }


def _build_prediction_schema() -> dict[str, Any]:
    """Build JSON Schema Draft-07 object contract for the 8 housing regression features."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(FEATURE_ORDER),
        "properties": {
            spec.name: {
                "type": "number",
                "description": f"{spec.description} Unit: {spec.unit}.",
                "minimum": spec.min_value,
                "maximum": spec.max_value,
            }
            for spec in CALIFORNIA_FEATURE_SPECS
        },
    }


def _build_search_schema() -> dict[str, Any]:
    """Build JSON Schema object contract for knowledge base RAG retrieval."""
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["query"],
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language question or search query (3 to 500 characters).",
                "minLength": MIN_QUERY_LENGTH,
                "maxLength": MAX_QUERY_LENGTH,
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of chunks to retrieve (1 to 10).",
                "minimum": 1,
                "maximum": MAX_TOP_K,
                "default": DEFAULT_TOP_K,
            },
        },
    }


def create_default_registry(
    rag_pipeline: RAGPipeline | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    knowledge_dir: Path | str = KNOWLEDGE_DIR,
) -> ToolRegistry:
    """Create the default domain ToolRegistry exposing only safe, schema-validated tools."""
    pipeline = rag_pipeline or RAGPipeline(knowledge_dir=knowledge_dir)
    predictor = CaliforniaHousingPredictor(model_path=model_path)

    def handle_search(arguments: Any) -> dict[str, Any]:
        query, top_k = validate_search_arguments(arguments)
        retrieved = pipeline.retrieve(query, top_k=top_k)
        return {
            "query": query,
            "top_k": top_k,
            "embedder": pipeline.embedder.name,
            "min_score": pipeline.min_score,
            "sufficient_evidence": len(retrieved) > 0,
            "num_results": len(retrieved),
            "results": [
                {
                    "rank": item.rank,
                    "score": round(item.score, 4),
                    "chunk_id": item.chunk.chunk_id,
                    "doc_id": item.chunk.doc_id,
                    "title": item.chunk.title,
                    "source_name": item.chunk.source_name,
                    "source_url": item.chunk.source_url,
                    "text": item.chunk.text,
                }
                for item in retrieved
            ],
        }

    def handle_predict(arguments: Any) -> dict[str, Any]:
        return predictor.predict(arguments)

    def handle_list_sources(arguments: Any) -> dict[str, Any]:
        args = _require_mapping(arguments)
        _reject_unexpected_keys(args, ())
        entries = load_metadata(knowledge_dir=knowledge_dir)
        return {
            "num_sources": len(entries),
            "sources": [
                {
                    "doc_id": entry["id"],
                    "filename": entry["filename"],
                    "title": entry["title"],
                    "source_name": entry["source_name"],
                    "source_url": entry["source_url"],
                    "license": entry["license"],
                    "language": entry["language"],
                }
                for entry in entries
            ],
        }

    return ToolRegistry(
        tools=(
            ToolDefinition(
                name="search_knowledge_base",
                description=(
                    "Retrieve relevant text passages with source provenance from the "
                    "curated California & housing knowledge base."
                ),
                input_schema=_build_search_schema(),
                returns_description=(
                    "JSON object with matched chunks, cosine scores, provenance URLs, "
                    "and sufficient_evidence flag (false triggers abstention)."
                ),
                validations=(
                    f"Requires string 'query' ({MIN_QUERY_LENGTH}..{MAX_QUERY_LENGTH} chars).",
                    f"Optional integer 'top_k' (1..{MAX_TOP_K}, bool rejected).",
                    "Rejects unknown keys or non-object payloads.",
                ),
                error_policy=(
                    "Returns structured error (INVALID_TYPE / MISSING_ARGUMENTS / OUT_OF_RANGE) "
                    "without crashing; empty hits return ok=True with sufficient_evidence=False."
                ),
                handler=handle_search,
            ),
            ToolDefinition(
                name="predict_california_housing_price",
                description=(
                    "Predict median house value ($100,000 units, 1990 Census scale) for a "
                    "California census block group using the trained Q2 RandomForest regressor."
                ),
                input_schema=_build_prediction_schema(),
                returns_description=(
                    "JSON object with predicted_med_house_val, predicted_usd_1990_estimate, "
                    "validated inputs, and domain caveats."
                ),
                validations=(
                    "Requires all 8 features; rejects missing or unexpected keys.",
                    "Rejects booleans, strings, None, NaN, and Inf.",
                    "Enforces documented 1990 California Census min/max bounds per feature.",
                    "Rejects physically inconsistent inputs where AveBedrms > AveRooms.",
                ),
                error_policy=(
                    "Rejects invalid inputs cleanly with MISSING_ARGUMENTS, INVALID_TYPE, "
                    "NON_FINITE_NUMBER, OUT_OF_RANGE, or INCONSISTENT_FEATURES; never extrapolates silently."
                ),
                handler=handle_predict,
            ),
            ToolDefinition(
                name="list_knowledge_sources",
                description=(
                    "List all curated public documents indexed in base_conhecimento/ "
                    "along with source URLs and licenses."
                ),
                input_schema={
                    "type": "object",
                    "additionalProperties": False,
                    "required": [],
                    "properties": {},
                },
                returns_description="JSON object enumerating doc_id, title, URL, license, and language.",
                validations=("Takes zero arguments; rejects any unexpected keys.",),
                error_policy="Returns UNEXPECTED_ARGUMENTS on invalid input; read-only metadata lookup.",
                handler=handle_list_sources,
            ),
        )
    )


def main() -> None:
    """Demonstrate strict tool contracts, valid executions, and defensive rejections."""
    registry = create_default_registry()

    print("=" * 92)
    print("[1/2] Registered Domain Tool Contracts (Allowlist)")
    print("=" * 92)
    for definition in registry.list_definitions():
        print(f"\n• Tool        : {definition.name}")
        print(f"  Description : {definition.description}")
        print(f"  Validations : {' | '.join(definition.validations)}")
        print(f"  ErrorPolicy : {definition.error_policy}")

    valid_sample = {
        "MedInc": 5.2,
        "HouseAge": 28.0,
        "AveRooms": 6.1,
        "AveBedrms": 1.1,
        "Population": 1150.0,
        "AveOccup": 2.7,
        "Latitude": 37.77,
        "Longitude": -122.42,
    }
    cases = [
        ("Valid ML Prediction (San Francisco sample)", "predict_california_housing_price", valid_sample),
        (
            "Valid RAG Search (Domain English Query)",
            "search_knowledge_base",
            {"query": "What factors cause California's housing shortage?", "top_k": 2},
        ),
        ("Valid Catalog Lookup (Knowledge Sources)", "list_knowledge_sources", {}),
        (
            "Invalid ML Call — Missing Features",
            "predict_california_housing_price",
            {"MedInc": 5.2, "HouseAge": 28.0},
        ),
        (
            "Invalid ML Call — Latitude Out of California Bounds",
            "predict_california_housing_price",
            {**valid_sample, "Latitude": -22.90},
        ),
        (
            "Invalid ML Call — Incompatible Type (bool instead of number)",
            "predict_california_housing_price",
            {**valid_sample, "MedInc": True},
        ),
        (
            "Invalid ML Call — Non-finite Float (NaN)",
            "predict_california_housing_price",
            {**valid_sample, "Population": float("nan")},
        ),
        (
            "Invalid ML Call — Inconsistent AveBedrms > AveRooms",
            "predict_california_housing_price",
            {**valid_sample, "AveRooms": 3.0, "AveBedrms": 4.0},
        ),
        (
            "Forbidden Tool Call — Arbitrary Shell / Python Blocked",
            "execute_shell",
            {"command": "rm -rf /"},
        ),
    ]

    print("\n" + "=" * 92)
    print("[2/2] Contract Validation & Execution Scenarios")
    print("=" * 92)
    for label, tool_name, payload in cases:
        outcome = registry.execute(tool_name, payload)
        print(f"\n--- {label} ---")
        print(f"Tool   : {tool_name}")
        print(f"Status : {'OK' if outcome['ok'] else 'REJECTED'}")
        if outcome["ok"]:
            summary = outcome["result"]
            if "results" in summary:
                docs = [f"{r['doc_id']}({r['score']:.4f})" for r in summary["results"]]
                print(
                    f"Result : embedder={summary['embedder']} | matches={len(docs)} {docs}"
                )
            elif "sources" in summary:
                doc_ids = [s["doc_id"] for s in summary["sources"]]
                print(f"Result : {summary['num_sources']} curated sources {doc_ids}")
            else:
                print(
                    f"Result : MedHouseVal={summary['predicted_med_house_val']} "
                    f"(~${summary['predicted_usd_1990_estimate']:,.2f} in 1990 USD)"
                )
        else:
            print(f"Error  : [{outcome['error']['code']}] {outcome['error']['message']}")


if __name__ == "__main__":
    main()
