"""Six-stage RAG pipeline supporting lexical TF-IDF and dense Ollama embeddings."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import textwrap
from typing import Protocol
import urllib.error
import urllib.request

from dotenv import load_dotenv
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from linguagem.corpus import KNOWLEDGE_DIR, load_corpus_documents
from ml.data_pipeline import format_table


DEFAULT_CHUNK_SIZE = 140
DEFAULT_CHUNK_OVERLAP = 30
DEFAULT_TOP_K = 3
DEFAULT_LEXICAL_MIN_SCORE = 0.10
DEFAULT_DENSE_MIN_SCORE = 0.45
DEFAULT_MIN_SCORE = DEFAULT_LEXICAL_MIN_SCORE
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_EMBEDDING_MODEL = "bge-m3"
DEFAULT_CACHE_DIR = Path("agente/.cache")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!i\.e)(?<!e\.g)(?<!U\.S)(?<!No)(?<=[.!?])\s+(?=[A-Z0-9\"(\[])"
)

EmbeddingMatrix = csr_matrix | np.ndarray


@dataclass(frozen=True)
class Chunk:
    """Single text chunk derived from a knowledge-base document."""

    chunk_id: str
    doc_id: str
    filename: str
    title: str
    source_name: str
    source_url: str
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    """Ranked chunk returned by similarity search."""

    rank: int
    score: float
    chunk: Chunk


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Ground-truth evaluation query for retrieval metrics."""

    query_id: str
    topic: str
    query: str
    expected_doc_ids: frozenset[str]


class TextEmbedder(Protocol):
    """Shared interface for lexical and dense chunk/query embedders."""

    @property
    def name(self) -> str: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def embedding_dim(self) -> int: ...

    @property
    def default_min_score(self) -> float: ...

    def fit_transform(self, texts: Sequence[str]) -> EmbeddingMatrix: ...

    def embed_query(self, query: str) -> EmbeddingMatrix: ...


# Stage 1: Carregamento (Document loading)
def load_documents(knowledge_dir: Path | str = KNOWLEDGE_DIR) -> list[dict]:
    """Load documents and metadata from the curated knowledge base."""
    documents = load_corpus_documents(knowledge_dir=knowledge_dir)
    if not documents:
        raise ValueError(f"Nenhum documento encontrado em {knowledge_dir}.")
    return documents


# Stage 2: Chunking (Overlapping word windows preserving metadata)
def chunk_documents(
    documents: Sequence[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split each document into overlapping word chunks with provenance metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size.")

    step = chunk_size - overlap
    chunks: list[Chunk] = []

    for doc in documents:
        words = " ".join(doc["text"].split()).split(" ")
        words = [word for word in words if word]
        if not words:
            continue

        chunk_idx = 0
        for start in range(0, len(words), step):
            window = words[start : start + chunk_size]
            chunk_idx += 1
            chunks.append(
                Chunk(
                    chunk_id=f"{doc['id']}_c{chunk_idx:03d}",
                    doc_id=doc["id"],
                    filename=doc["filename"],
                    title=doc["title"],
                    source_name=doc["source_name"],
                    source_url=doc["source_url"],
                    text=" ".join(window),
                )
            )
            if start + chunk_size >= len(words):
                break

    if not chunks:
        raise ValueError("Document chunking produced zero chunks.")
    return chunks


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """Normalize dense vectors row-wise to unit L2 norm."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32)


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    """Send a JSON HTTP POST request using stdlib urllib."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def is_ollama_available(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    model: str | None = None,
    timeout: float = 2.0,
) -> bool:
    """Check whether the local Ollama server is reachable and has the target model."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False

    if model is None:
        return True

    installed = {
        str(entry.get("name", "")).strip()
        for entry in payload.get("models", [])
        if isinstance(entry, dict)
    }
    candidates = {model} if ":" in model else {model, f"{model}:latest"}
    return bool(installed & candidates)


# Stage 3: Embeddings (Lexical TF-IDF baseline & Dense Ollama embedder)
class TfidfEmbedder:
    """Deterministic lexical vector embedder based on L2-normalized TF-IDF."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        sublinear_tf: bool = True,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
            norm="l2",
        )
        self._is_fitted = False

    @property
    def name(self) -> str:
        """Human-readable embedder identifier."""
        return "tfidf (lexical 1-2g)"

    @property
    def is_fitted(self) -> bool:
        """Return whether the TF-IDF vocabulary has been fitted."""
        return self._is_fitted

    @property
    def vocab_size(self) -> int:
        """Return the number of unigram/bigram features in the fitted vocabulary."""
        if not self._is_fitted:
            return 0
        return len(self.vectorizer.vocabulary_)

    @property
    def embedding_dim(self) -> int:
        """Return vector dimensionality (vocabulary size)."""
        return self.vocab_size

    @property
    def default_min_score(self) -> float:
        """Default similarity threshold calibrated for sparse TF-IDF vectors."""
        return DEFAULT_LEXICAL_MIN_SCORE

    def fit_transform(self, texts: Sequence[str]) -> csr_matrix:
        """Fit vocabulary on chunk texts and return L2-normalized document vectors."""
        if not texts:
            raise ValueError("Cannot fit embedder on an empty list of texts.")
        matrix = self.vectorizer.fit_transform(texts)
        self._is_fitted = True
        return matrix

    def embed_query(self, query: str) -> csr_matrix:
        """Transform a single query string into the fitted TF-IDF vector space."""
        if not self._is_fitted:
            raise RuntimeError("TfidfEmbedder must be fitted before embedding queries.")
        return self.vectorizer.transform([query])


class OllamaEmbedder:
    """Dense semantic vector embedder backed by Ollama's local embedding API."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_EMBEDDING_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        batch_size: int = 32,
        timeout: float = 120.0,
        cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.batch_size = batch_size
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._is_fitted = False
        self._embedding_dim = 0
        self.last_loaded_from_cache = False

    @property
    def name(self) -> str:
        """Human-readable embedder identifier."""
        return f"ollama:{self.model} (dense)"

    @property
    def is_fitted(self) -> bool:
        """Return whether document chunks have been indexed/embedded."""
        return self._is_fitted

    @property
    def embedding_dim(self) -> int:
        """Return dense embedding vector dimensionality."""
        return self._embedding_dim

    @property
    def default_min_score(self) -> float:
        """Default cosine threshold calibrated for dense normalized embeddings."""
        return DEFAULT_DENSE_MIN_SCORE

    def _cache_path(self, texts: Sequence[str]) -> Path | None:
        """Build deterministic disk cache path keyed by model name and chunk contents."""
        if self.cache_dir is None:
            return None
        hasher = hashlib.sha256()
        hasher.update(self.model.encode("utf-8"))
        for text in texts:
            hasher.update(b"\x00")
            hasher.update(text.encode("utf-8"))
        safe_model = re.sub(r"[^a-zA-Z0-9_.-]+", "_", self.model)
        return self.cache_dir / f"embeddings_{safe_model}_{hasher.hexdigest()[:16]}.npy"

    def _request_embeddings(self, texts: Sequence[str]) -> np.ndarray:
        """Request dense embeddings via /api/embed with fallback to legacy /api/embeddings."""
        embed_url = f"{self.base_url}/api/embed"
        try:
            data = _post_json(
                embed_url,
                {"model": self.model, "input": list(texts)},
                timeout=self.timeout,
            )
            vectors = data.get("embeddings")
            if isinstance(vectors, list) and len(vectors) == len(texts):
                return _l2_normalize_rows(np.asarray(vectors, dtype=np.float32))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise ConnectionError(
                    f"Ollama embedding request failed ({exc.code}) for model '{self.model}'."
                ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Nao foi possivel conectar ao servidor Ollama em {self.base_url}."
            ) from exc

        # Legacy Ollama API fallback (/api/embeddings accepts one prompt per request).
        legacy_url = f"{self.base_url}/api/embeddings"
        rows: list[list[float]] = []
        try:
            for item in texts:
                data = _post_json(
                    legacy_url,
                    {"model": self.model, "prompt": item},
                    timeout=self.timeout,
                )
                rows.append(data["embedding"])
        except (urllib.error.URLError, KeyError) as exc:
            raise ConnectionError(
                f"Falha ao obter embeddings do Ollama para o modelo '{self.model}'."
            ) from exc
        return _l2_normalize_rows(np.asarray(rows, dtype=np.float32))

    def fit_transform(self, texts: Sequence[str]) -> np.ndarray:
        """Embed all chunk texts (loading/saving normalized vectors from disk cache)."""
        if not texts:
            raise ValueError("Cannot fit embedder on an empty list of texts.")

        cache_path = self._cache_path(texts)
        if cache_path is not None and cache_path.exists():
            cached = np.load(cache_path)
            if cached.ndim == 2 and cached.shape[0] == len(texts):
                self._embedding_dim = int(cached.shape[1])
                self._is_fitted = True
                self.last_loaded_from_cache = True
                return cached.astype(np.float32)

        batches = [
            self._request_embeddings(texts[idx : idx + self.batch_size])
            for idx in range(0, len(texts), self.batch_size)
        ]
        matrix = np.vstack(batches).astype(np.float32)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, matrix)

        self._embedding_dim = int(matrix.shape[1])
        self._is_fitted = True
        self.last_loaded_from_cache = False
        return matrix

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into the normalized dense vector space."""
        if not self._is_fitted:
            raise RuntimeError("OllamaEmbedder must be fitted before embedding queries.")
        return self._request_embeddings([query])


# Stage 4: Armazenamento (In-memory vector index)
class VectorStore:
    """In-memory vector store indexing chunk payloads alongside their embeddings."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embeddings: EmbeddingMatrix,
        embedder: TextEmbedder,
    ) -> None:
        if len(chunks) != embeddings.shape[0]:
            raise ValueError("Number of chunks must match embedding matrix rows.")
        self.chunks: tuple[Chunk, ...] = tuple(chunks)
        self.embeddings: EmbeddingMatrix = embeddings
        self.embedder: TextEmbedder = embedder

    @property
    def num_chunks(self) -> int:
        """Return total indexed chunks."""
        return len(self.chunks)

    @property
    def num_documents(self) -> int:
        """Return distinct source documents represented in the store."""
        return len({chunk.doc_id for chunk in self.chunks})

    @property
    def embedding_dim(self) -> int:
        """Return dimensionality of indexed vectors."""
        return int(self.embeddings.shape[1])


# Stage 5: Recuperacao (Cosine similarity search + threshold filtering)
def retrieve(
    query: str,
    vector_store: VectorStore,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks exceeding min_score ordered by descending cosine similarity."""
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    cleaned = query.strip()
    if not cleaned:
        return []

    query_vec = vector_store.embedder.embed_query(cleaned)
    scores = cosine_similarity(query_vec, vector_store.embeddings).ravel()
    ranked_indices = np.argsort(scores)[::-1]

    results: list[RetrievedChunk] = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score < min_score:
            break
        results.append(
            RetrievedChunk(
                rank=len(results) + 1,
                score=score,
                chunk=vector_store.chunks[int(idx)],
            )
        )
        if len(results) >= top_k:
            break
    return results


def _query_terms(text: str) -> set[str]:
    """Extract normalized non-stopword content terms for sentence-level grounding."""
    return {
        token
        for token in _WORD_RE.findall(text.lower())
        if token not in ENGLISH_STOP_WORDS and len(token) > 1
    }


def _collect_citations(retrieved: Sequence[RetrievedChunk]) -> list[dict]:
    """Deduplicate provenance citations preserving highest similarity per document."""
    by_doc: dict[str, dict] = {}
    for item in retrieved:
        doc_id = item.chunk.doc_id
        if doc_id not in by_doc:
            by_doc[doc_id] = {
                "doc_id": doc_id,
                "title": item.chunk.title,
                "source_name": item.chunk.source_name,
                "source_url": item.chunk.source_url,
                "max_score": round(item.score, 4),
            }
    return list(by_doc.values())


def _build_extractive_answer(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    max_sentences: int = 4,
) -> tuple[str, list[dict]]:
    """Synthesize a concise grounded answer from retrieved sentences and used citations."""
    q_terms = _query_terms(query)
    candidates: list[tuple[float, int, str, str]] = []
    seen_sentences: set[str] = set()

    for item in retrieved:
        sentences = [
            sent.strip()
            for sent in _SENTENCE_SPLIT_RE.split(item.chunk.text)
            if len(sent.strip()) >= 25
        ]
        if not sentences:
            sentences = [item.chunk.text.strip()]
        for sent in sentences:
            normalized = sent.lower()
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            s_terms = _query_terms(sent)
            overlap_ratio = len(q_terms & s_terms) / max(len(q_terms), 1)
            combined_score = (0.7 * overlap_ratio) + (0.3 * item.score)
            candidates.append((combined_score, -item.rank, item.chunk.doc_id, sent))

    candidates.sort(key=lambda row: (row[0], row[1]), reverse=True)
    chosen = candidates[:max_sentences]

    all_citations = _collect_citations(retrieved)
    if chosen:
        selected_with_sources = [f"[{doc_id}] {sent}" for _, _, doc_id, sent in chosen]
        used_doc_ids = {doc_id for _, _, doc_id, _ in chosen}
        used_citations = [c for c in all_citations if c["doc_id"] in used_doc_ids]
        body = " ".join(selected_with_sources)
    else:
        used_citations = [all_citations[0]]
        body = f"[{retrieved[0].chunk.doc_id}] {retrieved[0].chunk.text}"

    refs = "; ".join(
        f"[{c['doc_id']}] {c['title']} ({c['source_url']})" for c in used_citations
    )
    return f"{body}\nSources: {refs}", used_citations


# Stage 6: Geracao (Grounded synthesis or abstention)
def generate_grounded_answer(
    query: str,
    retrieved: Sequence[RetrievedChunk],
    generator_fn: Callable[[str, Sequence[RetrievedChunk]], str] | None = None,
    max_sentences: int = 4,
) -> dict:
    """Generate a grounded response citing retrieved sources, or abstain explicitly."""
    if not retrieved:
        return {
            "query": query,
            "abstained": True,
            "answer": (
                "Grounded abstention: insufficient evidence found in the knowledge base "
                "above the minimum relevance threshold to answer safely."
            ),
            "citations": [],
            "retrieved": [],
        }

    if generator_fn is not None:
        citations = _collect_citations(retrieved)
        answer_text = generator_fn(query, retrieved)
    else:
        answer_text, citations = _build_extractive_answer(
            query=query,
            retrieved=retrieved,
            max_sentences=max_sentences,
        )

    return {
        "query": query,
        "abstained": False,
        "answer": answer_text,
        "citations": citations,
        "retrieved": list(retrieved),
    }


def resolve_embedder(
    provider: str | None = None,
    embedding_model: str | None = None,
    ollama_base_url: str | None = None,
) -> TextEmbedder:
    """Resolve active embedder from explicit arguments or .env / environment variables."""
    load_dotenv(override=False)
    resolved_provider = (
        provider or os.getenv("RAG_EMBEDDING_PROVIDER", "auto")
    ).strip().lower()
    resolved_model = (
        embedding_model or os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL)
    ).strip()
    resolved_url = (
        ollama_base_url or os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
    ).strip()

    if resolved_provider == "tfidf":
        return TfidfEmbedder()
    if resolved_provider == "ollama":
        return OllamaEmbedder(model=resolved_model, base_url=resolved_url)
    if resolved_provider == "auto":
        if is_ollama_available(base_url=resolved_url, model=resolved_model):
            return OllamaEmbedder(model=resolved_model, base_url=resolved_url)
        return TfidfEmbedder()
    raise ValueError(
        f"Provedor de embeddings invalido: {resolved_provider!r}. Use 'auto', 'tfidf' ou 'ollama'."
    )


class RAGPipeline:
    """Composable six-stage RAG pipeline over the curated knowledge base."""

    def __init__(
        self,
        knowledge_dir: Path | str = KNOWLEDGE_DIR,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
        min_score: float | None = None,
        embedder: TextEmbedder | None = None,
        provider: str | None = None,
        embedding_model: str | None = None,
        ollama_base_url: str | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedder: TextEmbedder = (
            embedder
            if embedder is not None
            else resolve_embedder(
                provider=provider,
                embedding_model=embedding_model,
                ollama_base_url=ollama_base_url,
            )
        )
        self.min_score = (
            float(min_score)
            if min_score is not None
            else self.embedder.default_min_score
        )
        self.documents: list[dict] = []
        self.chunks: list[Chunk] = []
        self.vector_store: VectorStore | None = None

    def build(self) -> VectorStore:
        """Execute stages 1-4 (load, chunk, embed, store) and return the VectorStore."""
        self.documents = load_documents(self.knowledge_dir)
        self.chunks = chunk_documents(
            self.documents,
            chunk_size=self.chunk_size,
            overlap=self.overlap,
        )
        matrix = self.embedder.fit_transform([chunk.text for chunk in self.chunks])
        self.vector_store = VectorStore(
            chunks=self.chunks,
            embeddings=matrix,
            embedder=self.embedder,
        )
        return self.vector_store

    def _require_store(self) -> VectorStore:
        if self.vector_store is None:
            return self.build()
        return self.vector_store

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievedChunk]:
        """Run stage 5 retrieval against the indexed vector store."""
        store = self._require_store()
        return retrieve(query, store, top_k=top_k, min_score=self.min_score)

    def answer(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        generator_fn: Callable[[str, Sequence[RetrievedChunk]], str] | None = None,
    ) -> dict:
        """Run stages 5-6 (retrieve + grounded generation or abstention)."""
        retrieved = self.retrieve(query, top_k=top_k)
        return generate_grounded_answer(
            query=query,
            retrieved=retrieved,
            generator_fn=generator_fn,
        )


EVALUATION_QUERIES: tuple[RetrievalEvalCase, ...] = (
    RetrievalEvalCase(
        query_id="Q01",
        topic="Census Block Group",
        query="What is a census block group and what does the 12th digit of its FIPS code identify?",
        expected_doc_ids=frozenset({"doc4"}),
    ),
    RetrievalEvalCase(
        query_id="Q02",
        topic="CA Housing Shortage",
        query="How large is California's housing unit shortage and how do CEQA appeals delay projects?",
        expected_doc_ids=frozenset({"doc2"}),
    ),
    RetrievalEvalCase(
        query_id="Q03",
        topic="Global Housing Crisis",
        query="What did Hilber and Schoni (2022) report about restrictive zoning, Japan, and the affordable housing crisis?",
        expected_doc_ids=frozenset({"doc3"}),
    ),
    RetrievalEvalCase(
        query_id="Q04",
        topic="CA GSP & Sectors (2025)",
        query="What was California's gross state product in 2025 and which sector had the largest GDP?",
        expected_doc_ids=frozenset({"doc5"}),
    ),
    RetrievalEvalCase(
        query_id="Q05",
        topic="California Employment",
        query="Which employer is California's largest single employer and how many workers are in the healthcare sector?",
        expected_doc_ids=frozenset({"doc5"}),
    ),
    RetrievalEvalCase(
        query_id="Q06",
        topic="Right to Housing",
        query="Which core components define the right to adequate housing under ICESCR and the Grootboom case?",
        expected_doc_ids=frozenset({"doc6"}),
    ),
    RetrievalEvalCase(
        query_id="Q07",
        topic="Geography & Rivers",
        query="Which rivers drain the Central Valley into San Francisco Bay and how high is Mount Whitney?",
        expected_doc_ids=frozenset({"doc1"}),
    ),
    RetrievalEvalCase(
        query_id="Q08",
        topic="Parks & Transit Guide",
        query="How many U.S. national parks are in California and which Bay Area airports connect to BART?",
        expected_doc_ids=frozenset({"doc7"}),
    ),
    RetrievalEvalCase(
        query_id="Q09",
        topic="Zoning & NIMBY Impact",
        query="How do single-family zoning regulations and NIMBY policies constrain housing supply and raise costs?",
        expected_doc_ids=frozenset({"doc2", "doc3"}),
    ),
    RetrievalEvalCase(
        query_id="Q10",
        topic="Silicon Valley Origins",
        query="How did Stanford University help grow Silicon Valley technology firms in the Bay Area?",
        expected_doc_ids=frozenset({"doc1", "doc5"}),
    ),
)

MULTILINGUAL_EVAL_QUERIES: tuple[RetrievalEvalCase, ...] = (
    RetrievalEvalCase(
        query_id="PT01",
        topic="Census Block Group (PT)",
        query="Qual é a menor unidade geográfica do censo dos Estados Unidos para dados amostrais e quantos habitantes ela costuma ter?",
        expected_doc_ids=frozenset({"doc4"}),
    ),
    RetrievalEvalCase(
        query_id="PT02",
        topic="CA Housing Shortage (PT)",
        query="Por que faltam milhões de moradias na Califórnia e como a lei ambiental CEQA e a resistência comunitária atrasam obras?",
        expected_doc_ids=frozenset({"doc2"}),
    ),
    RetrievalEvalCase(
        query_id="PT03",
        topic="California Economy (PT)",
        query="Qual foi o produto estadual bruto da Califórnia em 2025 e qual é o maior empregador único do estado?",
        expected_doc_ids=frozenset({"doc5"}),
    ),
    RetrievalEvalCase(
        query_id="PT04",
        topic="Right to Housing (PT)",
        query="Quais componentes fundamentais definem o direito à moradia adequada nos tratados internacionais de direitos humanos?",
        expected_doc_ids=frozenset({"doc6"}),
    ),
    RetrievalEvalCase(
        query_id="PT05",
        topic="Geography & Rivers (PT)",
        query="Quais rios drenam o Vale Central até a baía de São Francisco e qual a montanha mais alta dos Estados Unidos contíguos?",
        expected_doc_ids=frozenset({"doc1"}),
    ),
    RetrievalEvalCase(
        query_id="PT06",
        topic="Housing Crisis (PT)",
        query="Como leis restritivas de zoneamento e oposição local afetam o preço dos imóveis segundo pesquisas econômicas comparando países?",
        expected_doc_ids=frozenset({"doc2", "doc3"}),
    ),
)

ABSTENTION_QUERIES: tuple[str, ...] = (
    "What chemical reagents synthesize acetylsalicylic acid (aspirin) in an organic lab?",
    "How do transformer multi-head self-attention layers compute scaled dot-product weights?",
    "Which ingredients are used to bake traditional Portuguese pastel de nata custard tarts?",
)


def evaluate_retrieval(
    pipeline: RAGPipeline,
    cases: Sequence[RetrievalEvalCase] = EVALUATION_QUERIES,
    top_k: int = DEFAULT_TOP_K,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute Hit@k, document Recall@k, and chunk Precision@k over evaluation cases."""
    rows: list[dict] = []
    for case in cases:
        retrieved = pipeline.retrieve(case.query, top_k=top_k)
        retrieved_docs_seq = [item.chunk.doc_id for item in retrieved]
        retrieved_docs_set = set(retrieved_docs_seq)
        matched_docs = case.expected_doc_ids & retrieved_docs_set

        hit_at_k = 1.0 if matched_docs else 0.0
        recall_at_k = len(matched_docs) / len(case.expected_doc_ids)
        precision_at_k = (
            sum(1 for doc_id in retrieved_docs_seq if doc_id in case.expected_doc_ids)
            / len(retrieved_docs_seq)
            if retrieved_docs_seq
            else 0.0
        )

        rows.append(
            {
                "Topic": case.topic,
                "Expected": ",".join(sorted(case.expected_doc_ids)),
                "Retrieved": ",".join(retrieved_docs_seq) if retrieved_docs_seq else "-",
                "TopScore": retrieved[0].score if retrieved else 0.0,
                f"Hit@{top_k}": hit_at_k,
                f"Recall@{top_k}": recall_at_k,
                f"Precision@{top_k}": precision_at_k,
            }
        )

    df = pd.DataFrame(rows, index=[case.query_id for case in cases])
    summary = {
        f"hit_at_{top_k}": float(df[f"Hit@{top_k}"].mean()),
        f"recall_at_{top_k}": float(df[f"Recall@{top_k}"].mean()),
        f"precision_at_{top_k}": float(df[f"Precision@{top_k}"].mean()),
    }
    return df, summary


def evaluate_abstention(
    pipeline: RAGPipeline,
    queries: Sequence[str] = ABSTENTION_QUERIES,
    top_k: int = DEFAULT_TOP_K,
) -> pd.DataFrame:
    """Verify out-of-domain queries fall below min_score and abstain cleanly."""
    store = pipeline._require_store()
    rows: list[dict] = []
    for query in queries:
        raw_top = retrieve(query, store, top_k=1, min_score=0.0)
        raw_max_score = raw_top[0].score if raw_top else 0.0
        result = pipeline.answer(query, top_k=top_k)
        rows.append(
            {
                "Query": textwrap.shorten(query, width=54, placeholder="..."),
                "RawMaxScore": raw_max_score,
                "Chunks": len(result["retrieved"]),
                "Abstained": "Yes" if result["abstained"] else "No",
            }
        )
    return pd.DataFrame(rows, index=[f"OOD{i:02d}" for i in range(1, len(queries) + 1)])


def _print_section(title: str) -> None:
    """Print a visual major-section banner for terminal output."""
    bar = "=" * 92
    print(f"\n{bar}\n{title}\n{bar}")


def _print_subsection(title: str) -> None:
    """Print a crisp subsection divider."""
    print(f"\n--- {title} ---")


def _corpus_summary_table(documents: Sequence[dict], chunks: Sequence[Chunk]) -> pd.DataFrame:
    """Build a compact per-document summary showing chunk distribution."""
    chunk_counts: dict[str, int] = {}
    for chunk in chunks:
        chunk_counts[chunk.doc_id] = chunk_counts.get(chunk.doc_id, 0) + 1

    rows = [
        {
            "File": doc["filename"],
            "Title": textwrap.shorten(doc["title"], width=36, placeholder="..."),
            "Words": len(doc["text"].split()),
            "Chunks": chunk_counts.get(doc["id"], 0),
        }
        for doc in documents
    ]
    return pd.DataFrame(rows, index=[doc["id"] for doc in documents])


def _print_formatted_sample(
    title: str,
    pipeline: RAGPipeline,
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> None:
    """Print a structured retrieval + generation inspection card for a single query."""
    store = pipeline._require_store()
    result = pipeline.answer(query, top_k=top_k)
    retrieved: list[RetrievedChunk] = result["retrieved"]

    _print_subsection(title)
    print(textwrap.fill(query, width=92, initial_indent="Query    : ", subsequent_indent="           "))

    if result["abstained"]:
        raw_top = retrieve(query, store, top_k=1, min_score=0.0)
        if raw_top and raw_top[0].score > 0.0:
            best = raw_top[0]
            excerpt = textwrap.shorten(best.chunk.text, width=54, placeholder="...")
            print(
                f"Decision : ABSTAINED (0 chunks >= min_score={pipeline.min_score:.2f}; "
                f"closest={best.score:.4f})"
            )
            print(
                f"Evidence : Below threshold -> {best.chunk.chunk_id} "
                f"({best.chunk.doc_id}, score={best.score:.4f}): \"{excerpt}\""
            )
        else:
            print(f"Decision : ABSTAINED (0 chunks >= min_score={pipeline.min_score:.2f}; closest=0.0000)")
            print("Evidence : None (zero lexical/semantic overlap with indexed chunks)")
        print("Answer   :")
        print(textwrap.fill(result["answer"], width=90, initial_indent="  ", subsequent_indent="  "))
        print("Sources  : None")
        return

    print(f"Decision : ANSWERED ({len(retrieved)} chunks >= min_score={pipeline.min_score:.2f})")
    evidence_rows = [
        {
            "Chunk": item.chunk.chunk_id,
            "Doc": item.chunk.doc_id,
            "Score": item.score,
            "Excerpt": textwrap.shorten(item.chunk.text, width=52, placeholder="..."),
        }
        for item in retrieved
    ]
    evidence_df = pd.DataFrame(
        evidence_rows,
        index=[f"#{item.rank}" for item in retrieved],
    )
    print("Evidence :")
    print(textwrap.indent(format_table(evidence_df, index_label="Rank"), "  "))

    body, _, _ = result["answer"].partition("\nSources:")
    print("Answer   :")
    for snippet in re.split(r"(?=\[doc\d+\])", body.strip()):
        cleaned = snippet.strip()
        if cleaned:
            print(textwrap.fill(cleaned, width=90, initial_indent="  • ", subsequent_indent="    "))
    print("Sources  :")
    for cite in result["citations"]:
        print(f"  - [{cite['doc_id']}] {cite['title']} — {cite['source_url']}")


def _run_pipeline_report(
    pipeline: RAGPipeline,
    section_title: str,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    """Build index, print organized evaluation sections, and return summary metrics."""
    store = pipeline.build()
    _print_section(section_title)

    cache_info = ""
    if isinstance(pipeline.embedder, OllamaEmbedder):
        cache_origin = "disk cache" if pipeline.embedder.last_loaded_from_cache else "computed via HTTP"
        cache_info = f" | Origin: {cache_origin}"

    print(
        f"Embedder: {pipeline.embedder.name} | Dimension: {store.embedding_dim} | "
        f"min_score threshold: {pipeline.min_score:.2f} | top_k: {top_k}{cache_info}"
    )

    en_df, en_summary = evaluate_retrieval(pipeline, EVALUATION_QUERIES, top_k=top_k)
    _print_subsection(f"A) English Queries ({len(EVALUATION_QUERIES)} queries)")
    print(format_table(en_df, index_label="ID"))
    print(
        f"Mean EN -> Hit@{top_k}: {en_summary[f'hit_at_{top_k}']:.4f} | "
        f"Recall@{top_k}: {en_summary[f'recall_at_{top_k}']:.4f} | "
        f"Precision@{top_k}: {en_summary[f'precision_at_{top_k}']:.4f}"
    )

    pt_df, pt_summary = evaluate_retrieval(pipeline, MULTILINGUAL_EVAL_QUERIES, top_k=top_k)
    _print_subsection(f"B) Cross-Lingual Portuguese Queries ({len(MULTILINGUAL_EVAL_QUERIES)} queries)")
    print(format_table(pt_df, index_label="ID"))
    print(
        f"Mean PT -> Hit@{top_k}: {pt_summary[f'hit_at_{top_k}']:.4f} | "
        f"Recall@{top_k}: {pt_summary[f'recall_at_{top_k}']:.4f} | "
        f"Precision@{top_k}: {pt_summary[f'precision_at_{top_k}']:.4f}"
    )

    ood_df = evaluate_abstention(pipeline, ABSTENTION_QUERIES, top_k=top_k)
    _print_subsection(f"C) Out-of-Domain Abstention Check ({len(ABSTENTION_QUERIES)} OOD queries)")
    print(format_table(ood_df, index_label="ID"))

    abstention_rate = float((ood_df["Abstained"] == "Yes").mean())
    return {
        "Embedder": pipeline.embedder.name,
        "Dim": store.embedding_dim,
        f"EN Hit@{top_k}": en_summary[f"hit_at_{top_k}"],
        f"EN Rec@{top_k}": en_summary[f"recall_at_{top_k}"],
        f"EN Prec@{top_k}": en_summary[f"precision_at_{top_k}"],
        f"PT Hit@{top_k}": pt_summary[f"hit_at_{top_k}"],
        f"PT Rec@{top_k}": pt_summary[f"recall_at_{top_k}"],
        f"PT Prec@{top_k}": pt_summary[f"precision_at_{top_k}"],
        "OOD Abst": abstention_rate,
    }


def main() -> None:
    """Evaluate lexical TF-IDF baseline and, when available, dense Ollama embeddings."""
    load_dotenv(override=False)
    top_k = DEFAULT_TOP_K
    ollama_url = os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).strip()
    ollama_model = os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL).strip()
    ollama_ready = is_ollama_available(base_url=ollama_url, model=ollama_model)
    total_steps = 5 if ollama_ready else 4

    lexical_pipeline = RAGPipeline(provider="tfidf")
    lexical_pipeline.build()

    _print_section(f"[1/{total_steps}] Knowledge Base & Chunking (Stages 1 & 2)")
    print(
        f"Documents: {lexical_pipeline.vector_store.num_documents} | "
        f"Total Chunks: {lexical_pipeline.vector_store.num_chunks} | "
        f"chunk_size={lexical_pipeline.chunk_size} | overlap={lexical_pipeline.overlap}"
    )
    corpus_df = _corpus_summary_table(lexical_pipeline.documents, lexical_pipeline.chunks)
    print(format_table(corpus_df, index_label="Doc"))

    comparisons: list[dict] = [
        _run_pipeline_report(
            lexical_pipeline,
            f"[2/{total_steps}] Lexical Pipeline — Deterministic Baseline (TF-IDF)",
            top_k=top_k,
        )
    ]

    dense_pipeline: RAGPipeline | None = None
    if ollama_ready:
        dense_pipeline = RAGPipeline(
            provider="ollama",
            embedding_model=ollama_model,
            ollama_base_url=ollama_url,
        )
        comparisons.append(
            _run_pipeline_report(
                dense_pipeline,
                f"[3/{total_steps}] Semantic Pipeline — Dense Embeddings ({ollama_model})",
                top_k=top_k,
            )
        )
    else:
        print(
            f"\n[Notice] Ollama ({ollama_url}) or model '{ollama_model}' unavailable in this environment; "
            "running TF-IDF baseline only."
        )

    comp_step = 4 if ollama_ready else 3
    _print_section(f"[{comp_step}/{total_steps}] Comparative Retrieval Summary")
    comp_df = pd.DataFrame(comparisons).set_index("Embedder")
    print(format_table(comp_df, index_label="Model"))

    active_pipeline = dense_pipeline or lexical_pipeline
    _print_section(f"[{total_steps}/{total_steps}] Active Model Inference Samples (Stages 5 & 6)")
    print(
        f"Active Embedder: {active_pipeline.embedder.name} | "
        f"min_score: {active_pipeline.min_score:.2f} | top_k: {top_k}"
    )
    _print_formatted_sample(
        f"Sample 1 — In-Domain English Query ({EVALUATION_QUERIES[3].query_id})",
        active_pipeline,
        EVALUATION_QUERIES[3].query,
        top_k=top_k,
    )
    _print_formatted_sample(
        f"Sample 2 — Cross-Lingual Portuguese Query ({MULTILINGUAL_EVAL_QUERIES[0].query_id})",
        active_pipeline,
        MULTILINGUAL_EVAL_QUERIES[0].query,
        top_k=top_k,
    )
    _print_formatted_sample(
        "Sample 3 — Out-of-Domain Query (OOD01 Abstention)",
        active_pipeline,
        ABSTENTION_QUERIES[0],
        top_k=top_k,
    )


if __name__ == "__main__":
    main()
