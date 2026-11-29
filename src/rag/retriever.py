"""Hybrid SRD retrieval: dense (Qdrant) + BM25 (in-memory) -> RRF -> rerank.

The dense leg is Qdrant (Qwen3-Embedding-0.6B vectors). The sparse leg is a
BM25 index the retriever builds in memory from the passage text stored in the
Qdrant payload (single source of truth — no second corpus to keep in sync). Both
legs return ranked candidate ids, fused with Reciprocal Rank Fusion; the fused
top-k is re-scored by the Qwen3-Reranker-0.6B cross-encoder and the best
``final_top_k`` passages are returned.

``RulesToolHandler`` adapts the retriever to the GM's ``ToolHandler`` contract
for the ``search_rules`` tool.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import pydantic
from qdrant_client import QdrantClient

from src.config import settings
from src.rag.models import Embedder, Reranker

_TOKEN = re.compile(r"[a-z0-9]+")
RRF_K = 60.0  # standard reciprocal-rank-fusion constant


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class RetrievedPassage:
    id: int
    section: str
    text: str
    score: float  # final rerank score (0..1)
    source: str  # "dense", "bm25", or "both"
    dense_rank: int | None = None  # 1-based rank in the dense list
    bm25_rank: int | None = None  # 1-based rank in the BM25 list


class BM25:
    """Minimal Okapi BM25 over a fixed corpus (the SRD passages)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tf: list[dict[str, int]] = []
        self._dl = [0] * len(docs)
        df: dict[str, int] = {}
        for d in docs:
            freq: dict[str, int] = {}
            for t in d:
                freq[t] = freq.get(t, 0) + 1
            self._tf.append(freq)
            self._dl.append(len(d))
            for t in freq:
                df[t] = df.get(t, 0) + 1
        n = len(docs) or 1
        self._avgdl = (sum(self._dl) / n) if any(self._dl) else 0.0
        self._idf = {t: math.log(1.0 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self._tf)
        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for i, freq in enumerate(self._tf):
                f = freq.get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * self._dl[i] / (self._avgdl or 1.0))
                scores[i] += idf * (f * (self.k1 + 1.0)) / denom
        return scores


class Retriever:
    """Dense (Qdrant) + sparse (BM25) hybrid search with cross-encoder rerank."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        client: QdrantClient | None = None,
        collection: str = settings.qdrant_collection,
        bm25_top_k: int = settings.bm25_top_k,
        dense_top_k: int = settings.dense_top_k,
        fused_top_k: int = settings.fused_top_k,
        final_top_k: int = settings.final_top_k,
    ) -> None:
        self.embedder = embedder or Embedder()
        self.reranker = reranker or Reranker()
        self.client = client or QdrantClient(url=settings.qdrant_url, prefer_grpc=False)
        self.collection = collection
        self.bm25_top_k, self.dense_top_k = bm25_top_k, dense_top_k
        self.fused_top_k, self.final_top_k = fused_top_k, final_top_k
        self._payload: dict[int, dict[str, str]] = {}
        self._bm25: BM25 | None = None
        self._ids: list[int] = []

    def load(self) -> None:
        """Read passage text from Qdrant and build the in-memory BM25 index."""
        self._payload = {}
        offset: int | None = None
        while True:
            page, offset = self.client.scroll(
                collection_name=self.collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for h in page:
                self._payload[int(h.payload["id"])] = {
                    "text": h.payload["text"],
                    "section": h.payload.get("section", ""),
                    "heading": h.payload.get("heading", ""),
                }
            if offset is None or not page:
                break
        self._ids = sorted(self._payload)
        self._bm25 = BM25([_tokenize(self._payload[i]["text"]) for i in self._ids])
        print(f"retriever loaded {len(self._ids)} passages; BM25 built")

    def _ensure_loaded(self) -> None:
        if self._bm25 is None:
            self.load()

    def _dense(self, query: str) -> list[tuple[int, int]]:
        vec = self.embedder.encode([query], is_query=True)[0].tolist()
        res = self.client.query_points(
            collection_name=self.collection, query=vec, limit=self.dense_top_k, with_payload=True
        )
        return [(int(h.payload["id"]), r + 1) for r, h in enumerate(res.points)]

    def _bm25_ranked(self, query: str) -> list[tuple[int, int]]:
        assert self._bm25 is not None
        scores = self._bm25.score(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self._ids[i], r + 1) for r, i in enumerate(order) if scores[i] > 0][: self.bm25_top_k]

    @staticmethod
    def _fuse(dense: list[tuple[int, int]], bm25: list[tuple[int, int]]) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for pid, rank in dense:
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (RRF_K + rank)
        for pid, rank in bm25:
            fused[pid] = fused.get(pid, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)

    def search(self, query: str) -> list[RetrievedPassage]:
        self._ensure_loaded()
        dense, bm25 = self._dense(query), self._bm25_ranked(query)
        fused = self._fuse(dense, bm25)[: self.fused_top_k]
        if not fused:
            return []
        texts = [self._payload[pid]["text"] for pid, _ in fused]
        rerank = self.reranker.score(query, texts)
        dset, bset = dict(dense), dict(bm25)
        out = [
            RetrievedPassage(
                id=pid,
                section=self._payload[pid]["section"],
                text=self._payload[pid]["text"],
                score=s,
                source="both" if (pid in dset and pid in bset) else ("dense" if pid in dset else "bm25"),
                dense_rank=dset.get(pid),
                bm25_rank=bset.get(pid),
            )
            for (pid, _), s in zip(fused, rerank)
        ]
        out.sort(key=lambda p: p.score, reverse=True)
        return out[: self.final_top_k]


# --- search_rules tool --------------------------------------------------------


class SearchRulesArgs(pydantic.BaseModel):
    query: str = pydantic.Field(description="The rules question or topic to look up in the SRD.")


def search_rules_spec() -> dict[str, Any]:
    """OpenAI function-calling spec for the ``search_rules`` tool."""
    schema = SearchRulesArgs.model_json_schema()
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {
            "name": "search_rules",
            "description": (
                "Search the SRD (Dungeons & Dragons 5e System Reference Document) for the passage that "
                "answers a rules, creature, item, or spell question. Use whenever you need authoritative "
                "5e rules or exact numbers (AC, HP, save DC, damage, range)."
            ),
            "parameters": schema,
        },
    }


class RulesToolHandler:
    """Implements the GM ``ToolHandler`` contract for ``search_rules``.

    Structurally matches :class:`src.gm.tools.ToolHandler` (``handle(name, args)``)
    without importing it, keeping the RAG layer free of GM dependencies.
    """

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever

    def handle(self, name: str, args: dict[str, Any]) -> Any:
        if name != "search_rules":
            raise ValueError(f"not a rules tool: {name!r}")
        a = SearchRulesArgs.model_validate(args)
        results = self.retriever.search(a.query)
        if not results:
            return "No relevant SRD passage found."
        return "\n\n---\n\n".join(
            f"[{r.section}] (rerank {r.score:.3f}, via {r.source})\n{r.text}" for r in results
        )
