"""Resident loaders for the two Qwen3 retrieval models.

``Embedder`` wraps ``sentence_transformers.SentenceTransformer``
(Qwen3-Embedding-0.6B, 1024-dim, L2-normalized); ``Reranker`` wraps
``CrossEncoder`` (Qwen3-Reranker-0.6B, yes/no logit-diff relevance). Each is
loaded once per process and stays resident. On CPU we force float32 to dodge
the bfloat16 CPU slowdown the embedding model reports on load.

Query vs document asymmetry (per the official model cards): the query carries
a task instruction, the document is encoded as-is. Keep this identical in the
indexer (docs) and the retriever (queries) or retrieval quality drops.
"""
from __future__ import annotations

import numpy as np
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import settings

# Tailored to the game. Both models are instruction-aware; a specific instruct
# beats the generic "web search query" default by roughly 1-5% (per the cards).
QUERY_INSTRUCT = (
    "Given a question about Dungeons & Dragons 5th-edition rules, creatures, "
    "items, abilities, or game mechanics, retrieve the passage from the "
    "System Reference Document that answers it."
)
RERANK_INSTRUCT = (
    "Judge whether the document answers the player's question about Dungeons "
    "& Dragons 5th-edition rules, creatures, items, or game mechanics."
)


class Embedder:
    """Qwen3-Embedding-0.6B. ``encode`` returns L2-normalized vectors."""

    def __init__(self, model_name: str = settings.embed_model) -> None:
        dtype = torch.float32 if settings.device == "cpu" else torch.bfloat16
        self.model = SentenceTransformer(
            model_name,
            device=settings.device,
            model_kwargs={"dtype": dtype},
        )
        try:
            self.dim = int(self.model.get_sentence_embedding_dimension())
        except Exception:  # noqa: BLE001 - dim-probe fallback if the getter is missing
            self.dim = int(self.model.encode("dim probe", convert_to_numpy=True).shape[1])

    def encode(self, texts, is_query: bool = False) -> np.ndarray:
        """L2-normalized embeddings for ``texts``. Queries get the instruct prefix."""
        if isinstance(texts, str):
            texts = [texts]
        if is_query:
            texts = [f"Instruct: {QUERY_INSTRUCT}\nQuery: {t}" for t in texts]
        return self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )


class Reranker:
    """Qwen3-Reranker-0.6B. ``score`` returns one 0-1 score per passage."""

    def __init__(
        self, model_name: str = settings.rerank_model, max_chars: int = settings.rerank_max_chars
    ) -> None:
        dtype = torch.float32 if settings.device == "cpu" else torch.bfloat16
        self.model = CrossEncoder(
            model_name,
            device=settings.device,
            model_kwargs={"dtype": dtype},
            prompts={"game": RERANK_INSTRUCT},
            default_prompt_name="game",
        )
        self.max_chars = max_chars

    def score(self, query: str, passages) -> list[float]:
        """Relevance per passage. Each passage is ranked on its first ``max_chars``
        (a bounded prefix); the caller keeps the full text, so this only affects
        scoring speed, never what is returned."""
        passages = [p[: self.max_chars] for p in passages]
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        raw = self.model.predict(
            pairs,
            activation_fn=torch.nn.Sigmoid(),
            show_progress_bar=False,
        )
        return [float(s) for s in raw]
