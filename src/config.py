"""Environment-driven settings for the ML core.

Every value is overridable via env vars; defaults match ``docker-compose.yml``
and the local vLLM/Qdrant endpoints. Construct a fresh ``Settings`` explicitly
in tests, or use the process-wide ``settings`` singleton.
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


@dataclass(frozen=True)
class Settings:
    # LLM — vLLM OpenAI-compatible endpoint
    llm_base_url: str
    llm_api_key: str
    llm_model: str

    # Vector DB
    qdrant_url: str
    qdrant_collection: str

    # Game-state DB (owned by the backend team; consumed only by the tool handler)
    postgres_url: str

    # Retrieval models + placement
    embed_model: str
    rerank_model: str
    device: str

    # RAG corpus
    srd_path: str

    # Retrieval knobs
    bm25_top_k: int
    dense_top_k: int
    fused_top_k: int
    final_top_k: int
    # Rerank relevance is judged on a bounded prefix of each passage; the full
    # text is still returned to the model. Cross-encoder cost scales with input
    # length, so this caps the CPU rerank cost on long passages.
    rerank_max_chars: int

    # Generation
    max_tokens: int
    temperature: float

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:9999/v1"),
            llm_api_key=os.getenv("LLM_API_KEY", "not-needed"),
            llm_model=os.getenv("LLM_MODEL", "nvidia/Qwen3.8-27B-NVFP4"),
            qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            qdrant_collection=os.getenv("QDRANT_COLLECTION", "dnd_rules"),
            postgres_url=os.getenv(
                "POSTGRES_URL",
                "postgresql://dnd_user:dnd_pass@localhost:5432/dnd_db",
            ),
            embed_model=os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B"),
            rerank_model=os.getenv("RERANK_MODEL", "Qwen/Qwen3-Reranker-0.6B"),
            device=os.getenv("DEVICE", "cpu"),
            srd_path=os.getenv(
                "SRD_PATH", "data/srd/OGL-SRD5/D&D 5E SRD v5.1 Compilation.md"
            ),
            bm25_top_k=_int("BM25_TOP_K", 30),
            dense_top_k=_int("DENSE_TOP_K", 30),
            # Rerank only the top RRF candidates: the CPU cross-encoder is the
            # dominant latency cost (~0.4s/passage at full batch), and we keep
            # only final_top_k=8. Reranking 15 gives 7 slack over the 8 we
            # return, so recall is preserved while cutting the rerank ~3.3x.
            fused_top_k=_int("FUSED_TOP_K", 15),
            final_top_k=_int("FINAL_TOP_K", 8),
            # Default just under the chunker's 1400-char passage cap so the
            # heading + core definition are always seen; raise to 1400 to rerank
            # on full passages.
            rerank_max_chars=_int("RERANK_MAX_CHARS", 900),
            max_tokens=_int("MAX_TOKENS", 1024),
            temperature=_float("TEMPERATURE", 0.7),
        )


settings = Settings.from_env()
