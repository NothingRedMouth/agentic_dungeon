"""Build the SRD retrieval index in Qdrant.

Reads the SRD, chunks it with :func:`src.rag.chunker.chunk_text` (the section-
based chunker), embeds every passage with the dense model, and upserts each as a
Qdrant point: a dense vector plus the passage ``section``/``text`` in the
payload. The payload text is the single source of truth the
:class:`retriever.Retriever` re-reads to build its BM25 (sparse) index, so the
index needs no side channel.

Run with ``python -m src.rag.indexer`` (add ``--force`` to rebuild an existing
collection).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.config import settings
from src.rag.chunker import chunk_text
from src.rag.models import Embedder

DIM = 1024


def build(force: bool = False) -> int:
    t0 = time.time()
    client = QdrantClient(url=settings.qdrant_url, prefer_grpc=False)
    embedder = Embedder()
    cfg = qm.VectorParams(size=DIM, distance=qm.Distance.COSINE)

    if client.collection_exists(settings.qdrant_collection):
        if not force:
            print(f"collection {settings.qdrant_collection!r} already exists; pass force=True to rebuild")
            return -1
        client.recreate_collection(collection_name=settings.qdrant_collection, vectors_config=cfg)
    else:
        client.create_collection(collection_name=settings.qdrant_collection, vectors_config=cfg)

    passages = chunk_text(Path(settings.srd_path).read_text(encoding="utf-8"), doc_id="srd")
    if not passages:
        raise SystemExit("chunker produced no passages")

    vectors = embedder.encode([p.text for p in passages])  # (N, DIM), L2-normalized
    # Upsert in batches: a single upsert of the whole collection exceeds Qdrant's
    # 32 MB per-request JSON limit. ~500 passages keeps each payload well under it.
    batch = 500
    for start in range(0, len(passages), batch):
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=[
                qm.PointStruct(
                    id=start + j,
                    vector=vectors[start + j].tolist(),
                    payload={"id": start + j, "section": c.heading, "text": c.text},
                )
                for j, c in enumerate(passages[start : start + batch])
            ],
            wait=True,
        )
    print(f"indexed {len(passages)} passages into {settings.qdrant_collection!r} in {time.time() - t0:.1f}s")
    return len(passages)


if __name__ == "__main__":
    force = "--force" in sys.argv
    ok = build(force=force)
    sys.exit(0 if ok in (-1, 0) else 1)
