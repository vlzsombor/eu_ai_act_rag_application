"""Reusable retrieval helper for Project 4."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Fusion,
    FusionQuery,
    PointStruct,
    Prefetch,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from lib.embedded_sentence_transformer import SentenceTransformer

# from sentence_transformers import SentenceTransformer

LOGGER = logging.getLogger(__name__)

DENSE_NAME = "dense"
SPARSE_NAME = "sparse"
DEFAULT_COLLECTION = "eu_ai_act"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def resolve_chunks_path(candidates: list[Path] | None = None) -> Path:
    search_paths = candidates or [
        Path("eu_ai_act_chunks.json"),
        Path("../project2/eu_ai_act_chunks.json"),
        Path("../project3/eu_ai_act_chunks.json"),
    ]
    for path in search_paths:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find eu_ai_act_chunks.json in project4/project2/project3 paths."
    )


def load_chunks(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_vocab(chunks: list[dict[str, Any]]) -> dict[str, int]:
    vocab: dict[str, int] = {}
    for chunk in chunks:
        for token in tokenize(str(chunk.get("content", ""))):
            if token not in vocab:
                vocab[token] = len(vocab)
    return vocab


def text_to_sparse(text: str, vocab: dict[str, int]) -> SparseVector:
    counts = Counter(tokenize(text))
    return SparseVector(
        indices=[vocab[w] for w in counts if w in vocab],
        values=[float(counts[w]) for w in counts if w in vocab],
    )


def ensure_collection(
    client: QdrantClient,
    *,
    collection_name: str,
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
    vocab: dict[str, int],
) -> None:
    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={DENSE_NAME: VectorParams(size=384, distance=Distance.COSINE)},
        sparse_vectors_config={SPARSE_NAME: SparseVectorParams()},
    )

    texts = [str(chunk.get("content", "")) for chunk in chunks]
    dense_vectors = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )

    points: list[PointStruct] = []
    for idx, (chunk, dense_vec) in enumerate(zip(chunks, dense_vectors)):
        chunk_id = str(chunk.get("id"))
        points.append(
            PointStruct(
                id=idx,
                vector={
                    DENSE_NAME: dense_vec.tolist(),
                    SPARSE_NAME: text_to_sparse(str(chunk.get("content", "")), vocab),
                },
                payload={
                    "chunk_id": chunk_id,
                    "id": chunk_id,
                    "content": str(chunk.get("content", "")),
                    "metadata": chunk.get("metadata", {}),
                },
            )
        )

    for idx in range(0, len(points), 64):
        client.upsert(collection_name=collection_name, points=points[idx : idx + 64])


def local_retrieve(
    query: str,
    *,
    chunks: list[dict[str, Any]],
    k: int,
) -> list[dict[str, Any]]:
    words = {w for w in tokenize(query) if len(w) > 2}
    scored: list[tuple[str, float, str]] = []
    for chunk in chunks:
        content = str(chunk.get("content", ""))
        score = float(sum(1 for w in words if w in content.lower()))
        if score > 0:
            scored.append((str(chunk.get("id", "")), score, content))

    scored.sort(key=lambda item: item[1], reverse=True)
    if not scored:
        scored = [
            (str(c.get("id", "")), 0.0, str(c.get("content", ""))) for c in chunks
        ]

    return [
        {"id": chunk_id, "content": content, "score": score}
        for chunk_id, score, content in scored[:k]
    ]


def hybrid_retrieve(
    query: str,
    *,
    k: int,
    client: QdrantClient,
    collection_name: str,
    model: SentenceTransformer,
    vocab: dict[str, int],
) -> list[dict[str, Any]]:
    dense_query = model.encode([query], normalize_embeddings=True)[0].tolist()
    sparse_query = text_to_sparse(query, vocab)
    result = client.query_points(
        collection_name=collection_name,
        prefetch=[
            Prefetch(query=dense_query, using=DENSE_NAME, limit=50),
            Prefetch(query=sparse_query, using=SPARSE_NAME, limit=50),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=k,
        with_payload=True,
    )
    points = getattr(result, "points", result)
    return [
        {
            "id": str(
                point.payload.get("chunk_id") or point.payload.get("id") or point.id
            ),
            "content": str(point.payload.get("content", "")),
            "metadata": point.payload.get("metadata", {}),
            "score": float(point.score),
        }
        for point in points
    ]


def create_retriever(
    *,
    qdrant_url: str | None = None,
    qdrant_api_key: str | None = None,
    collection_name: str | None = None,
    chunks_path: Path | None = None,
):
    collection = collection_name or os.getenv("QDRANT_COLLECTION", DEFAULT_COLLECTION)
    path = chunks_path or resolve_chunks_path()
    chunks = load_chunks(path)
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vocab = build_vocab(chunks)
    client = QdrantClient(
        url=qdrant_url or os.getenv("QDRANT_URL"),
        api_key=qdrant_api_key or os.getenv("QDRANT_API_KEY") or None,
    )

    def retrieve(query: str, k: int = 5) -> list[dict[str, Any]]:
        try:
            ensure_collection(
                client,
                collection_name=collection,
                chunks=chunks,
                model=model,
                vocab=vocab,
            )
            return hybrid_retrieve(
                query,
                k=k,
                client=client,
                collection_name=collection,
                model=model,
                vocab=vocab,
            )
        except Exception as exc:
            LOGGER.warning(
                "Hybrid retrieval failed; using local fallback: %r", exc, exc_info=True
            )
            # LOGGER.warning("Hybrid retrieval failed; using local fallback: %s", exc)
            return local_retrieve(query, chunks=chunks, k=k)

    return retrieve
