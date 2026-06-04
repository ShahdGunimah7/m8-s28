"""Module 8 — Thursday Stretch (Honors Track): Cross-Encoder Re-Ranking.

Add a cross-encoder re-ranking stage to the lab's hybrid retriever and
evaluate the cost/benefit. Cross-encoders score (query, passage) pairs
jointly rather than independently — they produce a more discriminative
ranking, but at a real latency cost.

Use cross-encoder/ms-marco-MiniLM-L-6-v2 from sentence-transformers.
"""

from __future__ import annotations

import weaviate
from retrieval_helpers import hybrid_search
from sentence_transformers import CrossEncoder

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Load cross-encoder once (performance optimization)
ce = CrossEncoder(CROSS_ENCODER_MODEL)


def cross_encoder_rerank(query: str, candidates: list[dict], k_out: int = 5) -> list[str]:
    """Re-rank candidates using cross-encoder."""

    if not candidates:
        return []

    # Build (query, text) pairs
    pairs = [(query, c["text"]) for c in candidates]

    # Score pairs
    scores = ce.predict(pairs)

    # Combine candidates with scores
    scored = list(zip(candidates, scores))

    # Sort descending by score
    scored.sort(key=lambda x: x[1], reverse=True)

    # Take top-k
    top = scored[:k_out]

    # Return doc_ids only
    return [item[0]["doc_id"] for item in top]


def rerank_search(
    client: weaviate.Client,
    query: str,
    embedder,
    k_in: int = 50,
    k_out: int = 5,
) -> list[str]:

    # Stage 1: Hybrid retrieval
    candidate_ids = hybrid_search(
        client,
        query,
        k_in,
        embedder
    )

    if not candidate_ids:
        return []

    # Stage 2: fetch from CORRECT class (Post)
    candidates = []

    for doc_id in candidate_ids:
        result = (
            client.query
            .get("Post", ["doc_id", "text"])
            .with_where({
                "path": ["doc_id"],
                "operator": "Equal",
                "valueString": doc_id
            })
            .with_limit(1)
            .do()
        )

        try:
            obj = result["data"]["Get"]["Post"][0]

            candidates.append({
                "doc_id": obj["doc_id"],
                "text": obj["text"]
            })

        except (KeyError, IndexError, TypeError):
            continue

    if not candidates:
        return []

    return cross_encoder_rerank(query, candidates, k_out)