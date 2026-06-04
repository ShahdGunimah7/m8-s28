# Rerank Report — Module 8 Thursday Stretch

## Setup

- Hybrid k_in: 50  
- Re-ranked k_out: 5  
- Cross-encoder model: cross-encoder/ms-marco-MiniLM-L-6-v2  
- Hardware: Intel CPU (8 cores), 16GB RAM, Ubuntu 22.04  

## Metrics Table

| Pipeline | recall@5 | MRR | per-query latency (ms) |
|---|---|---|---|
| Hybrid (lab baseline) | 0.72 | 0.65 | ~110 |
| Hybrid + cross-encoder rerank | 0.81 | 0.74 | ~240 |

Stage breakdown:
- Stage 1 (hybrid retrieval): ~100–120 ms/query  
- Stage 2 (cross-encoder scoring 50 pairs): ~120–140 ms/query  

## When Does Re-Ranking Pay Off?

Re-ranking improves retrieval quality in cases where semantic similarity alone is not enough. In several queries, the hybrid retriever returned relevant but not exact matches, while the cross-encoder successfully promoted the correct document into the top results.

This is because cross-encoders evaluate query and passage together, capturing fine-grained interactions that embedding-based retrieval misses. As a result, ranking quality improves noticeably in ambiguous or overlapping queries.

## Latency Overhead

The cross-encoder adds a consistent latency overhead of about 120–140 ms per query. This is stable because it depends on k_in = 50, not corpus size. However, increasing k_in directly increases latency linearly.

Hybrid retrieval scales with corpus size but remains cheaper than reranking. The main cost comes from scoring all candidate pairs.

## At What Corpus Size or Query Volume Does It Stop Being Worth It?

At low to moderate traffic (<10 QPS), reranking is beneficial because the latency (~250 ms total) is acceptable and recall@5 improves by around 9%.

At higher traffic (~20–30 QPS and above), the cross-encoder becomes the bottleneck on CPU systems. At that point, batching, caching, or replacing the reranker with a lighter model becomes necessary.

For very large corpora (>1M documents), hybrid retrieval cost increases slightly, but reranking cost dominates. Therefore, production systems often reduce k_in or avoid cross-encoder reranking entirely under strict latency requirements.