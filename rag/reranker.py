"""
Cross-encoder reranker: re-scores retrieved chunks for better precision.
Uses BAAI/bge-reranker-base by default.
"""

from loguru import logger
from rag.chunker import Chunk

_reranker = None


def _get_reranker(model_name: str = "BAAI/bge-reranker-base"):
    global _reranker
    if _reranker is None:
        from FlagEmbedding import FlagReranker
        logger.info(f"Loading reranker: {model_name}")
        _reranker = FlagReranker(model_name, use_fp16=True)
    return _reranker


def rerank(
    query: str,
    candidates: list[tuple[Chunk, float]],
    top_k: int = 5,
    model_name: str = "BAAI/bge-reranker-base",
) -> list[tuple[Chunk, float]]:
    if not candidates:
        return []

    reranker = _get_reranker(model_name)
    pairs = [[query, chunk.text] for chunk, _ in candidates]
    scores = reranker.compute_score(pairs, normalize=True)

    reranked = sorted(
        zip([c for c, _ in candidates], scores),
        key=lambda x: x[1],
        reverse=True,
    )
    return reranked[:top_k]
