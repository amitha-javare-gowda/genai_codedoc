"""
High-level retriever: combines VectorStore search + reranker into a single call.
Returns ranked chunks with confidence scores for citation.
"""

from dataclasses import dataclass

import yaml
from loguru import logger

from rag.chunker import Chunk
from rag.embedder import VectorStore
from rag.reranker import rerank

_cfg = yaml.safe_load(open("configs/config.yaml"))["rag"]


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    citation: str  # Human-readable "path/to/file.py:42-67"


class Retriever:
    def __init__(self, vector_store: VectorStore):
        self.vs = vector_store
        self.top_k_retrieve = _cfg["top_k_retrieve"]
        self.top_k_rerank = _cfg["top_k_rerank"]

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        # Step 1: fast ANN search
        candidates = self.vs.search(query, top_k=self.top_k_retrieve)
        if not candidates:
            return []

        # Step 2: cross-encoder reranking
        try:
            ranked = rerank(query, candidates, top_k=self.top_k_rerank)
        except Exception as e:
            logger.warning(f"Reranker failed ({e}), using raw scores")
            ranked = sorted(candidates, key=lambda x: x[1], reverse=True)[: self.top_k_rerank]

        return [
            RetrievedChunk(
                chunk=chunk,
                score=score,
                citation=f"{chunk.file}:{chunk.start_line}-{chunk.end_line}",
            )
            for chunk, score in ranked
        ]

    def format_context(self, retrieved: list[RetrievedChunk]) -> str:
        parts = []
        for r in retrieved:
            header = f"# [{r.citation}] ({r.chunk.chunk_type}: {r.chunk.name or 'file'})"
            parts.append(f"{header}\n```{r.chunk.language}\n{r.chunk.text}\n```")
        return "\n\n".join(parts)
