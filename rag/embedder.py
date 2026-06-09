"""
Embeds code chunks using CodeBERT and stores them in FAISS or ChromaDB.
"""

import hashlib
import json
import pickle
from pathlib import Path
from typing import Literal

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from rag.chunker import Chunk

EMBEDDING_MODEL = "microsoft/codebert-base"
_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def embed_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    model = _get_model()
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)


class VectorStore:
    def __init__(self, backend: Literal["faiss", "chromadb"] = "faiss", persist_dir: str = ".vectorstore"):
        self.backend = backend
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._index = None
        self._chunks: list[Chunk] = []

        if backend == "chromadb":
            import chromadb
            self._chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._chroma_client.get_or_create_collection(
                name="codebase",
                metadata={"hnsw:space": "cosine"},
            )

    def build(self, chunks: list[Chunk]):
        logger.info(f"Building vector store ({self.backend}) for {len(chunks)} chunks ...")
        texts = [c.text for c in chunks]
        embeddings = embed_texts(texts)

        if self.backend == "faiss":
            import faiss
            dim = embeddings.shape[1]
            self._index = faiss.IndexFlatIP(dim)  # inner product on normalized vecs = cosine
            self._index.add(embeddings.astype("float32"))
            self._chunks = chunks
            self._save_faiss()
        else:
            self._build_chroma(chunks, embeddings)

        logger.info("Vector store built.")

    def _save_faiss(self):
        import faiss
        faiss.write_index(self._index, str(self.persist_dir / "index.faiss"))
        with open(self.persist_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)

    def _load_faiss(self):
        import faiss
        idx_path = self.persist_dir / "index.faiss"
        chunks_path = self.persist_dir / "chunks.pkl"
        if idx_path.exists() and chunks_path.exists():
            self._index = faiss.read_index(str(idx_path))
            with open(chunks_path, "rb") as f:
                self._chunks = pickle.load(f)
            logger.info(f"Loaded FAISS index with {self._index.ntotal} vectors.")
            return True
        return False

    def _build_chroma(self, chunks: list[Chunk], embeddings: np.ndarray):
        ids = [c.id for c in chunks]
        docs = [c.text for c in chunks]
        metas = [
            {
                "file": c.file,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "chunk_type": c.chunk_type,
                "language": c.language,
                "name": c.name or "",
            }
            for c in chunks
        ]
        # ChromaDB upsert in batches
        batch = 500
        for i in range(0, len(chunks), batch):
            self._collection.upsert(
                ids=ids[i: i + batch],
                documents=docs[i: i + batch],
                embeddings=embeddings[i: i + batch].tolist(),
                metadatas=metas[i: i + batch],
            )

    def load(self) -> bool:
        if self.backend == "faiss":
            return self._load_faiss()
        # ChromaDB is already persistent
        return self._collection.count() > 0

    def search(self, query: str, top_k: int = 10) -> list[tuple[Chunk, float]]:
        q_vec = embed_texts([query])
        if self.backend == "faiss":
            return self._search_faiss(q_vec, top_k)
        return self._search_chroma(query, q_vec, top_k)

    def _search_faiss(self, q_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        if self._index is None:
            self._load_faiss()
        scores, idxs = self._index.search(q_vec.astype("float32"), top_k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx < 0:
                continue
            results.append((self._chunks[idx], float(score)))
        return results

    def _search_chroma(self, query: str, q_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]:
        res = self._collection.query(
            query_embeddings=q_vec.tolist(),
            n_results=top_k,
        )
        results = []
        for doc, meta, dist in zip(
            res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            chunk = Chunk(
                id=meta.get("id", ""),
                text=doc,
                file=meta["file"],
                start_line=meta["start_line"],
                end_line=meta["end_line"],
                chunk_type=meta["chunk_type"],
                language=meta["language"],
                name=meta.get("name") or None,
            )
            results.append((chunk, 1 - dist))  # convert distance to similarity
        return results
