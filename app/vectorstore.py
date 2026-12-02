"""FAISS-backed vector store with save/load."""
import json
from pathlib import Path

import faiss
import joblib
import numpy as np

from .embeddings import SbertEmbedder


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.index = None
        self.chunks: list[dict] = []

    def build(self, chunks: list[dict]) -> None:
        if not chunks:
            raise ValueError("No chunks to index")
        texts = [c["text"] for c in chunks]
        if hasattr(self.embedder, "fit"):
            self.embedder.fit(texts)
        vectors = self.embedder.encode(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # cosine on normalised vecs
        self.index.add(np.ascontiguousarray(vectors))
        self.chunks = chunks

    def search(self, query: str, k: int = 4) -> list[dict]:
        q = np.ascontiguousarray(self.embedder.encode([query]))
        scores, ids = self.index.search(q, min(k, len(self.chunks)))
        return [
            {**self.chunks[i], "score": float(s)}
            for s, i in zip(scores[0], ids[0]) if i >= 0
        ]

    def save(self, directory: str) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "index.faiss"))
        (d / "chunks.json").write_text(json.dumps(self.chunks), encoding="utf-8")
        meta = {"embedder": self.embedder.name}
        if self.embedder.name == "tfidf":
            joblib.dump(self.embedder, d / "embedder.joblib")
        else:
            meta["model"] = self.embedder.model_name
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, directory: str) -> "VectorStore":
        d = Path(directory)
        if not (d / "index.faiss").exists():
            raise FileNotFoundError(f"No index in {directory}")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        embedder = (joblib.load(d / "embedder.joblib") if meta["embedder"] == "tfidf"
                    else SbertEmbedder(meta["model"]))
        store = cls(embedder)
        store.index = faiss.read_index(str(d / "index.faiss"))
        store.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        return store
