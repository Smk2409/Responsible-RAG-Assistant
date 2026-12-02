"""Pluggable embedders. Both return L2-normalised float32 vectors."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _normalise(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype("float32")


class TfidfEmbedder:
    """Lightweight lexical embedder: no model download, works offline/CI."""
    name = "tfidf"

    def __init__(self, max_features: int = 4096):
        self.vec = TfidfVectorizer(
            max_features=max_features, ngram_range=(1, 2),
            sublinear_tf=True, stop_words="english",
        )

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(self.vec.transform(texts).toarray())


class SbertEmbedder:
    """Semantic embedder (needs `pip install -r requirements-sbert.txt`)."""
    name = "sbert"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self.model.encode(texts), dtype="float32"))


def get_embedder(settings):
    if settings.embedder == "sbert":
        return SbertEmbedder(settings.sbert_model)
    return TfidfEmbedder()
