"""Central configuration, read from environment variables (12-factor style)."""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    embedder: str          # "tfidf" (offline, light) or "sbert" (semantic)
    sbert_model: str
    llm_backend: str       # "extractive" (no LLM) or "ollama" (local LLM)
    ollama_url: str
    ollama_model: str
    chunk_words: int
    overlap_words: int
    top_k: int
    min_score: float       # retrieval confidence threshold -> "I don't know"
    index_dir: str
    docs_dir: str


def get_settings() -> Settings:
    return Settings(
        embedder=os.getenv("EMBEDDER", "tfidf"),
        sbert_model=os.getenv("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        llm_backend=os.getenv("LLM_BACKEND", "extractive"),
        ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
        chunk_words=int(os.getenv("CHUNK_WORDS", "80")),
        overlap_words=int(os.getenv("OVERLAP_WORDS", "20")),
        top_k=int(os.getenv("TOP_K", "4")),
        min_score=float(os.getenv("MIN_SCORE", "0.12")),
        index_dir=os.getenv("INDEX_DIR", "storage"),
        docs_dir=os.getenv("DOCS_DIR", "data/sample_docs"),
    )
