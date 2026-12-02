"""The RAG pipeline: guard -> retrieve -> filter -> generate -> redact."""
import time

from .config import Settings, get_settings
from .embeddings import get_embedder
from .ingest import load_chunks
from .llm import generate
from .safety import detect_injection, redact_pii
from .vectorstore import VectorStore

NO_ANSWER = "I don't know based on the provided documents."
BLOCKED = "This request looks like a prompt-injection attempt, so I can't process it."


class RAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.s = settings or get_settings()
        self.store: VectorStore | None = None
        self.stats = {"requests": 0, "answered": 0, "no_answer": 0,
                      "blocked_injection": 0, "chunks_dropped_injection": 0}

    @property
    def ready(self) -> bool:
        return self.store is not None

    def build(self, docs_dir: str | None = None) -> int:
        chunks = load_chunks(docs_dir or self.s.docs_dir, self.s.chunk_words, self.s.overlap_words)
        if not chunks:
            raise ValueError("No supported documents (.txt/.md/.pdf) found")
        store = VectorStore(get_embedder(self.s))
        store.build(chunks)
        store.save(self.s.index_dir)
        self.store = store
        return len(chunks)

    def load_or_build(self) -> None:
        try:
            self.store = VectorStore.load(self.s.index_dir)
        except FileNotFoundError:
            try:
                self.build()
            except ValueError:
                self.store = None

    def ask(self, question: str, top_k: int | None = None) -> dict:
        t0 = time.perf_counter()
        self.stats["requests"] += 1
        result = {"answer": "", "status": "", "sources": [], "confidence": 0.0,
                  "backend": None, "dropped_chunks": 0}

        if detect_injection(question):
            self.stats["blocked_injection"] += 1
            result.update(answer=BLOCKED, status="blocked")
        elif not self.ready:
            raise RuntimeError("Index not ready. Add documents and call /ingest.")
        else:
            hits = self.store.search(question, k=top_k or self.s.top_k)
            hits = [h for h in hits if h["score"] >= self.s.min_score]
            safe = [h for h in hits if not detect_injection(h["text"])]  # indirect injection
            result["dropped_chunks"] = len(hits) - len(safe)
            self.stats["chunks_dropped_injection"] += result["dropped_chunks"]
            answer = ""
            if safe:
                answer, backend = generate(question, safe, self.s)
                result["backend"] = backend
            if safe and answer:
                result.update(answer=redact_pii(answer), status="answered",
                              confidence=round(safe[0]["score"], 3))
                self.stats["answered"] += 1
            else:
                result.update(answer=NO_ANSWER, status="no_answer")
                self.stats["no_answer"] += 1
            result["sources"] = [
                {"source": h["source"], "chunk_id": h["chunk_id"], "score": round(h["score"], 3),
                 "snippet": redact_pii(h["text"][:160])} for h in safe
            ]
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return result
