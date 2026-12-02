"""Document loading and sentence-aware chunking."""
import re
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".txt", ".md", ".pdf"}


def read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def chunk_text(text: str, chunk_words: int = 80, overlap_words: int = 20) -> list[str]:
    """Group whole sentences into chunks of ~chunk_words, carrying overlap."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")
    flat = " ".join(text.split())
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", flat) if s.strip()]
    chunks, current, count = [], [], 0
    for sent in sentences:
        n = len(sent.split())
        if current and count + n > chunk_words:
            chunks.append(" ".join(current))
            carry, c = [], 0
            for prev in reversed(current):
                w = len(prev.split())
                if c + w > overlap_words:
                    break
                carry.insert(0, prev)
                c += w
            current, count = carry, c
        current.append(sent)
        count += n
    if current:
        chunks.append(" ".join(current))
    return chunks


def load_chunks(docs_dir: str, chunk_words: int, overlap_words: int) -> list[dict]:
    chunks: list[dict] = []
    for path in sorted(Path(docs_dir).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        for i, piece in enumerate(chunk_text(read_file(path), chunk_words, overlap_words)):
            chunks.append({"text": piece, "source": path.name, "chunk_id": i})
    return chunks
