import pytest

from app.ingest import chunk_text


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(40))
    chunks = chunk_text(text, chunk_words=30, overlap_words=8)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 40 for c in chunks)


def test_empty_text_gives_no_chunks():
    assert chunk_text("   ") == []


def test_bad_overlap_raises():
    with pytest.raises(ValueError):
        chunk_text("Hello there.", chunk_words=10, overlap_words=10)
