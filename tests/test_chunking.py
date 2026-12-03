import pytest

from app.services.chunking_service import (
    chunk_text,
    fixed_size_chunking,
    recursive_chunking,
)


def test_fixed_chunks_overlap() -> None:
    text = "abcdefghij" * 10
    chunks = fixed_size_chunking(text, chunk_size=30, overlap=10)

    assert all(len(chunk) <= 30 for chunk in chunks)
    assert chunks[0][-10:] == chunks[1][:10]


@pytest.mark.parametrize("chunk_size, overlap", [(0, 0), (10, 10), (10, -1)])
def test_fixed_rejects_bad_parameters(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        fixed_size_chunking("some text", chunk_size, overlap)


def test_recursive_prefers_paragraph_boundaries() -> None:
    text = "First paragraph about cats.\n\nSecond paragraph about dogs."
    chunks = recursive_chunking(text, chunk_size=35)

    assert chunks == ["First paragraph about cats.", "Second paragraph about dogs."]


def test_recursive_splits_oversized_text_without_loss() -> None:
    text = "word " * 200
    chunks = recursive_chunking(text, chunk_size=50)

    assert all(len(chunk) <= 50 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_chunk_text_dispatch_and_unknown_strategy() -> None:
    assert chunk_text("hello world", "fixed", 50, 5) == ["hello world"]
    assert chunk_text("hello world", "recursive", 50, 5) == ["hello world"]
    with pytest.raises(ValueError):
        chunk_text("hello", "semantic", 50, 5)  # type: ignore[arg-type]
