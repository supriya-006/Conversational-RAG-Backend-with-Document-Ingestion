from typing import Literal

ChunkStrategy = Literal["fixed", "recursive"]


def fixed_size_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100
) -> list[str]:
    """Split text into fixed-size overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


def recursive_chunking(
    text: str,
    chunk_size: int = 500
) -> list[str]:
    """Split text while preserving natural text boundaries."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    separators = ["\n\n", "\n", ". ", " ", ""]

    def split_text(content: str, level: int) -> list[str]:
        if len(content) <= chunk_size:
            return [content] if content.strip() else []

        separator = separators[level]

        if not separator:
            return [
                content[i:i + chunk_size]
                for i in range(0, len(content), chunk_size)
            ]

        parts = content.split(separator)
        chunks: list[str] = []
        current = ""

        for part in parts:
            candidate = (
                current + separator + part if current else part
            )

            if len(candidate) <= chunk_size:
                current = candidate
            else:
                if current:
                    chunks.append(current)

                if len(part) > chunk_size:
                    chunks.extend(
                        split_text(part, level + 1)
                    )
                    current = ""
                else:
                    current = part

        if current:
            chunks.append(current)

        return chunks

    return [chunk.strip() for chunk in split_text(text, 0) if chunk.strip()]


def chunk_text(
    text: str,
    strategy: ChunkStrategy,
    chunk_size: int,
    overlap: int,
) -> list[str]:
    """Dispatch to the chunking strategy selected by the caller.

    `overlap` only applies to the fixed-size strategy; the recursive
    strategy relies on natural boundaries instead of a sliding window.
    """

    if strategy == "fixed":
        return fixed_size_chunking(text, chunk_size, overlap)
    if strategy == "recursive":
        return recursive_chunking(text, chunk_size)
    raise ValueError(f"Unknown chunking strategy: {strategy}")
