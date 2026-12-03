import pymupdf
import pytest
from httpx import AsyncClient

from app.api.deps import Container
from app.services.vector_service import VectorService
from tests.conftest import HashingEmbedder

_TEXT = (
    "Our remote work policy allows employees to work from home three days a week.\n\n"
    "The company provides a yearly learning budget of one thousand dollars.\n\n"
    "Interviews are held on weekdays between nine and five."
)


def _pdf_bytes(text: str) -> bytes:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    data: bytes = document.tobytes()
    document.close()
    return data


async def test_upload_txt_with_each_strategy(client: AsyncClient) -> None:
    for strategy in ("fixed", "recursive"):
        response = await client.post(
            "/documents/upload",
            files={"file": ("policy.txt", _TEXT.encode(), "text/plain")},
            data={"chunk_strategy": strategy},
        )
        assert response.status_code == 201
        body = response.json()
        assert body["chunk_strategy"] == strategy
        assert body["total_chunks"] >= 1
        assert body["file_type"] == "txt"

    listing = await client.get("/documents")
    assert len(listing.json()) == 2


async def test_upload_pdf(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("note.pdf", _pdf_bytes("Hello from a PDF"), "application/pdf")},
    )
    assert response.status_code == 201
    assert response.json()["file_type"] == "pdf"


async def test_rejects_unsupported_empty_and_oversized(client: AsyncClient) -> None:
    unsupported = await client.post(
        "/documents/upload", files={"file": ("a.docx", b"x", "application/zip")}
    )
    empty = await client.post(
        "/documents/upload", files={"file": ("a.txt", b"", "text/plain")}
    )
    oversized = await client.post(
        "/documents/upload",
        files={"file": ("a.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
    )
    corrupt_pdf = await client.post(
        "/documents/upload", files={"file": ("a.pdf", b"not a pdf", "application/pdf")}
    )

    assert unsupported.status_code == 415
    assert empty.status_code == 422
    assert oversized.status_code == 413
    assert corrupt_pdf.status_code == 422


async def test_invalid_strategy_is_rejected(client: AsyncClient) -> None:
    response = await client.post(
        "/documents/upload",
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"chunk_strategy": "semantic"},
    )
    assert response.status_code == 422


async def test_chunks_are_searchable_and_deletable(
    client: AsyncClient, container: Container
) -> None:
    upload = await client.post(
        "/documents/upload", files={"file": ("policy.txt", _TEXT.encode(), "text/plain")}
    )
    document_id = upload.json()["id"]

    query = (await HashingEmbedder().embed(["remote work policy home"]))[0]
    vectors = container.documents._vectors
    hits = await vectors.search(query, top_k=3, min_score=0.1)
    assert hits and hits[0].document_id == document_id
    assert "remote" in hits[0].text

    assert (await client.delete(f"/documents/{document_id}")).status_code == 204
    assert await vectors.search(query, top_k=3, min_score=0.0) == []
    assert (await client.delete(f"/documents/{document_id}")).status_code == 404


async def test_startup_rejects_mismatched_collection_dimensions(
    container: Container,
) -> None:
    vectors = container.documents._vectors
    mismatched = VectorService(vectors._client, vectors._collection, dimensions=999)

    with pytest.raises(RuntimeError, match="999"):
        await mismatched.ensure_collection()
