from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, get_container, get_db
from app.core.exceptions import UnsupportedFileTypeError
from app.schemas.ingestion import DocumentResponse
from app.services.chunking_service import ChunkStrategy

router = APIRouter(prefix="/documents", tags=["Document Ingestion"])


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: Annotated[UploadFile, File(description="A .pdf or .txt file")],
    chunk_strategy: Annotated[
        ChunkStrategy,
        Form(description="'fixed' (sliding window) or 'recursive' (boundary-aware)"),
    ] = "fixed",
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> DocumentResponse:
    """Extract text, chunk it, embed the chunks and index them in Qdrant."""

    if not file.filename:
        raise UnsupportedFileTypeError("Filename is required.")

    content = await file.read()
    document = await container.documents.ingest(
        db, file.filename, content, chunk_strategy
    )
    return DocumentResponse.model_validate(document)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentResponse]:
    documents = await container.documents.list_documents(db)
    return [DocumentResponse.model_validate(item) for item in documents]


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: str,
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await container.documents.delete(db, document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
