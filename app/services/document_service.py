import logging
import uuid

from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    DocumentNotFoundError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from app.models.document import Document
from app.services.chunking_service import ChunkStrategy, chunk_text
from app.services.embedding_service import Embedder
from app.services.vector_service import VectorService
from app.utils.file_extractor import SUPPORTED_EXTENSIONS, extract_text, get_extension

logger = logging.getLogger(__name__)


class DocumentService:
    """Ingestion pipeline: extract -> chunk -> embed -> index -> record."""

    def __init__(
        self,
        embedder: Embedder,
        vectors: VectorService,
        chunk_size: int,
        chunk_overlap: int,
        max_upload_bytes: int,
    ) -> None:
        self._embedder = embedder
        self._vectors = vectors
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._max_upload_bytes = max_upload_bytes

    async def ingest(
        self,
        session: AsyncSession,
        filename: str,
        content: bytes,
        strategy: ChunkStrategy,
    ) -> Document:
        extension = get_extension(filename)
        if extension not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFileTypeError("Only PDF and TXT files are supported.")
        if not content:
            raise EmptyDocumentError("Uploaded file is empty.")
        if len(content) > self._max_upload_bytes:
            limit_mb = self._max_upload_bytes // (1024 * 1024)
            raise FileTooLargeError(f"File size must not exceed {limit_mb} MB.")

        # PDF parsing is CPU-bound, keep it off the event loop.
        text = await run_in_threadpool(extract_text, content, filename)
        if not text:
            raise EmptyDocumentError("No readable text found in document.")

        chunks = chunk_text(text, strategy, self._chunk_size, self._chunk_overlap)
        if not chunks:
            raise EmptyDocumentError("No readable text found in document.")

        vectors = await self._embedder.embed(chunks)

        document_id = str(uuid.uuid4())
        await self._vectors.upsert_chunks(document_id, filename, chunks, vectors)

        document = Document(
            id=document_id,
            filename=filename,
            file_type=extension,
            chunk_strategy=strategy,
            total_characters=len(text),
            total_chunks=len(chunks),
        )
        try:
            session.add(document)
            await session.commit()
        except Exception:
            # Don't leave orphaned vectors behind if the metadata write fails.
            await session.rollback()
            logger.exception("Metadata write failed for %s; removing vectors", filename)
            await self._vectors.delete_document(document_id)
            raise
        return document

    async def list_documents(self, session: AsyncSession) -> list[Document]:
        result = await session.scalars(
            select(Document).order_by(Document.created_at.desc())
        )
        return list(result)

    async def delete(self, session: AsyncSession, document_id: str) -> None:
        document = await session.get(Document, document_id)
        if document is None:
            raise DocumentNotFoundError("Document not found.")
        await self._vectors.delete_document(document_id)
        await session.delete(document)
        await session.commit()
