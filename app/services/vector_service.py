import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models as qm
from qdrant_client.http.exceptions import (
    ResponseHandlingException,
    UnexpectedResponse,
)

from app.core.exceptions import UpstreamServiceError

_UPSERT_BATCH_SIZE = 64
_QDRANT_ERRORS = (UnexpectedResponse, ResponseHandlingException, ConnectionError)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    document_id: str
    filename: str
    chunk_index: int
    text: str
    score: float


class VectorService:
    """Thin wrapper around a single Qdrant collection of document chunks."""

    def __init__(
        self,
        client: AsyncQdrantClient,
        collection: str,
        dimensions: int,
    ) -> None:
        self._client = client
        self._collection = collection
        self._dimensions = dimensions

    async def ensure_collection(self) -> None:
        if await self._client.collection_exists(self._collection):
            await self._check_dimensions()
            return
        await self._client.create_collection(
            collection_name=self._collection,
            vectors_config=qm.VectorParams(
                size=self._dimensions, distance=qm.Distance.COSINE
            ),
        )
        await self._client.create_payload_index(
            collection_name=self._collection,
            field_name="document_id",
            field_schema=qm.PayloadSchemaType.KEYWORD,
        )

    async def _check_dimensions(self) -> None:
        info = await self._client.get_collection(self._collection)
        params = info.config.params.vectors
        size = params.size if isinstance(params, qm.VectorParams) else None
        if size is not None and size != self._dimensions:
            raise RuntimeError(
                f"Qdrant collection '{self._collection}' has {size}-dimensional "
                f"vectors but EMBEDDING_DIMENSIONS is {self._dimensions}. Use a "
                "new QDRANT_COLLECTION or delete the old one."
            )

    async def upsert_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: Sequence[str],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        points = [
            qm.PointStruct(
                id=str(uuid.uuid4()),
                vector=list(vector),
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_index": index,
                    "text": chunk,
                },
            )
            for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        try:
            for start in range(0, len(points), _UPSERT_BATCH_SIZE):
                await self._client.upsert(
                    collection_name=self._collection,
                    points=points[start : start + _UPSERT_BATCH_SIZE],
                )
        except _QDRANT_ERRORS as error:
            raise UpstreamServiceError("Could not store vectors.") from error

    async def search(
        self,
        vector: Sequence[float],
        top_k: int,
        min_score: float,
    ) -> list[RetrievedChunk]:
        try:
            response = await self._client.query_points(
                collection_name=self._collection,
                query=list(vector),
                limit=top_k,
                score_threshold=min_score,
                with_payload=True,
            )
        except _QDRANT_ERRORS as error:
            raise UpstreamServiceError("Vector search failed.") from error

        return [
            RetrievedChunk(
                document_id=str(point.payload["document_id"]),
                filename=str(point.payload["filename"]),
                chunk_index=int(point.payload["chunk_index"]),
                text=str(point.payload["text"]),
                score=point.score,
            )
            for point in response.points
            if point.payload is not None
        ]

    async def delete_document(self, document_id: str) -> None:
        try:
            await self._client.delete(
                collection_name=self._collection,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(
                                key="document_id",
                                match=qm.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
            )
        except _QDRANT_ERRORS as error:
            raise UpstreamServiceError("Could not delete vectors.") from error
