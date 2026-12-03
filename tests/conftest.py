import hashlib
import math
import re
from collections.abc import AsyncIterator, Sequence
from datetime import datetime

import fakeredis
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from qdrant_client import AsyncQdrantClient
from sqlalchemy.pool import StaticPool
from sqlalchemy.ext.asyncio import create_async_engine

from app.api.deps import Container
from app.db.database import build_session_factory, create_tables
from app.main import create_app
from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.llm_service import Message
from app.services.memory_service import MemoryService
from app.services.query_analyzer import QueryAnalyzer
from app.services.rag_service import RagService
from app.services.vector_service import VectorService

DIMENSIONS = 64
FIXED_NOW = datetime(2030, 3, 4, 9, 0)


class HashingEmbedder:
    """Deterministic bag-of-words embedder so retrieval tests need no API."""

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % DIMENSIONS
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class ScriptedLLM:
    """Returns queued JSON for analysis calls and a canned reply otherwise."""

    def __init__(self) -> None:
        self.analyses: list[str] = []
        self.answer = "stubbed answer"
        self.calls: list[list[Message]] = []

    async def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        self.calls.append(messages)
        if json_mode:
            return self.analyses.pop(0)
        return self.answer


@pytest.fixture
def llm() -> ScriptedLLM:
    return ScriptedLLM()


@pytest.fixture
async def container(llm: ScriptedLLM) -> AsyncIterator[Container]:
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    await create_tables(engine)

    embedder = HashingEmbedder()
    vectors = VectorService(AsyncQdrantClient(":memory:"), "test_docs", DIMENSIONS)
    await vectors.ensure_collection()

    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    memory = MemoryService(redis, max_messages=10, history_ttl=600, draft_ttl=600)
    booking = BookingService(memory, clock=lambda: FIXED_NOW)
    rag = RagService(llm, embedder, vectors, top_k=3, min_score=0.1)

    yield Container(
        session_factory=build_session_factory(engine),
        documents=DocumentService(
            embedder,
            vectors,
            chunk_size=120,
            chunk_overlap=20,
            max_upload_bytes=1024 * 1024,
        ),
        chat=ChatService(
            QueryAnalyzer(llm), rag, booking, memory, clock=lambda: FIXED_NOW
        ),
        booking=booking,
        memory=memory,
    )

    await redis.aclose()
    await engine.dispose()


@pytest.fixture
async def client(container: Container) -> AsyncIterator[AsyncClient]:
    app: FastAPI = create_app()
    app.state.container = container
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        yield http_client
