import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.api.chat import router as chat_router
from app.api.deps import Container
from app.api.ingestion import router as ingestion_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppError
from app.db.database import build_engine, build_session_factory, create_tables
from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.embedding_service import OpenAIEmbedder
from app.services.llm_service import OpenAIChatModel
from app.services.memory_service import MemoryService
from app.services.query_analyzer import QueryAnalyzer
from app.services.rag_service import RagService
from app.services.vector_service import VectorService

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = get_settings()

    engine = build_engine(settings.database_url)
    await create_tables(engine)

    openai_client = AsyncOpenAI(
        api_key=settings.llm_api_key.get_secret_value(),
        base_url=settings.llm_base_url,
    )
    qdrant_client = AsyncQdrantClient(url=settings.qdrant_url)
    redis_client: Redis = Redis.from_url(settings.redis_url, decode_responses=True)

    llm = OpenAIChatModel(openai_client, settings.llm_model)
    embedder = OpenAIEmbedder(
        openai_client, settings.embedding_model, settings.embedding_dimensions
    )
    vectors = VectorService(
        qdrant_client, settings.qdrant_collection, settings.embedding_dimensions
    )
    await vectors.ensure_collection()

    memory = MemoryService(
        redis_client,
        max_messages=settings.memory_max_messages,
        history_ttl=settings.memory_ttl_seconds,
        draft_ttl=settings.booking_draft_ttl_seconds,
    )
    booking = BookingService(memory)
    rag = RagService(
        llm, embedder, vectors, settings.retrieval_top_k, settings.retrieval_min_score
    )

    app.state.container = Container(
        session_factory=build_session_factory(engine),
        documents=DocumentService(
            embedder,
            vectors,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            max_upload_bytes=settings.max_upload_bytes,
        ),
        chat=ChatService(QueryAnalyzer(llm), rag, booking, memory),
        booking=booking,
        memory=memory,
    )

    yield

    await redis_client.aclose()
    await qdrant_client.close()
    await openai_client.close()
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Interview Booking System",
        description="Document ingestion and conversational RAG with interview booking",
        version="1.0.0",
        lifespan=lifespan,
    )

    @app.exception_handler(AppError)
    async def handle_app_error(_: Request, error: AppError) -> JSONResponse:
        return JSONResponse(status_code=error.status_code, content={"detail": error.detail})

    @app.get("/health", tags=["Health"])
    async def health_check() -> dict[str, str]:
        return {"status": "healthy"}

    app.include_router(ingestion_router)
    app.include_router(chat_router)
    return app


app = create_app()
