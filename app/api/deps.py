from collections.abc import AsyncIterator
from dataclasses import dataclass

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.services.booking_service import BookingService
from app.services.chat_service import ChatService
from app.services.document_service import DocumentService
from app.services.memory_service import MemoryService


@dataclass(slots=True)
class Container:
    """Long-lived services, built once at startup and stored on `app.state`."""

    session_factory: async_sessionmaker[AsyncSession]
    documents: DocumentService
    chat: ChatService
    booking: BookingService
    memory: MemoryService


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


async def get_db(
    container: Container = Depends(get_container),
) -> AsyncIterator[AsyncSession]:
    async with container.session_factory() as session:
        yield session
