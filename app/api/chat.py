from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import Container, get_container, get_db
from app.schemas.booking import BookingResponse
from app.schemas.chat import ChatRequest, ChatResponse, HistoryMessage, HistoryResponse

router = APIRouter(tags=["Conversational RAG"])


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> ChatResponse:
    """One conversational turn: document Q&A, small talk or interview booking."""
    return await container.chat.handle(db, payload.session_id, payload.message)


@router.get("/chat/{session_id}/history", response_model=HistoryResponse)
async def get_history(
    session_id: str,
    container: Container = Depends(get_container),
) -> HistoryResponse:
    messages = await container.memory.get_history(session_id)
    return HistoryResponse(
        session_id=session_id,
        messages=[HistoryMessage(**message) for message in messages],
    )


@router.delete("/chat/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def reset_session(
    session_id: str,
    container: Container = Depends(get_container),
) -> Response:
    await container.memory.clear_history(session_id)
    await container.memory.clear_draft(session_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/bookings", response_model=list[BookingResponse], tags=["Bookings"])
async def list_bookings(
    container: Container = Depends(get_container),
    db: AsyncSession = Depends(get_db),
) -> list[BookingResponse]:
    bookings = await container.booking.list_bookings(db)
    return [BookingResponse.model_validate(item) for item in bookings]
