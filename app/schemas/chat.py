from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.booking import BookingResponse

Intent = Literal["question", "booking", "chitchat"]


class ChatRequest(BaseModel):
    session_id: str | None = Field(
        default=None,
        max_length=64,
        description="Omit on the first turn; reuse the returned id afterwards.",
    )
    message: str = Field(min_length=1, max_length=2000)


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    score: float


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    intent: Intent
    sources: list[Source] = []
    booking: BookingResponse | None = None


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[HistoryMessage]
