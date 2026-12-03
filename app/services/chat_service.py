import uuid
from collections.abc import Callable
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.schemas.booking import BookingResponse
from app.schemas.chat import ChatResponse, Intent, Source
from app.services.booking_service import BookingService
from app.services.memory_service import MemoryService
from app.services.query_analyzer import QueryAnalyzer
from app.services.rag_service import RagService


class ChatService:
    """Routes each user turn to booking, document Q&A or small talk."""

    def __init__(
        self,
        analyzer: QueryAnalyzer,
        rag: RagService,
        booking: BookingService,
        memory: MemoryService,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._analyzer = analyzer
        self._rag = rag
        self._booking = booking
        self._memory = memory
        self._clock = clock

    async def handle(
        self,
        db: AsyncSession,
        session_id: str | None,
        message: str,
    ) -> ChatResponse:
        session_id = session_id or uuid.uuid4().hex
        history = await self._memory.get_history(session_id)
        draft = await self._memory.get_draft(session_id)

        analysis = await self._analyzer.analyze(message, history, draft, self._clock())
        slots_given = bool(analysis.provided_slots())

        intent: Intent
        sources: list[Source] = []
        booking_row = None

        if analysis.cancel_booking:
            intent = "booking"
            reply = (await self._booking.cancel(session_id)).reply
        elif analysis.intent == "booking" or (draft is not None and slots_given):
            intent = "booking"
            turn = await self._booking.advance(db, session_id, analysis)
            reply, booking_row = turn.reply, turn.booking
        elif analysis.intent == "question":
            intent = "question"
            answer = await self._rag.answer(
                message, analysis.standalone_query, history
            )
            reply, sources = answer.reply, answer.sources
            reminder = await self._booking.pending_reminder(session_id)
            if reminder:
                reply = f"{reply}\n\n{reminder}"
        else:
            intent = "chitchat"
            reply = await self._rag.chitchat(message, history)

        await self._memory.append_turn(session_id, message, reply)
        return ChatResponse(
            session_id=session_id,
            reply=reply,
            intent=intent,
            sources=sources,
            booking=BookingResponse.model_validate(booking_row) if booking_row else None,
        )
