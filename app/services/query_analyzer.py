import json
import logging
from datetime import datetime

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from app.schemas.chat import Intent
from app.services.llm_service import ChatModel, Message
from app.services.memory_service import StoredMessage

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """\
You analyse one message in a conversation between a user and an assistant \
that (a) answers questions about uploaded documents and (b) books interviews.

Return a single JSON object with exactly these keys:
- "intent": "question" if the user asks something that needs the documents, \
"booking" if they want to book/schedule an interview or are supplying details \
for a booking in progress, otherwise "chitchat" (greetings, thanks, small talk).
- "standalone_query": the user's message rewritten so it makes sense without \
the earlier conversation (resolve pronouns and references such as "it" or \
"that policy"). For non-questions, repeat the message unchanged.
- "cancel_booking": true only if the user explicitly abandons the booking.
- "name", "email", "date", "time": booking details the user has EXPLICITLY \
stated in this message, else null. Never guess or invent values. \
"date" must be ISO format YYYY-MM-DD (resolve phrases like "next Monday" \
using the current date given below). "time" must be 24-hour HH:MM.

A booking draft with details collected so far may be provided; use it only to \
understand context, do not repeat those values unless the user restates them.\
"""


class QueryAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    intent: Intent = "question"
    standalone_query: str = ""
    cancel_booking: bool = False
    name: str | None = None
    email: str | None = None
    date: str | None = None
    time: str | None = None

    @field_validator("name", "email", "date", "time", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def provided_slots(self) -> dict[str, str]:
        slots = {
            "name": self.name,
            "email": self.email,
            "date": self.date,
            "time": self.time,
        }
        return {key: value.strip() for key, value in slots.items() if value}


class QueryAnalyzer:
    """Single LLM call that classifies intent, rewrites follow-ups and
    extracts any booking details mentioned in the message."""

    def __init__(self, llm: ChatModel, history_window: int = 6) -> None:
        self._llm = llm
        self._history_window = history_window

    async def analyze(
        self,
        message: str,
        history: list[StoredMessage],
        draft: dict[str, str] | None,
        now: datetime,
    ) -> QueryAnalysis:
        context = (
            f"Current date: {now.strftime('%Y-%m-%d (%A)')}\n"
            f"Booking draft so far: {json.dumps(draft) if draft else 'none'}"
        )
        messages: list[Message] = [
            {"role": "system", "content": f"{_SYSTEM_PROMPT}\n\n{context}"},
            *history[-self._history_window :],
            {"role": "user", "content": message},
        ]
        raw = await self._llm.complete(messages, json_mode=True, temperature=0.0)

        try:
            analysis = QueryAnalysis.model_validate_json(raw)
        except ValidationError:
            logger.warning("Unparseable analysis output, defaulting to question")
            analysis = QueryAnalysis()

        if not analysis.standalone_query.strip():
            analysis.standalone_query = message
        return analysis
