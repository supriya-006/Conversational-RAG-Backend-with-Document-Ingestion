from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time

from pydantic import EmailStr, TypeAdapter, ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.booking import Booking
from app.services.memory_service import MemoryService
from app.services.query_analyzer import QueryAnalysis

_EMAIL_ADAPTER: TypeAdapter[str] = TypeAdapter(EmailStr)

_SLOT_ORDER = ("name", "email", "date", "time")
_SLOT_PROMPTS = {
    "name": "your full name",
    "email": "your email address",
    "date": "your preferred interview date",
    "time": "your preferred interview time",
}


@dataclass(frozen=True, slots=True)
class BookingTurn:
    reply: str
    booking: Booking | None = None


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


class BookingService:
    """Collects booking details across turns and persists the final booking.

    The LLM only *extracts* values; every value is validated here before it
    is accepted, so a hallucinated email or past date never reaches the DB.
    """

    def __init__(
        self,
        memory: MemoryService,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._memory = memory
        self._clock = clock

    async def cancel(self, session_id: str) -> BookingTurn:
        await self._memory.clear_draft(session_id)
        return BookingTurn("No problem, I've dropped the booking request.")

    async def advance(
        self,
        db: AsyncSession,
        session_id: str,
        analysis: QueryAnalysis,
    ) -> BookingTurn:
        draft = await self._memory.get_draft(session_id) or {}
        accepted, problems = self._validate(analysis.provided_slots())
        draft.update(accepted)

        if "date" in draft and "time" in draft:
            slot = datetime.combine(
                date.fromisoformat(draft["date"]), time.fromisoformat(draft["time"])
            )
            if slot <= self._clock():
                del draft["time"]
                problems.append("that time has already passed today")

        missing = [slot for slot in _SLOT_ORDER if slot not in draft]
        if missing:
            await self._memory.save_draft(session_id, draft)
            return BookingTurn(self._ask_for(missing, problems))

        booking = Booking(
            session_id=session_id,
            name=draft["name"],
            email=draft["email"],
            interview_date=date.fromisoformat(draft["date"]),
            interview_time=time.fromisoformat(draft["time"]),
        )
        db.add(booking)
        await db.commit()
        await self._memory.clear_draft(session_id)

        reply = (
            f"Your interview is booked, {booking.name}. "
            f"We have you down for {booking.interview_date:%A, %d %B %Y} at "
            f"{booking.interview_time:%H:%M}, and a confirmation will go to "
            f"{booking.email}."
        )
        return BookingTurn(reply, booking)

    async def pending_reminder(self, session_id: str) -> str | None:
        """Nudge appended to answers while a booking is half-finished."""
        draft = await self._memory.get_draft(session_id)
        if draft is None:
            return None
        missing = [slot for slot in _SLOT_ORDER if slot not in draft]
        if not missing:
            return None
        needed = _join([_SLOT_PROMPTS[slot] for slot in missing])
        return f"Whenever you're ready, I still need {needed} to finish your booking."

    async def list_bookings(self, db: AsyncSession) -> list[Booking]:
        result = await db.scalars(select(Booking).order_by(Booking.created_at.desc()))
        return list(result)

    def _validate(self, slots: dict[str, str]) -> tuple[dict[str, str], list[str]]:
        accepted: dict[str, str] = {}
        problems: list[str] = []
        now = self._clock()

        if "name" in slots:
            name = " ".join(slots["name"].split())
            if 2 <= len(name) <= 120:
                accepted["name"] = name
            else:
                problems.append("that name doesn't look right")

        if "email" in slots:
            try:
                accepted["email"] = _EMAIL_ADAPTER.validate_python(slots["email"])
            except ValidationError:
                problems.append("that email address doesn't look valid")

        if "date" in slots:
            try:
                parsed_date = date.fromisoformat(slots["date"])
            except ValueError:
                problems.append("I couldn't understand that date")
            else:
                if parsed_date < now.date():
                    problems.append("that date has already passed")
                else:
                    accepted["date"] = parsed_date.isoformat()

        if "time" in slots:
            try:
                parsed_time = time.fromisoformat(slots["time"]).replace(
                    second=0, microsecond=0
                )
            except ValueError:
                problems.append("I couldn't understand that time")
            else:
                accepted["time"] = parsed_time.strftime("%H:%M")

        return accepted, problems

    def _ask_for(self, missing: list[str], problems: list[str]) -> str:
        needed = _join([_SLOT_PROMPTS[slot] for slot in missing])
        if problems:
            return f"Sorry, {_join(problems)}. Could you share {needed}?"
        return f"Happy to set that up. Could you share {needed}?"
