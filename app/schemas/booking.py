from datetime import date, datetime, time

from pydantic import BaseModel, ConfigDict


class BookingResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    name: str
    email: str
    interview_date: date
    interview_time: time
    created_at: datetime
