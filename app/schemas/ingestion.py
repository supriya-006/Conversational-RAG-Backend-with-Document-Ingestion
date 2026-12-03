from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.services.chunking_service import ChunkStrategy


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    file_type: str
    chunk_strategy: ChunkStrategy
    total_characters: int
    total_chunks: int
    created_at: datetime
