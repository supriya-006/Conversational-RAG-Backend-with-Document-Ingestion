import logging
from collections.abc import Sequence
from typing import Protocol

from openai import AsyncOpenAI, OpenAIError

from app.core.exceptions import UpstreamServiceError

logger = logging.getLogger(__name__)

_BATCH_SIZE = 96


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = list(texts[start : start + _BATCH_SIZE])
            try:
                response = await self._client.embeddings.create(
                    model=self._model, input=batch
                )
            except OpenAIError as error:
                logger.error("OpenAI request failed: %s", error)
                raise UpstreamServiceError("The embedding request failed.") from error
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return vectors
