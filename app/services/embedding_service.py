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
    def __init__(self, client: AsyncOpenAI, model: str, dimensions: int) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), _BATCH_SIZE):
            batch = list(texts[start : start + _BATCH_SIZE])
            try:
                response = await self._client.embeddings.create(
                    model=self._model, input=batch, dimensions=self._dimensions
                )
            except OpenAIError as error:
                logger.error("OpenAI request failed: %s", error)
                raise UpstreamServiceError("The embedding request failed.") from error
            # Providers return items in input order; `index` is not reliably
            # populated by every OpenAI-compatible API, so don't depend on it.
            vectors.extend(item.embedding for item in response.data)
        return vectors
