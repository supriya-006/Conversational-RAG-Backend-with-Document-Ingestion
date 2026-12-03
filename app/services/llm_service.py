import logging
from typing import Literal, Protocol, TypedDict, cast

from openai import AsyncOpenAI, OpenAIError
from openai.types.chat import ChatCompletionMessageParam

from app.core.exceptions import UpstreamServiceError

logger = logging.getLogger(__name__)


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(Protocol):
    async def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str: ...


class OpenAIChatModel:
    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self._client = client
        self._model = model

    async def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        payload = cast(list[ChatCompletionMessageParam], messages)
        try:
            if json_mode:
                response = await self._client.chat.completions.create(
                    model=self._model,
                    messages=payload,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                )
            else:
                response = await self._client.chat.completions.create(
                    model=self._model, messages=payload, temperature=temperature
                )
        except OpenAIError as error:
            logger.error("OpenAI request failed: %s", error)
            raise UpstreamServiceError("The language model request failed.") from error
        return (response.choices[0].message.content or "").strip()
