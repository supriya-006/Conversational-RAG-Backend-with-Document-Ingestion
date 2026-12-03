import json

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.exceptions import UpstreamServiceError
from app.services.llm_service import Message

# Stored turns only ever contain user/assistant roles, but share the chat
# message shape so history can be passed straight to the model.
StoredMessage = Message


class MemoryService:
    """Chat memory and in-progress booking drafts, both kept in Redis.

    History is a capped list per session so long conversations cannot grow
    without bound; every key expires after a period of inactivity.
    """

    def __init__(
        self,
        redis: Redis,
        max_messages: int,
        history_ttl: int,
        draft_ttl: int,
    ) -> None:
        self._redis = redis
        self._max_messages = max_messages
        self._history_ttl = history_ttl
        self._draft_ttl = draft_ttl

    @staticmethod
    def _history_key(session_id: str) -> str:
        return f"chat:history:{session_id}"

    @staticmethod
    def _draft_key(session_id: str) -> str:
        return f"chat:booking_draft:{session_id}"

    async def get_history(
        self, session_id: str, limit: int | None = None
    ) -> list[StoredMessage]:
        count = limit or self._max_messages
        try:
            raw = await self._redis.lrange(self._history_key(session_id), -count, -1)
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error
        return [json.loads(item) for item in raw]

    async def append_turn(
        self, session_id: str, user_message: str, assistant_message: str
    ) -> None:
        key = self._history_key(session_id)
        entries = [
            json.dumps({"role": "user", "content": user_message}),
            json.dumps({"role": "assistant", "content": assistant_message}),
        ]
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.rpush(key, *entries)
                pipe.ltrim(key, -self._max_messages, -1)
                pipe.expire(key, self._history_ttl)
                await pipe.execute()
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error

    async def clear_history(self, session_id: str) -> None:
        try:
            await self._redis.delete(self._history_key(session_id))
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error

    async def get_draft(self, session_id: str) -> dict[str, str] | None:
        try:
            raw = await self._redis.get(self._draft_key(session_id))
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error
        return json.loads(raw) if raw else None

    async def save_draft(self, session_id: str, draft: dict[str, str]) -> None:
        try:
            await self._redis.set(
                self._draft_key(session_id), json.dumps(draft), ex=self._draft_ttl
            )
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error

    async def clear_draft(self, session_id: str) -> None:
        try:
            await self._redis.delete(self._draft_key(session_id))
        except RedisError as error:
            raise UpstreamServiceError("Chat memory is unavailable.") from error
