from dataclasses import dataclass

from app.schemas.chat import Source
from app.services.embedding_service import Embedder
from app.services.llm_service import ChatModel, Message
from app.services.memory_service import StoredMessage
from app.services.vector_service import RetrievedChunk, VectorService

_RAG_SYSTEM_PROMPT = """\
You are an assistant that answers questions about the user's uploaded \
documents. Use ONLY the numbered context passages provided with the question. \
If the passages do not contain the answer, say you could not find it in the \
documents instead of guessing. Keep answers concise and, where useful, \
mention the source file name.\
"""

_CHITCHAT_SYSTEM_PROMPT = """\
You are a friendly assistant for a document Q&A and interview booking service. \
Reply briefly. If the user seems to need something, mention that you can \
answer questions about uploaded documents or book an interview.\
"""

_NO_CONTEXT_REPLY = (
    "I couldn't find anything relevant to that in the uploaded documents. "
    "Try rephrasing, or upload a document that covers it."
)


@dataclass(frozen=True, slots=True)
class RagAnswer:
    reply: str
    sources: list[Source]


def _format_context(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        f"[{number}] (source: {chunk.filename})\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )


class RagService:
    """Hand-rolled retrieve-then-generate pipeline (no RetrievalQAChain)."""

    def __init__(
        self,
        llm: ChatModel,
        embedder: Embedder,
        vectors: VectorService,
        top_k: int,
        min_score: float,
    ) -> None:
        self._llm = llm
        self._embedder = embedder
        self._vectors = vectors
        self._top_k = top_k
        self._min_score = min_score

    async def answer(
        self,
        question: str,
        retrieval_query: str,
        history: list[StoredMessage],
    ) -> RagAnswer:
        [query_vector] = await self._embedder.embed([retrieval_query])
        chunks = await self._vectors.search(query_vector, self._top_k, self._min_score)
        if not chunks:
            return RagAnswer(_NO_CONTEXT_REPLY, [])

        messages: list[Message] = [
            {"role": "system", "content": _RAG_SYSTEM_PROMPT},
            *history,
            {
                "role": "user",
                "content": f"Context:\n{_format_context(chunks)}\n\nQuestion: {question}",
            },
        ]
        reply = await self._llm.complete(messages, temperature=0.2)
        sources = [
            Source(
                document_id=chunk.document_id,
                filename=chunk.filename,
                chunk_index=chunk.chunk_index,
                score=round(chunk.score, 4),
            )
            for chunk in chunks
        ]
        return RagAnswer(reply, sources)

    async def chitchat(self, message: str, history: list[StoredMessage]) -> str:
        messages: list[Message] = [
            {"role": "system", "content": _CHITCHAT_SYSTEM_PROMPT},
            *history,
            {"role": "user", "content": message},
        ]
        return await self._llm.complete(messages, temperature=0.5)
