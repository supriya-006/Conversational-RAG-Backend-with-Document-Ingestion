# RAG Interview Booking Backend

FastAPI backend with two parts:

1. **Document ingestion** - upload `.pdf` / `.txt`, extract text, chunk it with
   a selectable strategy, embed the chunks and index them in Qdrant. File
   metadata is stored in SQL (SQLite by default).
2. **Conversational RAG** - a hand-written retrieve-then-generate pipeline (no
   `RetrievalQAChain`, no LangChain) with Redis-backed chat memory and
   LLM-assisted interview booking (name, email, date, time).

## Stack

| Concern        | Choice                                   |
| -------------- | ---------------------------------------- |
| API            | FastAPI (async)                          |
| Vector store   | Qdrant                                   |
| Chat memory    | Redis (capped list per session, TTL)     |
| Metadata / bookings | SQLAlchemy 2 async + SQLite (swap via `DATABASE_URL`) |
| LLM / embeddings | Any OpenAI-compatible API via the `openai` SDK; verified with Gemini (`gemini-3.5-flash-lite`, `gemini-embedding-001`, 768 dims) |

## Layout

```
app/
  api/        routers + dependency wiring
  core/       settings, domain exceptions
  db/         engine / session / Base
  models/     ORM models (Document, Booking)
  schemas/    pydantic request/response models
  services/   chunking, embeddings, vector store, memory, RAG, booking, chat
  utils/      text extraction
tests/        pytest suite (no network needed)
```

## Running

```bash
cp .env.example .env          # add your LLM_API_KEY (Gemini or OpenAI)
docker compose up -d          # Qdrant + Redis
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

To use OpenAI instead, leave `LLM_BASE_URL` empty and set
`LLM_MODEL=gpt-4o-mini`, `EMBEDDING_MODEL=text-embedding-3-small`,
`EMBEDDING_DIMENSIONS=1536`. If you change embedding model or dimensions, use a
new `QDRANT_COLLECTION`; the app refuses to start on a vector-size mismatch.

Note: variables already exported in your shell override `.env`.

Interactive docs: http://localhost:8000/docs

## API

### `POST /documents/upload`

Multipart form: `file` (`.pdf`/`.txt`, max 10 MB) and `chunk_strategy`
(`fixed` or `recursive`, default `fixed`).

- `fixed` - sliding window of `CHUNK_SIZE` characters with `CHUNK_OVERLAP`.
- `recursive` - splits on paragraphs, lines, sentences, then words, so chunks
  end on natural boundaries.

```bash
curl -F "file=@handbook.pdf" -F "chunk_strategy=recursive" localhost:8000/documents/upload
```

Also: `GET /documents`, `DELETE /documents/{id}` (removes the vectors too).

### `POST /chat`

```json
{ "session_id": null, "message": "How many remote days are allowed?" }
```

Omit `session_id` on the first turn and reuse the returned one afterwards.
The response contains `reply`, `intent` (`question` / `booking` / `chitchat`),
the retrieved `sources`, and the saved `booking` once a booking completes.

How a turn is handled:

1. Last messages and any booking draft are loaded from Redis.
2. One LLM call returns JSON: intent, a standalone rewrite of the question
   (so follow-ups like "and for contractors?" retrieve properly) and any
   booking fields the user stated.
3. **Question** -> embed the rewritten query, search Qdrant, answer from the
   retrieved passages only. **Booking** -> merge extracted fields into the
   draft, validate them, ask for what is missing, and write a `Booking` row
   when all four are present. **Chitchat** -> short direct reply.
4. The turn is appended to Redis memory.

Extracted booking values are validated in code (email syntax, ISO date not in
the past, `HH:MM` time not already passed today) before they are accepted.

Also: `GET /chat/{session_id}/history`, `DELETE /chat/{session_id}`,
`GET /bookings`.

## Tests and type checking

```bash
pip install -r requirements-dev.txt
pytest
mypy app tests
```

Tests use an in-memory Qdrant, fakeredis, in-memory SQLite and a scripted LLM,
so they run without Docker or an API key.
