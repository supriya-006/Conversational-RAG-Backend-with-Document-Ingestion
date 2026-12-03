from fastapi import FastAPI

from app.api.ingestion import router as ingestion_router

app = FastAPI(
    title="RAG Interview Booking System",
    description="Document-based conversational AI backend",
    version="1.0.0",
)


@app.get("/")
async def root():
    return {
        "message": "RAG Interview Booking API is running!"
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy"
    }


app.include_router(ingestion_router)
