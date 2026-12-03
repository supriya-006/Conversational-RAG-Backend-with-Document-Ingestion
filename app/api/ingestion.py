
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.utils.file_extractor import extract_text
from app.services.chunking_service import (
    fixed_size_chunking,
    recursive_chunking,
)

router = APIRouter(prefix="/documents", tags=["Document Ingestion"])


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_strategy: Literal["fixed", "recursive"] = Form("fixed"),
):
    """Upload a PDF or TXT file and generate text chunks."""

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required."
        )

    if not file.filename.lower().endswith((".pdf", ".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only PDF and TXT files are supported."
        )

    try:
        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if len(content) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="File size must not exceed 10 MB."
            )

        text = extract_text(content, file.filename)

        if not text:
            raise HTTPException(
                status_code=400,
                detail="No readable text found in document."
            )

        if chunk_strategy == "fixed":
            chunks = fixed_size_chunking(text)
        else:
            chunks = recursive_chunking(text)

        return {
            "filename": file.filename,
            "chunk_strategy": chunk_strategy,
            "total_characters": len(text),
            "total_chunks": len(chunks),
            "chunks": chunks,
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Document processing failed: {str(error)}"
        ) from error
