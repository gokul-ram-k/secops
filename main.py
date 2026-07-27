from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel

from src.core.database import init_db
from src.core.logger import logger
from src.core.vector_store import vector_db
from src.orchestrator import AIOrchestrator
from src.schemas.ingest import IngestRequest, IngestResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Create SQLite tables
    logger.info("Initializing Local SQLite Database...")
    await init_db()
    yield
    # Shutdown logic (if any)
    logger.info("Shutting down...")


app = FastAPI(title="Local Agentic RAG", lifespan=lifespan)

orchestrator = AIOrchestrator()


class ChatRequest(BaseModel):
    query: str
    user_id: str


@app.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Knowledge Management"],
)
async def ingest_knowledge(request: IngestRequest) -> IngestResponse:
    """Ingests raw text into the Vector Database.

    This endpoint processes a list of documents, generates embeddings via the
    VectorStore, and persists them to the local Qdrant storage.

    Args:
        request: The Pydantic model containing the list of documents.

    Returns:
        IngestResponse: Confirmation of the number of documents indexed.

    Raises:
        HTTPException: 400 if input data is invalid, 500 for internal errors.
    """
    try:
        # Optimized log: avoid str() call inside f-string (RUF010)
        logger.info(f"Ingest API: Received {len(request.documents)} documents.")

        # Primary logic
        count = vector_db.add_documents(request.documents)

        return IngestResponse(
            status="success",
            message="Knowledge base updated successfully.",
            count=count,
        )

    except ValueError as exc:
        # Handle specific known logic errors (Solves BLE001 by narrowing scope)
        logger.warning(f"Invalid data provided for ingestion: {exc!s}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid document format: {exc!s}",
        ) from exc

    except Exception as err:
        # For unexpected errors, use logger.exception to capture the traceback.
        # Use !s or !r conversion flags (Solves RUF010).
        logger.exception(f"Ingest API Critical Error: {err!s}")

        # Raise generic message to user to avoid leaking system internals
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process and index documents due to a system error.",
        ) from err


@app.post("/api/v1/chat")
async def chat_endpoint(request: ChatRequest):
    """
    Handles chat requests with explicit error handling.
    """
    try:
        logger.info(f"Chat request from user: {request.user_id}")
        result = await orchestrator.execute(request.query, request.user_id)

        if "error" in result:
            # We return status 400 for logic failures
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=result)

        return {"status": "success", "data": result}

    except HTTPException:
        # Re-raise FastAPIs own HTTP exceptions to maintain status codes
        raise
    except Exception as err:
        # Resolves BLE001: We log the specific error but don't leak it to user
        logger.error(
            f"Critical System Failure: {err!r}"
        )  # Resolves RUF010: !r for repr
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal server error occurred.",
        ) from err


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
