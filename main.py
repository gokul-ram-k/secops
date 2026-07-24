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


# main.py


@app.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Knowledge Management"],
)
async def ingest_knowledge(request: IngestRequest):
    """
    Ingests raw text into the Vector Database.
    This replaces the need for a separate ingestion script.
    """
    try:
        logger.info(f"Ingest API: Received {len(request.documents)} documents.")

        count = vector_db.add_documents(request.documents)

        return IngestResponse(
            status="success",
            message="Knowledge base updated successfully.",
            count=count,
        )
    except Exception as e:
        logger.error(f"Ingest API Error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process and index documents.",
        )


@app.post("/api/v1/chat")
async def chat_endpoint(request: ChatRequest):
    try:
        logger.info(f"Request received: {request.user_id}")
        result = await orchestrator.execute(request.query, request.user_id)

        if "error" in result:
            raise HTTPException(status_code=400, detail=result["error"])

        return {"status": "success", "data": result}
    except Exception as e:
        logger.exception("Global exception in chat_endpoint")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
