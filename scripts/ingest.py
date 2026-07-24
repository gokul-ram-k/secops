import sys
import os

# Add the project root (one level up from /scripts) to the system path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.vector_store import vector_db
from src.core.config import settings
from src.core.logger import logger

def ingest_sample_data():
    """
    Ingests sample technical documentation into the local Qdrant collection.
    """
    documents = [
        "The security agent API manages user sessions and permissions using OAuth2.",
        "The AI Orchestrator uses a state-machine pattern to coordinate agents.",
        "Qdrant is a vector database that supports HNSW indexing for fast search.",
        "Ollama provides a local REST API to interact with Llama 3 and Mistral models.",
        "The Validation Agent ensures the LLM output is grounded in retrieved context."
    ]
    
    logger.info("Initializing ingestion into local Qdrant storage...")
    
    try:
        # High-level add() method handles embedding generation automatically
        vector_db.client.add(
            collection_name=settings.COLLECTION_NAME,
            documents=documents,
            # We store the original text in metadata so the Retriever can read it back
            metadata=[{"document": d} for d in documents]
        )
        logger.info(f"Successfully ingested {len(documents)} documents.")
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")

if __name__ == "__main__":
    ingest_sample_data()