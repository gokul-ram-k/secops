# src/core/vector_store.py
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from src.core.config import settings
from src.core.logger import logger
from typing import List

class VectorStore:
    def __init__(self) -> None:
        self.client = QdrantClient(path=settings.QDRANT_PATH)
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_size = self.encoder.get_sentence_embedding_dimension()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(settings.COLLECTION_NAME):
            logger.info(f"Initializing collection: {settings.COLLECTION_NAME}")
            self.client.create_collection(
                collection_name=settings.COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=self.vector_size, 
                    distance=models.Distance.COSINE
                )
            )

    def add_documents(self, documents: List[str]) -> int:
        """Embeds and persists documents. Returns the number of items processed."""
        try:
            embeddings = self.encoder.encode(documents)
            points = [
                models.PointStruct(
                    id=hash(doc + str(i)) % (10**10), # Simple stable ID generation
                    vector=emb.tolist(),
                    payload={"text": doc}
                ) for i, (emb, doc) in enumerate(zip(embeddings, documents))
            ]
            self.client.upsert(collection_name=settings.COLLECTION_NAME, points=points)
            return len(documents)
        except Exception as e:
            logger.error(f"In-process ingestion failure: {e}")
            raise e

    def search(self, query: str, limit: int = 3) -> str:
        query_vector = self.encoder.encode(query).tolist()
        response = self.client.query_points(
            collection_name=settings.COLLECTION_NAME,
            query=query_vector,
            limit=limit
        )
        return "\n".join([p.payload.get("text", "") for p in response.points if p.payload])

vector_db = VectorStore()