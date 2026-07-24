from typing import Any, Dict

from src.agents.base import AgentResponse, BaseAgent
from src.core.logger import logger
from src.core.vector_store import vector_db


class RetrieverAgent(BaseAgent):
    async def run(self, state: Dict[str, Any]) -> AgentResponse:
        query = state.get("query")
        logger.info(f"RetrieverAgent: Searching Qdrant for: {query}")

        try:
            # Note: Local Qdrant search is fast and blocking, so we call it directly
            context = vector_db.search(query)

            return AgentResponse(
                success=True,
                data={"context": context or "No relevant information found."},
                message="Retrieval complete",
            )
        except Exception as e:
            logger.error(f"RetrieverAgent Error: {str(e)}")
            return AgentResponse(success=False, data={}, message=str(e))
