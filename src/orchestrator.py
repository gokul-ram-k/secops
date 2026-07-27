from typing import Any

from src.agents.auth_check import AuthCheckAgent
from src.agents.response import ResponseAgent
from src.agents.retriever import RetrieverAgent
from src.agents.validation import ValidationAgent
from src.core.logger import logger


class AIOrchestrator:
    def __init__(self) -> None:
        self.pipeline = [
            AuthCheckAgent("AuthAgent"),
            RetrieverAgent("RetrieverAgent"),
            ResponseAgent("ResponseAgent"),
            ValidationAgent("ValidationAgent"),
        ]

    async def execute(self, user_query: str, user_id: str) -> dict[str, Any]:
        """Runs the agentic pipeline with modern dictionary type hints."""
        state: dict[str, Any] = {"query": user_query, "user_id": user_id}

        for agent in self.pipeline:
            result = await agent.run(state)
            if not result.success:
                logger.error(f"Pipeline halted at {agent.name}: {result.message}")
                return {"error": result.message, "step": agent.name}

            state.update(result.data)

        return state
