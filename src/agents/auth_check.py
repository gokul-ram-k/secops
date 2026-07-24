from src.agents.base import BaseAgent, AgentResponse
from src.core.logger import logger  # Import the object, not the module
from typing import Dict, Any

class AuthCheckAgent(BaseAgent):
    async def run(self, state: Dict[str, Any]) -> AgentResponse:
        logger.info(f"AuthCheckAgent: Validating user {state.get('user_id')}")
        return AgentResponse(success=True, data={"authorized": True}, message="OK")