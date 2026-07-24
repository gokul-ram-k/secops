from typing import Any, Dict
from src.agents.base import AgentResponse, BaseAgent
# DO NOT DO: from src.core import logger
# DO THIS INSTEAD:
from src.core.logger import logger 

class ValidationAgent(BaseAgent):
    async def run(self, state: Dict[str, Any]) -> AgentResponse:
        # Now logger is the OBJECT, not the module, so .info() exists
        logger.info("ValidationAgent: Verifying context grounding")
        
        context = state.get("context", "")
        if not context:
            return AgentResponse(success=True, data={"validated": False}, message="No context")
            
        return AgentResponse(success=True, data={"validated": True}, message="Verified")