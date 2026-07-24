from typing import Any, Dict
from src.agents.base import AgentResponse, BaseAgent
from src.core.llm_engine import llm_engine
from src.core.logger import logger

class ResponseAgent(BaseAgent):
    async def run(self, state: Dict[str, Any]) -> AgentResponse:
        context = state.get("context", "")
        query = state.get("query", "")

        logger.info("ResponseAgent: Synthesizing final answer...")
        
        try:
            # Generate the cleaned answer
            answer = llm_engine.generate(context, query)
            
            # If the model echoes back uppercase or weirdness, we can add a secondary filter
            # but temperature=0.3 usually fixes the "screaming" issue.
            return AgentResponse(
                success=True, 
                data={"answer": answer}, 
                message="Response synthesized successfully."
            )
        except Exception as e:
            logger.error(f"Inference error: {str(e)}")
            return AgentResponse(success=False, data={}, message=str(e))