import re
from typing import Any

from src.agents.base import AgentResponse, BaseAgent
from src.core.llm_engine import llm_engine
from src.core.logger import logger
from src.schemas.validation import Citation, ValidationResult


class ValidationAgent(BaseAgent):
    """
    Performs Response Confidence and Citation Tracing.
    Uses modern Python list/dict syntax.
    """

    async def run(self, state: dict[str, Any]) -> AgentResponse:
        answer = state.get("answer", "")
        context = state.get("context", "")

        if not answer or not context:
            return AgentResponse(success=False, data={}, message="Missing data.")

        logger.info("ValidationAgent: Executing reliability framework...")

        sentences = [s.strip() for s in re.split(r"(?<=[.!?]) +", answer) if s]
        citations: list[Citation] = []
        verified_count = 0

        for sentence in sentences:
            is_supported = llm_engine.verify_claim(context, sentence)
            citations.append(Citation(source_segment=sentence, verified=is_supported))
            if is_supported:
                verified_count += 1

        confidence_score = verified_count / len(sentences) if sentences else 0
        is_reliable = confidence_score >= 0.70

        validation_data = ValidationResult(
            is_reliable=is_reliable,
            confidence_score=round(confidence_score, 2),
            citations=citations,
        )

        return AgentResponse(
            success=is_reliable,
            data={"validation": validation_data.model_dump()},
            message="Check passed" if is_reliable else "Low confidence",
        )
