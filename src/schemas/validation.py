# src/schemas/validation.py
from pydantic import BaseModel, Field
from typing import List, Optional

class Citation(BaseModel):
    source_segment: str
    verified: bool

class ValidationResult(BaseModel):
    is_reliable: bool = Field(..., description="True if the answer is grounded in context")
    confidence_score: float = Field(..., ge=0, le=1.0)
    citations: List[Citation]
    issues: Optional[List[str]] = None