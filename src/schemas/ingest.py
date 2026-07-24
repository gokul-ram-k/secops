# src/schemas/ingest.py
from pydantic import BaseModel, Field
from typing import List

class IngestRequest(BaseModel):
    documents: List[str] = Field(
        ..., 
        min_items=1, 
        description="A list of text strings to be embedded and stored."
    )

class IngestResponse(BaseModel):
    status: str
    message: str
    count: int