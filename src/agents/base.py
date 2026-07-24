from abc import ABC, abstractmethod
from typing import Dict, Any
from pydantic import BaseModel

class AgentResponse(BaseModel):
    success: bool
    data: Dict[str, Any]
    message: str

class BaseAgent(ABC):
    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    async def run(self, state: Dict[str, Any]) -> AgentResponse:
        pass