import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # App DB (Local SQLite)
    DATABASE_URL: str = "sqlite+aiosqlite:///./secops_poc.db"
    
    # Vector DB (Local Storage Mode)
    # If path is None, it runs in-memory. If path is provided, it persists to disk.
    QDRANT_PATH: str = "./qdrant_storage"
    COLLECTION_NAME: str = "knowledge_base"
    
    # AI Model (Ollama Local)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "llama3"

    class Config:
        env_file = ".env"

settings = Settings()