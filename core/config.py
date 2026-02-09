"""
Configuration management using Pydantic Settings.
Loads settings from environment variables and .env file.
"""

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # API Configuration (OpenAI-compatible, supports z.ai/GLM)
    openai_api_key: str = Field(
        ...,
        description="API key for embeddings and LLM (OpenAI or z.ai)",
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description="Custom API base URL (for z.ai, Azure, etc.)",
    )
    openai_embedding_model: str = Field(
        default="embedding-3",
        description="Embedding model name (z.ai: embedding-3, OpenAI: text-embedding-3-small)",
    )
    openai_chat_model: str = Field(
        default="glm-4.5-flash",
        description="Chat model name (z.ai: glm-4.5-flash, OpenAI: gpt-4o-mini)",
    )

    # ChromaDB Configuration
    chroma_persist_dir: Path = Field(
        default=Path("./data/chroma_db"),
        description="Directory for ChromaDB persistence",
    )
    chroma_collection_name: str = Field(
        default="apartment_announcements",
        description="ChromaDB collection name",
    )

    # PDF Processing Configuration
    pdf_source_dir: Path = Field(
        default=Path("./DB"),
        description="Source directory for PDF files",
    )
    processed_data_dir: Path = Field(
        default=Path("./data/processed"),
        description="Directory for processed data",
    )
    cache_dir: Path = Field(
        default=Path("./data/cache"),
        description="Directory for cache files",
    )

    # Chunking Configuration
    chunk_size: int = Field(
        default=512,
        description="Text chunk size in tokens for splitting",
        ge=100,
        le=10000,
    )
    chunk_overlap: int = Field(
        default=50,
        description="Overlap tokens between text chunks",
        ge=0,
        le=500,
    )

    # Retrieval Configuration
    retrieval_top_k: int = Field(
        default=5,
        description="Number of documents to retrieve",
        ge=1,
        le=20,
    )

    # Logging Configuration
    log_level: str = Field(
        default="INFO",
        description="Logging level",
    )

    @field_validator("chroma_persist_dir", "pdf_source_dir", "processed_data_dir", "cache_dir", mode="before")
    @classmethod
    def validate_path(cls, v: str | Path) -> Path:
        """Convert string paths to Path objects."""
        return Path(v) if isinstance(v, str) else v

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        directories = [
            self.chroma_persist_dir,
            self.processed_data_dir,
            self.cache_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """Get the global settings instance (singleton pattern)."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings
