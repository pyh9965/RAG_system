"""
Core module for RAG system configuration and utilities.
"""

from core.config import Settings, get_settings
from core.exceptions import (
    ConfigurationError,
    DataProcessingError,
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingGenerationError,
    LLMError,
    LLMGenerationError,
    LLMRateLimitError,
    NoResultsError,
    PDFError,
    PDFExtractionError,
    PDFNotFoundError,
    PDFParseError,
    QueryError,
    RAGSystemError,
    RetrievalError,
    ValidationError,
    VectorStoreError,
)

__all__ = [
    # Config
    "Settings",
    "get_settings",
    # Exceptions
    "RAGSystemError",
    "PDFError",
    "PDFParseError",
    "PDFNotFoundError",
    "PDFExtractionError",
    "EmbeddingError",
    "EmbeddingGenerationError",
    "EmbeddingDimensionError",
    "RetrievalError",
    "VectorStoreError",
    "QueryError",
    "NoResultsError",
    "ConfigurationError",
    "LLMError",
    "LLMGenerationError",
    "LLMRateLimitError",
    "DataProcessingError",
    "ValidationError",
]
