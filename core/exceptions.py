"""
Custom exception classes for the RAG system.
Provides structured error handling across all modules.
"""

from typing import Any, Optional


class RAGSystemError(Exception):
    """Base exception for all RAG system errors."""

    def __init__(
        self,
        message: str,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} | Details: {self.details}"
        return self.message


# PDF Processing Exceptions
class PDFError(RAGSystemError):
    """Base exception for PDF-related errors."""

    pass


class PDFParseError(PDFError):
    """Raised when PDF parsing fails."""

    def __init__(
        self,
        message: str,
        file_path: Optional[str] = None,
        page_number: Optional[int] = None,
    ) -> None:
        details = {}
        if file_path:
            details["file_path"] = file_path
        if page_number is not None:
            details["page_number"] = page_number
        super().__init__(message, details)


class PDFNotFoundError(PDFError):
    """Raised when PDF file is not found."""

    def __init__(self, file_path: str) -> None:
        super().__init__(
            f"PDF file not found: {file_path}",
            {"file_path": file_path},
        )


class PDFExtractionError(PDFError):
    """Raised when text extraction from PDF fails."""

    def __init__(
        self,
        message: str,
        file_path: str,
        extraction_method: Optional[str] = None,
    ) -> None:
        details = {"file_path": file_path}
        if extraction_method:
            details["extraction_method"] = extraction_method
        super().__init__(message, details)


# Embedding Exceptions
class EmbeddingError(RAGSystemError):
    """Base exception for embedding-related errors."""

    pass


class EmbeddingGenerationError(EmbeddingError):
    """Raised when embedding generation fails."""

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        text_length: Optional[int] = None,
    ) -> None:
        details = {}
        if model_name:
            details["model_name"] = model_name
        if text_length is not None:
            details["text_length"] = text_length
        super().__init__(message, details)


class EmbeddingDimensionError(EmbeddingError):
    """Raised when embedding dimensions don't match."""

    def __init__(
        self,
        expected_dim: int,
        actual_dim: int,
    ) -> None:
        super().__init__(
            f"Embedding dimension mismatch: expected {expected_dim}, got {actual_dim}",
            {"expected_dim": expected_dim, "actual_dim": actual_dim},
        )


# Retrieval Exceptions
class RetrievalError(RAGSystemError):
    """Base exception for retrieval-related errors."""

    pass


class VectorStoreError(RetrievalError):
    """Raised when vector store operations fail."""

    def __init__(
        self,
        message: str,
        operation: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        details = {}
        if operation:
            details["operation"] = operation
        if collection_name:
            details["collection_name"] = collection_name
        super().__init__(message, details)


class QueryError(RetrievalError):
    """Raised when query processing fails."""

    def __init__(
        self,
        message: str,
        query: Optional[str] = None,
    ) -> None:
        details = {}
        if query:
            details["query"] = query[:100] + "..." if len(query) > 100 else query
        super().__init__(message, details)


class NoResultsError(RetrievalError):
    """Raised when no relevant results are found."""

    def __init__(self, query: str) -> None:
        super().__init__(
            "No relevant results found for the query",
            {"query": query[:100] + "..." if len(query) > 100 else query},
        )


# Configuration Exceptions
class ConfigurationError(RAGSystemError):
    """Raised when configuration is invalid or missing."""

    def __init__(
        self,
        message: str,
        config_key: Optional[str] = None,
    ) -> None:
        details = {}
        if config_key:
            details["config_key"] = config_key
        super().__init__(message, details)


# LLM Exceptions
class LLMError(RAGSystemError):
    """Base exception for LLM-related errors."""

    pass


class LLMGenerationError(LLMError):
    """Raised when LLM text generation fails."""

    def __init__(
        self,
        message: str,
        model_name: Optional[str] = None,
        prompt_length: Optional[int] = None,
    ) -> None:
        details = {}
        if model_name:
            details["model_name"] = model_name
        if prompt_length is not None:
            details["prompt_length"] = prompt_length
        super().__init__(message, details)


class LLMRateLimitError(LLMError):
    """Raised when LLM rate limit is exceeded."""

    def __init__(
        self,
        retry_after: Optional[float] = None,
    ) -> None:
        details = {}
        if retry_after is not None:
            details["retry_after_seconds"] = retry_after
        super().__init__("LLM rate limit exceeded", details)


# Data Processing Exceptions
class DataProcessingError(RAGSystemError):
    """Raised when data processing fails."""

    def __init__(
        self,
        message: str,
        data_type: Optional[str] = None,
        stage: Optional[str] = None,
    ) -> None:
        details = {}
        if data_type:
            details["data_type"] = data_type
        if stage:
            details["processing_stage"] = stage
        super().__init__(message, details)


class ValidationError(DataProcessingError):
    """Raised when data validation fails."""

    def __init__(
        self,
        message: str,
        field_name: Optional[str] = None,
        expected_type: Optional[str] = None,
    ) -> None:
        details = {}
        if field_name:
            details["field_name"] = field_name
        if expected_type:
            details["expected_type"] = expected_type
        super().__init__(message, details)
