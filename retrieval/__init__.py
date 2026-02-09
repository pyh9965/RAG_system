"""
Retrieval module for semantic search and document retrieval.

This module provides:
- HybridRetriever: Combines vector similarity search with metadata filtering
- Rerankers: Score-based, cross-encoder, and diversity-aware reranking
- RAGChain: LangChain-based question-answering with retrieval
"""

from retrieval.retriever import (
    HybridRetriever,
    RetrievalFilters,
    RetrievalResult,
    create_retriever,
)
from retrieval.reranker import (
    BaseReranker,
    CrossEncoderReranker,
    DiversityReranker,
    HybridReranker,
    RerankConfig,
    ScoreReranker,
    create_reranker,
)
from retrieval.rag_chain import (
    RAGChain,
    RAGResponse,
    ask,
    create_rag_chain,
    run_qa,
    search_and_answer,
)

__all__ = [
    # Retriever
    "HybridRetriever",
    "RetrievalFilters",
    "RetrievalResult",
    "create_retriever",
    # Rerankers
    "BaseReranker",
    "ScoreReranker",
    "CrossEncoderReranker",
    "DiversityReranker",
    "HybridReranker",
    "RerankConfig",
    "create_reranker",
    # RAG Chain
    "RAGChain",
    "RAGResponse",
    "create_rag_chain",
    "run_qa",
    "ask",
    "search_and_answer",
]
