"""
Embedding module for RAG system.
Provides document chunking, embedding generation, and vector storage.
"""

from embedding.chunker import (
    BaseChunker,
    SemanticChunker,
    TableAwareChunker,
    Chunk,
)
from embedding.embedder import OpenAIEmbedder
from embedding.vectorstore import ChromaVectorStore

__all__ = [
    "BaseChunker",
    "SemanticChunker",
    "TableAwareChunker",
    "Chunk",
    "OpenAIEmbedder",
    "ChromaVectorStore",
]
