"""
Hybrid retriever for the RAG system.
Combines vector similarity search with metadata filtering.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

from core.config import get_settings
from core.exceptions import RetrievalError, NoResultsError
from embedding.vectorstore import ChromaVectorStore, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class RetrievalFilters:
    """
    Filter configuration for hybrid retrieval.
    Supports year range, region, and complex name filtering.
    """

    year: Optional[int] = None
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    region: Optional[str] = None
    complex_name: Optional[str] = None
    custom_filters: dict[str, Any] = field(default_factory=dict)

    def to_chroma_where(self) -> Optional[dict[str, Any]]:
        """
        Convert filters to ChromaDB where clause format.

        Returns:
            ChromaDB-compatible where clause or None if no filters.
        """
        conditions: list[dict[str, Any]] = []

        # Year exact match
        if self.year is not None:
            conditions.append({"year": {"$eq": self.year}})

        # Year range
        if self.year_min is not None:
            conditions.append({"year": {"$gte": self.year_min}})
        if self.year_max is not None:
            conditions.append({"year": {"$lte": self.year_max}})

        # Region filter
        if self.region is not None:
            conditions.append({"region": {"$eq": self.region}})

        # Complex name contains search
        if self.complex_name is not None:
            conditions.append({"complex_name": {"$eq": self.complex_name}})

        # Custom filters
        for key, value in self.custom_filters.items():
            if isinstance(value, dict):
                conditions.append({key: value})
            else:
                conditions.append({key: {"$eq": value}})

        if not conditions:
            return None

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}

    def to_where_document(self) -> Optional[dict[str, str]]:
        """
        Convert complex_name to document content filter.
        Used for full-text search within document content.

        Returns:
            ChromaDB-compatible where_document clause or None.
        """
        if self.complex_name:
            return {"$contains": self.complex_name}
        return None


@dataclass
class RetrievalResult:
    """
    Enhanced retrieval result with additional scoring and metadata.
    """

    id: str
    content: str
    metadata: dict[str, Any]
    vector_score: float
    final_score: float
    source_file: Optional[str] = None
    page_number: Optional[int] = None

    @classmethod
    def from_search_result(
        cls,
        search_result: SearchResult,
        final_score: Optional[float] = None,
    ) -> "RetrievalResult":
        """
        Create RetrievalResult from SearchResult.

        Args:
            search_result: ChromaDB search result.
            final_score: Optional reranked score.

        Returns:
            RetrievalResult instance.
        """
        return cls(
            id=search_result.id,
            content=search_result.content,
            metadata=search_result.metadata,
            vector_score=search_result.score,
            final_score=final_score if final_score is not None else search_result.score,
            source_file=search_result.metadata.get("source_file"),
            page_number=search_result.metadata.get("page_number"),
        )

    def __repr__(self) -> str:
        preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"RetrievalResult(id='{self.id}', score={self.final_score:.4f}, preview='{preview}')"


class HybridRetriever:
    """
    Hybrid retriever combining vector similarity search with metadata filtering.
    Supports pure vector search, metadata-only filtering, and hybrid approaches.
    """

    def __init__(
        self,
        vectorstore: Optional[ChromaVectorStore] = None,
        default_top_k: Optional[int] = None,
    ) -> None:
        """
        Initialize the hybrid retriever.

        Args:
            vectorstore: ChromaVectorStore instance. Created if None.
            default_top_k: Default number of results to retrieve.
        """
        settings = get_settings()

        self._vectorstore = vectorstore or ChromaVectorStore()
        self.default_top_k = default_top_k or settings.retrieval_top_k

        logger.info(f"Initialized HybridRetriever with top_k={self.default_top_k}")

    @property
    def vectorstore(self) -> ChromaVectorStore:
        """Get the underlying vector store."""
        return self._vectorstore

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        filters: Optional[RetrievalFilters] = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """
        Perform hybrid retrieval with vector search and metadata filtering.

        This is the primary retrieval method that combines:
        - Vector similarity search for semantic matching
        - Metadata filters for structured constraints
        - Score threshold for quality control

        Args:
            query: The search query text.
            top_k: Number of results to return. Uses default if None.
            filters: Optional filter configuration.
            min_score: Minimum similarity score threshold.

        Returns:
            List of RetrievalResult objects sorted by score.

        Raises:
            RetrievalError: If retrieval operation fails.
        """
        top_k = top_k or self.default_top_k

        try:
            # Build filter clauses
            where_clause = None
            where_document = None

            if filters:
                where_clause = filters.to_chroma_where()
                where_document = filters.to_where_document()

            logger.debug(
                f"Retrieving: query='{query[:50]}...', top_k={top_k}, "
                f"where={where_clause}, where_document={where_document}"
            )

            # Execute search
            search_results = self._vectorstore.search(
                query=query,
                top_k=top_k * 2,  # Fetch more for filtering
                where=where_clause,
                where_document=where_document,
            )

            # Convert to RetrievalResult and apply score threshold
            results = []
            for sr in search_results:
                if sr.score >= min_score:
                    results.append(RetrievalResult.from_search_result(sr))

            # Sort by score and limit
            results.sort(key=lambda x: x.final_score, reverse=True)
            results = results[:top_k]

            logger.info(f"Retrieved {len(results)} documents for query")
            return results

        except Exception as e:
            raise RetrievalError(
                f"Hybrid retrieval failed: {str(e)}",
                details={"query": query[:100], "top_k": top_k},
            ) from e

    def vector_search(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_score: float = 0.0,
    ) -> list[RetrievalResult]:
        """
        Perform pure vector similarity search without metadata filters.

        Args:
            query: The search query text.
            top_k: Number of results to return.
            min_score: Minimum similarity score threshold.

        Returns:
            List of RetrievalResult objects sorted by score.

        Raises:
            RetrievalError: If search operation fails.
        """
        top_k = top_k or self.default_top_k

        try:
            search_results = self._vectorstore.search(
                query=query,
                top_k=top_k,
            )

            results = [
                RetrievalResult.from_search_result(sr)
                for sr in search_results
                if sr.score >= min_score
            ]

            logger.info(f"Vector search returned {len(results)} documents")
            return results

        except Exception as e:
            raise RetrievalError(
                f"Vector search failed: {str(e)}",
                details={"query": query[:100]},
            ) from e

    def metadata_filter(
        self,
        filters: RetrievalFilters,
        limit: int = 100,
    ) -> list[RetrievalResult]:
        """
        Filter documents by metadata only, without semantic search.

        Useful for browsing documents by year, region, or complex name
        without a specific query.

        Args:
            filters: Filter configuration.
            limit: Maximum number of results.

        Returns:
            List of RetrievalResult objects.

        Raises:
            RetrievalError: If filter operation fails.
        """
        where_clause = filters.to_chroma_where()

        if where_clause is None:
            raise RetrievalError(
                "No filters provided for metadata filtering",
                details={"filters": str(filters)},
            )

        try:
            search_results = self._vectorstore.filter(
                where=where_clause,
                limit=limit,
            )

            results = [
                RetrievalResult.from_search_result(sr)
                for sr in search_results
            ]

            logger.info(f"Metadata filter returned {len(results)} documents")
            return results

        except Exception as e:
            raise RetrievalError(
                f"Metadata filtering failed: {str(e)}",
                details={"filters": str(filters)},
            ) from e

    def search_by_year(
        self,
        query: str,
        year: int,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Convenience method for year-filtered search.

        Args:
            query: The search query text.
            year: Target year (2020-2026).
            top_k: Number of results.

        Returns:
            List of RetrievalResult objects.
        """
        filters = RetrievalFilters(year=year)
        return self.retrieve(query, top_k=top_k, filters=filters)

    def search_by_region(
        self,
        query: str,
        region: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Convenience method for region-filtered search.

        Args:
            query: The search query text.
            region: Target region (e.g., "서울", "경기").
            top_k: Number of results.

        Returns:
            List of RetrievalResult objects.
        """
        filters = RetrievalFilters(region=region)
        return self.retrieve(query, top_k=top_k, filters=filters)

    def search_by_complex(
        self,
        query: str,
        complex_name: str,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Convenience method for complex name search.

        Args:
            query: The search query text.
            complex_name: Target apartment complex name.
            top_k: Number of results.

        Returns:
            List of RetrievalResult objects.
        """
        filters = RetrievalFilters(complex_name=complex_name)
        return self.retrieve(query, top_k=top_k, filters=filters)

    def search_by_year_range(
        self,
        query: str,
        year_min: int,
        year_max: int,
        top_k: Optional[int] = None,
    ) -> list[RetrievalResult]:
        """
        Search within a year range.

        Args:
            query: The search query text.
            year_min: Minimum year (inclusive).
            year_max: Maximum year (inclusive).
            top_k: Number of results.

        Returns:
            List of RetrievalResult objects.
        """
        filters = RetrievalFilters(year_min=year_min, year_max=year_max)
        return self.retrieve(query, top_k=top_k, filters=filters)

    def get_document_by_id(self, doc_id: str) -> Optional[RetrievalResult]:
        """
        Retrieve a specific document by its ID.

        Args:
            doc_id: Document ID.

        Returns:
            RetrievalResult if found, None otherwise.
        """
        try:
            results = self._vectorstore.get(ids=[doc_id])
            if results:
                return RetrievalResult.from_search_result(results[0])
            return None
        except Exception as e:
            logger.warning(f"Failed to get document {doc_id}: {e}")
            return None

    def get_similar_documents(
        self,
        doc_id: str,
        top_k: Optional[int] = None,
        exclude_self: bool = True,
    ) -> list[RetrievalResult]:
        """
        Find documents similar to a given document.

        Args:
            doc_id: Reference document ID.
            top_k: Number of similar documents.
            exclude_self: Whether to exclude the reference document.

        Returns:
            List of similar documents.
        """
        top_k = top_k or self.default_top_k

        # Get the reference document
        doc_results = self._vectorstore.get(ids=[doc_id])
        if not doc_results:
            raise NoResultsError(f"Document not found: {doc_id}")

        ref_doc = doc_results[0]

        # Search for similar documents
        results = self.vector_search(ref_doc.content, top_k=top_k + 1)

        # Filter out self if requested
        if exclude_self:
            results = [r for r in results if r.id != doc_id]

        return results[:top_k]

    def count(self) -> int:
        """Get total number of documents in the store."""
        return self._vectorstore.count()

    def __repr__(self) -> str:
        return (
            f"HybridRetriever(vectorstore={self._vectorstore.collection_name}, "
            f"count={self.count()}, default_top_k={self.default_top_k})"
        )


def create_retriever(
    vectorstore: Optional[ChromaVectorStore] = None,
    default_top_k: Optional[int] = None,
) -> HybridRetriever:
    """
    Factory function to create a hybrid retriever.

    Args:
        vectorstore: Optional vector store instance.
        default_top_k: Default number of results.

    Returns:
        HybridRetriever instance.
    """
    return HybridRetriever(
        vectorstore=vectorstore,
        default_top_k=default_top_k,
    )
