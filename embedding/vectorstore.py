"""
ChromaDB vector store for the RAG system.
Provides document storage, similarity search, and metadata filtering.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings

from core.config import get_settings
from core.exceptions import VectorStoreError
from embedding.embedder import HuggingFaceEmbedder

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """Represents a single search result."""

    id: str
    content: str
    metadata: dict[str, Any]
    distance: float
    score: float  # Similarity score (1 - distance for cosine)

    def __repr__(self) -> str:
        preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"SearchResult(id='{self.id}', score={self.score:.4f}, preview='{preview}')"


@dataclass
class CollectionStats:
    """Statistics for a vector store collection."""

    name: str
    count: int
    metadata: dict[str, Any]

    def __repr__(self) -> str:
        return f"CollectionStats(name='{self.name}', count={self.count})"


class ChromaVectorStore:
    """
    ChromaDB-based vector store with embedding integration.
    Supports document addition, similarity search, and metadata filtering.
    """

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_directory: Optional[Path] = None,
        embedder: Optional[HuggingFaceEmbedder] = None,
        distance_metric: str = "cosine",
    ) -> None:
        """
        Initialize the ChromaDB vector store.

        Args:
            collection_name: Name of the ChromaDB collection.
            persist_directory: Directory for ChromaDB persistence.
            embedder: Embedder instance. Uses local HuggingFace model if None.
            distance_metric: Distance metric ('cosine', 'l2', 'ip').
        """
        settings = get_settings()

        self.collection_name = collection_name or settings.chroma_collection_name
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        self.distance_metric = distance_metric

        # Normalize path for Windows compatibility
        persist_path = Path(self.persist_directory).resolve()
        persist_path.mkdir(parents=True, exist_ok=True)

        # Use forward slashes and convert to string for ChromaDB
        persist_path_str = str(persist_path).replace("\\", "/")

        logger.info(f"Initializing ChromaDB at: {persist_path_str}")

        # Initialize ChromaDB client with Windows-safe settings
        try:
            self._client = chromadb.PersistentClient(
                path=persist_path_str,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                    is_persistent=True,
                ),
            )
        except Exception as e:
            logger.warning(f"Failed with primary init: {e}. Trying ephemeral client...")
            # Fallback to in-memory client if persistent fails
            self._client = chromadb.EphemeralClient(
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                ),
            )
            logger.warning("Using in-memory ChromaDB (data will not persist)")

        # Initialize embedder (use local HuggingFace model - free, no API key required)
        self._embedder = embedder or HuggingFaceEmbedder()

        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )

        logger.info(
            f"Initialized ChromaVectorStore: collection='{self.collection_name}', "
            f"persist_dir='{persist_path_str}'"
        )

    def add(
        self,
        documents: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
        ids: Optional[list[str]] = None,
        embeddings: Optional[list[list[float]]] = None,
    ) -> list[str]:
        """
        Add documents to the vector store.

        Args:
            documents: List of document texts.
            metadatas: Optional metadata for each document.
            ids: Optional document IDs. Generated if None.
            embeddings: Optional pre-computed embeddings.

        Returns:
            List of document IDs.

        Raises:
            VectorStoreError: If adding documents fails.
        """
        if not documents:
            return []

        # Generate IDs if not provided
        if ids is None:
            ids = [str(uuid4()) for _ in documents]

        # Ensure metadata list matches documents
        if metadatas is None:
            metadatas = [{} for _ in documents]

        # Generate embeddings if not provided
        if embeddings is None:
            try:
                embeddings = self._embedder.embed_batch(documents)
            except Exception as e:
                raise VectorStoreError(
                    f"Failed to generate embeddings: {str(e)}",
                    operation="add",
                    collection_name=self.collection_name,
                ) from e

        try:
            self._collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            logger.info(f"Added {len(documents)} documents to collection")
            return ids

        except Exception as e:
            raise VectorStoreError(
                f"Failed to add documents: {str(e)}",
                operation="add",
                collection_name=self.collection_name,
            ) from e

    def add_single(
        self,
        document: str,
        metadata: Optional[dict[str, Any]] = None,
        doc_id: Optional[str] = None,
    ) -> str:
        """
        Add a single document to the vector store.

        Args:
            document: Document text.
            metadata: Optional document metadata.
            doc_id: Optional document ID.

        Returns:
            Document ID.
        """
        ids = self.add(
            documents=[document],
            metadatas=[metadata] if metadata else None,
            ids=[doc_id] if doc_id else None,
        )
        return ids[0]

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[dict[str, Any]] = None,
        where_document: Optional[dict[str, str]] = None,
    ) -> list[SearchResult]:
        """
        Search for similar documents.

        Args:
            query: Search query text.
            top_k: Number of results to return.
            where: Metadata filter conditions.
            where_document: Document content filter conditions.

        Returns:
            List of SearchResult objects.

        Raises:
            VectorStoreError: If search fails.
        """
        try:
            # Generate query embedding
            query_embedding = self._embedder.embed_query(query)

            # Build query kwargs
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }

            if where:
                query_kwargs["where"] = where
            if where_document:
                query_kwargs["where_document"] = where_document

            # Execute query
            results = self._collection.query(**query_kwargs)

            # Parse results
            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i] if results["distances"] else 0.0

                    # Convert distance to similarity score
                    if self.distance_metric == "cosine":
                        score = 1 - distance
                    elif self.distance_metric == "l2":
                        score = 1 / (1 + distance)
                    else:  # inner product
                        score = distance

                    search_results.append(SearchResult(
                        id=doc_id,
                        content=results["documents"][0][i] if results["documents"] else "",
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        distance=distance,
                        score=score,
                    ))

            logger.debug(f"Search returned {len(search_results)} results")
            return search_results

        except Exception as e:
            raise VectorStoreError(
                f"Search failed: {str(e)}",
                operation="search",
                collection_name=self.collection_name,
            ) from e

    def search_by_embedding(
        self,
        embedding: list[float],
        top_k: int = 5,
        where: Optional[dict[str, Any]] = None,
    ) -> list[SearchResult]:
        """
        Search using a pre-computed embedding vector.

        Args:
            embedding: Query embedding vector.
            top_k: Number of results to return.
            where: Metadata filter conditions.

        Returns:
            List of SearchResult objects.
        """
        try:
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [embedding],
                "n_results": top_k,
                "include": ["documents", "metadatas", "distances"],
            }

            if where:
                query_kwargs["where"] = where

            results = self._collection.query(**query_kwargs)

            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    distance = results["distances"][0][i] if results["distances"] else 0.0

                    if self.distance_metric == "cosine":
                        score = 1 - distance
                    elif self.distance_metric == "l2":
                        score = 1 / (1 + distance)
                    else:
                        score = distance

                    search_results.append(SearchResult(
                        id=doc_id,
                        content=results["documents"][0][i] if results["documents"] else "",
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                        distance=distance,
                        score=score,
                    ))

            return search_results

        except Exception as e:
            raise VectorStoreError(
                f"Search by embedding failed: {str(e)}",
                operation="search_by_embedding",
                collection_name=self.collection_name,
            ) from e

    def filter(
        self,
        where: dict[str, Any],
        limit: int = 100,
    ) -> list[SearchResult]:
        """
        Filter documents by metadata without semantic search.

        Args:
            where: Metadata filter conditions.
            limit: Maximum number of results.

        Returns:
            List of SearchResult objects (with score=1.0).

        Raises:
            VectorStoreError: If filtering fails.
        """
        try:
            results = self._collection.get(
                where=where,
                limit=limit,
                include=["documents", "metadatas"],
            )

            search_results = []
            if results["ids"]:
                for i, doc_id in enumerate(results["ids"]):
                    search_results.append(SearchResult(
                        id=doc_id,
                        content=results["documents"][i] if results["documents"] else "",
                        metadata=results["metadatas"][i] if results["metadatas"] else {},
                        distance=0.0,
                        score=1.0,
                    ))

            logger.debug(f"Filter returned {len(search_results)} results")
            return search_results

        except Exception as e:
            raise VectorStoreError(
                f"Filter failed: {str(e)}",
                operation="filter",
                collection_name=self.collection_name,
            ) from e

    def get(
        self,
        ids: list[str],
    ) -> list[SearchResult]:
        """
        Get documents by their IDs.

        Args:
            ids: List of document IDs.

        Returns:
            List of SearchResult objects.
        """
        try:
            results = self._collection.get(
                ids=ids,
                include=["documents", "metadatas"],
            )

            search_results = []
            if results["ids"]:
                for i, doc_id in enumerate(results["ids"]):
                    search_results.append(SearchResult(
                        id=doc_id,
                        content=results["documents"][i] if results["documents"] else "",
                        metadata=results["metadatas"][i] if results["metadatas"] else {},
                        distance=0.0,
                        score=1.0,
                    ))

            return search_results

        except Exception as e:
            raise VectorStoreError(
                f"Get by IDs failed: {str(e)}",
                operation="get",
                collection_name=self.collection_name,
            ) from e

    def update(
        self,
        ids: list[str],
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict[str, Any]]] = None,
        embeddings: Optional[list[list[float]]] = None,
    ) -> None:
        """
        Update existing documents.

        Args:
            ids: Document IDs to update.
            documents: New document texts.
            metadatas: New metadata.
            embeddings: New embeddings (generated if documents provided).

        Raises:
            VectorStoreError: If update fails.
        """
        try:
            update_kwargs: dict[str, Any] = {"ids": ids}

            if documents:
                update_kwargs["documents"] = documents
                if embeddings is None:
                    embeddings = self._embedder.embed_batch(documents)
                update_kwargs["embeddings"] = embeddings

            if metadatas:
                update_kwargs["metadatas"] = metadatas

            self._collection.update(**update_kwargs)
            logger.info(f"Updated {len(ids)} documents")

        except Exception as e:
            raise VectorStoreError(
                f"Update failed: {str(e)}",
                operation="update",
                collection_name=self.collection_name,
            ) from e

    def delete(
        self,
        ids: Optional[list[str]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Delete documents by IDs or metadata filter.

        Args:
            ids: Document IDs to delete.
            where: Metadata filter for deletion.

        Raises:
            VectorStoreError: If deletion fails.
        """
        if ids is None and where is None:
            raise VectorStoreError(
                "Either 'ids' or 'where' must be provided for deletion",
                operation="delete",
                collection_name=self.collection_name,
            )

        try:
            delete_kwargs: dict[str, Any] = {}
            if ids:
                delete_kwargs["ids"] = ids
            if where:
                delete_kwargs["where"] = where

            self._collection.delete(**delete_kwargs)
            logger.info("Deleted documents from collection")

        except Exception as e:
            raise VectorStoreError(
                f"Delete failed: {str(e)}",
                operation="delete",
                collection_name=self.collection_name,
            ) from e

    def stats(self) -> CollectionStats:
        """
        Get collection statistics.

        Returns:
            CollectionStats object with count and metadata.
        """
        return CollectionStats(
            name=self.collection_name,
            count=self._collection.count(),
            metadata=self._collection.metadata or {},
        )

    def count(self) -> int:
        """Get number of documents in collection."""
        return self._collection.count()

    def reset(self) -> None:
        """
        Delete and recreate the collection.
        WARNING: This permanently deletes all data.
        """
        try:
            self._client.delete_collection(self.collection_name)
            self._collection = self._client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": self.distance_metric},
            )
            logger.warning(f"Reset collection: {self.collection_name}")

        except Exception as e:
            raise VectorStoreError(
                f"Reset failed: {str(e)}",
                operation="reset",
                collection_name=self.collection_name,
            ) from e

    def list_collections(self) -> list[str]:
        """List all collection names in the database."""
        return [col.name for col in self._client.list_collections()]

    def switch_collection(self, collection_name: str) -> None:
        """
        Switch to a different collection.

        Args:
            collection_name: Name of the collection to switch to.
        """
        self.collection_name = collection_name
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )
        logger.info(f"Switched to collection: {collection_name}")

    def persist(self) -> None:
        """
        Persist data to disk.
        Note: PersistentClient auto-persists, but this ensures cache is saved.
        """
        self._embedder.save_cache()
        logger.info("Persisted vector store data")

    def __repr__(self) -> str:
        return (
            f"ChromaVectorStore(collection='{self.collection_name}', "
            f"count={self.count()}, "
            f"persist_dir='{self.persist_directory}')"
        )


def create_vectorstore(
    collection_name: Optional[str] = None,
    persist_directory: Optional[Path] = None,
    embedder: Optional[HuggingFaceEmbedder] = None,
) -> ChromaVectorStore:
    """
    Factory function to create a vector store.

    Args:
        collection_name: ChromaDB collection name.
        persist_directory: Persistence directory.
        embedder: Optional embedder instance.

    Returns:
        ChromaVectorStore instance.
    """
    return ChromaVectorStore(
        collection_name=collection_name,
        persist_directory=persist_directory,
        embedder=embedder,
    )
