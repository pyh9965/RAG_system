"""
Reranking modules for search result refinement.
Provides score-based and cross-encoder reranking strategies.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from core.config import get_settings
from core.exceptions import RetrievalError
from retrieval.retriever import RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class RerankConfig:
    """Configuration for reranking operations."""

    top_k: int = 5
    min_score: float = 0.0
    score_weight: float = 1.0
    diversity_weight: float = 0.0


class BaseReranker(ABC):
    """Abstract base class for rerankers."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        config: Optional[RerankConfig] = None,
    ) -> list[RetrievalResult]:
        """
        Rerank search results based on relevance to the query.

        Args:
            query: The original search query.
            results: Initial retrieval results.
            config: Reranking configuration.

        Returns:
            Reranked list of results.
        """
        pass


class ScoreReranker(BaseReranker):
    """
    Simple score-based reranker.
    Combines vector similarity with metadata-based scoring.
    """

    def __init__(
        self,
        recency_weight: float = 0.1,
        source_weight: float = 0.1,
    ) -> None:
        """
        Initialize the score reranker.

        Args:
            recency_weight: Weight for recency scoring (newer = higher).
            source_weight: Weight for source quality scoring.
        """
        self.recency_weight = recency_weight
        self.source_weight = source_weight

        logger.info(
            f"Initialized ScoreReranker: recency_weight={recency_weight}, "
            f"source_weight={source_weight}"
        )

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        config: Optional[RerankConfig] = None,
    ) -> list[RetrievalResult]:
        """
        Rerank results using a weighted scoring formula.

        The final score combines:
        - Vector similarity score (primary)
        - Recency bonus (if year metadata available)
        - Source quality bonus (based on metadata completeness)

        Args:
            query: The original search query.
            results: Initial retrieval results.
            config: Reranking configuration.

        Returns:
            Reranked list of results.
        """
        if not results:
            return []

        config = config or RerankConfig()

        reranked = []
        for result in results:
            # Calculate recency score
            recency_score = self._calculate_recency_score(result)

            # Calculate source quality score
            source_score = self._calculate_source_score(result)

            # Calculate keyword match bonus
            keyword_score = self._calculate_keyword_score(query, result)

            # Combine scores
            final_score = (
                result.vector_score * (1 - self.recency_weight - self.source_weight)
                + recency_score * self.recency_weight
                + source_score * self.source_weight
                + keyword_score * 0.1
            )

            # Create new result with updated score
            reranked_result = RetrievalResult(
                id=result.id,
                content=result.content,
                metadata=result.metadata,
                vector_score=result.vector_score,
                final_score=final_score,
                source_file=result.source_file,
                page_number=result.page_number,
            )
            reranked.append(reranked_result)

        # Sort by final score descending
        reranked.sort(key=lambda x: x.final_score, reverse=True)

        # Apply minimum score threshold
        reranked = [r for r in reranked if r.final_score >= config.min_score]

        # Limit to top_k
        reranked = reranked[: config.top_k]

        logger.debug(f"Reranked {len(results)} results to {len(reranked)}")
        return reranked

    def _calculate_recency_score(self, result: RetrievalResult) -> float:
        """
        Calculate recency score based on year metadata.
        More recent documents get higher scores.
        """
        year = result.metadata.get("year")
        if year is None:
            return 0.5  # Neutral score for unknown years

        try:
            year = int(year)
            # Normalize year to 0-1 range (2020-2026)
            min_year, max_year = 2020, 2026
            if year < min_year:
                return 0.0
            if year > max_year:
                return 1.0
            return (year - min_year) / (max_year - min_year)
        except (ValueError, TypeError):
            return 0.5

    def _calculate_source_score(self, result: RetrievalResult) -> float:
        """
        Calculate source quality score based on metadata completeness.
        Documents with more metadata get higher scores.
        """
        metadata = result.metadata
        score = 0.0
        total_fields = 5

        # Check for important metadata fields
        if metadata.get("source_file"):
            score += 1.0
        if metadata.get("page_number") is not None:
            score += 1.0
        if metadata.get("year") is not None:
            score += 1.0
        if metadata.get("region"):
            score += 1.0
        if metadata.get("complex_name"):
            score += 1.0

        return score / total_fields

    def _calculate_keyword_score(self, query: str, result: RetrievalResult) -> float:
        """
        Calculate simple keyword matching score.
        Checks how many query terms appear in the content.
        """
        if not query or not result.content:
            return 0.0

        # Normalize texts
        query_lower = query.lower()
        content_lower = result.content.lower()

        # Split query into terms
        query_terms = query_lower.split()
        if not query_terms:
            return 0.0

        # Count matching terms
        matches = sum(1 for term in query_terms if term in content_lower)

        return matches / len(query_terms)


class CrossEncoderReranker(BaseReranker):
    """
    Cross-encoder based reranker for higher quality reranking.
    Uses a pre-trained cross-encoder model to score query-document pairs.

    Note: Requires sentence-transformers library.
    Falls back to ScoreReranker if not available.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
    ) -> None:
        """
        Initialize the cross-encoder reranker.

        Args:
            model_name: HuggingFace model name for cross-encoder.
            device: Device to run model on ('cpu', 'cuda', or None for auto).
        """
        self.model_name = model_name
        self.device = device
        self._model = None
        self._fallback_reranker = ScoreReranker()

        logger.info(f"Initialized CrossEncoderReranker with model: {model_name}")

    def _load_model(self) -> bool:
        """
        Lazy load the cross-encoder model.

        Returns:
            True if model loaded successfully, False otherwise.
        """
        if self._model is not None:
            return True

        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
            )
            logger.info(f"Loaded cross-encoder model: {self.model_name}")
            return True

        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Falling back to ScoreReranker. "
                "Install with: pip install sentence-transformers"
            )
            return False
        except Exception as e:
            logger.warning(f"Failed to load cross-encoder model: {e}")
            return False

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        config: Optional[RerankConfig] = None,
    ) -> list[RetrievalResult]:
        """
        Rerank results using cross-encoder scoring.

        Args:
            query: The original search query.
            results: Initial retrieval results.
            config: Reranking configuration.

        Returns:
            Reranked list of results.
        """
        if not results:
            return []

        config = config or RerankConfig()

        # Try to load model, fallback if unavailable
        if not self._load_model():
            logger.debug("Using fallback ScoreReranker")
            return self._fallback_reranker.rerank(query, results, config)

        try:
            # Prepare query-document pairs
            pairs = [(query, r.content) for r in results]

            # Get cross-encoder scores
            scores = self._model.predict(pairs)

            # Normalize scores to 0-1 range
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score

            if score_range > 0:
                normalized_scores = [(s - min_score) / score_range for s in scores]
            else:
                normalized_scores = [0.5 for _ in scores]

            # Create reranked results
            reranked = []
            for result, ce_score in zip(results, normalized_scores):
                # Combine cross-encoder score with vector score
                final_score = (
                    ce_score * config.score_weight
                    + result.vector_score * (1 - config.score_weight)
                )

                reranked_result = RetrievalResult(
                    id=result.id,
                    content=result.content,
                    metadata=result.metadata,
                    vector_score=result.vector_score,
                    final_score=final_score,
                    source_file=result.source_file,
                    page_number=result.page_number,
                )
                reranked.append(reranked_result)

            # Sort by final score
            reranked.sort(key=lambda x: x.final_score, reverse=True)

            # Apply thresholds
            reranked = [r for r in reranked if r.final_score >= config.min_score]
            reranked = reranked[: config.top_k]

            logger.debug(
                f"Cross-encoder reranked {len(results)} results to {len(reranked)}"
            )
            return reranked

        except Exception as e:
            logger.warning(f"Cross-encoder reranking failed: {e}. Using fallback.")
            return self._fallback_reranker.rerank(query, results, config)


class DiversityReranker(BaseReranker):
    """
    Diversity-aware reranker using MMR (Maximal Marginal Relevance).
    Balances relevance with diversity to avoid redundant results.
    """

    def __init__(
        self,
        lambda_param: float = 0.5,
    ) -> None:
        """
        Initialize the diversity reranker.

        Args:
            lambda_param: Balance between relevance (1.0) and diversity (0.0).
        """
        self.lambda_param = lambda_param
        logger.info(f"Initialized DiversityReranker with lambda={lambda_param}")

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        config: Optional[RerankConfig] = None,
    ) -> list[RetrievalResult]:
        """
        Rerank using MMR to balance relevance and diversity.

        Args:
            query: The original search query.
            results: Initial retrieval results.
            config: Reranking configuration.

        Returns:
            Diversified list of results.
        """
        if not results:
            return []

        config = config or RerankConfig()
        top_k = config.top_k

        if len(results) <= 1:
            return results[:top_k]

        # Initialize selected and remaining sets
        selected: list[RetrievalResult] = []
        remaining = list(results)

        # Select first result (highest relevance)
        selected.append(remaining.pop(0))

        # Iteratively select diverse results
        while len(selected) < top_k and remaining:
            best_score = float("-inf")
            best_idx = 0

            for i, candidate in enumerate(remaining):
                # Relevance score
                relevance = candidate.vector_score

                # Diversity score (max similarity to already selected)
                max_sim = max(
                    self._content_similarity(candidate.content, s.content)
                    for s in selected
                )

                # MMR score
                mmr_score = (
                    self.lambda_param * relevance
                    - (1 - self.lambda_param) * max_sim
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = i

            # Add best candidate to selected
            best_result = remaining.pop(best_idx)
            # Update final score to reflect MMR ranking
            diverse_result = RetrievalResult(
                id=best_result.id,
                content=best_result.content,
                metadata=best_result.metadata,
                vector_score=best_result.vector_score,
                final_score=best_score,
                source_file=best_result.source_file,
                page_number=best_result.page_number,
            )
            selected.append(diverse_result)

        # Filter by minimum score
        selected = [r for r in selected if r.vector_score >= config.min_score]

        logger.debug(f"Diversity reranked {len(results)} results to {len(selected)}")
        return selected

    def _content_similarity(self, content1: str, content2: str) -> float:
        """
        Calculate simple content similarity using Jaccard index.
        """
        if not content1 or not content2:
            return 0.0

        # Tokenize
        words1 = set(content1.lower().split())
        words2 = set(content2.lower().split())

        # Calculate Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)

        if union == 0:
            return 0.0

        return intersection / union


class HybridReranker(BaseReranker):
    """
    Combines multiple reranking strategies.
    Uses a pipeline of rerankers for comprehensive result refinement.
    """

    def __init__(
        self,
        rerankers: Optional[list[BaseReranker]] = None,
    ) -> None:
        """
        Initialize the hybrid reranker.

        Args:
            rerankers: List of rerankers to apply in sequence.
        """
        self.rerankers = rerankers or [
            ScoreReranker(),
            DiversityReranker(lambda_param=0.7),
        ]
        logger.info(f"Initialized HybridReranker with {len(self.rerankers)} rerankers")

    def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        config: Optional[RerankConfig] = None,
    ) -> list[RetrievalResult]:
        """
        Apply multiple rerankers in sequence.

        Args:
            query: The original search query.
            results: Initial retrieval results.
            config: Reranking configuration.

        Returns:
            Reranked list of results.
        """
        current_results = results
        config = config or RerankConfig()

        # Increase top_k for intermediate steps
        intermediate_config = RerankConfig(
            top_k=config.top_k * 2,
            min_score=0.0,
            score_weight=config.score_weight,
        )

        for i, reranker in enumerate(self.rerankers[:-1]):
            current_results = reranker.rerank(query, current_results, intermediate_config)

        # Apply final config to last reranker
        if self.rerankers:
            current_results = self.rerankers[-1].rerank(query, current_results, config)

        return current_results


def create_reranker(
    reranker_type: str = "score",
    **kwargs,
) -> BaseReranker:
    """
    Factory function to create a reranker.

    Args:
        reranker_type: Type of reranker ('score', 'cross_encoder', 'diversity', 'hybrid').
        **kwargs: Additional arguments for the reranker.

    Returns:
        BaseReranker instance.

    Raises:
        ValueError: If unknown reranker type.
    """
    rerankers = {
        "score": ScoreReranker,
        "cross_encoder": CrossEncoderReranker,
        "diversity": DiversityReranker,
        "hybrid": HybridReranker,
    }

    if reranker_type not in rerankers:
        raise ValueError(
            f"Unknown reranker type: {reranker_type}. "
            f"Available: {list(rerankers.keys())}"
        )

    return rerankers[reranker_type](**kwargs)
