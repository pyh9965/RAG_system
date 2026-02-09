"""
Embedding wrapper for the RAG system.
Supports both OpenAI API and local HuggingFace models.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Optional

from core.config import get_settings
from core.exceptions import EmbeddingGenerationError

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """File-based cache for embeddings."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_file = self.cache_dir / "embeddings_cache.json"
        self._cache: dict[str, list[float]] = self._load_cache()

    def _load_cache(self) -> dict[str, list[float]]:
        if self._cache_file.exists():
            try:
                with open(self._cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError) as e:
                logger.warning(f"Failed to load embedding cache: {e}")
                return {}
        return {}

    def _save_cache(self) -> None:
        try:
            with open(self._cache_file, "w", encoding="utf-8") as f:
                json.dump(self._cache, f)
        except IOError as e:
            logger.warning(f"Failed to save embedding cache: {e}")

    def _compute_key(self, text: str, model: str) -> str:
        content = f"{model}:{text}"
        return hashlib.sha256(content.encode()).hexdigest()

    def get(self, text: str, model: str) -> Optional[list[float]]:
        key = self._compute_key(text, model)
        return self._cache.get(key)

    def set(self, text: str, model: str, embedding: list[float]) -> None:
        key = self._compute_key(text, model)
        self._cache[key] = embedding

    def save(self) -> None:
        self._save_cache()

    def clear(self) -> None:
        self._cache.clear()
        if self._cache_file.exists():
            self._cache_file.unlink()

    @property
    def size(self) -> int:
        return len(self._cache)


class HuggingFaceEmbedder:
    """
    Local HuggingFace embedding using sentence-transformers.
    Free, no API key required, runs locally.
    """

    # Recommended multilingual models for Korean
    RECOMMENDED_MODELS = {
        "multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",  # 384 dim, fast
        "korean": "jhgan/ko-sroberta-multitask",  # 768 dim, Korean optimized
        "english": "all-MiniLM-L6-v2",  # 384 dim, English only
    }

    def __init__(
        self,
        model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_enabled: bool = True,
        cache_dir: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        Initialize local HuggingFace embedder.

        Args:
            model: HuggingFace model name or path.
            cache_enabled: Whether to enable embedding caching.
            cache_dir: Directory for cache files.
            device: Device to use ('cpu', 'cuda', etc.). Auto-detect if None.
        """
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for local embeddings. "
                "Install with: pip install sentence-transformers"
            )

        settings = get_settings()
        self.model_name = model
        self.cache_enabled = cache_enabled

        # Initialize model
        logger.info(f"Loading HuggingFace model: {model}")
        self._model = SentenceTransformer(model, device=device)
        self._dimension = self._model.get_sentence_embedding_dimension()

        if cache_enabled:
            cache_path = cache_dir or settings.cache_dir
            self._cache = EmbeddingCache(cache_path)
        else:
            self._cache = None

        logger.info(f"Initialized HuggingFaceEmbedder: model={model}, dimension={self._dimension}")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model(self) -> str:
        return self.model_name

    def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        if not text.strip():
            raise EmbeddingGenerationError(
                "Cannot embed empty text",
                model_name=self.model_name,
                text_length=0,
            )

        # Check cache
        if self._cache:
            cached = self._cache.get(text, self.model_name)
            if cached is not None:
                return cached

        try:
            embedding = self._model.encode(text, convert_to_numpy=True).tolist()

            # Cache result
            if self._cache:
                self._cache.set(text, self.model_name, embedding)

            return embedding

        except Exception as e:
            raise EmbeddingGenerationError(
                f"Failed to generate embedding: {str(e)}",
                model_name=self.model_name,
                text_length=len(text),
            ) from e

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts."""
        if not texts:
            return []

        embeddings: list[list[float]] = [[] for _ in range(len(texts))]
        texts_to_embed: list[tuple[int, str]] = []

        # Check cache
        for i, text in enumerate(texts):
            if not text.strip():
                embeddings[i] = [0.0] * self.dimension
                continue

            if self._cache:
                cached = self._cache.get(text, self.model_name)
                if cached is not None:
                    embeddings[i] = cached
                    continue

            texts_to_embed.append((i, text))

        if not texts_to_embed:
            return embeddings

        logger.info(f"Generating embeddings for {len(texts_to_embed)} texts")

        # Batch encode
        try:
            batch_texts = [text for _, text in texts_to_embed]
            batch_embeddings = self._model.encode(
                batch_texts,
                batch_size=batch_size,
                show_progress_bar=show_progress,
                convert_to_numpy=True,
            )

            for (original_idx, text), embedding in zip(texts_to_embed, batch_embeddings):
                embedding_list = embedding.tolist()
                embeddings[original_idx] = embedding_list

                if self._cache:
                    self._cache.set(text, self.model_name, embedding_list)

        except Exception as e:
            raise EmbeddingGenerationError(
                f"Failed to generate batch embeddings: {str(e)}",
                model_name=self.model_name,
            ) from e

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a search query."""
        return self.embed(query)

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """Generate embeddings for documents (LangChain compatibility)."""
        return self.embed_batch(documents)

    def save_cache(self) -> None:
        if self._cache:
            self._cache.save()

    def clear_cache(self) -> None:
        if self._cache:
            self._cache.clear()

    @property
    def cache_size(self) -> int:
        return self._cache.size if self._cache else 0

    def __repr__(self) -> str:
        return f"HuggingFaceEmbedder(model='{self.model_name}', dimension={self.dimension})"


class OpenAIEmbedder:
    """OpenAI embedding wrapper (for reference, not used with z.ai Coding Lite)."""

    EMBEDDING_DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    MAX_BATCH_SIZE = 2048

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        cache_enabled: bool = True,
        cache_dir: Optional[Path] = None,
    ) -> None:
        from openai import OpenAI

        settings = get_settings()

        self.api_key = api_key or settings.openai_api_key
        self.base_url = base_url or settings.openai_base_url
        self.model = model or settings.openai_embedding_model
        self.cache_enabled = cache_enabled

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._client = OpenAI(**client_kwargs)

        if cache_enabled:
            cache_path = cache_dir or settings.cache_dir
            self._cache = EmbeddingCache(cache_path)
        else:
            self._cache = None

        logger.info(f"Initialized OpenAIEmbedder with model: {self.model}")

    @property
    def dimension(self) -> int:
        return self.EMBEDDING_DIMENSIONS.get(self.model, 1536)

    def embed(self, text: str) -> list[float]:
        if not text.strip():
            raise EmbeddingGenerationError("Cannot embed empty text", model_name=self.model, text_length=0)

        if self._cache:
            cached = self._cache.get(text, self.model)
            if cached is not None:
                return cached

        try:
            response = self._client.embeddings.create(input=text, model=self.model)
            embedding = response.data[0].embedding

            if self._cache:
                self._cache.set(text, self.model, embedding)

            return embedding

        except Exception as e:
            raise EmbeddingGenerationError(f"Failed to generate embedding: {str(e)}", model_name=self.model, text_length=len(text)) from e

    def embed_batch(self, texts: list[str], batch_size: int = 100, show_progress: bool = True) -> list[list[float]]:
        if not texts:
            return []

        embeddings: list[list[float]] = [[] for _ in range(len(texts))]
        texts_to_embed: list[tuple[int, str]] = []

        for i, text in enumerate(texts):
            if not text.strip():
                embeddings[i] = [0.0] * self.dimension
                continue

            if self._cache:
                cached = self._cache.get(text, self.model)
                if cached is not None:
                    embeddings[i] = cached
                    continue

            texts_to_embed.append((i, text))

        if not texts_to_embed:
            return embeddings

        for batch_start in range(0, len(texts_to_embed), batch_size):
            batch = texts_to_embed[batch_start:batch_start + batch_size]
            batch_texts = [text for _, text in batch]

            try:
                response = self._client.embeddings.create(input=batch_texts, model=self.model)
                sorted_data = sorted(response.data, key=lambda x: x.index)

                for (original_idx, text), embedding_data in zip(batch, sorted_data):
                    embedding = embedding_data.embedding
                    embeddings[original_idx] = embedding
                    if self._cache:
                        self._cache.set(text, self.model, embedding)

            except Exception as e:
                raise EmbeddingGenerationError(f"Failed to generate batch embeddings: {str(e)}", model_name=self.model) from e

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        return self.embed(query)

    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        return self.embed_batch(documents)

    def save_cache(self) -> None:
        if self._cache:
            self._cache.save()

    def clear_cache(self) -> None:
        if self._cache:
            self._cache.clear()

    @property
    def cache_size(self) -> int:
        return self._cache.size if self._cache else 0


# Default embedder - use HuggingFace for local embeddings (free, no API key)
def create_embedder(
    use_local: bool = True,
    model: Optional[str] = None,
    cache_enabled: bool = True,
) -> HuggingFaceEmbedder | OpenAIEmbedder:
    """
    Factory function to create an embedder.

    Args:
        use_local: If True, use local HuggingFace model. If False, use OpenAI API.
        model: Model name. If None, uses default.
        cache_enabled: Whether to enable caching.

    Returns:
        Embedder instance.
    """
    if use_local:
        model = model or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        return HuggingFaceEmbedder(model=model, cache_enabled=cache_enabled)
    else:
        return OpenAIEmbedder(model=model, cache_enabled=cache_enabled)
