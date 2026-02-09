"""
Document chunking strategies for the RAG system.
Provides semantic and table-aware chunking with configurable parameters.
"""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import tiktoken


@dataclass
class Chunk:
    """Represents a single text chunk with metadata."""

    content: str
    index: int
    start_char: int
    end_char: int
    token_count: int
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        preview = self.content[:50] + "..." if len(self.content) > 50 else self.content
        return f"Chunk(index={self.index}, tokens={self.token_count}, preview='{preview}')"


class BaseChunker(ABC):
    """Abstract base class for text chunking strategies."""

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
    ) -> None:
        """
        Initialize the chunker.

        Args:
            chunk_size: Maximum number of tokens per chunk.
            chunk_overlap: Number of overlapping tokens between chunks.
            encoding_name: Tiktoken encoding name for token counting.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._encoding = tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in text."""
        return len(self._encoding.encode(text))

    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to a maximum number of tokens."""
        tokens = self._encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self._encoding.decode(tokens[:max_tokens])

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        """
        Split text into chunks.

        Args:
            text: The text to chunk.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        pass


class SemanticChunker(BaseChunker):
    """
    Semantic chunker that splits text at natural boundaries.
    Prioritizes splitting at paragraph, sentence, and word boundaries.
    """

    # Semantic boundary patterns ordered by priority
    PARAGRAPH_PATTERN = re.compile(r"\n\s*\n")
    SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
    CLAUSE_PATTERN = re.compile(r"(?<=[,;:])\s+")

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
        respect_sentence_boundary: bool = True,
    ) -> None:
        """
        Initialize the semantic chunker.

        Args:
            chunk_size: Maximum number of tokens per chunk.
            chunk_overlap: Number of overlapping tokens between chunks.
            encoding_name: Tiktoken encoding name.
            respect_sentence_boundary: Whether to avoid splitting mid-sentence.
        """
        super().__init__(chunk_size, chunk_overlap, encoding_name)
        self.respect_sentence_boundary = respect_sentence_boundary

    def _split_by_pattern(self, text: str, pattern: re.Pattern) -> list[str]:
        """Split text by regex pattern while preserving delimiters."""
        parts = pattern.split(text)
        return [p for p in parts if p.strip()]

    def _find_best_split_point(self, text: str, target_tokens: int) -> int:
        """
        Find the best character position to split text near target_tokens.
        Tries to split at semantic boundaries.
        """
        if self.count_tokens(text) <= target_tokens:
            return len(text)

        # Binary search for approximate position
        left, right = 0, len(text)
        while left < right:
            mid = (left + right) // 2
            if self.count_tokens(text[:mid]) < target_tokens:
                left = mid + 1
            else:
                right = mid

        approx_pos = left

        # Look for semantic boundaries near approx_pos
        search_window = min(500, approx_pos // 2)
        search_start = max(0, approx_pos - search_window)
        search_end = min(len(text), approx_pos + search_window)
        search_text = text[search_start:search_end]

        # Try paragraph boundary first
        for match in self.PARAGRAPH_PATTERN.finditer(search_text):
            boundary_pos = search_start + match.end()
            if self.count_tokens(text[:boundary_pos]) <= target_tokens:
                return boundary_pos

        # Try sentence boundary
        if self.respect_sentence_boundary:
            for match in self.SENTENCE_PATTERN.finditer(search_text):
                boundary_pos = search_start + match.end()
                if self.count_tokens(text[:boundary_pos]) <= target_tokens:
                    return boundary_pos

        # Try clause boundary
        for match in self.CLAUSE_PATTERN.finditer(search_text):
            boundary_pos = search_start + match.end()
            if self.count_tokens(text[:boundary_pos]) <= target_tokens:
                return boundary_pos

        # Fall back to word boundary
        space_pos = text.rfind(" ", search_start, approx_pos)
        if space_pos > 0:
            return space_pos + 1

        return approx_pos

    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        """
        Split text into semantic chunks.

        Args:
            text: The text to chunk.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        if not text.strip():
            return []

        chunks = []
        current_pos = 0
        chunk_index = 0
        base_metadata = metadata or {}

        while current_pos < len(text):
            remaining_text = text[current_pos:]

            # Find split point
            split_pos = self._find_best_split_point(remaining_text, self.chunk_size)
            chunk_text = remaining_text[:split_pos].strip()

            if chunk_text:
                chunk = Chunk(
                    content=chunk_text,
                    index=chunk_index,
                    start_char=current_pos,
                    end_char=current_pos + split_pos,
                    token_count=self.count_tokens(chunk_text),
                    metadata={**base_metadata, "chunk_type": "semantic"},
                )
                chunks.append(chunk)
                chunk_index += 1

            # Calculate overlap for next chunk
            if split_pos < len(remaining_text):
                overlap_text = self._truncate_to_tokens(chunk_text, self.chunk_overlap)
                overlap_chars = len(overlap_text)
                current_pos += split_pos - overlap_chars
            else:
                current_pos += split_pos

            # Prevent infinite loop
            if split_pos == 0:
                current_pos += 1

        return chunks


class TableAwareChunker(BaseChunker):
    """
    Table-aware chunker that preserves table boundaries.
    Detects and keeps tables intact, chunking surrounding text normally.
    """

    # Common table patterns
    TABLE_START_PATTERNS = [
        re.compile(r"^\s*\|.*\|", re.MULTILINE),  # Markdown tables
        re.compile(r"^\s*\+[-+]+\+", re.MULTILINE),  # ASCII tables
        re.compile(r"<table", re.IGNORECASE),  # HTML tables
    ]

    TABLE_ROW_PATTERN = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
    ASCII_TABLE_PATTERN = re.compile(r"^\s*[|+][-|+]+[|+]\s*$", re.MULTILINE)

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        encoding_name: str = "cl100k_base",
        max_table_tokens: int = 1024,
    ) -> None:
        """
        Initialize the table-aware chunker.

        Args:
            chunk_size: Maximum number of tokens per chunk.
            chunk_overlap: Number of overlapping tokens between chunks.
            encoding_name: Tiktoken encoding name.
            max_table_tokens: Maximum tokens for a table before splitting.
        """
        super().__init__(chunk_size, chunk_overlap, encoding_name)
        self.max_table_tokens = max_table_tokens
        self._semantic_chunker = SemanticChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )

    def _detect_table_regions(self, text: str) -> list[tuple[int, int, str]]:
        """
        Detect table regions in text.

        Returns:
            List of (start, end, table_type) tuples.
        """
        regions = []

        # Detect markdown-style tables
        lines = text.split("\n")
        in_table = False
        table_start = 0
        current_pos = 0

        for i, line in enumerate(lines):
            line_start = current_pos
            current_pos += len(line) + 1  # +1 for newline

            is_table_line = bool(
                self.TABLE_ROW_PATTERN.match(line) or
                self.ASCII_TABLE_PATTERN.match(line)
            )

            if is_table_line and not in_table:
                in_table = True
                table_start = line_start
            elif not is_table_line and in_table:
                in_table = False
                regions.append((table_start, line_start, "markdown"))

        # Handle table at end of text
        if in_table:
            regions.append((table_start, len(text), "markdown"))

        return regions

    def _chunk_table(self, table_text: str, metadata: dict) -> list[Chunk]:
        """
        Chunk a table while trying to preserve row boundaries.
        """
        chunks = []
        lines = table_text.strip().split("\n")

        current_chunk_lines = []
        current_tokens = 0
        chunk_start = 0
        chunk_index = 0

        for line in lines:
            line_tokens = self.count_tokens(line + "\n")

            if current_tokens + line_tokens > self.max_table_tokens and current_chunk_lines:
                # Save current chunk
                chunk_content = "\n".join(current_chunk_lines)
                chunks.append(Chunk(
                    content=chunk_content,
                    index=chunk_index,
                    start_char=chunk_start,
                    end_char=chunk_start + len(chunk_content),
                    token_count=current_tokens,
                    metadata={**metadata, "chunk_type": "table_fragment"},
                ))
                chunk_index += 1
                chunk_start += len(chunk_content) + 1
                current_chunk_lines = []
                current_tokens = 0

            current_chunk_lines.append(line)
            current_tokens += line_tokens

        # Add remaining lines
        if current_chunk_lines:
            chunk_content = "\n".join(current_chunk_lines)
            chunks.append(Chunk(
                content=chunk_content,
                index=chunk_index,
                start_char=chunk_start,
                end_char=chunk_start + len(chunk_content),
                token_count=current_tokens,
                metadata={**metadata, "chunk_type": "table"},
            ))

        return chunks

    def chunk(self, text: str, metadata: Optional[dict] = None) -> list[Chunk]:
        """
        Split text into chunks while preserving table boundaries.

        Args:
            text: The text to chunk.
            metadata: Optional metadata to attach to each chunk.

        Returns:
            List of Chunk objects.
        """
        if not text.strip():
            return []

        base_metadata = metadata or {}
        table_regions = self._detect_table_regions(text)

        if not table_regions:
            # No tables, use semantic chunking
            return self._semantic_chunker.chunk(text, base_metadata)

        chunks = []
        current_pos = 0
        global_chunk_index = 0

        for table_start, table_end, table_type in sorted(table_regions):
            # Chunk text before table
            if current_pos < table_start:
                pre_text = text[current_pos:table_start]
                pre_chunks = self._semantic_chunker.chunk(
                    pre_text,
                    {**base_metadata, "region": "pre_table"},
                )
                for chunk in pre_chunks:
                    chunk.index = global_chunk_index
                    chunk.start_char += current_pos
                    chunk.end_char += current_pos
                    chunks.append(chunk)
                    global_chunk_index += 1

            # Handle table
            table_text = text[table_start:table_end]
            table_tokens = self.count_tokens(table_text)

            if table_tokens <= self.chunk_size:
                # Table fits in one chunk
                chunks.append(Chunk(
                    content=table_text.strip(),
                    index=global_chunk_index,
                    start_char=table_start,
                    end_char=table_end,
                    token_count=table_tokens,
                    metadata={**base_metadata, "chunk_type": "table", "table_type": table_type},
                ))
                global_chunk_index += 1
            else:
                # Table needs splitting
                table_chunks = self._chunk_table(
                    table_text,
                    {**base_metadata, "table_type": table_type},
                )
                for chunk in table_chunks:
                    chunk.index = global_chunk_index
                    chunk.start_char += table_start
                    chunk.end_char += table_start
                    chunks.append(chunk)
                    global_chunk_index += 1

            current_pos = table_end

        # Chunk remaining text after last table
        if current_pos < len(text):
            post_text = text[current_pos:]
            post_chunks = self._semantic_chunker.chunk(
                post_text,
                {**base_metadata, "region": "post_table"},
            )
            for chunk in post_chunks:
                chunk.index = global_chunk_index
                chunk.start_char += current_pos
                chunk.end_char += current_pos
                chunks.append(chunk)
                global_chunk_index += 1

        return chunks


def create_chunker(
    strategy: str = "semantic",
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    **kwargs,
) -> BaseChunker:
    """
    Factory function to create a chunker.

    Args:
        strategy: Chunking strategy ('semantic' or 'table_aware').
        chunk_size: Maximum tokens per chunk.
        chunk_overlap: Overlap tokens between chunks.
        **kwargs: Additional arguments for specific chunkers.

    Returns:
        A chunker instance.
    """
    chunkers = {
        "semantic": SemanticChunker,
        "table_aware": TableAwareChunker,
    }

    if strategy not in chunkers:
        raise ValueError(f"Unknown chunking strategy: {strategy}. Available: {list(chunkers.keys())}")

    return chunkers[strategy](
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        **kwargs,
    )
