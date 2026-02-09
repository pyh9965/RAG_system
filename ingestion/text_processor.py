"""
Text Processor module for Korean text cleaning and normalization.

Handles:
- Whitespace normalization
- Special character removal
- Paragraph segmentation
- Korean-specific text processing
"""

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProcessedText:
    """Represents processed text with metadata."""

    original: str
    cleaned: str
    paragraphs: list[str] = field(default_factory=list)
    word_count: int = 0
    char_count: int = 0


class TextProcessor:
    """
    Korean text processor for cleaning and normalizing extracted text.

    Features:
    - Whitespace normalization
    - Special character handling
    - Paragraph detection
    - Korean-specific processing
    """

    # Characters to preserve (Korean, numbers, basic punctuation)
    PRESERVE_PATTERN = re.compile(
        r"[가-힣a-zA-Z0-9\s.,!?;:()%\-/·~㎡㎥℃°′″\[\]<>{}「」『』【】《》]"
    )

    # Multiple whitespace pattern
    MULTI_SPACE = re.compile(r"[ \t]+")
    MULTI_NEWLINE = re.compile(r"\n{3,}")

    # Bullet and list markers
    BULLET_PATTERN = re.compile(r"^[\s]*[○●◎◇◆□■△▲▽▼★☆※→←↔⇒⇔•·\-\*]+[\s]*")

    # Section header patterns (Korean apartment documents)
    SECTION_PATTERNS = [
        re.compile(r"^[제第]\s*\d+\s*[조條]"),  # 제1조
        re.compile(r"^[제第]\s*\d+\s*[장章]"),  # 제1장
        re.compile(r"^\d+\.\s+[가-힣]"),  # 1. 가나다
        re.compile(r"^[가나다라마바사아자차카타파하]\.\s"),  # 가. 나. 다.
        re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩]"),  # Circled numbers
        re.compile(r"^[(]\s*\d+\s*[)]"),  # (1) (2) (3)
    ]

    def __init__(
        self,
        remove_special_chars: bool = True,
        normalize_whitespace: bool = True,
        preserve_structure: bool = True,
    ):
        """
        Initialize text processor.

        Args:
            remove_special_chars: Remove non-essential special characters
            normalize_whitespace: Normalize multiple spaces and newlines
            preserve_structure: Try to preserve document structure (headers, lists)
        """
        self.remove_special_chars = remove_special_chars
        self.normalize_whitespace = normalize_whitespace
        self.preserve_structure = preserve_structure

    def process(self, text: str) -> ProcessedText:
        """
        Process and clean text.

        Args:
            text: Raw text to process

        Returns:
            ProcessedText with cleaned content and metadata
        """
        if not text:
            return ProcessedText(
                original="",
                cleaned="",
                paragraphs=[],
                word_count=0,
                char_count=0,
            )

        original = text
        cleaned = text

        # Step 1: Unicode normalization
        cleaned = self._normalize_unicode(cleaned)

        # Step 2: Remove/replace special characters
        if self.remove_special_chars:
            cleaned = self._clean_special_chars(cleaned)

        # Step 3: Normalize whitespace
        if self.normalize_whitespace:
            cleaned = self._normalize_whitespace(cleaned)

        # Step 4: Extract paragraphs
        paragraphs = self._extract_paragraphs(cleaned)

        # Calculate statistics
        word_count = len(cleaned.split())
        char_count = len(cleaned.replace(" ", "").replace("\n", ""))

        return ProcessedText(
            original=original,
            cleaned=cleaned,
            paragraphs=paragraphs,
            word_count=word_count,
            char_count=char_count,
        )

    def _normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode characters.

        Args:
            text: Input text

        Returns:
            Unicode-normalized text
        """
        # NFKC normalization for Korean compatibility
        text = unicodedata.normalize("NFKC", text)

        # Replace common Unicode variations
        replacements = {
            "\u3000": " ",  # Ideographic space
            "\u00a0": " ",  # Non-breaking space
            "\ufeff": "",  # BOM
            "\u200b": "",  # Zero-width space
            "\u200c": "",  # Zero-width non-joiner
            "\u200d": "",  # Zero-width joiner
            "\u2028": "\n",  # Line separator
            "\u2029": "\n\n",  # Paragraph separator
        }

        for old, new in replacements.items():
            text = text.replace(old, new)

        return text

    def _clean_special_chars(self, text: str) -> str:
        """
        Clean special characters while preserving Korean text.

        Args:
            text: Input text

        Returns:
            Cleaned text
        """
        # Keep only allowed characters
        result = []
        for char in text:
            if self.PRESERVE_PATTERN.match(char) or char == "\n":
                result.append(char)
            else:
                # Replace with space if not a combining character
                if not unicodedata.combining(char):
                    result.append(" ")

        return "".join(result)

    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace in text.

        Args:
            text: Input text

        Returns:
            Whitespace-normalized text
        """
        # Replace multiple spaces/tabs with single space
        text = self.MULTI_SPACE.sub(" ", text)

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Replace 3+ newlines with 2 newlines
        text = self.MULTI_NEWLINE.sub("\n\n", text)

        # Strip leading/trailing whitespace from lines
        lines = text.split("\n")
        lines = [line.strip() for line in lines]

        # Remove empty lines at start and end
        while lines and not lines[0]:
            lines.pop(0)
        while lines and not lines[-1]:
            lines.pop()

        return "\n".join(lines)

    def _extract_paragraphs(self, text: str) -> list[str]:
        """
        Extract paragraphs from text.

        Args:
            text: Cleaned text

        Returns:
            List of paragraphs
        """
        # Split by double newlines
        raw_paragraphs = text.split("\n\n")

        paragraphs = []
        current_paragraph = []

        for para in raw_paragraphs:
            lines = para.split("\n")

            for line in lines:
                line = line.strip()
                if not line:
                    continue

                # Check if line starts a new section
                is_section_header = self._is_section_header(line)

                if is_section_header and current_paragraph:
                    # Save current paragraph and start new one
                    paragraphs.append(" ".join(current_paragraph))
                    current_paragraph = [line]
                else:
                    current_paragraph.append(line)

            # End of raw paragraph - might be a paragraph break
            if current_paragraph and len(current_paragraph) > 1:
                paragraphs.append(" ".join(current_paragraph))
                current_paragraph = []
            elif current_paragraph:
                # Single line paragraph
                paragraphs.append(current_paragraph[0])
                current_paragraph = []

        # Add remaining content
        if current_paragraph:
            paragraphs.append(" ".join(current_paragraph))

        # Filter out very short paragraphs (likely noise)
        paragraphs = [p for p in paragraphs if len(p) > 5]

        return paragraphs

    def _is_section_header(self, line: str) -> bool:
        """
        Check if line is a section header.

        Args:
            line: Text line

        Returns:
            True if line is a section header
        """
        for pattern in self.SECTION_PATTERNS:
            if pattern.match(line):
                return True
        return False

    def clean_for_embedding(self, text: str) -> str:
        """
        Clean text specifically for embedding generation.

        Args:
            text: Input text

        Returns:
            Embedding-ready text
        """
        processed = self.process(text)

        # Join paragraphs with single space for embedding
        clean_text = " ".join(processed.paragraphs)

        # Remove any remaining multiple spaces
        clean_text = self.MULTI_SPACE.sub(" ", clean_text)

        return clean_text.strip()

    def extract_sentences(self, text: str) -> list[str]:
        """
        Extract sentences from text.

        Args:
            text: Input text

        Returns:
            List of sentences
        """
        # Clean text first
        processed = self.process(text)
        clean_text = " ".join(processed.paragraphs)

        # Korean sentence endings
        sentence_endings = re.compile(r"([.!?。])\s+")

        # Split by sentence endings
        sentences = sentence_endings.split(clean_text)

        # Reconstruct sentences with their endings
        result = []
        i = 0
        while i < len(sentences):
            if i + 1 < len(sentences) and len(sentences[i + 1]) == 1:
                result.append(sentences[i] + sentences[i + 1])
                i += 2
            else:
                if sentences[i].strip():
                    result.append(sentences[i].strip())
                i += 1

        return result

    def remove_headers_footers(
        self, text: str, header_lines: int = 2, footer_lines: int = 2
    ) -> str:
        """
        Remove potential headers and footers from page text.

        Args:
            text: Page text
            header_lines: Number of lines to consider as header
            footer_lines: Number of lines to consider as footer

        Returns:
            Text with headers/footers removed
        """
        lines = text.split("\n")

        if len(lines) <= header_lines + footer_lines:
            return text

        # Simple heuristic: remove first N and last M lines
        # Could be improved with pattern matching
        content_lines = lines[header_lines:-footer_lines] if footer_lines > 0 else lines[header_lines:]

        return "\n".join(content_lines)

    def detect_language(self, text: str) -> str:
        """
        Detect primary language of text.

        Args:
            text: Input text

        Returns:
            Language code ('ko', 'en', 'mixed')
        """
        korean_chars = len(re.findall(r"[가-힣]", text))
        english_chars = len(re.findall(r"[a-zA-Z]", text))

        total = korean_chars + english_chars
        if total == 0:
            return "unknown"

        korean_ratio = korean_chars / total

        if korean_ratio > 0.7:
            return "ko"
        elif korean_ratio < 0.3:
            return "en"
        else:
            return "mixed"


if __name__ == "__main__":
    # Test with sample text
    sample_text = """
    제1조   (목적)

    이 공고는    「주택법」  제54조 및 같은 법 시행규칙 제25조에
    따라   ○○아파트의  입주자를 모집하기 위한 것입니다.

    1. 공급위치: 서울특별시 서대문구 연희동 123-45
    2. 공급규모: 총 500세대
       - 전용면적 84㎡: 300세대
       - 전용면적 59㎡: 200세대

    ※ 상기 내용은 변경될 수 있습니다.
    """

    processor = TextProcessor()
    result = processor.process(sample_text)

    print("=== Original Text ===")
    print(result.original[:200])
    print("\n=== Cleaned Text ===")
    print(result.cleaned)
    print(f"\n=== Paragraphs ({len(result.paragraphs)}) ===")
    for i, para in enumerate(result.paragraphs):
        print(f"{i + 1}. {para[:100]}...")
    print(f"\nWord count: {result.word_count}")
    print(f"Char count: {result.char_count}")
    print(f"Language: {processor.detect_language(result.cleaned)}")
