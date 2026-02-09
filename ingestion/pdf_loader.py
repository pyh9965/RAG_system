"""
PDF Loader module using PyMuPDF (fitz).

Handles PDF loading, page-by-page text extraction, and image region detection.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import fitz  # PyMuPDF


@dataclass
class ImageRegion:
    """Represents an image region detected in a PDF page."""

    page_number: int
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    width: float
    height: float
    image_index: int


@dataclass
class PageContent:
    """Content extracted from a single PDF page."""

    page_number: int
    text: str
    image_regions: list[ImageRegion] = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0


@dataclass
class PDFDocument:
    """Represents a loaded PDF document with extracted content."""

    file_path: str
    file_name: str
    total_pages: int
    pages: list[PageContent] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        """Get concatenated text from all pages."""
        return "\n\n".join(page.text for page in self.pages if page.text)

    @property
    def all_image_regions(self) -> list[ImageRegion]:
        """Get all image regions from all pages."""
        regions = []
        for page in self.pages:
            regions.extend(page.image_regions)
        return regions


class PDFLoader:
    """
    PDF loader using PyMuPDF for text and image extraction.

    Supports:
    - Page-by-page text extraction
    - Image region detection
    - PDF metadata extraction
    """

    def __init__(self, extract_images: bool = True):
        """
        Initialize PDF loader.

        Args:
            extract_images: Whether to detect and extract image regions
        """
        self.extract_images = extract_images

    def load(self, file_path: str | Path) -> PDFDocument:
        """
        Load a PDF file and extract its contents.

        Args:
            file_path: Path to the PDF file

        Returns:
            PDFDocument with extracted content

        Raises:
            FileNotFoundError: If the PDF file doesn't exist
            ValueError: If the file is not a valid PDF
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if not file_path.suffix.lower() == ".pdf":
            raise ValueError(f"File is not a PDF: {file_path}")

        try:
            doc = fitz.open(str(file_path))
        except Exception as e:
            raise ValueError(f"Failed to open PDF: {e}")

        try:
            pages = []
            for page_num in range(len(doc)):
                page_content = self._extract_page_content(doc, page_num)
                pages.append(page_content)

            pdf_document = PDFDocument(
                file_path=str(file_path),
                file_name=file_path.name,
                total_pages=len(doc),
                pages=pages,
                metadata=self._extract_metadata(doc),
            )

            return pdf_document

        finally:
            doc.close()

    def _extract_page_content(self, doc: fitz.Document, page_num: int) -> PageContent:
        """
        Extract content from a single page.

        Args:
            doc: PyMuPDF document object
            page_num: Page number (0-indexed)

        Returns:
            PageContent with text and image regions
        """
        page = doc[page_num]

        # Extract text with layout preservation
        text = page.get_text("text")

        # Get page dimensions
        rect = page.rect
        width = rect.width
        height = rect.height

        # Extract image regions if enabled
        image_regions = []
        if self.extract_images:
            image_regions = self._detect_image_regions(page, page_num)

        return PageContent(
            page_number=page_num + 1,  # 1-indexed for user-facing
            text=text,
            image_regions=image_regions,
            width=width,
            height=height,
        )

    def _detect_image_regions(
        self, page: fitz.Page, page_num: int
    ) -> list[ImageRegion]:
        """
        Detect image regions in a page.

        Args:
            page: PyMuPDF page object
            page_num: Page number (0-indexed)

        Returns:
            List of ImageRegion objects
        """
        image_regions = []

        # Get image list from page
        image_list = page.get_images(full=True)

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]

            # Get image bounding boxes
            img_rects = page.get_image_rects(xref)

            for rect in img_rects:
                if rect.is_empty or rect.is_infinite:
                    continue

                image_regions.append(
                    ImageRegion(
                        page_number=page_num + 1,
                        bbox=(rect.x0, rect.y0, rect.x1, rect.y1),
                        width=rect.width,
                        height=rect.height,
                        image_index=img_index,
                    )
                )

        return image_regions

    def _extract_metadata(self, doc: fitz.Document) -> dict:
        """
        Extract PDF metadata.

        Args:
            doc: PyMuPDF document object

        Returns:
            Dictionary of metadata
        """
        metadata = doc.metadata or {}

        return {
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
            "subject": metadata.get("subject", ""),
            "keywords": metadata.get("keywords", ""),
            "creator": metadata.get("creator", ""),
            "producer": metadata.get("producer", ""),
            "creation_date": metadata.get("creationDate", ""),
            "modification_date": metadata.get("modDate", ""),
        }

    def extract_text_by_area(
        self,
        file_path: str | Path,
        page_num: int,
        bbox: tuple[float, float, float, float],
    ) -> str:
        """
        Extract text from a specific area of a page.

        Args:
            file_path: Path to the PDF file
            page_num: Page number (1-indexed)
            bbox: Bounding box (x0, y0, x1, y1)

        Returns:
            Extracted text from the specified area
        """
        file_path = Path(file_path)

        with fitz.open(str(file_path)) as doc:
            if page_num < 1 or page_num > len(doc):
                raise ValueError(f"Invalid page number: {page_num}")

            page = doc[page_num - 1]
            rect = fitz.Rect(*bbox)
            text = page.get_text("text", clip=rect)

            return text

    def get_page_count(self, file_path: str | Path) -> int:
        """
        Get the number of pages in a PDF.

        Args:
            file_path: Path to the PDF file

        Returns:
            Number of pages
        """
        file_path = Path(file_path)

        with fitz.open(str(file_path)) as doc:
            return len(doc)


if __name__ == "__main__":
    # Test with sample PDF
    import sys

    sample_path = Path(
        r"D:\ai_program\RAG_system\DB\260108_드파인 연희_입주자모집공고(최종).pdf"
    )

    if sample_path.exists():
        loader = PDFLoader()
        doc = loader.load(sample_path)

        print(f"File: {doc.file_name}")
        print(f"Total pages: {doc.total_pages}")
        print(f"Metadata: {doc.metadata}")
        print(f"\nFirst page text preview (first 500 chars):")
        if doc.pages:
            print(doc.pages[0].text[:500])
        print(f"\nTotal image regions: {len(doc.all_image_regions)}")
    else:
        print(f"Sample PDF not found: {sample_path}")
        sys.exit(1)
