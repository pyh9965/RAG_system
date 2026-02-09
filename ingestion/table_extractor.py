"""
Table Extractor module for PDF documents.

Extracts and structures tables from PDF documents,
including supply price tables, area tables, and schedule tables.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

import fitz  # PyMuPDF


@dataclass
class TableCell:
    """Represents a single cell in a table."""

    row: int
    col: int
    text: str
    bbox: Optional[tuple[float, float, float, float]] = None
    is_header: bool = False


@dataclass
class ExtractedTable:
    """Represents an extracted table with structured data."""

    page_number: int
    table_type: str  # 'price', 'area', 'schedule', 'general'
    headers: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    raw_text: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict:
        """Convert table to dictionary format."""
        if not self.headers or not self.rows:
            return {"type": self.table_type, "data": []}

        result = []
        for row in self.rows:
            row_dict = {}
            for i, header in enumerate(self.headers):
                if i < len(row):
                    row_dict[header] = row[i]
            result.append(row_dict)

        return {"type": self.table_type, "headers": self.headers, "data": result}


class TableExtractor:
    """
    Extracts tables from PDF documents.

    Supports extraction of:
    - Supply price tables (공급가격표)
    - Area tables (면적표)
    - Schedule tables (일정표)
    """

    # Korean table type patterns
    TABLE_PATTERNS = {
        "price": [
            r"공급가격",
            r"분양가격",
            r"공급금액",
            r"분양금액",
            r"가격표",
            r"공급대금",
        ],
        "area": [
            r"전용면적",
            r"공급면적",
            r"주거전용",
            r"면적표",
            r"세대별\s*면적",
            r"주택형",
        ],
        "schedule": [
            r"청약일정",
            r"분양일정",
            r"모집일정",
            r"입주예정",
            r"계약일",
            r"일정표",
            r"공급일정",
        ],
    }

    # Common header patterns for Korean apartment documents
    HEADER_PATTERNS = {
        "price": [
            "주택형",
            "타입",
            "공급가격",
            "분양가격",
            "계약금",
            "중도금",
            "잔금",
            "세대수",
            "공급세대",
        ],
        "area": [
            "주택형",
            "타입",
            "전용면적",
            "공급면적",
            "공용면적",
            "계약면적",
            "대지지분",
            "세대수",
        ],
        "schedule": [
            "구분",
            "일정",
            "일시",
            "기간",
            "비고",
            "장소",
            "대상",
            "청약",
            "계약",
        ],
    }

    def __init__(self):
        """Initialize table extractor."""
        self._compiled_patterns = {}
        for table_type, patterns in self.TABLE_PATTERNS.items():
            self._compiled_patterns[table_type] = [
                re.compile(p, re.IGNORECASE) for p in patterns
            ]

    def extract_tables(
        self, pdf_path: str, pages: Optional[list[int]] = None
    ) -> list[ExtractedTable]:
        """
        Extract all tables from a PDF document.

        Args:
            pdf_path: Path to the PDF file
            pages: Optional list of page numbers to process (1-indexed).
                   If None, processes all pages.

        Returns:
            List of ExtractedTable objects
        """
        tables = []

        with fitz.open(pdf_path) as doc:
            page_range = pages if pages else range(1, len(doc) + 1)

            for page_num in page_range:
                if page_num < 1 or page_num > len(doc):
                    continue

                page = doc[page_num - 1]
                page_tables = self._extract_tables_from_page(page, page_num)
                tables.extend(page_tables)

        return tables

    def _extract_tables_from_page(
        self, page: fitz.Page, page_num: int
    ) -> list[ExtractedTable]:
        """
        Extract tables from a single page.

        Args:
            page: PyMuPDF page object
            page_num: Page number (1-indexed)

        Returns:
            List of ExtractedTable objects from this page
        """
        tables = []

        # Get text blocks with position info
        blocks = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)["blocks"]

        # Find potential table regions based on text patterns
        text = page.get_text("text")

        # Check for table types in page text
        for table_type in ["price", "area", "schedule"]:
            if self._detect_table_type(text, table_type):
                table = self._parse_table_content(text, table_type, page_num)
                if table:
                    tables.append(table)

        return tables

    def _detect_table_type(self, text: str, table_type: str) -> bool:
        """
        Detect if text contains a specific table type.

        Args:
            text: Page text content
            table_type: Type of table to detect

        Returns:
            True if table type is detected
        """
        patterns = self._compiled_patterns.get(table_type, [])
        for pattern in patterns:
            if pattern.search(text):
                return True
        return False

    def _parse_table_content(
        self, text: str, table_type: str, page_num: int
    ) -> Optional[ExtractedTable]:
        """
        Parse table content from text.

        Args:
            text: Page text content
            table_type: Type of table
            page_num: Page number

        Returns:
            ExtractedTable if parsing succeeds, None otherwise
        """
        lines = text.split("\n")
        lines = [line.strip() for line in lines if line.strip()]

        if not lines:
            return None

        # Find header line
        headers = []
        header_line_idx = -1
        expected_headers = self.HEADER_PATTERNS.get(table_type, [])

        for idx, line in enumerate(lines):
            header_score = sum(1 for h in expected_headers if h in line)
            if header_score >= 2:  # At least 2 header matches
                headers = self._split_table_line(line)
                header_line_idx = idx
                break

        if not headers:
            # Try to infer headers from first few lines
            headers = self._infer_headers(lines[:5], table_type)
            header_line_idx = 0

        if not headers:
            return None

        # Extract data rows
        rows = []
        for line in lines[header_line_idx + 1 :]:
            row = self._split_table_line(line)
            if row and self._is_valid_data_row(row, headers, table_type):
                rows.append(row)

        # Calculate confidence based on structure
        confidence = self._calculate_confidence(headers, rows, table_type)

        return ExtractedTable(
            page_number=page_num,
            table_type=table_type,
            headers=headers,
            rows=rows,
            raw_text=text,
            confidence=confidence,
        )

    def _split_table_line(self, line: str) -> list[str]:
        """
        Split a table line into cells.

        Args:
            line: Text line from table

        Returns:
            List of cell values
        """
        # Try multiple splitting strategies
        # Strategy 1: Split by multiple spaces
        cells = re.split(r"\s{2,}", line)
        if len(cells) > 1:
            return [c.strip() for c in cells if c.strip()]

        # Strategy 2: Split by tabs
        cells = line.split("\t")
        if len(cells) > 1:
            return [c.strip() for c in cells if c.strip()]

        # Strategy 3: Split by common delimiters
        cells = re.split(r"[|/]", line)
        if len(cells) > 1:
            return [c.strip() for c in cells if c.strip()]

        # Return as single cell if no splitting works
        return [line.strip()] if line.strip() else []

    def _infer_headers(self, first_lines: list[str], table_type: str) -> list[str]:
        """
        Infer headers from first few lines of potential table.

        Args:
            first_lines: First lines of text
            table_type: Expected table type

        Returns:
            List of inferred headers
        """
        expected = self.HEADER_PATTERNS.get(table_type, [])

        for line in first_lines:
            cells = self._split_table_line(line)
            if len(cells) >= 2:
                # Check if cells match expected headers
                matches = sum(
                    1
                    for cell in cells
                    if any(exp in cell for exp in expected)
                )
                if matches >= 2:
                    return cells

        return []

    def _is_valid_data_row(
        self, row: list[str], headers: list[str], table_type: str
    ) -> bool:
        """
        Check if a row is a valid data row for the table type.

        Args:
            row: Row cells
            headers: Table headers
            table_type: Table type

        Returns:
            True if row is valid data
        """
        if not row:
            return False

        # Row should have similar number of columns as headers (allow some flexibility)
        if len(row) < len(headers) // 2:
            return False

        # Check for specific patterns based on table type
        if table_type == "price":
            # Price tables often have numbers
            has_number = any(re.search(r"\d", cell) for cell in row)
            return has_number

        if table_type == "area":
            # Area tables have area measurements (m2, ㎡)
            has_area = any(re.search(r"\d+\.?\d*\s*(?:m|㎡)?", cell) for cell in row)
            return has_area

        if table_type == "schedule":
            # Schedule tables have dates
            has_date = any(
                re.search(r"\d{4}[.-]\d{1,2}[.-]\d{1,2}|\d{1,2}[월]", cell)
                for cell in row
            )
            return has_date

        return True

    def _calculate_confidence(
        self, headers: list[str], rows: list[list[str]], table_type: str
    ) -> float:
        """
        Calculate extraction confidence score.

        Args:
            headers: Extracted headers
            rows: Extracted rows
            table_type: Table type

        Returns:
            Confidence score (0.0 to 1.0)
        """
        score = 0.0

        # Header matching score
        expected = self.HEADER_PATTERNS.get(table_type, [])
        header_matches = sum(
            1 for h in headers if any(exp in h for exp in expected)
        )
        if headers:
            score += 0.4 * (header_matches / len(headers))

        # Row structure consistency
        if rows:
            col_counts = [len(row) for row in rows]
            avg_cols = sum(col_counts) / len(col_counts)
            consistency = sum(
                1 for c in col_counts if abs(c - avg_cols) <= 1
            ) / len(col_counts)
            score += 0.3 * consistency

        # Data presence score
        if rows:
            score += 0.3

        return min(score, 1.0)

    def extract_price_table(self, pdf_path: str) -> list[ExtractedTable]:
        """
        Extract supply price tables from PDF.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of price tables
        """
        all_tables = self.extract_tables(pdf_path)
        return [t for t in all_tables if t.table_type == "price"]

    def extract_area_table(self, pdf_path: str) -> list[ExtractedTable]:
        """
        Extract area tables from PDF.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of area tables
        """
        all_tables = self.extract_tables(pdf_path)
        return [t for t in all_tables if t.table_type == "area"]

    def extract_schedule_table(self, pdf_path: str) -> list[ExtractedTable]:
        """
        Extract schedule tables from PDF.

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of schedule tables
        """
        all_tables = self.extract_tables(pdf_path)
        return [t for t in all_tables if t.table_type == "schedule"]


if __name__ == "__main__":
    # Test with sample PDF
    from pathlib import Path

    sample_path = Path(
        r"D:\ai_program\RAG_system\DB\260108_드파인 연희_입주자모집공고(최종).pdf"
    )

    if sample_path.exists():
        extractor = TableExtractor()
        tables = extractor.extract_tables(str(sample_path))

        print(f"Found {len(tables)} tables")
        for table in tables:
            print(f"\n--- Table (Page {table.page_number}, Type: {table.table_type}) ---")
            print(f"Headers: {table.headers}")
            print(f"Rows: {len(table.rows)}")
            print(f"Confidence: {table.confidence:.2f}")
            if table.rows:
                print(f"First row: {table.rows[0]}")
    else:
        print(f"Sample PDF not found: {sample_path}")
