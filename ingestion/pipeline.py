"""
Ingestion Pipeline module for PDF processing.

Orchestrates the complete PDF processing pipeline:
1. PDF loading
2. Text extraction
3. Table extraction
4. Text processing
5. Metadata parsing
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from ingestion.metadata_parser import DocumentMetadata, MetadataParser
from ingestion.pdf_loader import PDFDocument, PDFLoader
from ingestion.table_extractor import ExtractedTable, TableExtractor
from ingestion.text_processor import ProcessedText, TextProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class ProcessedDocument:
    """Complete processed document with all extracted information."""

    # Source info
    file_path: str
    file_name: str
    processed_at: datetime = field(default_factory=datetime.now)

    # PDF structure
    pdf_document: Optional[PDFDocument] = None
    total_pages: int = 0

    # Processed content
    processed_text: Optional[ProcessedText] = None
    full_text: str = ""
    paragraphs: list[str] = field(default_factory=list)

    # Tables
    tables: list[ExtractedTable] = field(default_factory=list)

    # Metadata
    metadata: Optional[DocumentMetadata] = None

    # Processing status
    success: bool = True
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "file_path": self.file_path,
            "file_name": self.file_name,
            "processed_at": self.processed_at.isoformat(),
            "total_pages": self.total_pages,
            "text_stats": {
                "word_count": (
                    self.processed_text.word_count if self.processed_text else 0
                ),
                "char_count": (
                    self.processed_text.char_count if self.processed_text else 0
                ),
                "paragraph_count": len(self.paragraphs),
            },
            "tables": [
                {
                    "page": t.page_number,
                    "type": t.table_type,
                    "headers": t.headers,
                    "row_count": len(t.rows),
                    "confidence": t.confidence,
                }
                for t in self.tables
            ],
            "metadata": self.metadata.to_dict() if self.metadata else {},
            "success": self.success,
            "errors": self.errors,
        }

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass
class PipelineConfig:
    """Configuration for the ingestion pipeline."""

    # PDF Loader settings
    extract_images: bool = True

    # Text Processor settings
    remove_special_chars: bool = True
    normalize_whitespace: bool = True
    preserve_structure: bool = True

    # Table Extractor settings
    extract_tables: bool = True

    # Metadata Parser settings
    parse_metadata: bool = True

    # Output settings
    output_dir: Optional[str] = None
    save_intermediate: bool = False


class IngestionPipeline:
    """
    Complete ingestion pipeline for apartment announcement PDFs.

    Orchestrates:
    - PDF loading and text extraction
    - Table extraction and structuring
    - Korean text processing
    - Metadata parsing
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the ingestion pipeline.

        Args:
            config: Pipeline configuration options
        """
        self.config = config or PipelineConfig()

        # Initialize components
        self.pdf_loader = PDFLoader(extract_images=self.config.extract_images)
        self.text_processor = TextProcessor(
            remove_special_chars=self.config.remove_special_chars,
            normalize_whitespace=self.config.normalize_whitespace,
            preserve_structure=self.config.preserve_structure,
        )
        self.table_extractor = TableExtractor()
        self.metadata_parser = MetadataParser()

        # Create output directory if specified
        if self.config.output_dir:
            Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

    def process_single(self, file_path: str | Path) -> ProcessedDocument:
        """
        Process a single PDF file through the complete pipeline.

        Args:
            file_path: Path to the PDF file

        Returns:
            ProcessedDocument with all extracted information
        """
        file_path = Path(file_path)
        logger.info(f"Processing: {file_path.name}")

        result = ProcessedDocument(
            file_path=str(file_path),
            file_name=file_path.name,
        )

        try:
            # Step 1: Load PDF
            logger.info("Step 1: Loading PDF...")
            pdf_doc = self.pdf_loader.load(file_path)
            result.pdf_document = pdf_doc
            result.total_pages = pdf_doc.total_pages
            logger.info(f"  - Loaded {pdf_doc.total_pages} pages")

            # Step 2: Process text
            logger.info("Step 2: Processing text...")
            full_text = pdf_doc.full_text
            processed = self.text_processor.process(full_text)
            result.processed_text = processed
            result.full_text = processed.cleaned
            result.paragraphs = processed.paragraphs
            logger.info(
                f"  - Extracted {processed.word_count} words, "
                f"{len(processed.paragraphs)} paragraphs"
            )

            # Step 3: Extract tables
            if self.config.extract_tables:
                logger.info("Step 3: Extracting tables...")
                tables = self.table_extractor.extract_tables(str(file_path))
                result.tables = tables
                logger.info(f"  - Found {len(tables)} tables")
                for table in tables:
                    logger.info(
                        f"    - {table.table_type} table on page {table.page_number} "
                        f"(confidence: {table.confidence:.2f})"
                    )

            # Step 4: Parse metadata
            if self.config.parse_metadata:
                logger.info("Step 4: Parsing metadata...")
                metadata = self.metadata_parser.parse(
                    processed.cleaned, filename=file_path.name
                )
                result.metadata = metadata
                logger.info(f"  - Metadata confidence: {metadata.confidence:.2f}")
                if metadata.complex_name:
                    logger.info(f"  - Complex name: {metadata.complex_name}")
                if metadata.region and metadata.district:
                    logger.info(f"  - Location: {metadata.region} {metadata.district}")

            # Save intermediate results if configured
            if self.config.save_intermediate and self.config.output_dir:
                self._save_intermediate(result)

            result.success = True
            logger.info(f"Successfully processed: {file_path.name}")

        except FileNotFoundError as e:
            error_msg = f"File not found: {e}"
            logger.error(error_msg)
            result.success = False
            result.errors.append(error_msg)

        except ValueError as e:
            error_msg = f"Invalid PDF: {e}"
            logger.error(error_msg)
            result.success = False
            result.errors.append(error_msg)

        except Exception as e:
            error_msg = f"Processing error: {e}"
            logger.exception(error_msg)
            result.success = False
            result.errors.append(error_msg)

        return result

    def process_batch(
        self,
        file_paths: list[str | Path],
        continue_on_error: bool = True,
    ) -> list[ProcessedDocument]:
        """
        Process multiple PDF files.

        Args:
            file_paths: List of paths to PDF files
            continue_on_error: Whether to continue processing on errors

        Returns:
            List of ProcessedDocument results
        """
        results = []
        total = len(file_paths)

        logger.info(f"Starting batch processing of {total} files")

        for idx, file_path in enumerate(file_paths, 1):
            logger.info(f"Processing file {idx}/{total}")

            try:
                result = self.process_single(file_path)
                results.append(result)
            except Exception as e:
                if continue_on_error:
                    logger.error(f"Error processing {file_path}: {e}")
                    result = ProcessedDocument(
                        file_path=str(file_path),
                        file_name=Path(file_path).name,
                        success=False,
                        errors=[str(e)],
                    )
                    results.append(result)
                else:
                    raise

        # Summary
        successful = sum(1 for r in results if r.success)
        failed = total - successful
        logger.info(f"Batch processing complete: {successful}/{total} successful")
        if failed > 0:
            logger.warning(f"{failed} files failed to process")

        return results

    def process_directory(
        self,
        directory: str | Path,
        pattern: str = "*.pdf",
        recursive: bool = False,
    ) -> list[ProcessedDocument]:
        """
        Process all PDF files in a directory.

        Args:
            directory: Directory path
            pattern: Glob pattern for file matching
            recursive: Whether to search recursively

        Returns:
            List of ProcessedDocument results
        """
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        if recursive:
            files = list(directory.rglob(pattern))
        else:
            files = list(directory.glob(pattern))

        if not files:
            logger.warning(f"No files matching '{pattern}' found in {directory}")
            return []

        logger.info(f"Found {len(files)} PDF files in {directory}")
        return self.process_batch(files)

    def _save_intermediate(self, result: ProcessedDocument) -> None:
        """Save intermediate processing results."""
        if not self.config.output_dir:
            return

        output_dir = Path(self.config.output_dir)
        base_name = Path(result.file_name).stem

        # Save JSON summary
        json_path = output_dir / f"{base_name}_result.json"
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(result.to_json())

        # Save cleaned text
        text_path = output_dir / f"{base_name}_text.txt"
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(result.full_text)

        logger.info(f"Saved intermediate results to {output_dir}")

    def get_summary(self, results: list[ProcessedDocument]) -> dict[str, Any]:
        """
        Generate summary statistics for batch processing results.

        Args:
            results: List of processing results

        Returns:
            Summary statistics dictionary
        """
        total = len(results)
        successful = sum(1 for r in results if r.success)
        failed = total - successful

        total_pages = sum(r.total_pages for r in results if r.success)
        total_words = sum(
            r.processed_text.word_count
            for r in results
            if r.success and r.processed_text
        )
        total_tables = sum(len(r.tables) for r in results if r.success)

        # Table type breakdown
        table_types: dict[str, int] = {}
        for r in results:
            if r.success:
                for table in r.tables:
                    table_types[table.table_type] = (
                        table_types.get(table.table_type, 0) + 1
                    )

        # Regions found
        regions: dict[str, int] = {}
        for r in results:
            if r.success and r.metadata and r.metadata.region:
                regions[r.metadata.region] = regions.get(r.metadata.region, 0) + 1

        return {
            "total_files": total,
            "successful": successful,
            "failed": failed,
            "success_rate": f"{successful / total * 100:.1f}%" if total > 0 else "N/A",
            "total_pages": total_pages,
            "total_words": total_words,
            "total_tables": total_tables,
            "table_types": table_types,
            "regions": regions,
            "failed_files": [r.file_name for r in results if not r.success],
        }


def main():
    """Main function for testing the pipeline."""
    import sys
    import io

    # Set stdout encoding to UTF-8 for Windows compatibility
    if sys.platform == "win32":
        sys.stdout = io.TextIOWrapper(
            sys.stdout.buffer, encoding="utf-8", errors="replace"
        )

    # Sample PDF path
    sample_path = Path(
        r"D:\ai_program\RAG_system\DB\260108_드파인 연희_입주자모집공고(최종).pdf"
    )

    if not sample_path.exists():
        print(f"Sample PDF not found: {sample_path}")
        return

    # Create pipeline with default config
    config = PipelineConfig(
        extract_images=True,
        extract_tables=True,
        parse_metadata=True,
        output_dir=None,  # Don't save intermediate files
    )

    pipeline = IngestionPipeline(config)

    # Process single file
    print("=" * 60)
    print("Processing PDF through ingestion pipeline")
    print("=" * 60)

    result = pipeline.process_single(sample_path)

    # Print results
    print("\n" + "=" * 60)
    print("PROCESSING RESULTS")
    print("=" * 60)

    print(f"\nFile: {result.file_name}")
    print(f"Status: {'Success' if result.success else 'Failed'}")
    print(f"Pages: {result.total_pages}")

    if result.processed_text:
        print("\nText Statistics:")
        print(f"  - Words: {result.processed_text.word_count}")
        print(f"  - Characters: {result.processed_text.char_count}")
        print(f"  - Paragraphs: {len(result.paragraphs)}")

    if result.tables:
        print(f"\nTables Found: {len(result.tables)}")
        for table in result.tables[:5]:  # Show first 5 tables only
            print(f"  - {table.table_type} (page {table.page_number})")
            # Safely display headers
            headers_preview = ", ".join(
                h[:20] + "..." if len(h) > 20 else h
                for h in table.headers[:3]
            )
            print(f"    Headers: [{headers_preview}]")
            print(f"    Rows: {len(table.rows)}")
            print(f"    Confidence: {table.confidence:.2f}")
        if len(result.tables) > 5:
            print(f"  ... and {len(result.tables) - 5} more tables")

    if result.metadata:
        print("\nMetadata:")
        meta = result.metadata
        if meta.year:
            print(f"  - Year: {meta.year}")
        if meta.region:
            print(f"  - Region: {meta.region}")
        if meta.district:
            print(f"  - District: {meta.district}")
        if meta.complex_name:
            print(f"  - Complex: {meta.complex_name}")
        if meta.total_units:
            print(f"  - Units: {meta.total_units}")
        if meta.housing_types:
            print(f"  - Types: {meta.housing_types}")
        if meta.move_in_date:
            print(f"  - Move-in: {meta.move_in_date}")
        print(f"  - Confidence: {meta.confidence:.2f}")

    if result.errors:
        print("\nErrors:")
        for error in result.errors:
            print(f"  - {error}")

    # Print text preview
    print("\n" + "=" * 60)
    print("TEXT PREVIEW (first 500 chars)")
    print("=" * 60)
    print(result.full_text[:500] if result.full_text else "No text extracted")

    # Print summary JSON output
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    summary = {
        "file": result.file_name,
        "pages": result.total_pages,
        "words": result.processed_text.word_count if result.processed_text else 0,
        "paragraphs": len(result.paragraphs),
        "tables": len(result.tables),
        "metadata_confidence": result.metadata.confidence if result.metadata else 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
