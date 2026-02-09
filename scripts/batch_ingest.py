"""
배치 PDF 수집 스크립트

대량의 PDF 파일을 일괄 처리하여 ChromaDB에 저장합니다.

Usage:
    python scripts/batch_ingest.py --input ./DB --recursive
    python scripts/batch_ingest.py --input ./data/raw --pattern "*.pdf"
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# 프로젝트 루트를 경로에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from core.config import get_settings
from ingestion.pipeline import IngestionPipeline, PipelineConfig
from embedding.chunker import SemanticChunker, TableAwareChunker
from embedding.embedder import OpenAIEmbedder
from embedding.vectorstore import ChromaVectorStore


def parse_args():
    """커맨드라인 인자 파싱"""
    parser = argparse.ArgumentParser(
        description="아파트 입주자모집공고 PDF 일괄 처리"
    )
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="PDF 파일이 있는 디렉토리 경로"
    )
    parser.add_argument(
        "--pattern", "-p",
        type=str,
        default="*.pdf",
        help="파일 패턴 (기본: *.pdf)"
    )
    parser.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="하위 디렉토리까지 검색"
    )
    parser.add_argument(
        "--chunk-strategy",
        type=str,
        choices=["semantic", "table-aware"],
        default="table-aware",
        help="청킹 전략 (기본: table-aware)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="임베딩 배치 크기 (기본: 10)"
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="이미 처리된 파일 건너뛰기"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="실제 처리 없이 대상 파일만 확인"
    )
    return parser.parse_args()


def get_pdf_files(input_dir: Path, pattern: str, recursive: bool) -> list[Path]:
    """PDF 파일 목록 조회"""
    if recursive:
        return list(input_dir.rglob(pattern))
    else:
        return list(input_dir.glob(pattern))


def main():
    args = parse_args()
    settings = get_settings()

    input_dir = Path(args.input)
    if not input_dir.exists():
        print(f"❌ 디렉토리를 찾을 수 없습니다: {input_dir}")
        sys.exit(1)

    # PDF 파일 목록 조회
    pdf_files = get_pdf_files(input_dir, args.pattern, args.recursive)

    if not pdf_files:
        print(f"⚠️ PDF 파일을 찾을 수 없습니다: {input_dir}/{args.pattern}")
        sys.exit(0)

    print(f"\n📁 발견된 PDF 파일: {len(pdf_files)}개")
    print(f"📂 입력 디렉토리: {input_dir}")
    print(f"🔧 청킹 전략: {args.chunk_strategy}")
    print(f"📦 배치 크기: {args.batch_size}")

    if args.dry_run:
        print("\n🔍 [Dry Run] 대상 파일 목록:")
        for i, pdf in enumerate(pdf_files, 1):
            print(f"  {i}. {pdf.name}")
        sys.exit(0)

    # 컴포넌트 초기화
    print("\n⚙️ 컴포넌트 초기화 중...")

    pipeline_config = PipelineConfig(
        extract_tables=True,
        parse_metadata=True,
        clean_text=True,
    )
    pipeline = IngestionPipeline(config=pipeline_config)

    if args.chunk_strategy == "semantic":
        chunker = SemanticChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )
    else:
        chunker = TableAwareChunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap
        )

    embedder = OpenAIEmbedder(cache_enabled=True)
    vectorstore = ChromaVectorStore(
        collection_name=settings.chroma_collection_name,
        persist_directory=Path(settings.chroma_persist_dir)
    )

    # 기존 문서 ID 조회 (skip-existing 옵션용)
    existing_ids = set()
    if args.skip_existing:
        try:
            stats = vectorstore.stats()
            print(f"📊 기존 문서 수: {stats.document_count}")
        except Exception:
            pass

    # 처리 통계
    stats = {
        "total": len(pdf_files),
        "success": 0,
        "failed": 0,
        "skipped": 0,
        "chunks": 0,
    }

    failed_files = []
    start_time = datetime.now()

    print(f"\n🚀 처리 시작: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    # PDF 처리 루프
    for pdf_path in tqdm(pdf_files, desc="Processing PDFs"):
        try:
            # 1. PDF 파싱
            result = pipeline.process_single(str(pdf_path))

            if not result or not result.paragraphs:
                stats["skipped"] += 1
                continue

            # 2. 텍스트 조합
            full_text = "\n\n".join(result.paragraphs)

            # 테이블 텍스트 추가
            for table in result.tables:
                if table.get("markdown"):
                    full_text += f"\n\n[테이블]\n{table['markdown']}"

            # 3. 청킹
            chunks = chunker.chunk(full_text, metadata={
                "source": pdf_path.name,
                "year": result.metadata.year if result.metadata else None,
                "region": result.metadata.region if result.metadata else None,
                "complex_name": result.metadata.complex_name if result.metadata else None,
            })

            if not chunks:
                stats["skipped"] += 1
                continue

            # 4. 임베딩 및 저장
            documents = [chunk.content for chunk in chunks]
            metadatas = [chunk.metadata for chunk in chunks]

            vectorstore.add(
                documents=documents,
                metadatas=metadatas,
            )

            stats["success"] += 1
            stats["chunks"] += len(chunks)

        except Exception as e:
            stats["failed"] += 1
            failed_files.append((pdf_path.name, str(e)))
            tqdm.write(f"❌ 실패: {pdf_path.name} - {str(e)[:50]}")

    # 완료 통계
    end_time = datetime.now()
    duration = end_time - start_time

    print("\n" + "=" * 60)
    print("📊 처리 완료 통계")
    print("=" * 60)
    print(f"  총 파일 수:     {stats['total']}")
    print(f"  ✅ 성공:        {stats['success']}")
    print(f"  ❌ 실패:        {stats['failed']}")
    print(f"  ⏭️ 건너뜀:      {stats['skipped']}")
    print(f"  📝 총 청크 수:  {stats['chunks']}")
    print(f"  ⏱️ 소요 시간:   {duration}")
    print("=" * 60)

    if failed_files:
        print("\n❌ 실패한 파일 목록:")
        for filename, error in failed_files:
            print(f"  - {filename}: {error[:80]}")

    # 벡터스토어 통계
    try:
        final_stats = vectorstore.stats()
        print(f"\n📦 ChromaDB 최종 상태:")
        print(f"  컬렉션: {final_stats.name}")
        print(f"  총 문서 수: {final_stats.document_count}")
    except Exception as e:
        print(f"⚠️ 통계 조회 실패: {e}")


if __name__ == "__main__":
    main()
