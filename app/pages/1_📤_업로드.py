"""
PDF 업로드 페이지.

PDF 파일 업로드 및 일괄 처리 인터페이스.
"""

import streamlit as st
from pathlib import Path
import sys
import tempfile
import os

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from ingestion.pipeline import IngestionPipeline, PipelineConfig
from embedding.vectorstore import ChromaVectorStore
from embedding.chunker import SemanticChunker


def init_page():
    """페이지 초기화."""
    st.set_page_config(
        page_title="문서 업로드 | 아파트 공고 RAG",
        page_icon="📤",
        layout="wide",
    )

    if "processed_documents" not in st.session_state:
        st.session_state.processed_documents = []

    if "processing_logs" not in st.session_state:
        st.session_state.processing_logs = []


def process_pdf_files(files: list, vectorstore: ChromaVectorStore) -> list:
    """
    PDF 파일들 처리.

    Args:
        files: 업로드된 파일 리스트
        vectorstore: 벡터 저장소

    Returns:
        처리 결과 리스트
    """
    results = []
    pipeline = IngestionPipeline(PipelineConfig(
        extract_images=True,
        extract_tables=True,
        parse_metadata=True,
    ))
    chunker = SemanticChunker()

    progress_bar = st.progress(0)
    status_text = st.empty()
    log_container = st.container()

    total = len(files)

    for idx, file in enumerate(files, 1):
        status_text.text(f"처리 중: {file.name} ({idx}/{total})")

        try:
            # 임시 파일로 저장
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".pdf",
                prefix=file.name.replace(".pdf", "_"),
            ) as tmp:
                tmp.write(file.getbuffer())
                tmp_path = tmp.name

            # 파이프라인 처리
            result = pipeline.process_single(tmp_path)

            if result.success:
                # 메타데이터 준비
                base_metadata = {
                    "file_name": result.file_name,
                    "year": result.metadata.year if result.metadata else None,
                    "region": result.metadata.region if result.metadata else None,
                    "district": result.metadata.district if result.metadata else None,
                    "complex_name": result.metadata.complex_name if result.metadata else None,
                    "total_units": result.metadata.total_units if result.metadata else None,
                }
                # None 값 필터링
                base_metadata = {k: v for k, v in base_metadata.items() if v is not None}

                # 청킹
                chunks = chunker.chunk(result.full_text, metadata=base_metadata)

                # 벡터 저장소에 추가
                documents = [chunk.content for chunk in chunks]
                metadatas = [chunk.metadata for chunk in chunks]

                vectorstore.add(documents=documents, metadatas=metadatas)

                results.append({
                    "file_name": result.file_name,
                    "success": True,
                    "pages": result.total_pages,
                    "chunks": len(chunks),
                    "words": result.processed_text.word_count if result.processed_text else 0,
                    "tables": len(result.tables),
                    "metadata": result.metadata.to_dict() if result.metadata else {},
                })

                with log_container:
                    st.success(
                        f"[성공] {result.file_name}: {result.total_pages}페이지, "
                        f"{len(chunks)}청크 처리 완료"
                    )
            else:
                results.append({
                    "file_name": result.file_name,
                    "success": False,
                    "errors": result.errors,
                })
                with log_container:
                    st.error(f"[실패] {result.file_name}: {', '.join(result.errors)}")

            # 임시 파일 삭제
            os.unlink(tmp_path)

        except Exception as e:
            results.append({
                "file_name": file.name,
                "success": False,
                "errors": [str(e)],
            })
            with log_container:
                st.error(f"[오류] {file.name}: {str(e)}")

        progress_bar.progress(idx / total)

    status_text.text("처리 완료!")
    return results


def process_directory(directory_path: str, vectorstore: ChromaVectorStore) -> list:
    """
    디렉토리 내 PDF 파일들 처리.

    Args:
        directory_path: 디렉토리 경로
        vectorstore: 벡터 저장소

    Returns:
        처리 결과 리스트
    """
    results = []
    dir_path = Path(directory_path)

    if not dir_path.exists():
        st.error(f"디렉토리가 존재하지 않습니다: {directory_path}")
        return results

    pdf_files = list(dir_path.glob("*.pdf"))

    if not pdf_files:
        st.warning(f"PDF 파일을 찾을 수 없습니다: {directory_path}")
        return results

    pipeline = IngestionPipeline(PipelineConfig(
        extract_images=True,
        extract_tables=True,
        parse_metadata=True,
    ))
    chunker = SemanticChunker()

    progress_bar = st.progress(0)
    status_text = st.empty()
    log_container = st.container()

    total = len(pdf_files)

    for idx, pdf_path in enumerate(pdf_files, 1):
        status_text.text(f"처리 중: {pdf_path.name} ({idx}/{total})")

        try:
            result = pipeline.process_single(pdf_path)

            if result.success:
                # 메타데이터 준비
                base_metadata = {
                    "file_name": result.file_name,
                    "year": result.metadata.year if result.metadata else None,
                    "region": result.metadata.region if result.metadata else None,
                    "district": result.metadata.district if result.metadata else None,
                    "complex_name": result.metadata.complex_name if result.metadata else None,
                    "total_units": result.metadata.total_units if result.metadata else None,
                }
                # None 값 필터링
                base_metadata = {k: v for k, v in base_metadata.items() if v is not None}

                # 청킹
                chunks = chunker.chunk(result.full_text, metadata=base_metadata)

                # 벡터 저장소에 추가
                documents = [chunk.content for chunk in chunks]
                metadatas = [chunk.metadata for chunk in chunks]

                vectorstore.add(documents=documents, metadatas=metadatas)

                results.append({
                    "file_name": result.file_name,
                    "success": True,
                    "pages": result.total_pages,
                    "chunks": len(chunks),
                    "words": result.processed_text.word_count if result.processed_text else 0,
                    "tables": len(result.tables),
                    "metadata": result.metadata.to_dict() if result.metadata else {},
                })

                with log_container:
                    st.success(
                        f"[성공] {result.file_name}: {result.total_pages}페이지, "
                        f"{len(chunks)}청크 처리 완료"
                    )
            else:
                results.append({
                    "file_name": result.file_name,
                    "success": False,
                    "errors": result.errors,
                })
                with log_container:
                    st.error(f"[실패] {result.file_name}: {', '.join(result.errors)}")

        except Exception as e:
            results.append({
                "file_name": pdf_path.name,
                "success": False,
                "errors": [str(e)],
            })
            with log_container:
                st.error(f"[오류] {pdf_path.name}: {str(e)}")

        progress_bar.progress(idx / total)

    status_text.text("처리 완료!")
    return results


def render_results_table(results: list):
    """처리 결과 테이블 렌더링."""
    if not results:
        return

    st.markdown("### 📊 처리 결과")

    # 통계
    total = len(results)
    success = sum(1 for r in results if r.get("success"))
    failed = total - success

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("전체 파일", total)
    with col2:
        st.metric("성공", success)
    with col3:
        st.metric("실패", failed)
    with col4:
        total_chunks = sum(r.get("chunks", 0) for r in results if r.get("success"))
        st.metric("총 청크", total_chunks)

    # 테이블
    import pandas as pd

    table_data = []
    for r in results:
        table_data.append({
            "파일명": r.get("file_name", ""),
            "상태": "성공" if r.get("success") else "실패",
            "페이지": r.get("pages", 0),
            "청크": r.get("chunks", 0),
            "단어수": r.get("words", 0),
            "테이블수": r.get("tables", 0),
            "단지명": r.get("metadata", {}).get("complex_name", ""),
            "지역": r.get("metadata", {}).get("region", ""),
        })

    df = pd.DataFrame(table_data)
    st.dataframe(df, use_container_width=True, hide_index=True)


def main():
    """메인 페이지."""
    init_page()

    st.title("📤 문서 업로드")
    st.markdown("PDF 파일을 업로드하여 RAG 시스템에 추가합니다.")

    # 사이드바 - 시스템 상태
    with st.sidebar:
        st.markdown("### 시스템 상태")
        try:
            vectorstore = ChromaVectorStore()
            doc_count = vectorstore.count()
            st.info(f"현재 저장된 문서: {doc_count:,}개")
        except Exception as e:
            st.error(f"벡터 저장소 연결 실패: {e}")
            vectorstore = None

        st.markdown("---")

        # 저장소 초기화 버튼
        if st.button("⚠️ 저장소 초기화", use_container_width=True):
            if vectorstore:
                if st.button("정말 초기화하시겠습니까?", type="primary"):
                    vectorstore.reset()
                    st.success("저장소가 초기화되었습니다.")
                    st.rerun()

    # 탭 구성
    tab1, tab2 = st.tabs(["📁 파일 업로드", "📂 폴더 일괄 처리"])

    with tab1:
        st.markdown("#### PDF 파일을 드래그 앤 드롭하거나 선택하세요")

        uploaded_files = st.file_uploader(
            "PDF 파일 선택",
            type=["pdf"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files:
            st.info(f"선택된 파일: {len(uploaded_files)}개")

            # 파일 목록 표시
            with st.expander("선택된 파일 목록", expanded=True):
                for f in uploaded_files:
                    st.text(f"- {f.name} ({f.size / 1024:.1f} KB)")

            if st.button("🚀 처리 시작", type="primary", use_container_width=True):
                if vectorstore:
                    with st.spinner("문서 처리 중..."):
                        results = process_pdf_files(uploaded_files, vectorstore)
                        st.session_state.processed_documents.extend(results)

                    render_results_table(results)
                else:
                    st.error("벡터 저장소가 연결되지 않았습니다.")

    with tab2:
        st.markdown("#### 폴더 경로를 입력하여 일괄 처리")

        directory_path = st.text_input(
            "폴더 경로",
            value=str(project_root / "DB"),
            placeholder="예: D:\\documents\\pdf_files",
        )

        if directory_path:
            dir_path = Path(directory_path)
            if dir_path.exists():
                pdf_count = len(list(dir_path.glob("*.pdf")))
                st.info(f"발견된 PDF 파일: {pdf_count}개")
            else:
                st.warning("존재하지 않는 경로입니다.")

        if st.button("🚀 일괄 처리 시작", type="primary", use_container_width=True):
            if vectorstore:
                with st.spinner("문서 처리 중..."):
                    results = process_directory(directory_path, vectorstore)
                    st.session_state.processed_documents.extend(results)

                render_results_table(results)
            else:
                st.error("벡터 저장소가 연결되지 않았습니다.")

    # 이전 처리 결과
    if st.session_state.processed_documents:
        st.markdown("---")
        st.markdown("### 📋 이전 처리 결과")
        render_results_table(st.session_state.processed_documents)

        if st.button("결과 기록 지우기"):
            st.session_state.processed_documents = []
            st.rerun()


if __name__ == "__main__":
    main()
