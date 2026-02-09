"""
문서 검색 페이지.

필터링 및 유사도 검색 인터페이스.
"""

import streamlit as st
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.components.sidebar import (
    render_filter_sidebar,
    build_chroma_filter,
    filter_by_complex_name,
)
from embedding.vectorstore import ChromaVectorStore


def init_page():
    """페이지 초기화."""
    st.set_page_config(
        page_title="문서 검색 | 아파트 공고 RAG",
        page_icon="🔍",
        layout="wide",
    )

    if "search_results" not in st.session_state:
        st.session_state.search_results = []

    if "current_page" not in st.session_state:
        st.session_state.current_page = 1

    if "filters" not in st.session_state:
        st.session_state.filters = {
            "year_range": (2020, 2030),
            "regions": [],
            "complex_name": "",
        }


def render_search_result_card(result, index: int):
    """
    검색 결과 카드 렌더링.

    Args:
        result: SearchResult 객체
        index: 결과 인덱스
    """
    metadata = result.metadata or {}
    content = result.content

    # 메타데이터 추출
    complex_name = metadata.get("complex_name", "알 수 없음")
    region = metadata.get("region", "")
    district = metadata.get("district", "")
    year = metadata.get("year", "")
    file_name = metadata.get("file_name", "")

    # 컨텐츠 미리보기
    preview = content[:300] + "..." if len(content) > 300 else content

    # 카드 스타일
    st.markdown(f"""
    <div style="
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    ">
        <div style="display: flex; justify-content: space-between; align-items: flex-start;">
            <div>
                <h3 style="margin: 0; color: #1a1a1a;">{complex_name}</h3>
                <p style="color: #666; margin: 5px 0; font-size: 0.9em;">
                    {region} {district} {f"| {year}년" if year else ""}
                </p>
            </div>
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 5px 12px;
                border-radius: 20px;
                font-size: 0.85em;
            ">
                유사도: {result.score:.1%}
            </div>
        </div>
        <div style="
            background: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            margin-top: 15px;
            font-size: 0.9em;
            color: #444;
            line-height: 1.6;
        ">
            {preview}
        </div>
        <div style="
            margin-top: 10px;
            color: #888;
            font-size: 0.8em;
        ">
            📄 {file_name}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_pagination(total_items: int, items_per_page: int = 10):
    """
    페이지네이션 렌더링.

    Args:
        total_items: 전체 항목 수
        items_per_page: 페이지당 항목 수

    Returns:
        현재 페이지의 시작/끝 인덱스
    """
    total_pages = (total_items + items_per_page - 1) // items_per_page

    if total_pages <= 1:
        return 0, total_items

    col1, col2, col3, col4, col5 = st.columns([1, 1, 2, 1, 1])

    with col1:
        if st.button("⏮️ 처음", disabled=st.session_state.current_page == 1):
            st.session_state.current_page = 1
            st.rerun()

    with col2:
        if st.button("◀️ 이전", disabled=st.session_state.current_page == 1):
            st.session_state.current_page -= 1
            st.rerun()

    with col3:
        st.markdown(
            f"<div style='text-align: center; padding: 8px;'>"
            f"페이지 {st.session_state.current_page} / {total_pages}"
            f"</div>",
            unsafe_allow_html=True,
        )

    with col4:
        if st.button("다음 ▶️", disabled=st.session_state.current_page == total_pages):
            st.session_state.current_page += 1
            st.rerun()

    with col5:
        if st.button("끝 ⏭️", disabled=st.session_state.current_page == total_pages):
            st.session_state.current_page = total_pages
            st.rerun()

    start_idx = (st.session_state.current_page - 1) * items_per_page
    end_idx = min(start_idx + items_per_page, total_items)

    return start_idx, end_idx


def main():
    """메인 페이지."""
    init_page()

    st.title("🔍 문서 검색")
    st.markdown("필터와 키워드로 문서를 검색합니다.")

    # 벡터 저장소 초기화
    try:
        vectorstore = ChromaVectorStore()
        doc_count = vectorstore.count()
    except Exception as e:
        st.error(f"벡터 저장소 연결 실패: {e}")
        return

    # 사이드바 필터
    with st.sidebar:
        st.info(f"저장된 문서: {doc_count:,}개")
        st.markdown("---")

        # 사용 가능한 지역 목록 가져오기
        try:
            results = vectorstore._collection.get(
                limit=10000,
                include=["metadatas"],
            )
            available_regions = set()
            if results["metadatas"]:
                for metadata in results["metadatas"]:
                    if metadata and "region" in metadata and metadata["region"]:
                        available_regions.add(metadata["region"])
            available_regions = sorted(list(available_regions))
        except Exception:
            available_regions = None

        filters = render_filter_sidebar(
            show_year=True,
            show_region=True,
            show_complex=True,
            available_regions=available_regions if available_regions else None,
        )

    # 검색 입력
    col1, col2 = st.columns([4, 1])

    with col1:
        search_query = st.text_input(
            "검색어 입력",
            placeholder="검색할 내용을 입력하세요 (예: 청약 일정, 분양가, 평형)",
            label_visibility="collapsed",
        )

    with col2:
        search_clicked = st.button("🔍 검색", type="primary", use_container_width=True)

    # 검색 실행
    if search_clicked or search_query:
        if search_query:
            with st.spinner("검색 중..."):
                # ChromaDB 필터 생성
                chroma_filter = build_chroma_filter(filters)

                # 검색 실행
                try:
                    results = vectorstore.search(
                        query=search_query,
                        top_k=50,  # 더 많이 가져와서 필터링
                        where=chroma_filter,
                    )

                    # 단지명 필터링 (부분 일치)
                    if filters.get("complex_name"):
                        results = filter_by_complex_name(
                            results, filters["complex_name"]
                        )

                    st.session_state.search_results = results
                    st.session_state.current_page = 1

                except Exception as e:
                    st.error(f"검색 오류: {e}")
                    results = []

    # 결과 표시
    results = st.session_state.search_results

    if results:
        st.markdown(f"### 검색 결과 ({len(results)}건)")

        # 페이지네이션
        start_idx, end_idx = render_pagination(len(results), items_per_page=10)

        # 결과 카드 렌더링
        for i, result in enumerate(results[start_idx:end_idx], start=start_idx + 1):
            render_search_result_card(result, i)

        # 하단 페이지네이션
        if len(results) > 10:
            st.markdown("---")
            render_pagination(len(results), items_per_page=10)

    elif search_query:
        st.info("검색 결과가 없습니다. 다른 검색어나 필터를 시도해보세요.")
    else:
        # 검색 전 안내
        st.markdown("""
        <div style="
            background: #f8f9fa;
            border-radius: 12px;
            padding: 40px;
            text-align: center;
            margin-top: 40px;
        ">
            <h3 style="color: #666;">🔍 검색어를 입력하세요</h3>
            <p style="color: #888;">
                왼쪽 사이드바에서 필터를 설정하고,<br>
                검색어를 입력하여 문서를 찾아보세요.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # 통계 표시
        if doc_count > 0:
            st.markdown("---")
            st.markdown("### 📊 저장소 통계")

            try:
                results = vectorstore._collection.get(
                    limit=10000,
                    include=["metadatas"],
                )

                regions = {}
                years = {}

                if results["metadatas"]:
                    for metadata in results["metadatas"]:
                        if metadata:
                            region = metadata.get("region", "미분류")
                            year = metadata.get("year", "미분류")

                            regions[region] = regions.get(region, 0) + 1
                            years[year] = years.get(year, 0) + 1

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("#### 지역별 문서 수")
                    import pandas as pd
                    if regions:
                        df_regions = pd.DataFrame(
                            list(regions.items()),
                            columns=["지역", "문서 수"],
                        ).sort_values("문서 수", ascending=False)
                        st.bar_chart(df_regions.set_index("지역"))

                with col2:
                    st.markdown("#### 연도별 문서 수")
                    if years:
                        # 숫자 연도만 필터링
                        valid_years = {
                            k: v for k, v in years.items()
                            if isinstance(k, int) or (isinstance(k, str) and k.isdigit())
                        }
                        if valid_years:
                            df_years = pd.DataFrame(
                                list(valid_years.items()),
                                columns=["연도", "문서 수"],
                            ).sort_values("연도")
                            st.bar_chart(df_years.set_index("연도"))

            except Exception as e:
                st.warning(f"통계를 불러오는 중 오류 발생: {e}")


if __name__ == "__main__":
    main()
