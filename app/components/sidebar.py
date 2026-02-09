"""
공통 사이드바 필터 컴포넌트.

연도, 지역, 단지명 필터링 기능 제공.
"""

import streamlit as st
from typing import Optional


# 한국 주요 지역 목록
REGIONS = [
    "서울특별시",
    "부산광역시",
    "대구광역시",
    "인천광역시",
    "광주광역시",
    "대전광역시",
    "울산광역시",
    "세종특별자치시",
    "경기도",
    "강원도",
    "충청북도",
    "충청남도",
    "전라북도",
    "전라남도",
    "경상북도",
    "경상남도",
    "제주특별자치도",
]


def render_filter_sidebar(
    show_year: bool = True,
    show_region: bool = True,
    show_complex: bool = True,
    available_regions: Optional[list[str]] = None,
) -> dict:
    """
    필터 사이드바 렌더링.

    Args:
        show_year: 연도 필터 표시 여부
        show_region: 지역 필터 표시 여부
        show_complex: 단지명 필터 표시 여부
        available_regions: 사용 가능한 지역 목록 (None이면 기본 목록 사용)

    Returns:
        필터 값 딕셔너리
    """
    st.sidebar.markdown("### 🔍 검색 필터")

    filters = {}

    # 연도 필터
    if show_year:
        st.sidebar.markdown("#### 연도 범위")
        year_range = st.sidebar.slider(
            "연도 선택",
            min_value=2015,
            max_value=2035,
            value=st.session_state.filters.get("year_range", (2020, 2030)),
            key="year_slider",
            label_visibility="collapsed",
        )
        filters["year_range"] = year_range
        st.session_state.filters["year_range"] = year_range

    # 지역 필터
    if show_region:
        st.sidebar.markdown("#### 지역 선택")
        regions = available_regions or REGIONS
        selected_regions = st.sidebar.multiselect(
            "지역 선택",
            options=regions,
            default=st.session_state.filters.get("regions", []),
            key="region_select",
            label_visibility="collapsed",
        )
        filters["regions"] = selected_regions
        st.session_state.filters["regions"] = selected_regions

    # 단지명 검색
    if show_complex:
        st.sidebar.markdown("#### 단지명 검색")
        complex_name = st.sidebar.text_input(
            "단지명 입력",
            value=st.session_state.filters.get("complex_name", ""),
            placeholder="예: 래미안, 푸르지오",
            key="complex_input",
            label_visibility="collapsed",
        )
        filters["complex_name"] = complex_name
        st.session_state.filters["complex_name"] = complex_name

    # 필터 초기화 버튼
    st.sidebar.markdown("---")
    if st.sidebar.button("🔄 필터 초기화", use_container_width=True):
        st.session_state.filters = {
            "year_range": (2020, 2030),
            "regions": [],
            "complex_name": "",
        }
        st.rerun()

    return filters


def build_chroma_filter(filters: dict) -> Optional[dict]:
    """
    필터 딕셔너리를 ChromaDB where 조건으로 변환.

    Args:
        filters: 필터 값 딕셔너리

    Returns:
        ChromaDB where 조건 또는 None
    """
    conditions = []

    # 연도 필터
    if "year_range" in filters:
        year_min, year_max = filters["year_range"]
        conditions.append({
            "$and": [
                {"year": {"$gte": year_min}},
                {"year": {"$lte": year_max}},
            ]
        })

    # 지역 필터
    if filters.get("regions"):
        if len(filters["regions"]) == 1:
            conditions.append({"region": filters["regions"][0]})
        else:
            conditions.append({
                "region": {"$in": filters["regions"]}
            })

    # 단지명 필터 (부분 일치는 ChromaDB에서 직접 지원하지 않음)
    # 대신 검색 결과에서 필터링

    if not conditions:
        return None

    if len(conditions) == 1:
        return conditions[0]

    return {"$and": conditions}


def filter_by_complex_name(results: list, complex_name: str) -> list:
    """
    단지명으로 결과 필터링 (부분 일치).

    Args:
        results: 검색 결과 리스트
        complex_name: 검색할 단지명

    Returns:
        필터링된 결과 리스트
    """
    if not complex_name:
        return results

    filtered = []
    search_term = complex_name.lower()

    for result in results:
        metadata = getattr(result, "metadata", {}) or {}
        name = metadata.get("complex_name", "").lower()

        if search_term in name:
            filtered.append(result)

    return filtered
