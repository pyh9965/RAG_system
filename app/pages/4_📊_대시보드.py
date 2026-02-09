"""
Dashboard page for RAG System statistics visualization.

Provides:
- KPI cards with key metrics
- Interactive charts (line, bar, pie, histogram)
- Filtering capabilities
- Real-time data updates
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import sys

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from analytics.statistics import (
    calculate_stats,
    aggregate_by_year,
    aggregate_by_region,
    count_by_category,
    get_summary_metrics,
)
from analytics.price_analyzer import PriceAnalyzer
from analytics.area_analyzer import AreaAnalyzer
from app.components.charts import (
    create_line_chart,
    create_bar_chart,
    create_pie_chart,
    create_histogram,
    create_kpi_card,
)


# Page configuration
st.set_page_config(
    page_title="통계 대시보드",
    page_icon="📊",
    layout="wide",
)

# Custom CSS for KPI cards
st.markdown("""
<style>
.kpi-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 20px;
    border-radius: 12px;
    color: white;
    text-align: center;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    margin-bottom: 10px;
}
.kpi-value {
    font-size: 2.5rem;
    font-weight: bold;
    margin: 10px 0;
}
.kpi-title {
    font-size: 1rem;
    opacity: 0.9;
}
.kpi-delta {
    font-size: 0.9rem;
    margin-top: 5px;
}
.kpi-delta.positive {
    color: #90EE90;
}
.kpi-delta.negative {
    color: #FFB6C1;
}
.metric-container {
    background: white;
    padding: 15px;
    border-radius: 8px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    border-left: 4px solid #3366CC;
}
</style>
""", unsafe_allow_html=True)


def load_sample_data() -> list[dict]:
    """Load sample data for demonstration."""
    # Sample data for demonstration
    sample_docs = [
        {
            "year": 2022,
            "region": "서울특별시",
            "district": "강남구",
            "complex_name": "래미안 원베일리",
            "total_units": 2990,
            "housing_types": ["59A", "84A", "114A"],
            "constructor": "삼성물산",
            "price": 180000,
            "area": 84,
        },
        {
            "year": 2022,
            "region": "서울특별시",
            "district": "서초구",
            "complex_name": "아크로 리버뷰",
            "total_units": 1500,
            "housing_types": ["84A", "84B", "102A"],
            "constructor": "대림건설",
            "price": 220000,
            "area": 102,
        },
        {
            "year": 2023,
            "region": "경기도",
            "district": "성남시",
            "complex_name": "판교 더샵",
            "total_units": 2200,
            "housing_types": ["59A", "59B", "74A", "84A"],
            "constructor": "포스코건설",
            "price": 140000,
            "area": 74,
        },
        {
            "year": 2023,
            "region": "서울특별시",
            "district": "용산구",
            "complex_name": "한남 더힐",
            "total_units": 600,
            "housing_types": ["135A", "165A", "200A"],
            "constructor": "현대건설",
            "price": 350000,
            "area": 165,
        },
        {
            "year": 2023,
            "region": "인천광역시",
            "district": "연수구",
            "complex_name": "송도 자이",
            "total_units": 3500,
            "housing_types": ["59A", "84A", "102A"],
            "constructor": "GS건설",
            "price": 85000,
            "area": 84,
        },
        {
            "year": 2024,
            "region": "경기도",
            "district": "하남시",
            "complex_name": "미사 강변도시",
            "total_units": 4200,
            "housing_types": ["59A", "59B", "74A", "84A"],
            "constructor": "현대건설",
            "price": 95000,
            "area": 59,
        },
        {
            "year": 2024,
            "region": "서울특별시",
            "district": "마포구",
            "complex_name": "마포 래미안",
            "total_units": 1800,
            "housing_types": ["59A", "84A"],
            "constructor": "삼성물산",
            "price": 150000,
            "area": 84,
        },
        {
            "year": 2024,
            "region": "경기도",
            "district": "용인시",
            "complex_name": "동천 자이",
            "total_units": 2800,
            "housing_types": ["59A", "74A", "84A"],
            "constructor": "GS건설",
            "price": 75000,
            "area": 74,
        },
        {
            "year": 2025,
            "region": "서울특별시",
            "district": "서대문구",
            "complex_name": "드파인 연희",
            "total_units": 500,
            "housing_types": ["59A", "59B", "84A", "84B"],
            "constructor": "현대건설",
            "price": 130000,
            "area": 84,
        },
        {
            "year": 2025,
            "region": "경기도",
            "district": "화성시",
            "complex_name": "동탄 푸르지오",
            "total_units": 5000,
            "housing_types": ["49A", "59A", "84A"],
            "constructor": "대우건설",
            "price": 65000,
            "area": 59,
        },
    ]
    return sample_docs


def render_kpi_cards(metrics: dict) -> None:
    """Render KPI cards in a row."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="총 문서 수",
            value=f"{metrics['total_documents']:,}",
            delta=f"{metrics.get('yoy_growth', 0):.1f}% YoY" if metrics.get('yoy_growth') else None,
        )

    with col2:
        st.metric(
            label="총 세대수",
            value=f"{metrics['total_units']:,}",
        )

    with col3:
        st.metric(
            label="평균 세대수",
            value=f"{metrics['average_units']:,.0f}",
        )

    with col4:
        st.metric(
            label="지역 수",
            value=f"{metrics['unique_regions']:,}",
        )


def render_filters(documents: list[dict]) -> dict:
    """Render sidebar filters and return filter settings."""
    st.sidebar.header("필터 설정")

    # Extract unique values for filters
    years = sorted(set(doc.get("year") for doc in documents if doc.get("year")))
    regions = sorted(set(doc.get("region") for doc in documents if doc.get("region")))

    # Year filter
    year_range = st.sidebar.slider(
        "연도 범위",
        min_value=min(years) if years else 2020,
        max_value=max(years) if years else 2025,
        value=(min(years) if years else 2020, max(years) if years else 2025),
    )

    # Region filter
    selected_regions = st.sidebar.multiselect(
        "지역 선택",
        options=regions,
        default=regions,
    )

    return {
        "year_range": year_range,
        "regions": selected_regions,
    }


def filter_documents(documents: list[dict], filters: dict) -> list[dict]:
    """Filter documents based on filter settings."""
    filtered = []

    for doc in documents:
        year = doc.get("year")
        region = doc.get("region")

        # Apply year filter
        if year and filters["year_range"]:
            if not (filters["year_range"][0] <= year <= filters["year_range"][1]):
                continue

        # Apply region filter
        if region and filters["regions"]:
            if region not in filters["regions"]:
                continue

        filtered.append(doc)

    return filtered


def main():
    """Main dashboard function."""
    st.title("📊 통계 대시보드")
    st.markdown("---")

    # Load data
    documents = load_sample_data()

    # Render filters
    filters = render_filters(documents)

    # Apply filters
    filtered_docs = filter_documents(documents, filters)

    if not filtered_docs:
        st.warning("선택한 필터 조건에 맞는 데이터가 없습니다.")
        return

    # Calculate metrics
    metrics = get_summary_metrics(filtered_docs)

    # Render KPI cards
    st.subheader("📈 주요 지표")
    render_kpi_cards(metrics)

    st.markdown("---")

    # Charts section
    st.subheader("📉 차트 분석")

    # First row of charts
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 연도별 공급량 추이")
        yearly_df = aggregate_by_year(filtered_docs)
        if not yearly_df.empty:
            fig = create_line_chart(
                yearly_df,
                x="year",
                y="count",
                title="",
                x_label="연도",
                y_label="공급 건수",
                markers=True,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("연도별 데이터가 없습니다.")

    with col2:
        st.markdown("#### 지역별 분포")
        regional_df = aggregate_by_region(filtered_docs)
        if not regional_df.empty:
            fig = create_pie_chart(
                regional_df,
                names="region",
                values="count",
                title="",
                hole=0.4,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("지역별 데이터가 없습니다.")

    # Second row of charts
    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### 연도별 총 세대수")
        if not yearly_df.empty:
            fig = create_bar_chart(
                yearly_df,
                x="year",
                y="total_units",
                title="",
                x_label="연도",
                y_label="총 세대수",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("세대수 데이터가 없습니다.")

    with col4:
        st.markdown("#### 지역별 평균 세대수")
        if not regional_df.empty:
            fig = create_bar_chart(
                regional_df.head(10),
                x="region",
                y="avg_units",
                title="",
                x_label="지역",
                y_label="평균 세대수",
                orientation="v",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("지역별 데이터가 없습니다.")

    st.markdown("---")

    # Price Analysis Section
    st.subheader("💰 가격 분석")

    price_analyzer = PriceAnalyzer(filtered_docs)

    col5, col6 = st.columns(2)

    with col5:
        st.markdown("#### 연도별 평균 가격 추이")
        price_trend = price_analyzer.trend()
        if not price_trend.empty:
            fig = create_line_chart(
                price_trend,
                x="year",
                y="avg_price",
                title="",
                x_label="연도",
                y_label="평균 가격 (만원)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("가격 데이터가 없습니다.")

    with col6:
        st.markdown("#### 지역별 평균 가격 비교")
        regional_price = price_analyzer.compare_regions()
        if not regional_price.empty:
            fig = create_bar_chart(
                regional_price,
                x="region",
                y="avg_price",
                title="",
                x_label="지역",
                y_label="평균 가격 (만원)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("가격 데이터가 없습니다.")

    st.markdown("---")

    # Area Analysis Section
    st.subheader("📐 면적 분석")

    area_analyzer = AreaAnalyzer(filtered_docs)

    col7, col8 = st.columns(2)

    with col7:
        st.markdown("#### 면적 카테고리별 분포")
        area_dist = area_analyzer.distribution()
        if not area_dist.empty:
            fig = create_bar_chart(
                area_dist,
                x="category",
                y="count",
                title="",
                x_label="면적 카테고리",
                y_label="건수",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("면적 데이터가 없습니다.")

    with col8:
        st.markdown("#### 인기 면적대 분포")
        popular = area_analyzer.popular_sizes(top_n=8)
        if not popular.empty:
            fig = create_bar_chart(
                popular,
                x="area",
                y="count",
                title="",
                x_label="면적 (㎡)",
                y_label="건수",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("면적 데이터가 없습니다.")

    # Area histogram
    st.markdown("#### 면적 히스토그램")
    df = pd.DataFrame(filtered_docs)
    if "area" in df.columns:
        fig = create_histogram(
            df,
            x="area",
            title="",
            x_label="면적 (㎡)",
            y_label="빈도",
            bins=15,
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Detailed Data Table
    st.subheader("📋 상세 데이터")

    with st.expander("데이터 테이블 보기", expanded=False):
        df = pd.DataFrame(filtered_docs)
        display_cols = ["year", "region", "district", "complex_name", "total_units", "constructor"]
        available_cols = [col for col in display_cols if col in df.columns]

        if available_cols:
            display_df = df[available_cols].copy()
            display_df.columns = ["연도", "지역", "구/군", "단지명", "세대수", "시공사"][:len(available_cols)]
            st.dataframe(display_df, use_container_width=True)
        else:
            st.dataframe(df, use_container_width=True)

    # Footer
    st.markdown("---")
    st.caption("📊 RAG System 통계 대시보드 | 데이터 기준: 샘플 데이터")


if __name__ == "__main__":
    main()
