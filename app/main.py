"""
Streamlit 메인 애플리케이션.

아파트 입주자모집공고 RAG 시스템 웹 인터페이스.
"""

import streamlit as st
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def init_session_state():
    """세션 상태 초기화."""
    # 채팅 히스토리
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # 처리된 문서 목록
    if "processed_documents" not in st.session_state:
        st.session_state.processed_documents = []

    # 필터 상태
    if "filters" not in st.session_state:
        st.session_state.filters = {
            "year_range": (2020, 2030),
            "regions": [],
            "complex_name": "",
        }

    # 검색 결과
    if "search_results" not in st.session_state:
        st.session_state.search_results = []

    # 현재 페이지 (페이지네이션)
    if "current_page" not in st.session_state:
        st.session_state.current_page = 1


def main():
    """메인 애플리케이션."""
    # 페이지 설정
    st.set_page_config(
        page_title="아파트 공고 RAG 시스템",
        page_icon="🏠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # 세션 상태 초기화
    init_session_state()

    # 사이드바
    with st.sidebar:
        st.image(
            "https://em-content.zobj.net/source/twitter/376/house_1f3e0.png",
            width=80,
        )
        st.title("아파트 공고 RAG")
        st.markdown("---")

        st.markdown("""
        ### 사용 방법
        1. **업로드**: PDF 파일을 업로드하여 처리
        2. **검색**: 필터링으로 문서 검색
        3. **Q&A**: 자연어로 질문하기
        """)

        st.markdown("---")

        # 시스템 상태
        st.markdown("### 시스템 상태")
        try:
            from embedding.vectorstore import ChromaVectorStore
            vectorstore = ChromaVectorStore()
            doc_count = vectorstore.count()
            st.success(f"저장된 문서: {doc_count:,}개")
        except Exception as e:
            st.warning("벡터 저장소 연결 대기중...")

    # 메인 콘텐츠
    st.title("🏠 아파트 입주자모집공고 RAG 시스템")

    st.markdown("""
    이 시스템은 아파트 입주자모집공고 PDF 문서를 분석하고,
    자연어 질문에 답변하는 RAG(Retrieval-Augmented Generation) 시스템입니다.
    """)

    # 기능 카드
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        ">
            <h3>📤 문서 업로드</h3>
            <p>PDF 파일을 업로드하여<br>벡터 저장소에 저장</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("업로드 페이지로", key="btn_upload", use_container_width=True):
            st.switch_page("pages/1_📤_업로드.py")

    with col2:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        ">
            <h3>🔍 문서 검색</h3>
            <p>연도, 지역, 단지명으로<br>문서 필터링 검색</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("검색 페이지로", key="btn_search", use_container_width=True):
            st.switch_page("pages/2_🔍_검색.py")

    with col3:
        st.markdown("""
        <div style="
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            padding: 20px;
            border-radius: 10px;
            color: white;
            text-align: center;
        ">
            <h3>💬 Q&A 챗봇</h3>
            <p>자연어로 질문하고<br>AI 답변 받기</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Q&A 페이지로", key="btn_qa", use_container_width=True):
            st.switch_page("pages/3_💬_Q&A.py")

    # 푸터
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9em;">
        <p>아파트 입주자모집공고 RAG 시스템 v1.0</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
