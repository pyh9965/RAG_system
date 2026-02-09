"""
Q&A 챗봇 페이지.

자연어 질문-답변 인터페이스.
"""

import streamlit as st
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from app.components.chat_interface import (
    ChatMessage,
    render_chat_history,
    clear_chat_history,
    render_suggested_questions,
)
from app.components.sidebar import render_filter_sidebar


def init_page():
    """페이지 초기화."""
    st.set_page_config(
        page_title="Q&A | 아파트 공고 RAG",
        page_icon="💬",
        layout="wide",
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "filters" not in st.session_state:
        st.session_state.filters = {
            "year_range": (2020, 2030),
            "regions": [],
            "complex_name": "",
        }


def render_source_card_new(source, index: int):
    """
    소스 문서 카드 렌더링 (새 RetrievalResult 형식).

    Args:
        source: RetrievalResult 객체
        index: 문서 인덱스
    """
    metadata = getattr(source, "metadata", {}) or {}
    content = getattr(source, "content", "")
    score = getattr(source, "final_score", 0.0)
    source_file = getattr(source, "source_file", "") or metadata.get("file_name", "")

    # 메타데이터 추출
    complex_name = metadata.get("complex_name", "알 수 없음")
    region = metadata.get("region", "")
    year = metadata.get("year", "")

    # 컨텐츠 미리보기
    preview = content[:200] + "..." if len(content) > 200 else content

    st.markdown(f"""
    <div style="
        background-color: #f8f9fa;
        border-left: 4px solid #4CAF50;
        padding: 10px 15px;
        margin: 10px 0;
        border-radius: 0 8px 8px 0;
    ">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <strong style="color: #333;">[{index}] {complex_name}</strong>
            <span style="
                background-color: #e3f2fd;
                color: #1976d2;
                padding: 2px 8px;
                border-radius: 12px;
                font-size: 0.8em;
            ">유사도: {score:.1%}</span>
        </div>
        <div style="color: #666; font-size: 0.85em; margin: 5px 0;">
            {region} {f"| {year}년" if year else ""}
        </div>
        <div style="color: #555; font-size: 0.9em; margin-top: 8px;">
            {preview}
        </div>
        <div style="color: #888; font-size: 0.75em; margin-top: 5px;">
            {source_file}
        </div>
    </div>
    """, unsafe_allow_html=True)


def main():
    """메인 페이지."""
    init_page()

    st.title("💬 Q&A 챗봇")
    st.markdown("아파트 입주자모집공고에 대해 질문하세요.")

    # RAG 체인 및 벡터 저장소 초기화
    try:
        from retrieval.rag_chain import RAGChain
        from retrieval.retriever import RetrievalFilters
        from embedding.vectorstore import ChromaVectorStore

        vectorstore = ChromaVectorStore()
        doc_count = vectorstore.count()

        rag_chain = RAGChain()

    except Exception as e:
        st.error(f"시스템 초기화 실패: {e}")
        st.info("환경 변수(.env)에 OPENAI_API_KEY가 설정되어 있는지 확인하세요.")
        st.code(str(e))
        return

    # 사이드바
    with st.sidebar:
        st.info(f"저장된 문서: {doc_count:,}개")
        st.markdown("---")

        # 필터 (선택적)
        use_filters = st.checkbox("필터 적용", value=False)

        if use_filters:
            filters = render_filter_sidebar(
                show_year=True,
                show_region=True,
                show_complex=False,  # 단지명은 Q&A에서 비활성화
            )
        else:
            filters = {}

        st.markdown("---")

        # 대화 관리
        st.markdown("### 대화 관리")
        if st.button("🗑️ 대화 내용 지우기", use_container_width=True):
            clear_chat_history()
            st.rerun()

        # 설정
        st.markdown("---")
        st.markdown("### 설정")

        top_k = st.slider(
            "검색할 문서 수",
            min_value=1,
            max_value=10,
            value=5,
            help="질문에 답변할 때 참고할 문서 수",
        )

        show_sources = st.checkbox("참고 문서 표시", value=True)

    # 메인 채팅 영역
    chat_container = st.container()

    # 채팅 히스토리 표시
    with chat_container:
        if not st.session_state.chat_history:
            # 초기 안내 메시지
            st.markdown("""
            <div style="
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border-radius: 12px;
                padding: 30px;
                text-align: center;
                color: white;
                margin-bottom: 20px;
            ">
                <h3>안녕하세요!</h3>
                <p>아파트 입주자모집공고에 대해 궁금한 것을 질문해주세요.</p>
            </div>
            """, unsafe_allow_html=True)

            # 추천 질문
            selected_suggestion = render_suggested_questions()
            if selected_suggestion:
                st.session_state.pending_question = selected_suggestion
                st.rerun()
        else:
            # 기존 채팅 히스토리 렌더링
            for message in st.session_state.chat_history:
                with st.chat_message(message.role):
                    st.markdown(message.content)

                    # 소스 문서 표시
                    if message.role == "assistant" and message.sources and show_sources:
                        with st.expander(
                            f"참고 문서 ({len(message.sources)}개)",
                            expanded=False,
                        ):
                            for i, source in enumerate(message.sources, 1):
                                render_source_card_new(source, i)

    # 대기 중인 질문 처리
    if hasattr(st.session_state, "pending_question"):
        user_input = st.session_state.pending_question
        del st.session_state.pending_question
    else:
        user_input = None

    # 채팅 입력
    if prompt := st.chat_input("질문을 입력하세요..."):
        user_input = prompt

    # 질문 처리
    if user_input:
        # 사용자 메시지 추가
        user_message = ChatMessage(role="user", content=user_input)
        st.session_state.chat_history.append(user_message)

        # 사용자 메시지 표시
        with st.chat_message("user"):
            st.markdown(user_input)

        # AI 응답 생성
        with st.chat_message("assistant"):
            with st.spinner("답변을 생성하고 있습니다..."):
                try:
                    # 필터 적용
                    retrieval_filters = None
                    if use_filters and filters:
                        year_range = filters.get("year_range", (2020, 2030))
                        regions = filters.get("regions", [])

                        retrieval_filters = RetrievalFilters(
                            year_min=year_range[0],
                            year_max=year_range[1],
                            region=regions[0] if len(regions) == 1 else None,
                        )

                    # RAG 쿼리 실행
                    response = rag_chain.run(
                        question=user_input,
                        filters=retrieval_filters,
                        top_k=top_k,
                    )

                    # 답변 표시
                    st.markdown(response.answer)

                    # 참고 문서 표시
                    if response.source_documents and show_sources:
                        with st.expander(
                            f"참고 문서 ({len(response.source_documents)}개)",
                            expanded=False,
                        ):
                            for i, source in enumerate(response.source_documents, 1):
                                render_source_card_new(source, i)

                    # 어시스턴트 메시지 저장
                    assistant_message = ChatMessage(
                        role="assistant",
                        content=response.answer,
                        sources=response.source_documents,
                    )
                    st.session_state.chat_history.append(assistant_message)

                except Exception as e:
                    error_msg = f"죄송합니다. 오류가 발생했습니다: {str(e)}"
                    st.error(error_msg)

                    assistant_message = ChatMessage(
                        role="assistant",
                        content=error_msg,
                    )
                    st.session_state.chat_history.append(assistant_message)

    # 문서가 없을 때 안내
    if doc_count == 0:
        st.warning("""
        저장된 문서가 없습니다.

        먼저 **업로드** 페이지에서 PDF 문서를 업로드해주세요.
        """)


if __name__ == "__main__":
    main()
