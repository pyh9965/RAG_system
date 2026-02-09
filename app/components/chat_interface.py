"""
채팅 인터페이스 컴포넌트.

메시지 버블 스타일 및 채팅 UI 기능 제공.
"""

import streamlit as st
from dataclasses import dataclass
from typing import Literal, Optional
import time


@dataclass
class ChatMessage:
    """채팅 메시지 데이터 클래스."""

    role: Literal["user", "assistant"]
    content: str
    sources: Optional[list] = None
    timestamp: Optional[str] = None


def render_chat_message(message: ChatMessage):
    """
    채팅 메시지 렌더링.

    Args:
        message: ChatMessage 객체
    """
    with st.chat_message(message.role):
        st.markdown(message.content)

        # 소스 문서 표시 (어시스턴트 메시지인 경우)
        if message.role == "assistant" and message.sources:
            with st.expander(f"📚 참고 문서 ({len(message.sources)}개)", expanded=False):
                for i, source in enumerate(message.sources, 1):
                    render_source_card(source, i)


def render_source_card(source, index: int):
    """
    소스 문서 카드 렌더링.

    Args:
        source: SearchResult 객체
        index: 문서 인덱스
    """
    metadata = getattr(source, "metadata", {}) or {}
    content = getattr(source, "content", "")
    score = getattr(source, "score", 0.0)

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
    </div>
    """, unsafe_allow_html=True)


def render_chat_history(history: list[ChatMessage]):
    """
    전체 채팅 히스토리 렌더링.

    Args:
        history: ChatMessage 리스트
    """
    for message in history:
        render_chat_message(message)


def add_message_to_history(
    role: Literal["user", "assistant"],
    content: str,
    sources: Optional[list] = None,
):
    """
    세션 상태의 채팅 히스토리에 메시지 추가.

    Args:
        role: 메시지 역할
        content: 메시지 내용
        sources: 참고 문서 (어시스턴트인 경우)
    """
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    message = ChatMessage(
        role=role,
        content=content,
        sources=sources,
    )
    st.session_state.chat_history.append(message)


def clear_chat_history():
    """채팅 히스토리 초기화."""
    st.session_state.chat_history = []


def render_typing_animation():
    """
    타이핑 애니메이션 효과.

    Returns:
        placeholder 객체
    """
    placeholder = st.empty()
    dots = ""

    for i in range(3):
        dots += "."
        placeholder.markdown(f"*AI가 답변을 생성 중입니다{dots}*")
        time.sleep(0.3)

    return placeholder


def render_loading_spinner(message: str = "처리 중..."):
    """
    로딩 스피너 컨텍스트 매니저.

    Args:
        message: 로딩 메시지
    """
    return st.spinner(message)


def render_chat_input_area() -> Optional[str]:
    """
    채팅 입력 영역 렌더링.

    Returns:
        사용자 입력 텍스트 또는 None
    """
    return st.chat_input(
        placeholder="질문을 입력하세요... (예: 서울 지역 2026년 아파트 청약 일정은?)",
        key="chat_input",
    )


def render_suggested_questions():
    """추천 질문 버튼 렌더링."""
    st.markdown("#### 💡 추천 질문")

    suggestions = [
        "2026년 서울 아파트 청약 일정을 알려주세요",
        "특별공급 자격 조건이 어떻게 되나요?",
        "가장 최근 공고된 아파트는 무엇인가요?",
        "경기도 신규 분양 아파트 정보를 알려주세요",
    ]

    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(
                suggestion,
                key=f"suggest_{i}",
                use_container_width=True,
            ):
                return suggestion

    return None


def display_error_message(error: str):
    """
    에러 메시지 표시.

    Args:
        error: 에러 메시지
    """
    st.error(f"오류가 발생했습니다: {error}")


def display_warning_message(warning: str):
    """
    경고 메시지 표시.

    Args:
        warning: 경고 메시지
    """
    st.warning(warning)


def display_success_message(message: str):
    """
    성공 메시지 표시.

    Args:
        message: 성공 메시지
    """
    st.success(message)
