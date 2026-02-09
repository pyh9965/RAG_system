"""
Streamlit application module for RAG system web interface.

This module provides the web UI for:
- PDF document upload and processing
- Document search with filtering
- Q&A chatbot interface
"""

from app.components.sidebar import (
    render_filter_sidebar,
    build_chroma_filter,
    filter_by_complex_name,
    REGIONS,
)
from app.components.chat_interface import (
    ChatMessage,
    render_chat_message,
    render_chat_history,
    add_message_to_history,
    clear_chat_history,
    render_suggested_questions,
    render_source_card,
)

__all__ = [
    # Sidebar components
    "render_filter_sidebar",
    "build_chroma_filter",
    "filter_by_complex_name",
    "REGIONS",
    # Chat components
    "ChatMessage",
    "render_chat_message",
    "render_chat_history",
    "add_message_to_history",
    "clear_chat_history",
    "render_suggested_questions",
    "render_source_card",
]
