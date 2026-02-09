"""
UI components module for Streamlit application.

Provides:
- Chart creation functions with Plotly
- Sidebar filter components
- Chat interface components
- Consistent styling and theming
"""

# Import chart components if available
try:
    from app.components.charts import (
        COLOR_PALETTE,
        COLOR_SCALE,
        THEME_CONFIG,
        apply_theme,
        create_line_chart,
        create_bar_chart,
        create_pie_chart,
        create_histogram,
        create_scatter_chart,
        create_heatmap,
        create_area_chart,
        create_kpi_card,
        create_multi_chart,
    )
    _charts_available = True
except ImportError:
    _charts_available = False

# Import sidebar components
from app.components.sidebar import (
    render_filter_sidebar,
    build_chroma_filter,
    filter_by_complex_name,
    REGIONS,
)

# Import chat components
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

# Add chart exports if available
if _charts_available:
    __all__.extend([
        "COLOR_PALETTE",
        "COLOR_SCALE",
        "THEME_CONFIG",
        "apply_theme",
        "create_line_chart",
        "create_bar_chart",
        "create_pie_chart",
        "create_histogram",
        "create_scatter_chart",
        "create_heatmap",
        "create_area_chart",
        "create_kpi_card",
        "create_multi_chart",
    ])
