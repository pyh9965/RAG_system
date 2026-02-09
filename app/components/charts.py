"""
Chart components module using Plotly.

Provides standardized chart creation functions with:
- Consistent styling theme
- Korean language labels
- Responsive sizing
- Unified color palette
"""

from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Color palette for consistent styling
COLOR_PALETTE = {
    "primary": "#3366CC",
    "secondary": "#DC3912",
    "tertiary": "#FF9900",
    "quaternary": "#109618",
    "quinary": "#990099",
    "senary": "#0099C6",
    "septenary": "#DD4477",
    "octonary": "#66AA00",
}

# Sequential color scale for gradients
COLOR_SCALE = [
    "#3366CC",
    "#6699FF",
    "#99CCFF",
    "#FFCC99",
    "#FF9966",
    "#FF6633",
]

# Theme configuration
THEME_CONFIG = {
    "font_family": "Malgun Gothic, Noto Sans KR, sans-serif",
    "font_size": 12,
    "title_font_size": 16,
    "background_color": "rgba(0,0,0,0)",
    "paper_color": "rgba(0,0,0,0)",
    "grid_color": "#E0E0E0",
    "legend_bgcolor": "rgba(255,255,255,0.8)",
}


def apply_theme(fig: go.Figure) -> go.Figure:
    """
    Apply consistent theme to a Plotly figure.

    Args:
        fig: Plotly figure to style

    Returns:
        Styled Plotly figure
    """
    fig.update_layout(
        font=dict(
            family=THEME_CONFIG["font_family"],
            size=THEME_CONFIG["font_size"],
        ),
        title_font=dict(
            size=THEME_CONFIG["title_font_size"],
        ),
        plot_bgcolor=THEME_CONFIG["background_color"],
        paper_bgcolor=THEME_CONFIG["paper_color"],
        legend=dict(
            bgcolor=THEME_CONFIG["legend_bgcolor"],
            bordercolor="#E0E0E0",
            borderwidth=1,
        ),
        margin=dict(l=40, r=40, t=60, b=40),
    )

    fig.update_xaxes(
        gridcolor=THEME_CONFIG["grid_color"],
        showline=True,
        linewidth=1,
        linecolor="#E0E0E0",
    )

    fig.update_yaxes(
        gridcolor=THEME_CONFIG["grid_color"],
        showline=True,
        linewidth=1,
        linecolor="#E0E0E0",
    )

    return fig


def create_line_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    color: Optional[str] = None,
    markers: bool = True,
    height: int = 400,
) -> go.Figure:
    """
    Create a line chart.

    Args:
        data: DataFrame with data
        x: Column name for x-axis
        y: Column name for y-axis
        title: Chart title
        x_label: X-axis label (defaults to column name)
        y_label: Y-axis label (defaults to column name)
        color: Optional column for color grouping
        markers: Whether to show markers
        height: Chart height in pixels

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    mode = "lines+markers" if markers else "lines"

    if color:
        fig = px.line(
            data,
            x=x,
            y=y,
            color=color,
            title=title,
            markers=markers,
            color_discrete_sequence=list(COLOR_PALETTE.values()),
        )
    else:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=data[x],
                y=data[y],
                mode=mode,
                line=dict(color=COLOR_PALETTE["primary"], width=2),
                marker=dict(size=8),
                name=y_label or y,
            )
        )
        fig.update_layout(title=title)

    fig.update_layout(
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        height=height,
        hovermode="x unified",
    )

    return apply_theme(fig)


def create_bar_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    color: Optional[str] = None,
    orientation: str = "v",
    height: int = 400,
    show_values: bool = True,
) -> go.Figure:
    """
    Create a bar chart.

    Args:
        data: DataFrame with data
        x: Column name for x-axis
        y: Column name for y-axis
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        color: Optional column for color
        orientation: 'v' for vertical, 'h' for horizontal
        height: Chart height
        show_values: Whether to show values on bars

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    text_template = "%{y:,.0f}" if orientation == "v" else "%{x:,.0f}"
    textposition = "outside" if orientation == "v" else "auto"

    if color:
        fig = px.bar(
            data,
            x=x,
            y=y,
            color=color,
            title=title,
            orientation=orientation,
            color_discrete_sequence=list(COLOR_PALETTE.values()),
            text=y if show_values else None,
        )
    else:
        if orientation == "v":
            fig = go.Figure(
                go.Bar(
                    x=data[x],
                    y=data[y],
                    marker_color=COLOR_PALETTE["primary"],
                    text=data[y].apply(lambda v: f"{v:,.0f}") if show_values else None,
                    textposition=textposition,
                )
            )
        else:
            fig = go.Figure(
                go.Bar(
                    x=data[y],
                    y=data[x],
                    orientation="h",
                    marker_color=COLOR_PALETTE["primary"],
                    text=data[y].apply(lambda v: f"{v:,.0f}") if show_values else None,
                    textposition=textposition,
                )
            )
        fig.update_layout(title=title)

    fig.update_layout(
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        height=height,
    )

    return apply_theme(fig)


def create_pie_chart(
    data: pd.DataFrame,
    names: str,
    values: str,
    title: str = "",
    height: int = 400,
    hole: float = 0.0,
    show_legend: bool = True,
) -> go.Figure:
    """
    Create a pie chart.

    Args:
        data: DataFrame with data
        names: Column name for labels
        values: Column name for values
        title: Chart title
        height: Chart height
        hole: Hole size for donut chart (0.0-1.0)
        show_legend: Whether to show legend

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    fig = go.Figure(
        go.Pie(
            labels=data[names],
            values=data[values],
            hole=hole,
            marker=dict(colors=list(COLOR_PALETTE.values())),
            textinfo="label+percent",
            textposition="auto",
            hovertemplate="<b>%{label}</b><br>"
            + "수량: %{value:,.0f}<br>"
            + "비율: %{percent}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        height=height,
        showlegend=show_legend,
    )

    return apply_theme(fig)


def create_histogram(
    data: pd.DataFrame,
    x: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: str = "빈도",
    bins: int = 20,
    height: int = 400,
    color: Optional[str] = None,
) -> go.Figure:
    """
    Create a histogram.

    Args:
        data: DataFrame with data
        x: Column name for values
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        bins: Number of bins
        height: Chart height
        color: Optional color column

    Returns:
        Plotly figure
    """
    if data.empty or x not in data.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    # Filter out NaN values
    valid_data = data[data[x].notna()]

    if valid_data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="유효한 데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    if color:
        fig = px.histogram(
            valid_data,
            x=x,
            color=color,
            nbins=bins,
            title=title,
            color_discrete_sequence=list(COLOR_PALETTE.values()),
        )
    else:
        fig = go.Figure(
            go.Histogram(
                x=valid_data[x],
                nbinsx=bins,
                marker_color=COLOR_PALETTE["primary"],
                hovertemplate="범위: %{x}<br>빈도: %{y}<extra></extra>",
            )
        )
        fig.update_layout(title=title)

    fig.update_layout(
        xaxis_title=x_label or x,
        yaxis_title=y_label,
        height=height,
        bargap=0.05,
    )

    return apply_theme(fig)


def create_scatter_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    color: Optional[str] = None,
    size: Optional[str] = None,
    height: int = 400,
    trendline: bool = False,
) -> go.Figure:
    """
    Create a scatter chart.

    Args:
        data: DataFrame with data
        x: Column name for x-axis
        y: Column name for y-axis
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        color: Optional column for color
        size: Optional column for marker size
        height: Chart height
        trendline: Whether to add trendline

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    trendline_opt = "ols" if trendline else None

    fig = px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        size=size,
        title=title,
        trendline=trendline_opt,
        color_discrete_sequence=list(COLOR_PALETTE.values()),
    )

    fig.update_layout(
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        height=height,
    )

    return apply_theme(fig)


def create_heatmap(
    data: pd.DataFrame,
    x: str,
    y: str,
    z: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    height: int = 400,
) -> go.Figure:
    """
    Create a heatmap.

    Args:
        data: DataFrame with data
        x: Column name for x-axis
        y: Column name for y-axis
        z: Column name for values
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        height: Chart height

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    # Pivot data for heatmap
    pivot_data = data.pivot_table(
        values=z,
        index=y,
        columns=x,
        aggfunc="mean",
    )

    fig = go.Figure(
        go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            colorscale="Blues",
            hovertemplate="%{x}<br>%{y}<br>값: %{z:,.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=title,
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        height=height,
    )

    return apply_theme(fig)


def create_area_chart(
    data: pd.DataFrame,
    x: str,
    y: str,
    title: str = "",
    x_label: Optional[str] = None,
    y_label: Optional[str] = None,
    color: Optional[str] = None,
    height: int = 400,
    stacked: bool = False,
) -> go.Figure:
    """
    Create an area chart.

    Args:
        data: DataFrame with data
        x: Column name for x-axis
        y: Column name for y-axis
        title: Chart title
        x_label: X-axis label
        y_label: Y-axis label
        color: Optional column for color grouping
        height: Chart height
        stacked: Whether to stack areas

    Returns:
        Plotly figure
    """
    if data.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="데이터가 없습니다",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16),
        )
        return apply_theme(fig)

    groupnorm = "percent" if stacked else None

    if color:
        fig = px.area(
            data,
            x=x,
            y=y,
            color=color,
            title=title,
            color_discrete_sequence=list(COLOR_PALETTE.values()),
            groupnorm=groupnorm,
        )
    else:
        fig = go.Figure(
            go.Scatter(
                x=data[x],
                y=data[y],
                fill="tozeroy",
                fillcolor=f"rgba(51, 102, 204, 0.3)",
                line=dict(color=COLOR_PALETTE["primary"], width=2),
                name=y_label or y,
            )
        )
        fig.update_layout(title=title)

    fig.update_layout(
        xaxis_title=x_label or x,
        yaxis_title=y_label or y,
        height=height,
    )

    return apply_theme(fig)


def create_kpi_card(
    value: Any,
    title: str,
    delta: Optional[float] = None,
    delta_text: Optional[str] = None,
    prefix: str = "",
    suffix: str = "",
) -> dict[str, Any]:
    """
    Create data for a KPI card display.

    Args:
        value: Main metric value
        title: Card title
        delta: Optional change value
        delta_text: Optional description of delta
        prefix: Value prefix (e.g., currency)
        suffix: Value suffix (e.g., units)

    Returns:
        Dictionary with KPI card data
    """
    # Format value
    if isinstance(value, (int, float)):
        if value >= 1000000:
            formatted_value = f"{value/1000000:,.1f}M"
        elif value >= 1000:
            formatted_value = f"{value/1000:,.1f}K"
        else:
            formatted_value = f"{value:,.0f}"
    else:
        formatted_value = str(value)

    # Format delta
    delta_color = None
    delta_icon = None
    if delta is not None:
        if delta > 0:
            delta_color = "green"
            delta_icon = "arrow_upward"
            delta_formatted = f"+{delta:.1f}%"
        elif delta < 0:
            delta_color = "red"
            delta_icon = "arrow_downward"
            delta_formatted = f"{delta:.1f}%"
        else:
            delta_color = "gray"
            delta_icon = "remove"
            delta_formatted = "0%"
    else:
        delta_formatted = None

    return {
        "value": f"{prefix}{formatted_value}{suffix}",
        "title": title,
        "delta": delta_formatted,
        "delta_text": delta_text,
        "delta_color": delta_color,
        "delta_icon": delta_icon,
    }


def create_multi_chart(
    charts: list[dict[str, Any]],
    rows: int = 2,
    cols: int = 2,
    height: int = 800,
) -> go.Figure:
    """
    Create a multi-chart figure with subplots.

    Args:
        charts: List of chart configurations
        rows: Number of rows
        cols: Number of columns
        height: Total height

    Returns:
        Plotly figure with subplots
    """
    titles = [c.get("title", "") for c in charts]

    fig = make_subplots(
        rows=rows,
        cols=cols,
        subplot_titles=titles,
        specs=[[{"type": "xy"}] * cols for _ in range(rows)],
    )

    for i, chart_config in enumerate(charts):
        row = i // cols + 1
        col = i % cols + 1

        chart_type = chart_config.get("type", "bar")
        data = chart_config.get("data", pd.DataFrame())
        x = chart_config.get("x")
        y = chart_config.get("y")

        if data.empty:
            continue

        if chart_type == "bar":
            fig.add_trace(
                go.Bar(
                    x=data[x],
                    y=data[y],
                    marker_color=list(COLOR_PALETTE.values())[i % len(COLOR_PALETTE)],
                    name=chart_config.get("name", y),
                ),
                row=row,
                col=col,
            )
        elif chart_type == "line":
            fig.add_trace(
                go.Scatter(
                    x=data[x],
                    y=data[y],
                    mode="lines+markers",
                    line=dict(
                        color=list(COLOR_PALETTE.values())[i % len(COLOR_PALETTE)]
                    ),
                    name=chart_config.get("name", y),
                ),
                row=row,
                col=col,
            )

    fig.update_layout(
        height=height,
        showlegend=True,
    )

    return apply_theme(fig)
