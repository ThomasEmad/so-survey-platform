"""Interactive charts.

Every function takes plain column names and a DataFrame and returns a Plotly
figure, so the Visualization page is only a menu on top of these builders.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .config import DARK_BG, DARK_TEXT, PALETTE, PLOTLY_TEMPLATE
from .eda import correlation_matrix, multi_select_frequency

CHART_TYPES = [
    "Histogram",
    "Bar chart",
    "Pie chart",
    "Box plot",
    "Scatter plot",
    "Line chart",
    "Correlation heatmap",
]


def _theme(fig: go.Figure, title: str, x_title: str | None = None, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(text=title, font=dict(size=16, color=DARK_TEXT)),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=DARK_TEXT),
        colorway=PALETTE,
        margin=dict(l=60, r=30, t=60, b=60),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    if x_title:
        fig.update_xaxes(title_text=x_title, gridcolor="#2A2F3A")
    if y_title:
        fig.update_yaxes(title_text=y_title, gridcolor="#2A2F3A")
    return fig


def histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
    colour_by: str | None = None,
    trim_outliers: bool = True,
) -> go.Figure:
    """Histogram of one numeric column.

    With trim_outliers the chart hides values beyond 1.5 x IQR so one impossible
    value (a 999 in a column of years) cannot flatten the whole picture. The
    caption says how many rows were hidden, so nothing is silently dropped.
    """
    data = df
    title = f"Distribution of {column}"
    if trim_outliers:
        series = df[column]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr and iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            data = df[series.isna() | ((series >= low) & (series <= high))]
            if len(data) < len(df):
                title = (
                    f"Distribution of {column} "
                    f"({len(data):,} of {len(df):,} rows; {low:.1f} to {high:.1f})"
                )
    fig = px.histogram(
        data, x=column, nbins=bins, color=colour_by, color_discrete_sequence=PALETTE
    )
    return _theme(fig, title, column, "Rows")


def bar_chart(
    df: pd.DataFrame,
    column: str,
    top_n: int = 15,
    horizontal: bool = True,
    agg_column: str | None = None,
    agg_func: str = "mean",
) -> go.Figure:
    """Bar chart of the top categories, by count or by an aggregated measure."""
    if agg_column:
        grouped = (
            df.groupby(df[column].astype(str))[agg_column]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index()
        )
        grouped.columns = [column, agg_func]
        y_values = agg_func
        title = f"{agg_func.title()} of {agg_column} by {column}"
    else:
        grouped = (
            df[column].astype(str).value_counts().head(top_n).reset_index()
        )
        grouped.columns = [column, "Count"]
        y_values = "Count"
        title = f"Most frequent {column} (top {top_n})"

    if horizontal:
        fig = px.bar(
            grouped.iloc[::-1], x=y_values, y=column, orientation="h",
            color=y_values, color_continuous_scale="Teal",
        )
        fig.update_layout(coloraxis_showscale=False)
        return _theme(fig, title, y_values, column)
    fig = px.bar(grouped, x=column, y=y_values, color=y_values, color_continuous_scale="Teal")
    fig.update_layout(coloraxis_showscale=False)
    return _theme(fig, title, column, y_values)


def pie_chart(df: pd.DataFrame, column: str, top_n: int = 10) -> go.Figure:
    counts = df[column].astype(str).value_counts().head(top_n).reset_index()
    counts.columns = [column, "Count"]
    fig = px.pie(counts, names=column, values="Count", hole=0.35,
                 color_discrete_sequence=PALETTE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _theme(fig, f"Share of {column}")


def box_plot(
    df: pd.DataFrame, y_column: str, x_column: str | None = None, points: str = "outliers"
) -> go.Figure:
    fig = px.box(
        df, y=y_column, x=x_column, color=x_column, points=points,
        color_discrete_sequence=PALETTE,
    )
    title = f"{y_column} by {x_column}" if x_column else f"Box plot of {y_column}"
    fig = _theme(fig, title, x_column or "", y_column)
    if x_column:
        fig.update_layout(showlegend=False)
    return fig


def scatter_plot(
    df: pd.DataFrame, x_column: str, y_column: str, colour_by: str | None = None,
    trendline: bool = False,
) -> go.Figure:
    fig = px.scatter(
        df, x=x_column, y=y_column, color=colour_by, opacity=0.65,
        color_discrete_sequence=PALETTE,
        trendline="ols" if trendline else None,
    )
    return _theme(fig, f"{y_column} vs {x_column}", x_column, y_column)


def line_chart(df: pd.DataFrame, x_column: str, y_column: str, colour_by: str | None = None) -> go.Figure:
    data = df.sort_values(x_column) if pd.api.types.is_numeric_dtype(df[x_column]) else df
    fig = px.line(data, x=x_column, y=y_column, color=colour_by,
                  color_discrete_sequence=PALETTE)
    return _theme(fig, f"{y_column} over {x_column}", x_column, y_column)


def heatmap(df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson") -> go.Figure:
    matrix = correlation_matrix(df, columns, method)
    fig = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return _theme(fig, f"{method.title()} correlation heatmap")


def missing_bar(missing_table: pd.DataFrame, top_n: int = 25) -> go.Figure:
    table = missing_table[missing_table["Missing"] > 0].head(top_n).iloc[::-1]
    fig = px.bar(
        table, x="Missing %", y="Column", orientation="h",
        color="Missing %", color_continuous_scale="Reds",
        hover_data=["Missing"],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(title_text="")
    return _theme(fig, "Missing values by column (%)", "Missing %", "")


def multi_select_bar(df: pd.DataFrame, column: str, top_n: int = 15) -> go.Figure:
    table = multi_select_frequency(df, column, top_n).iloc[::-1]
    fig = px.bar(
        table, x="Count", y="Option", orientation="h",
        color="Count", color_continuous_scale="Teal",
        hover_data=["Share of respondents %"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return _theme(fig, f"{column}: options chosen (top {top_n})", "Respondents", "")


def figure_to_html(fig: go.Figure) -> str:
    """Self-contained HTML for downloading one chart."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True)
