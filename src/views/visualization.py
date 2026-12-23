"""Visualization: pick a chart type, pick the columns, see the chart."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import viz
from ..schema import analyse_columns


def render(df: pd.DataFrame) -> None:
    st.header("Visualization")
    st.caption("Every chart is interactive: zoom, hover, and download the image from the toolbar.")
    profile = analyse_columns(df)
    numeric, categorical = profile["numeric"], profile["categorical"]
    chart_type = st.selectbox("Chart type", viz.CHART_TYPES)

    figure = None

    if chart_type == "Histogram":
        if not numeric:
            st.info("A histogram needs a numeric column.")
        else:
            column = st.selectbox("Column", numeric)
            bins = st.slider("Bins", 5, 100, 30)
            colour_by = st.selectbox("Split by (optional)", ["(none)"] + categorical)
            trim = st.checkbox("Hide extreme values so the shape is visible", value=True)
            figure = viz.histogram(
                df, column, bins, None if colour_by == "(none)" else colour_by, trim
            )

    elif chart_type == "Bar chart":
        column = st.selectbox("Category column", list(df.columns))
        measure = st.selectbox("Measure", ["(count rows)"] + numeric)
        top_n = st.slider("Top categories", 5, 40, 15)
        horizontal = st.checkbox("Horizontal bars", value=True)
        if measure == "(count rows)":
            figure = viz.bar_chart(df, column, top_n, horizontal)
        else:
            agg_func = st.selectbox("Aggregation", ["mean", "median", "sum", "min", "max"])
            figure = viz.bar_chart(df, column, top_n, horizontal, measure, agg_func)

    elif chart_type == "Pie chart":
        column = st.selectbox("Category column", list(df.columns))
        top_n = st.slider("Number of slices", 3, 20, 8)
        figure = viz.pie_chart(df, column, top_n)

    elif chart_type == "Box plot":
        if not numeric:
            st.info("A box plot needs a numeric column.")
        else:
            y_column = st.selectbox("Numeric column", numeric)
            x_column = st.selectbox("Group by (optional)", ["(none)"] + categorical)
            figure = viz.box_plot(df, y_column, None if x_column == "(none)" else x_column)

    elif chart_type == "Scatter plot":
        if len(numeric) < 2:
            st.info("A scatter plot needs two numeric columns.")
        else:
            left, right = st.columns(2)
            x_column = left.selectbox("X axis", numeric)
            y_column = right.selectbox("Y axis", numeric, index=1)
            colour_by = st.selectbox("Colour by (optional)", ["(none)"] + categorical)
            trendline = st.checkbox("Add a trend line", value=False)
            figure = viz.scatter_plot(
                df, x_column, y_column, None if colour_by == "(none)" else colour_by, trendline
            )

    elif chart_type == "Line chart":
        x_column = st.selectbox("X axis", list(df.columns))
        if not numeric:
            st.info("A line chart needs a numeric Y column.")
        else:
            y_column = st.selectbox("Y axis", numeric)
            colour_by = st.selectbox("Colour by (optional)", ["(none)"] + categorical)
            figure = viz.line_chart(df, x_column, y_column, None if colour_by == "(none)" else colour_by)

    elif chart_type == "Correlation heatmap":
        if len(numeric) < 2:
            st.info("The heatmap needs at least two numeric columns.")
        else:
            chosen = st.multiselect("Columns", numeric, default=numeric[: min(10, len(numeric))])
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"])
            if len(chosen) >= 2:
                figure = viz.heatmap(df, chosen, method)

    if figure is not None:
        st.plotly_chart(figure, width="stretch")
        name = f"{chart_type} - {st.session_state.get('dataset_name', 'dataset')}"
        figures = st.session_state.setdefault("figures", {})
        figures[name] = viz.figure_to_html(figure)
        left, right = st.columns(2)
        left.download_button(
            "Download this chart (HTML)",
            data=viz.figure_to_html(figure).encode("utf-8"),
            file_name=f"{chart_type.lower().replace(' ', '_')}.html",
            mime="text/html",
        )
        try:
            right.download_button(
                "Download this chart (PNG)",
                data=figure.to_image(format="png", scale=2),
                file_name=f"{chart_type.lower().replace(' ', '_')}.png",
                mime="image/png",
            )
        except Exception:  # noqa: BLE001 - PNG export needs kaleido and a browser engine
            right.caption("PNG export is unavailable on this machine; the HTML chart still works.")
        st.caption(f"{len(figures)} chart(s) saved in this session; the Export page can download all of them.")
