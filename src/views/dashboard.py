"""Dashboard: the first screen, answering 'what am I looking at?'."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import viz
from ..profiling import missing_table, overview
from ..quality import build_quality_report
from ..schema import analyse_columns


def render(df: pd.DataFrame) -> None:
    st.header("Dashboard")
    st.caption("An automatic health check of the loaded dataset. Nothing here needs to be configured.")

    profile = analyse_columns(df)
    ov = overview(df, profile["profile"])

    columns = st.columns(4)
    columns[0].metric("Rows", f"{ov['rows']:,}")
    columns[1].metric("Columns", f"{ov['columns']}")
    columns[2].metric("Missing cells", f"{ov['missing_pct']}%")
    columns[3].metric("Duplicate rows", f"{ov['duplicate_rows']:,}")

    columns = st.columns(4)
    columns[0].metric("Numeric columns", ov["numeric_columns"])
    columns[1].metric("Categorical columns", ov["categorical_columns"])
    columns[2].metric("Multi-select columns", ov["multi_select_columns"])
    columns[3].metric("Identifier columns", ov["identifier_columns"])

    # The quality report is expensive, so it is computed once and cached in state.
    if st.session_state.get("quality_raw") is None:
        with st.spinner("Running the data quality checks..."):
            st.session_state["quality_raw"] = build_quality_report(df, profile["profile"], ov)
    quality = st.session_state["quality_raw"]

    st.subheader("Data quality")
    left, right = st.columns([1, 3])
    left.metric("Quality score", f"{quality['score']}/100", f"grade {quality['grade']}")
    with right:
        for line in quality["findings"]:
            st.write(f"- {line}")

    st.subheader("Missing values")
    missing = missing_table(df)
    chart = viz.missing_bar(missing)
    st.plotly_chart(chart, width="stretch")
    with st.expander("Missing values table"):
        st.dataframe(missing, width="stretch")

    st.subheader("Columns and detected types")
    st.dataframe(profile["profile"], width="stretch", height=320)

    st.subheader("First rows")
    st.dataframe(df.head(10), width="stretch")
