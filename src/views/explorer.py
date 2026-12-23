"""Data Explorer: shape, types, head/tail, statistics and row filtering."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..profiling import numeric_summary
from ..schema import analyse_columns


def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    """Apply a list of user-built filters one after another."""
    out = df
    for rule in filters:
        column, operator, value = rule["column"], rule["operator"], rule["value"]
        if column not in out.columns:
            continue
        series = out[column]
        try:
            if operator == "==":
                out = out[series.astype(str).str.lower() == str(value).lower()]
            elif operator == "!=":
                out = out[series.astype(str).str.lower() != str(value).lower()]
            elif operator == ">":
                out = out[pd.to_numeric(series, errors="coerce") > float(value)]
            elif operator == ">=":
                out = out[pd.to_numeric(series, errors="coerce") >= float(value)]
            elif operator == "<":
                out = out[pd.to_numeric(series, errors="coerce") < float(value)]
            elif operator == "<=":
                out = out[pd.to_numeric(series, errors="coerce") <= float(value)]
            elif operator == "contains":
                out = out[series.astype(str).str.contains(str(value), case=False, na=False)]
            elif operator == "is missing":
                out = out[series.isna()]
            elif operator == "is not missing":
                out = out[series.notna()]
        except (ValueError, TypeError):
            st.warning(f"Filter on '{column}' could not be applied; it was skipped.")
    return out


def render(df: pd.DataFrame) -> None:
    st.header("Data Explorer")
    profile = analyse_columns(df)

    tab_shape, tab_roles, tab_types, tab_rows, tab_stats, tab_filter = st.tabs(
        ["Shape", "Column roles", "Columns & types", "First & last rows", "Descriptive statistics", "Filter rows"]
    )

    with tab_roles:
        st.caption(
            "How the app classified every column from its values. Every other page reads these "
            "roles, which is why nothing breaks when the dataset changes."
        )
        groups = {
            "Numeric (can be averaged and scaled)": profile["numeric"],
            "Categorical (can be counted and grouped)": profile["categorical"],
            "Multi-select (a;b;c, split before counting)": profile["multi_select"],
            "Datetime": profile["datetime"],
            "Identifier (excluded from statistics)": profile["ids"],
        }
        for label, columns in groups.items():
            st.write(f"**{label}** — {len(columns)}")
            st.write(", ".join(f"`{c}`" for c in columns) if columns else "_none in this dataset_")

    with tab_shape:
        left, right = st.columns(2)
        left.metric("Rows", f"{df.shape[0]:,}")
        left.metric("Columns", f"{df.shape[1]}")
        left.metric("Cells", f"{df.shape[0] * df.shape[1]:,}")
        right.metric("Numeric", len(profile["numeric"]))
        right.metric("Categorical", len(profile["categorical"]))
        right.metric("Multi-select", len(profile["multi_select"]))

        st.write("**Numeric columns**")
        st.write(", ".join(profile["numeric"]) or "none detected")
        st.write("**Categorical columns**")
        st.write(", ".join(profile["categorical"]) or "none detected")
        st.write("**Identifier columns** (excluded from statistics)")
        st.write(", ".join(profile["ids"]) or "none detected")

    with tab_types:
        st.dataframe(profile["profile"], width="stretch", height=420)
        st.caption(
            "The role column is what the rest of the app reads: numeric columns can be "
            "averaged, categorical columns can be counted, multi-select columns are "
            "split on ';' before counting."
        )

    with tab_rows:
        n = st.slider("Number of rows", 3, 50, 10)
        st.write("**First rows**")
        st.dataframe(df.head(n), width="stretch")
        st.write("**Last rows**")
        st.dataframe(df.tail(n), width="stretch")

    with tab_stats:
        summary = numeric_summary(df, profile["numeric"])
        if summary.empty:
            st.info("This dataset has no numeric columns.")
        else:
            st.dataframe(summary, width="stretch")
            st.caption(
                "Mean and median differ a lot when a column is skewed; the skew column "
                "shows how lopsided the distribution is."
            )

    with tab_filter:
        st.write("Build a filter, then apply it. The filtered rows can be downloaded.")
        filters = st.session_state.setdefault("explorer_filters", [])
        column = st.selectbox("Column", list(df.columns), key="filter_column")
        operator = st.selectbox(
            "Operator",
            ["==", "!=", ">", ">=", "<", "<=", "contains", "is missing", "is not missing"],
            key="filter_operator",
        )
        value = st.text_input("Value", key="filter_value")
        if st.button("Add filter"):
            filters.append({"column": column, "operator": operator, "value": value})
            st.session_state["explorer_filters"] = filters
            st.rerun()
        if filters:
            st.write("Active filters:")
            st.write(filters)
            if st.button("Clear filters"):
                st.session_state["explorer_filters"] = []
                st.rerun()

        filtered = _apply_filters(df, filters)
        st.caption(f"{len(filtered):,} of {len(df):,} rows match.")
        st.dataframe(filtered.head(200), width="stretch")
        st.download_button(
            "Download filtered rows (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_rows.csv",
            mime="text/csv",
        )
