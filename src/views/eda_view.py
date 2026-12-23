"""Exploratory analysis: statistics, frequencies, grouping, correlation."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import viz
from ..eda import (
    correlation_matrix,
    crosstab_table,
    frequency_table,
    groupby_aggregate,
    multi_select_frequency,
    numeric_profile,
    relationship_summary,
    top_correlations,
)
from ..profiling import numeric_summary
from ..schema import analyse_columns


def render(df: pd.DataFrame) -> None:
    st.header("Exploratory Data Analysis")
    profile = analyse_columns(df)
    numeric, categorical = profile["numeric"], profile["categorical"]
    multi = profile["multi_select"]

    tab_stats, tab_freq, tab_group, tab_corr, tab_rel, tab_target = st.tabs(
        ["Statistics", "Frequency", "Group by", "Correlation", "Relationships", "Target analysis"]
    )

    with tab_stats:
        summary = numeric_summary(df, numeric)
        if summary.empty:
            st.info("No numeric columns detected in this dataset.")
        else:
            st.dataframe(summary, width="stretch")
            column = st.selectbox("Detail for one column", numeric, key="stat_col")
            detail = numeric_profile(df, column)
            if detail:
                st.dataframe(
                    pd.DataFrame(
                        [{"Measure": k.replace("_", " ").title(), "Value": v} for k, v in detail.items()]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                trim = st.checkbox("Hide extreme values in the chart", value=True, key="eda_trim")
                st.plotly_chart(viz.histogram(df, column, trim_outliers=trim), width="stretch")

    with tab_freq:
        if not categorical:
            st.info("No categorical columns detected.")
        else:
            column = st.selectbox("Column", categorical, key="freq_col")
            top_n = st.slider("How many values", 5, 50, 15, key="freq_top")
            table = frequency_table(df[column], top_n)
            st.dataframe(table, width="stretch")
            st.plotly_chart(viz.bar_chart(df, column, top_n=top_n), width="stretch")

        if multi:
            st.subheader("Multi-select columns")
            column = st.selectbox("Multi-select column", multi, key="multi_col")
            top_n = st.slider("How many options", 5, 40, 15, key="multi_top")
            table = multi_select_frequency(df, column, top_n)
            st.dataframe(table, width="stretch")
            st.plotly_chart(viz.multi_select_bar(df, column, top_n), width="stretch")

    with tab_group:
        group_col = st.selectbox("Group by", list(df.columns), key="group_col")
        target = st.selectbox("Measure (optional)", ["(count rows)"] + numeric, key="group_target")
        aggs = st.multiselect("Aggregations", ["mean", "median", "sum", "min", "max", "std"], default=["mean"], key="group_aggs")
        if st.button("Run group by"):
            try:
                if target == "(count rows)":
                    table = groupby_aggregate(df, group_col, None)
                else:
                    table = groupby_aggregate(df, group_col, target, aggs or ["mean"])
                st.dataframe(table, width="stretch", height=400)
                if target != "(count rows)":
                    st.plotly_chart(
                        viz.bar_chart(df, group_col, top_n=20, agg_column=target, agg_func=(aggs or ["mean"])[0]),
                        width="stretch",
                    )
            except ValueError as exc:
                st.error(str(exc))

    with tab_corr:
        if len(numeric) < 2:
            st.info("Correlation needs at least two numeric columns.")
        else:
            chosen = st.multiselect("Columns", numeric, default=numeric[: min(8, len(numeric))], key="corr_cols")
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="corr_method")
            if len(chosen) >= 2:
                matrix = correlation_matrix(df, chosen, method)
                st.plotly_chart(viz.heatmap(df, chosen, method), width="stretch")
                st.dataframe(matrix, width="stretch")
                st.write("**Strongest pairs**")
                st.dataframe(top_correlations(df, chosen, method), width="stretch")

    with tab_target:
        st.caption(
            "Pick the column you care about, and the app runs the right test between it and "
            "every other column, then ranks them. This is the fastest way to see what actually "
            "moves the thing you are explaining."
        )
        target = st.selectbox("Target column", list(df.columns), key="target_analysis")
        limit = st.slider("Columns to test", 5, 40, 20, key="target_limit")
        if st.button("Analyse against the target"):
            rows = []
            for column in [c for c in df.columns if c != target][:limit]:
                try:
                    outcome = relationship_summary(df, column, target)
                except Exception:  # noqa: BLE001 - one bad column must not stop the sweep
                    continue
                if not outcome:
                    continue
                statistic = outcome.get("pearson", outcome.get("h", outcome.get("chi2")))
                rows.append(
                    {
                        "Column": column,
                        "Comparison": outcome.get("type", ""),
                        "Test": outcome.get("test", "correlation"),
                        "Statistic": round(float(statistic), 3) if isinstance(statistic, (int, float)) else None,
                        "p value": outcome.get("p_value"),
                        "Reads as": outcome.get("interpretation", "")
                        or ("significant" if outcome.get("significant") else "not significant"),
                    }
                )
            table = pd.DataFrame(rows)
            if table.empty:
                st.info("Nothing usable to compare against this target.")
            else:
                table = table.sort_values("p value", na_position="last")
                st.dataframe(table, width="stretch")
                st.caption(
                    "A small p value means the difference is unlikely to be chance; it says nothing "
                    "about how large it is. Read the 'Reads as' column together with the numbers on "
                    "the Relationships tab."
                )

    with tab_rel:
        st.caption("Pick any two columns; the app chooses a suitable test for their types.")
        left, right = st.columns(2)
        first = left.selectbox("First column", list(df.columns), key="rel_x")
        second = right.selectbox("Second column", list(df.columns), index=min(1, len(df.columns) - 1), key="rel_y")
        if st.button("Analyse relationship"):
            result = relationship_summary(df, first, second)
            st.write({k: v for k, v in result.items() if k != "group_means" and k != "crosstab"})
            if "group_means" in result:
                st.dataframe(result["group_means"], width="stretch")
            if "crosstab" in result:
                st.write("**Cross-tabulation (row %)**")
                st.dataframe(crosstab_table(df, first, second), width="stretch")
