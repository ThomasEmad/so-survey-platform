"""Data Cleaning: build a cleaning plan, apply it, read the log."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..cleaning import CleaningPlan, apply_cleaning
from ..config import DEFAULT_UNKNOWN_MARKERS
from ..profiling import overview
from ..quality import (
    build_quality_report,
    duplicate_report,
    formatting_report,
    iqr_outlier_table,
    mixed_format_report,
    numeric_anomaly_report,
)
from ..schema import analyse_columns


def _plan_controls(df: pd.DataFrame, profile: pd.DataFrame) -> CleaningPlan:
    """Draw every control and return the plan the user built."""
    plan = CleaningPlan()
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    id_columns = profile.loc[profile["Detected role"] == "identifier", "Column"].tolist()
    multi_columns = profile.loc[profile["Detected role"] == "multi-select", "Column"].tolist()
    text_columns = [
        c for c in df.columns
        if df[c].dtype == object and c not in id_columns and c not in multi_columns
    ]

    with st.expander("1. Columns to drop", expanded=False):
        plan.drop_columns = st.multiselect("Drop these columns", list(df.columns), key="drop_cols")

    with st.expander("2. Text formatting", expanded=True):
        plan.normalise_text = st.checkbox(
            "Strip spaces and unify letter case in text columns", value=True, key="norm_text"
        )
        plan.case_mode = st.selectbox(
            "Letter case",
            ["canonical", "lower", "upper", "keep"],
            help=(
                "canonical keeps the most frequent spelling in the column, so "
                "'EMPLOYED ' and ' employed ' both become 'Employed'."
            ),
            key="case_mode",
        )
        if text_columns:
            preview = formatting_report(df, text_columns)
            st.dataframe(preview, width="stretch", height=200)

    with st.expander("3. Missing-value markers", expanded=False):
        markers = st.text_input(
            "Values that mean 'no answer' (comma separated)",
            value=", ".join(st.session_state.get("unknown_markers", DEFAULT_UNKNOWN_MARKERS)),
            key="marker_input",
        )
        plan.unknown_markers = [m.strip() for m in markers.split(",") if m.strip()]
        st.caption(
            "These are converted to real missing values. Genuine survey options such as "
            "'Prefer not to say' should stay in the list only if you treat them as no answer."
        )
        plan.repair_junk = st.checkbox(
            "Also repair placeholder junk ('?', '-', '#N/A')", value=True, key="repair_junk"
        )

    with st.expander("4. Data types", expanded=False):
        plan.auto_convert_types = st.checkbox(
            "Convert text columns that hold numbers or dates", value=True, key="auto_types"
        )
        convert_cols = st.multiselect("Force these columns to another type", list(df.columns), key="conv_cols")
        target = st.selectbox("Target type", ["numeric", "datetime", "category", "text", "boolean"], key="conv_target")
        if convert_cols:
            plan.convert_columns = {c: target for c in convert_cols}

    with st.expander("5. Implausible values", expanded=False):
        st.caption(
            "Set a plausible range for a numeric column; values outside it become missing "
            "instead of skewing the average."
        )
        rule_col = st.selectbox("Column", ["(none)"] + numeric, key="rule_col")
        if rule_col != "(none)":
            low = st.number_input("Minimum allowed", value=float(df[rule_col].min()), key="rule_low")
            high = st.number_input("Maximum allowed", value=float(df[rule_col].max()), key="rule_high")
            if st.checkbox("Apply this range", value=True, key="rule_on"):
                plan.domain_rules = {rule_col: (low, high)}

        anomalies = numeric_anomaly_report(df)
        if not anomalies.empty:
            st.dataframe(anomalies, width="stretch", height=200)

        mixed = mixed_format_report(df)
        if not mixed.empty:
            st.write("**Values that break their column's format**")
            st.dataframe(mixed, width="stretch", height=160)

    with st.expander("6. Duplicates", expanded=True):
        dups = duplicate_report(df, id_columns)
        st.write(
            f"Exact duplicate rows: **{dups['exact_count']}** - "
            f"near duplicates on every non-id column: **{dups['near_count']}**"
        )
        plan.drop_duplicates = st.checkbox("Remove exact duplicate rows", value=True, key="drop_dups")

    with st.expander("7. Rows with too much missing data", expanded=False):
        use_threshold = st.checkbox("Drop rows above a missing-data limit", value=False, key="use_thr")
        if use_threshold:
            plan.drop_rows_missing_pct = st.slider("Maximum missing % per row", 0, 100, 70, key="thr")

    with st.expander("8. Missing-value handling", expanded=True):
        strategy = st.selectbox(
            "Strategy",
            ["none", "mean", "median", "mode", "constant", "forward fill", "backward fill", "zero", "drop rows"],
            key="impute_strategy",
        )
        impute_cols = st.multiselect("Apply to columns", list(df.columns), key="impute_cols")
        constant = st.text_input("Constant value (for the constant strategy)", value="Unknown", key="impute_const")
        if impute_cols and strategy != "none":
            plan.impute = {c: strategy for c in impute_cols}
            plan.impute_values = {c: constant for c in impute_cols}
        st.caption(
            "Mean and median only apply to numeric columns. 'drop rows' removes the row "
            "instead of filling it."
        )

    with st.expander("8b. Automatic imputation (every column, with a reason)", expanded=False):
        st.caption(
            "Every column gets a method chosen from its own statistics, and the run ends with no "
            "blank cells: median or mean for numbers (median when the column is skewed), the most "
            "common value for a categorical column with little missing data, and an explicit "
            "'Not stated' label for a multi-select list or a column too empty to estimate. A label "
            "is not a guess at the value — it keeps the non-answer visible as its own group."
        )
        from ..imputation import METHOD_CHOICES, build_imputation_plan, plan_summary, rebuild_plan_reasons

        auto_plan = build_imputation_plan(df, profile)
        if auto_plan.empty:
            st.info("No missing values in this dataset.")
        else:
            st.write(
                "These defaults are already filled in and Apply runs them, so doing nothing is a "
                "valid path. Change any method and the reason and the fill value follow your choice; "
                "Apply uses exactly what is on screen."
            )
            editable = auto_plan[["Column", "Type", "Missing", "Missing %", "Method", "Fill type", "Fill value"]].copy()
            # One text column, or the table mixes floats and strings and the grid fails to render.
            editable["Fill value"] = editable["Fill value"].astype(str)
            edited = st.data_editor(
                editable,
                width="stretch",
                height=320,
                hide_index=True,
                disabled=["Column", "Type", "Missing", "Missing %", "Fill type"],
                column_config={
                    "Method": st.column_config.SelectboxColumn(
                        "Method", options=METHOD_CHOICES, required=True,
                        help="The recommendation is the default; change it and the reason follows.",
                    ),
                },
                key="imputation_editor",
            )
            edited = rebuild_plan_reasons(df, edited)
            edited["Fill value"] = edited["Fill value"].astype(str)
            st.write("**Chosen method and reason** — this is exactly what Apply will do:")
            st.dataframe(edited[["Column", "Method", "Fill type", "Fill value", "Why"]],
                         width="stretch", height=260)
            summary = plan_summary(edited)
            st.write(
                f"{summary['columns']} column(s) with missing values: "
                f"{summary['filled']} will be filled ({summary['cells_filled']:,} cells) — "
                f"{summary['estimate_columns']} by estimate, {summary['label_columns']} by a label — "
                f"{summary['left']} left blank on purpose."
            )
            plan.auto_impute = st.checkbox(
                "Apply this imputation plan (on by default — untick to keep the blanks)",
                value=True,
                key="auto_impute",
            )
            st.session_state["edited_imputation_plan"] = edited if plan.auto_impute else None

    with st.expander("9. Outliers (IQR method)", expanded=True):
        plan.outlier_action = st.selectbox(
            "Action", ["none", "flag", "drop", "clip"], key="out_action",
            help="flag adds a 0/1 column, drop removes the row, clip caps the value at the fence.",
        )
        plan.outlier_columns = st.multiselect("Columns", numeric, key="out_cols")
        plan.outlier_factor = st.slider("IQR factor", 0.5, 3.0, 1.5, 0.1, key="out_factor")
        outliers = iqr_outlier_table(df, numeric, plan.outlier_factor)
        if not outliers.empty:
            st.dataframe(outliers, width="stretch", height=200)

    return plan


def render(df: pd.DataFrame) -> None:
    st.header("Data Cleaning")
    st.caption(
        "Choose the operations, apply them once, and read the log: every step reports how "
        "many rows and cells it changed."
    )
    profile = analyse_columns(df)["profile"]
    plan = _plan_controls(df, profile)

    if st.button("Apply cleaning", type="primary"):
        with st.spinner("Cleaning..."):
            cleaned, log = apply_cleaning(df, plan, profile)
        st.session_state["df_clean"] = cleaned
        from ..ui import bump_data_version

        bump_data_version()
        st.session_state["cleaning_log"] = log
        st.session_state["quality_clean"] = None
        st.session_state["quality_raw"] = None
        st.success(
            f"Cleaning finished: {len(df):,} rows -> {len(cleaned):,} rows, "
            f"{df.shape[1]} -> {cleaned.shape[1]} columns."
        )

    log = st.session_state.get("cleaning_log") or []
    if log:
        st.subheader("Cleaning log")
        st.dataframe(pd.DataFrame(log), width="stretch")
        cleaned = st.session_state.get("df_clean")
        if cleaned is not None:
            st.subheader("Before and after")
            left, right = st.columns(2)
            with left:
                st.write("**Before**")
                st.write(overview(df, analyse_columns(df)["profile"]))
            with right:
                st.write("**After**")
                st.write(overview(cleaned, analyse_columns(cleaned)["profile"]))
            st.dataframe(cleaned.head(20), width="stretch")
