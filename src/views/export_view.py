"""Export: cleaned data, report, charts and quality tables."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..data_loader import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from ..profiling import missing_table, numeric_summary
from ..quality import build_quality_report
from ..report import build_figures_zip, build_pdf_report
from ..schema import analyse_columns


def render(df: pd.DataFrame) -> None:
    from ..ui import data_version

    st.header("Export & Download")
    version = data_version()
    blank = int(df.isna().sum().sum())
    st.caption(
        "Everything produced in this session can be downloaded here. Every file below is built "
        f"from the data as it stands right now: {len(df):,} rows x {df.shape[1]} columns, "
        f"{blank:,} blank cells. The version stamp ({version}) changes whenever the data does, so "
        "a download can never hand you an older frame."
    )
    profile = analyse_columns(df)

    st.subheader("1. The dataset")
    left, right = st.columns(2)
    left.download_button(
        "Download as CSV",
        data=dataframe_to_csv_bytes(df),
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        type="primary",
        key=f"download_csv_v{version}",
    )
    right.download_button(
        "Download as Excel",
        data=dataframe_to_excel_bytes(df),
        file_name="cleaned_dataset.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"download_excel_v{version}",
    )
    st.caption(
        f"The file holds {len(df):,} rows x {df.shape[1]} columns and {blank:,} blank cells — "
        "the same numbers you see on the Dashboard, because both read the same frame."
    )

    st.subheader("2. Analysis workbook (Excel, several sheets)")
    st.caption(
        "One workbook with the cleaned data, the quality tables, the statistics and the "
        "imputation plan on separate sheets, so the numbers can be checked sheet by sheet."
    )
    if st.button("Build the workbook"):
        import io as _io

        from ..imputation import build_imputation_plan
        from ..profiling import missing_table as _missing

        buffer = _io.BytesIO()
        with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
            df.to_excel(writer, index=False, sheet_name="Cleaned data")
            _missing(df).to_excel(writer, index=False, sheet_name="Missing values")
            numeric_summary(df, profile["numeric"]).to_excel(
                writer, index=False, sheet_name="Statistics"
            )
            plan_table = build_imputation_plan(df, profile["profile"])
            (plan_table if not plan_table.empty else pd.DataFrame({"note": ["no missing values"]})).to_excel(
                writer, index=False, sheet_name="Imputation plan"
            )
            log = st.session_state.get("cleaning_log") or []
            (pd.DataFrame(log) if log else pd.DataFrame({"note": ["no cleaning applied"]})).to_excel(
                writer, index=False, sheet_name="Cleaning log"
            )
            profile["profile"].to_excel(writer, index=False, sheet_name="Column roles")
        st.session_state["workbook"] = buffer.getvalue()
        st.session_state["workbook_version"] = version
        st.success("Workbook built.")
    if st.session_state.get("workbook") and st.session_state.get("workbook_version") == version:
        st.download_button(
            "Download the workbook (.xlsx)",
            data=st.session_state["workbook"],
            file_name="analysis_workbook.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            key=f"download_workbook_v{version}",
        )

    st.subheader("3. Analysis report (PDF)")
    st.caption(
        "One PDF containing the overview, the quality findings, the statistics and the "
        "charts that were generated in this session."
    )
    if st.button("Generate PDF report"):
        if st.session_state.get("quality_raw") is None:
            st.session_state["quality_raw"] = build_quality_report(
                df, profile["profile"],
                {
                    "rows": len(df), "columns": df.shape[1],
                    "numeric_columns": len(profile["numeric"]),
                    "categorical_columns": len(profile["categorical"]),
                    "multi_select_columns": len(profile["multi_select"]),
                    "identifier_columns": len(profile["ids"]),
                    "datetime_columns": len(profile["datetime"]),
                    "missing_cells": int(df.isna().sum().sum()),
                    "missing_pct": round(float(df.isna().mean().mean() * 100), 2),
                    "duplicate_rows": int(df.duplicated().sum()),
                    "memory_mb": 0.0,
                    "complete_rows": int(df.dropna().shape[0]),
                },
            )
        quality = st.session_state["quality_raw"]
        top_categories = {
            column: df[column]
            for column in profile["categorical"][:3]
        }
        correlation = None
        if len(profile["numeric"]) >= 2:
            from ..eda import correlation_matrix
            correlation = correlation_matrix(df, profile["numeric"][:10])

        pdf = build_pdf_report(
            dataset_name=st.session_state.get("dataset_name", "dataset"),
            overview=quality["overview"],
            quality=quality,
            numeric_summary=numeric_summary(df, profile["numeric"]),
            missing_table=missing_table(df),
            dtypes=profile["profile"][["Column", "Dtype", "Detected role", "Unique"]],
            top_categories=top_categories,
            cleaning_log=st.session_state.get("cleaning_log"),
            correlation=correlation,
            answers=st.session_state.get("answers") or None,
        )
        st.session_state["report_pdf"] = pdf
        st.session_state["report_version"] = version
        st.success(f"Report generated ({len(pdf) // 1024} KB).")

    if st.session_state.get("report_pdf") and st.session_state.get("report_version") == version:
        st.download_button(
            "Download the PDF report",
            data=st.session_state["report_pdf"],
            file_name="analysis_report.pdf",
            mime="application/pdf",
            type="primary",
            key=f"download_report_v{version}",
        )
    elif st.session_state.get("report_pdf"):
        st.info("The data changed since that report was built — press Generate again to refresh it.")

    st.subheader("4. Charts")
    figures = st.session_state.get("figures") or {}
    if figures:
        st.write(f"{len(figures)} chart(s) were generated on the Visualization page.")
        st.download_button(
            "Download all charts (ZIP of HTML files)",
            data=build_figures_zip(figures),
            file_name="charts.zip",
            mime="application/zip",
            key=f"download_charts_v{version}",
        )
    else:
        st.info("No charts yet. Generate some on the Visualization page first.")

    st.subheader("5. Quality tables")
    quality = st.session_state.get("quality_raw")
    if quality:
        for name, table in [
            ("Missing values", quality["missing"]),
            ("Anomalies", quality["anomalies"]),
            ("Outliers", quality["outliers"]),
            ("Formatting", quality["formatting"]),
        ]:
            if isinstance(table, pd.DataFrame) and not table.empty:
                st.download_button(
                    f"Download {name.lower()} (CSV)",
                    data=table.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"{name.lower().replace(' ', '_')}.csv",
                    mime="text/csv",
                )
