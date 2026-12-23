"""Shared Streamlit helpers: session state, upload handling, small widgets."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .config import APP_NAME, DEFAULT_UNKNOWN_MARKERS
from .data_loader import LoadError, list_sheets, load_dataframe
from .schema import analyse_columns, auto_convert_types

STATE_DEFAULTS = {
    "df_raw": None,
    "df_clean": None,
    "dataset_name": "",
    "load_warnings": [],
    "cleaning_log": [],
    "quality_raw": None,
    "quality_clean": None,
    "figures": {},
    "answers": [],
    "sheets": [],
    "file_bytes": None,
}


def init_state() -> None:
    for key, value in STATE_DEFAULTS.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("unknown_markers", list(DEFAULT_UNKNOWN_MARKERS))


def data_version() -> int:
    """A counter that changes every time the working data changes.

    Download widgets and cached reports key off it, so nothing built from an
    earlier frame can be served after a clean, an imputation or a reset.
    """
    return int(st.session_state.get("data_version", 0))


def bump_data_version() -> int:
    st.session_state["data_version"] = data_version() + 1
    # Anything built from the old frame is now void.
    for key in ("workbook", "workbook_version", "report_pdf", "report_version"):
        st.session_state.pop(key, None)
    return st.session_state["data_version"]


def current_df() -> pd.DataFrame | None:
    """The frame every analysis page reads: cleaned data if present."""
    return st.session_state.get("df_clean") if st.session_state.get("df_clean") is not None else st.session_state.get("df_raw")


def has_data() -> bool:
    return current_df() is not None


def load_into_state(file_bytes: bytes, filename: str, sheet: str | None = None) -> None:
    """Load a file and reset everything derived from the previous dataset."""
    result = load_dataframe(file_bytes, filename, sheet)
    df, type_log = auto_convert_types(result.df)
    st.session_state["df_raw"] = df
    st.session_state["df_clean"] = None
    bump_data_version()
    st.session_state["dataset_name"] = filename
    st.session_state["load_warnings"] = result.warnings + type_log
    st.session_state["cleaning_log"] = []
    st.session_state["quality_raw"] = None
    st.session_state["quality_clean"] = None
    st.session_state["figures"] = {}
    st.session_state["answers"] = []
    st.session_state["auto_result"] = None


def reset_cleaning() -> None:
    """Go back to the raw data, discarding the cleaning result."""
    st.session_state["df_clean"] = None
    bump_data_version()
    st.session_state["cleaning_log"] = []


def sidebar_upload() -> None:
    """The uploader and sheet picker that every page depends on."""
    st.sidebar.header("Dataset")
    demo_choice = st.sidebar.selectbox("Bundled dataset", list(DEMO_DATASETS), key="demo_choice")
    if st.sidebar.button("Load the bundled dataset"):
        load_demo(demo_choice)
        st.rerun()
    uploaded = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "txt", "tsv", "xlsx", "xlsm", "xls"])
    if uploaded is not None:
        data = uploaded.getvalue()
        if data != st.session_state.get("file_bytes"):
            st.session_state["file_bytes"] = data
            st.session_state["sheets"] = list_sheets(data, uploaded.name)
            try:
                sheet = st.session_state["sheets"][0] if st.session_state["sheets"] else None
                load_into_state(data, uploaded.name, sheet)
                st.sidebar.success(f"Loaded {uploaded.name}")
            except LoadError as exc:
                st.sidebar.error(str(exc))

    if st.session_state.get("sheets") and st.session_state.get("file_bytes"):
        sheet = st.sidebar.selectbox(
            "Sheet", st.session_state["sheets"],
            index=0,
        )
        if st.sidebar.button("Reload sheet"):
            try:
                load_into_state(st.session_state["file_bytes"], st.session_state["dataset_name"], sheet)
                st.rerun()
            except LoadError as exc:
                st.sidebar.error(str(exc))

    if st.session_state.get("df_raw") is not None:
        df = current_df()
        st.sidebar.caption(
            f"{st.session_state['dataset_name']} - {df.shape[0]:,} rows x {df.shape[1]} columns"
        )
        if st.session_state.get("df_clean") is not None:
            st.sidebar.caption("Analysing the cleaned dataset.")
        else:
            st.sidebar.caption("Analysing the raw dataset.")
        if st.sidebar.button("Reset cleaning"):
            reset_cleaning()
            st.rerun()


DEMO_DATASETS = {
    "Stack Overflow Developer Survey 2026 (10,080 rows, 24 columns)": "so_survey_2026.csv",
    "Tips (244 rows, 7 columns)": "demo/tips.csv",
    "Palmer penguins (344 rows, 7 columns)": "demo/penguins.csv",
    "Flights (144 rows, 3 columns)": "demo/flights.csv",
}


def load_demo(name: str | None = None) -> None:
    """Load one of the bundled datasets.

    The point of the extra demos is to show, in front of an audience, that the
    same code handles a completely different table: three of these have nothing
    in common with the survey.
    """
    import os

    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
    filename = DEMO_DATASETS.get(name or "", "so_survey_2026.csv")
    path = os.path.join(data_dir, filename)
    if os.path.exists(path):
        with open(path, "rb") as handle:
            load_into_state(handle.read(), os.path.basename(filename))


def columns_for(role: str, df: pd.DataFrame | None = None) -> list[str]:
    df = df if df is not None else current_df()
    if df is None:
        return []
    return analyse_columns(df)[role]


def auto_run_block() -> None:
    """The one-click control: run the whole recommended pipeline on the loaded file."""
    from .auto_pipeline import run_auto_pipeline

    raw = st.session_state.get("df_raw")
    if raw is None:
        return

    box = st.container(border=True)
    with box:
        left, right = st.columns([2, 3])
        with left:
            pressed = st.button(
                "Run the full automatic pass",
                type="primary",
                help=(
                    "Detect the problems, clean them, apply the imputation plan and hand the "
                    "cleaned data to every other page. No choices needed."
                ),
            )
        with right:
            st.caption(
                "One press: detect what is wrong, fix it, fill what can be defended, and leave "
                "the rest missing with a reason. Every page after this reads the cleaned data."
            )
        if pressed:
            with st.spinner("Running the automatic pass..."):
                result = run_auto_pipeline(raw)
            st.session_state["df_clean"] = result["df"]
            bump_data_version()
            st.session_state["cleaning_log"] = result["log"]
            st.session_state["auto_result"] = result
            st.session_state["quality_raw"] = None
            st.session_state["quality_clean"] = None
            st.rerun()

        result = st.session_state.get("auto_result")
        if result and not result["summary"].get("failed"):
            summary = result["summary"]
            metrics = st.columns(4)
            metrics[0].metric("Rows", f"{summary['rows_after']:,}", f"-{summary['rows_removed']:,}")
            metrics[1].metric("Cells filled", f"{summary['cells_filled']:,}")
            metrics[2].metric("Columns imputed", summary["columns_filled"])
            metrics[3].metric("Left missing on purpose", summary["columns_left"])
            with st.expander("What the automatic pass did (full log)", expanded=False):
                st.dataframe(pd.DataFrame(result["log"]), width="stretch")
                if result["skipped"]:
                    st.write("**Left alone, with the reason**")
                    st.dataframe(pd.DataFrame(result["skipped"]), width="stretch")
        elif result and result["summary"].get("failed"):
            st.error("The automatic pass could not finish on this file. Nothing was changed.")
            st.dataframe(pd.DataFrame(result["log"]), width="stretch")


def metric_row(items: list[tuple[str, str]]) -> None:
    columns = st.columns(len(items))
    for column, (label, value) in zip(columns, items):
        column.metric(label, value)


def show_table(df: pd.DataFrame, height: int | None = None, caption: str | None = None) -> None:
    if df is None or df.empty:
        st.info("Nothing to show for this selection.")
        return
    if caption:
        st.caption(caption)
    st.dataframe(df, width="stretch", height=height)
