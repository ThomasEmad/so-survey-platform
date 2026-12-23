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
    st.session_state["dataset_name"] = filename
    st.session_state["load_warnings"] = result.warnings + type_log
    st.session_state["cleaning_log"] = []
    st.session_state["quality_raw"] = None
    st.session_state["quality_clean"] = None
    st.session_state["figures"] = {}
    st.session_state["answers"] = []


def reset_cleaning() -> None:
    """Go back to the raw data, discarding the cleaning result."""
    st.session_state["df_clean"] = None
    st.session_state["cleaning_log"] = []


def sidebar_upload() -> None:
    """The uploader and sheet picker that every page depends on."""
    st.sidebar.header("Dataset")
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


def load_demo() -> None:
    """Load the bundled Stack Overflow sample so the app opens with data."""
    import os

    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "so_survey_2026.csv")
    if os.path.exists(path):
        with open(path, "rb") as handle:
            load_into_state(handle.read(), "so_survey_2026.csv")


def columns_for(role: str, df: pd.DataFrame | None = None) -> list[str]:
    df = df if df is not None else current_df()
    if df is None:
        return []
    return analyse_columns(df)[role]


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
