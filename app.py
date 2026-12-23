"""Automated Data Analysis & Visualization Platform.

Run with:
    streamlit run app.py

The file is deliberately short: it only decides which section to draw. All the
work lives in the `src` package.
"""
from __future__ import annotations

import streamlit as st

from src.config import APP_NAME, APP_SUBTITLE, SECTIONS
from src.ui import auto_run_block, current_df, has_data, init_state, load_demo, sidebar_upload


def _requested_section() -> str | None:
    """Allow deep links such as ?section=Data%20Cleaning."""
    try:
        value = st.query_params.get("section")
    except Exception:  # noqa: BLE001 - older Streamlit versions
        return None
    return value if value in SECTIONS else None
from src.views import (
    cleaning_view,
    dashboard,
    eda_view,
    explorer,
    export_view,
    modeling_view,
    preprocessing_view,
    visualization,
)

VIEWS = {
    "Dashboard": dashboard.render,
    "Data Explorer": explorer.render,
    "Data Cleaning": cleaning_view.render,
    "Exploratory Analysis": eda_view.render,
    "Visualization": visualization.render,
    "Preprocessing": preprocessing_view.render,
    "Modelling (extra)": modeling_view.render,
    "Export & Download": export_view.render,
}


def welcome_screen() -> None:
    """Shown until a dataset is loaded."""
    st.title(APP_NAME)
    st.subheader(APP_SUBTITLE)
    st.write(
        "Upload a CSV or Excel file in the sidebar, or start with the bundled "
        "Stack Overflow Developer Survey sample. The application analyses whatever "
        "it is given: it does not assume any column names."
    )
    if st.button("Load the bundled Stack Overflow dataset", type="primary"):
        load_demo()
        st.rerun()
    st.caption(
        "After loading, the first control on the page runs the whole recommended pipeline "
        "on the file with one press."
    )
    st.caption(
        "Other bundled datasets are in the sidebar: tips, penguins and flights. "
        "They share no column with the survey, which is the quickest way to show "
        "that the application does not depend on any particular dataset."
    )

    st.markdown(
        """
        **What the application does**

        1. **Dataset overview** - dimensions, column names and types, first and last rows,
           numeric and categorical columns, descriptive statistics.
        2. **Data cleaning** - missing values with several strategies, duplicate removal,
           type conversion, IQR outliers, every operation chosen by the user.
        3. **Exploratory analysis** - mean, median, mode, standard deviation, minimum,
           maximum, frequency distributions, group-by aggregation, correlation and the
           relationship between two chosen columns.
        4. **Visualization** - histogram, bar, pie, box, scatter, line and correlation
           heatmap, with the columns and the chart type chosen by the user.
        5. **Preprocessing** - missing handling, label encoding, one-hot encoding,
           StandardScaler and MinMaxScaler.
        6. **Export** - cleaned dataset as CSV or Excel, a PDF analysis report and the
           generated charts.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_NAME,
        page_icon="chart_with_upwards_trend",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()

    st.sidebar.title("Analysis Platform")
    sidebar_upload()

    # ?demo=1 opens the bundled dataset straight away, which is convenient for a
    # demonstration and for linking to a specific section.
    if not has_data() and st.query_params.get("demo"):
        load_demo()

    if not has_data():
        welcome_screen()
        return

    requested = _requested_section()
    section = st.sidebar.radio(
        "Section", SECTIONS, index=SECTIONS.index(requested) if requested else 0
    )
    st.sidebar.divider()
    st.sidebar.caption(
        "Every section works on the loaded file. Clean the data first if you want the "
        "later sections to use the cleaned version."
    )

    auto_run_block()

    df = current_df()
    try:
        VIEWS[section](df)
    except Exception as exc:  # noqa: BLE001 - a bad dataset must not kill the app
        st.error(
            "This section could not finish on the current data. The error is shown below "
            "so it can be reported instead of guessed at."
        )
        st.write(f"**{type(exc).__name__}:** {exc}")
        with st.expander("Full details"):
            st.exception(exc)
        st.info(
            "Try another column selection, or go back to Data Cleaning and remove the "
            "column that caused it."
        )


if __name__ == "__main__":
    main()
