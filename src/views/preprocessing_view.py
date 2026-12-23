"""Preprocessing: encoding and scaling, with the resulting feature table."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..preprocessing import (
    build_feature_matrix,
    label_encode,
    one_hot_encode,
    scale_columns,
)
from ..schema import analyse_columns


def render(df: pd.DataFrame) -> None:
    st.header("Preprocessing")
    st.caption(
        "Turn the cleaned table into a numeric feature table: encode categories, scale "
        "measures. The preview shows exactly which columns were produced."
    )
    profile = analyse_columns(df)
    numeric, categorical = profile["numeric"], profile["categorical"]

    tab_label, tab_onehot, tab_scale, tab_build = st.tabs(
        ["Label encoding", "One-hot encoding", "Scaling", "Build feature table"]
    )

    with tab_label:
        columns = st.multiselect("Columns to label-encode", categorical, key="le_cols")
        if columns:
            encoded, mapping = label_encode(df, columns)
            new_columns = [c for c in encoded.columns if c.endswith("_encoded")]
            st.dataframe(encoded[columns + new_columns].head(20), width="stretch")
            for column, table in mapping.items():
                st.write(f"**{column}**")
                st.write(table)
            st.caption(
                "Codes are alphabetical, so they carry no order. Use them for tree models; "
                "for linear models prefer one-hot encoding."
            )
            st.download_button(
                "Download encoded table (CSV)",
                encoded.to_csv(index=False).encode("utf-8-sig"),
                file_name="label_encoded.csv",
                mime="text/csv",
            )

    with tab_onehot:
        columns = st.multiselect("Columns to one-hot encode", categorical, key="oh_cols")
        max_cardinality = st.slider("Maximum categories per column", 2, 100, 50, key="oh_max")
        if columns:
            encoded, created = one_hot_encode(df, columns, max_cardinality)
            st.write(f"{len(created)} indicator columns created.")
            st.dataframe(encoded.head(20), width="stretch")
            st.download_button(
                "Download one-hot table (CSV)",
                encoded.to_csv(index=False).encode("utf-8-sig"),
                file_name="one_hot_encoded.csv",
                mime="text/csv",
            )

    with tab_scale:
        columns = st.multiselect("Columns to scale", numeric, key="scale_cols")
        method = st.selectbox("Method", ["standard", "minmax"], key="scale_method")
        if columns:
            scaled, params = scale_columns(df, columns, method)
            new_columns = [c for c in scaled.columns if c.endswith("_scaled")]
            st.dataframe(scaled[columns + new_columns].head(20), width="stretch")
            st.write("**Parameters used**")
            st.write(params)
            st.caption(
                "StandardScaler gives mean 0 and standard deviation 1; MinMaxScaler "
                "squeezes the values into 0-1."
            )
            st.download_button(
                "Download scaled table (CSV)",
                scaled.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{method}_scaled.csv",
                mime="text/csv",
            )

    with tab_build:
        label_columns = st.multiselect("Label-encode", categorical, key="build_le")
        onehot_columns = st.multiselect("One-hot encode", categorical, key="build_oh")
        numeric_columns = st.multiselect("Scale", numeric, default=numeric[: min(5, len(numeric))], key="build_num")
        scaling = st.selectbox("Scaling method", ["none", "standard", "minmax"], key="build_scale")
        if st.button("Build feature table"):
            features, steps = build_feature_matrix(
                df, numeric_columns, label_columns, onehot_columns, scaling
            )
            st.write(
                f"{steps['start_columns']} original columns -> {features.shape[1]} numeric features."
            )
            st.dataframe(features.head(30), width="stretch")
            st.download_button(
                "Download feature table (CSV)",
                features.to_csv(index=False).encode("utf-8-sig"),
                file_name="features.csv",
                mime="text/csv",
            )
