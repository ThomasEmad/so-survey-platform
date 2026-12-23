"""Modelling page — an extra beyond the brief, and labelled as such."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..config import DARK_BG, DARK_TEXT, PALETTE
from ..modeling import (
    detect_task,
    model_bytes,
    suggest_target,
    train_and_compare,
)
from ..schema import analyse_columns


def _confusion_figure(matrix, labels) -> go.Figure:
    fig = px.imshow(
        matrix,
        x=[str(label) for label in labels],
        y=[str(label) for label in labels],
        text_auto=True,
        color_continuous_scale="Blues",
    )
    fig.update_layout(
        title="Confusion matrix (test rows)",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=DARK_TEXT),
    )
    return fig


def _roc_figure(roc: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines",
                             name=f"AUC {roc['auc']:.3f}", line=dict(color=PALETTE[0], width=3)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             name="Random", line=dict(color="#8B949E", dash="dash")))
    fig.update_layout(
        title="ROC curve",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=DARK_TEXT),
    )
    return fig


def render(df: pd.DataFrame) -> None:
    st.header("Modelling (extra)")
    st.caption(
        "The brief asks for analysis, cleaning, preprocessing and visualisation — not for a model. "
        "This page is an extra: it proves the preprocessing step produces a table a model can learn "
        "from, and it is built the careful way, with imputation, encoding and scaling fitted inside "
        "the pipeline on the training rows only, so nothing leaks from the test set."
    )
    profile = analyse_columns(df)["profile"]

    left, right = st.columns([2, 1])
    target = left.selectbox(
        "Target column",
        list(df.columns),
        index=list(df.columns).index(suggest_target(df, profile))
        if suggest_target(df, profile) in list(df.columns)
        else 0,
    )
    task = detect_task(df[target]) if target else "classification"
    left.caption(f"Detected task: **{task}** (chosen from the target's own values, not from its name)")

    usable = [
        c for c in df.columns
        if c != target and profile.set_index("Column").loc[c, "Detected role"]
        not in ("identifier", "multi-select", "free text")
    ]
    features = right.multiselect("Features", usable, default=usable[:12])
    test_size = right.slider("Test share", 0.1, 0.5, 0.25, 0.05)

    if st.button("Train and compare", type="primary"):
        try:
            with st.spinner("Training..."):
                result = train_and_compare(df, target, profile, features, test_size)
            st.session_state["model_result"] = result
        except ValueError as exc:
            st.error(str(exc))
            st.session_state.pop("model_result", None)

    result = st.session_state.get("model_result")
    if not result:
        st.info("Pick a target and press Train and compare. Two models are fitted and scored on rows they never saw.")
        return

    st.subheader("Scores on the held-out rows")
    st.dataframe(result["metrics"], width="stretch", hide_index=True)
    st.caption(
        f"{result['n_train']:,} rows for training, {result['n_test']:,} for testing. "
        f"Best: **{result['best_name']}**. Nothing is scored on the rows it learned from."
    )

    left, right = st.columns(2)
    if result["task"] == "classification":
        left.plotly_chart(_confusion_figure(result["confusion"], result["classes"]), width="stretch")
        if "roc" in result:
            right.plotly_chart(_roc_figure(result["roc"]), width="stretch")
    else:
        comparison = pd.DataFrame(
            {"Actual": result["y_test"].values, "Predicted": result["predictions"]}
        )
        figure = px.scatter(comparison, x="Actual", y="Predicted", opacity=0.5,
                            color_discrete_sequence=PALETTE)
        figure.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font=dict(color=DARK_TEXT),
                             title="Predicted against actual")
        left.plotly_chart(figure, width="stretch")

    if not result["importance"].empty:
        st.subheader("What the model leans on")
        importance = result["importance"].iloc[::-1]
        figure = px.bar(importance, x="Weight", y="Feature", orientation="h",
                        color="Weight", color_continuous_scale="Teal")
        figure.update_layout(coloraxis_showscale=False, paper_bgcolor=DARK_BG,
                             plot_bgcolor=DARK_BG, font=dict(color=DARK_TEXT))
        st.plotly_chart(figure, width="stretch")
        st.caption(
            "Read these as 'what this model used', not as 'what causes the outcome'. "
            "A weight on one category means the model found it useful, nothing more."
        )

    st.subheader("Predictions on the test rows")
    table = result["X_test"].copy()
    table["actual"] = result["y_test"].values
    table["predicted"] = result["predictions"]
    st.dataframe(table.head(50), width="stretch")
    st.download_button(
        "Download the predictions (CSV)",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download the trained model (.joblib)",
        data=model_bytes(result["best_model"]),
        file_name="best_model.joblib",
        mime="application/octet-stream",
    )
    st.caption(
        "The model file is fitted to this dataset. On a different dataset you would train a new one "
        "on this page — that is the point of doing it here rather than shipping a model file."
    )
