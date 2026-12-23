"""Modelling — an extra, clearly marked, on top of the analysis platform.

The brief asks for analysis, cleaning, preprocessing and visualisation; it does
not ask for a model. This module exists for one reason: to show that the
preprocessing step produces a table a model can actually learn from, and to give
the discussion something concrete to look at. It is deliberately small, and the
page that uses it says so.

Everything is built as a scikit-learn Pipeline, so the imputation, the encoding
and the scaling are fitted on the training rows only — the mistake that inflates
most student projects.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_CATEGORICAL_FOR_MODEL = 40


def suggest_target(df: pd.DataFrame, profile: pd.DataFrame) -> str | None:
    """Guess a sensible target: a low-cardinality column that is not an id."""
    candidates = []
    for _, row in profile.iterrows():
        column, role = row["Column"], row["Detected role"]
        if role in ("identifier", "multi-select", "free text"):
            continue
        if row["Unique"] <= 10 and row["Missing"] < len(df) * 0.3:
            candidates.append((column, row["Unique"]))
    if not candidates:
        return None
    # Prefer a binary column, then the one with the fewest distinct values.
    candidates.sort(key=lambda item: (abs(item[1] - 2), item[1]))
    return candidates[0][0]


def detect_task(series: pd.Series) -> str:
    """classification or regression, from the target's own values."""
    values = series.dropna()
    if not pd.api.types.is_numeric_dtype(values):
        return "classification"
    if values.nunique() <= 10:
        return "classification"
    return "regression"


def build_preprocessor(
    X: pd.DataFrame, numeric_columns: list[str], categorical_columns: list[str]
) -> ColumnTransformer:
    """Impute, encode and scale — fitted inside the pipeline, never before the split."""
    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_columns),
            ("cat", categorical_pipe, categorical_columns),
        ],
        remainder="drop",
    )


def _usable_columns(df: pd.DataFrame, target: str, profile: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric, categorical = [], []
    for _, row in profile.iterrows():
        column, role = row["Column"], row["Detected role"]
        if column == target or role in ("identifier", "multi-select", "free text", "datetime"):
            continue
        if role == "numeric":
            numeric.append(column)
        elif row["Unique"] <= MAX_CATEGORICAL_FOR_MODEL:
            categorical.append(column)
    return numeric, categorical


def train_and_compare(
    df: pd.DataFrame,
    target: str,
    profile: pd.DataFrame,
    features: list[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict:
    """Train two models and report honest test-set numbers.

    Returns a dictionary the page can render: the metrics table, the best
    pipeline, the held-out rows, and the curves for plotting.
    """
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in the data.")

    working = df.dropna(subset=[target]).copy()
    if len(working) < 40:
        raise ValueError("Not enough rows with a known target to train anything meaningful.")

    numeric, categorical = _usable_columns(working, target, profile)
    if features:
        numeric = [c for c in numeric if c in features]
        categorical = [c for c in categorical if c in features]
    if not numeric and not categorical:
        raise ValueError("No usable feature columns for this target.")

    task = detect_task(working[target])
    y = working[target]
    if task == "classification":
        y = y.astype(str) if not pd.api.types.is_numeric_dtype(y) else y.astype(int)
        if y.nunique() < 2:
            raise ValueError("The target has only one value, so there is nothing to predict.")

    X = working[numeric + categorical]

    stratify = y if task == "classification" and y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if task == "classification":
        models = {
            "Logistic regression": LogisticRegression(max_iter=1000),
            "Random forest": RandomForestClassifier(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
        }
    else:
        models = {
            "Ridge regression": Ridge(alpha=1.0),
            "Random forest": RandomForestRegressor(
                n_estimators=200, random_state=random_state, n_jobs=-1
            ),
        }

    rows, fitted = [], {}
    for name, estimator in models.items():
        pipeline = Pipeline(
            [("prepare", build_preprocessor(X, numeric, categorical)), ("model", estimator)]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        entry = {"Model": name}
        if task == "classification":
            entry.update(
                {
                    "Accuracy": round(float(accuracy_score(y_test, predictions)), 3),
                    "Precision": round(
                        float(precision_score(y_test, predictions, average="weighted", zero_division=0)), 3
                    ),
                    "Recall": round(
                        float(recall_score(y_test, predictions, average="weighted", zero_division=0)), 3
                    ),
                    "F1": round(
                        float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 3
                    ),
                }
            )
            try:
                proba = pipeline.predict_proba(X_test)
                if proba.shape[1] == 2:
                    entry["ROC AUC"] = round(float(roc_auc_score(
                        (y_test == pipeline.classes_[1]).astype(int), proba[:, 1])), 3)
            except Exception:  # noqa: BLE001 - not every model exposes probabilities
                pass
        else:
            entry.update(
                {
                    "RMSE": round(float(np.sqrt(((y_test - predictions) ** 2).mean())), 3),
                    "MAE": round(float(mean_absolute_error(y_test, predictions)), 3),
                    "R2": round(float(r2_score(y_test, predictions)), 3),
                }
            )
        rows.append(entry)
        fitted[name] = pipeline

    metrics = pd.DataFrame(rows)
    key = "Accuracy" if task == "classification" else "R2"
    best_name = metrics.sort_values(key, ascending=False).iloc[0]["Model"]
    best = fitted[best_name]

    result = {
        "task": task,
        "target": target,
        "metrics": metrics,
        "best_name": best_name,
        "best_model": best,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features_used": numeric + categorical,
        "numeric": numeric,
        "categorical": categorical,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": best.predict(X_test),
        "classes": list(getattr(best.named_steps["model"], "classes_", [])),
    }

    if task == "classification":
        result["confusion"] = confusion_matrix(y_test, result["predictions"], labels=result["classes"])
        try:
            proba = best.predict_proba(X_test)
            if proba.shape[1] == 2:
                binary_truth = (y_test == result["classes"][1]).astype(int)
                fpr, tpr, _ = roc_curve(binary_truth, proba[:, 1])
                result["roc"] = {"fpr": fpr, "tpr": tpr, "auc": roc_auc_score(binary_truth, proba[:, 1])}
        except Exception:  # noqa: BLE001
            pass

    result["importance"] = feature_importance(best, numeric, categorical)
    return result


def feature_importance(pipeline: Pipeline, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Read the importances (or the coefficients) back out of the fitted pipeline."""
    model = pipeline.named_steps["model"]
    try:
        names = list(pipeline.named_steps["prepare"].get_feature_names_out())
    except Exception:  # noqa: BLE001
        names = numeric + categorical

    values = None
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        values = coef[0] if getattr(coef, "ndim", 1) > 1 else coef

    if values is None or len(values) != len(names):
        return pd.DataFrame(columns=["Feature", "Weight"])

    table = pd.DataFrame({"Feature": names, "Weight": np.round(values, 4)})
    table["Feature"] = (
        table["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    table["Absolute"] = table["Weight"].abs()
    return table.sort_values("Absolute", ascending=False).drop(columns="Absolute").head(15).reset_index(drop=True)


def model_bytes(pipeline: Pipeline) -> bytes:
    """Serialise the fitted pipeline so it can be downloaded and reused."""
    import io

    import joblib

    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getvalue()
