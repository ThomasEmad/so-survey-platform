"""Data preprocessing for modelling: encoding and scaling.

The functions return the transformed frame plus an explanation dictionary, so the
Preprocessing page can show the user exactly which column became which feature.
"""
from __future__ import annotations

import pandas as pd

from .config import MAX_CATEGORICAL_CARDINALITY


def label_encode(
    df: pd.DataFrame, columns: list[str]
) -> tuple[pd.DataFrame, dict]:
    """Replace each category with an integer code.

    The mapping is alphabetical and therefore arbitrary: it is suitable for tree
    models, not for linear models that would read the codes as sizes.
    """
    out = df.copy()
    mappings: dict[str, dict] = {}
    for col in columns:
        if col not in out.columns:
            continue
        values = out[col].astype(str).where(out[col].notna())
        categories = sorted(values.dropna().unique())
        mapping = {category: index for index, category in enumerate(categories)}
        out[f"{col}_encoded"] = values.map(mapping).astype("Float64")
        mappings[col] = mapping
    return out, mappings


def one_hot_encode(
    df: pd.DataFrame, columns: list[str], max_cardinality: int = MAX_CATEGORICAL_CARDINALITY
) -> tuple[pd.DataFrame, list[str]]:
    """Create one 0/1 column per category, dropping the original column."""
    out = df.copy()
    created: list[str] = []
    for col in columns:
        if col not in out.columns:
            continue
        values = out[col].astype(str).where(out[col].notna())
        if values.nunique() > max_cardinality:
            continue  # too many categories: encoding would explode the table
        dummies = pd.get_dummies(values, prefix=col, dummy_na=False, dtype=int)
        out = pd.concat([out.drop(columns=[col]), dummies], axis=1)
        created.extend(dummies.columns.tolist())
    return out, created


def scale_column(series: pd.Series, method: str = "standard") -> pd.Series:
    """Scale one numeric column.

    standard: (x - mean) / std
    minmax:   (x - min) / (max - min)
    """
    values = pd.to_numeric(series, errors="coerce")
    if method == "standard":
        std = values.std()
        if std == 0 or pd.isna(std):
            return values - values.mean()
        return (values - values.mean()) / std
    if method == "minmax":
        low, high = values.min(), values.max()
        if high == low:
            return values - low
        return (values - low) / (high - low)
    raise ValueError(f"Unknown scaling method: {method}")


def scale_columns(
    df: pd.DataFrame, columns: list[str], method: str = "standard"
) -> tuple[pd.DataFrame, dict]:
    """Scale several numeric columns, keeping the parameters for the record."""
    out = df.copy()
    params: dict[str, dict] = {}
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        series = out[col]
        params[col] = {
            "mean": round(float(series.mean()), 4) if series.notna().any() else None,
            "std": round(float(series.std()), 4) if series.notna().any() else None,
            "min": round(float(series.min()), 4) if series.notna().any() else None,
            "max": round(float(series.max()), 4) if series.notna().any() else None,
        }
        out[f"{col}_{method}_scaled"] = scale_column(series, method).round(6)
    return out, params


def build_feature_matrix(
    df: pd.DataFrame,
    numeric_columns: list[str],
    label_columns: list[str],
    onehot_columns: list[str],
    scaling: str = "none",
    keep_original: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Compose encoding and scaling into one feature table.

    Returns the feature table and a summary the UI can print: how many features
    were produced and by which step.
    """
    working = df.copy()
    steps: dict = {"start_columns": len(df.columns)}

    if label_columns:
        working, label_map = label_encode(working, label_columns)
        steps["label_encoded"] = label_map
    if onehot_columns:
        working, created = one_hot_encode(working, onehot_columns)
        steps["one_hot_created"] = created

    numeric_to_scale = [c for c in numeric_columns if c in working.columns]
    if scaling in ("standard", "minmax") and numeric_to_scale:
        working, params = scale_columns(working, numeric_to_scale, scaling)
        steps["scaled"] = params

    feature_columns = [
        c
        for c in working.columns
        if pd.api.types.is_numeric_dtype(working[c]) and working[c].notna().any()
    ]
    steps["end_columns"] = len(working.columns)
    steps["feature_columns"] = feature_columns

    if keep_original:
        return working, steps
    return working[feature_columns].copy(), steps
