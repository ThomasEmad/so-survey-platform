"""Dataset overview and descriptive statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import memory_usage_mb, missing_cells


def overview(df: pd.DataFrame, profile: pd.DataFrame) -> dict:
    """Headline numbers for the dashboard."""
    total_cells = df.shape[0] * df.shape[1]
    missing = missing_cells(df)
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": int((profile["Detected role"] == "numeric").sum()),
        "categorical_columns": int(
            profile["Detected role"].isin(["categorical", "range label", "boolean"]).sum()
        ),
        "multi_select_columns": int((profile["Detected role"] == "multi-select").sum()),
        "identifier_columns": int((profile["Detected role"] == "identifier").sum()),
        "datetime_columns": int((profile["Detected role"] == "datetime").sum()),
        "missing_cells": missing,
        "missing_pct": round(missing / total_cells * 100, 2) if total_cells else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": memory_usage_mb(df),
        "complete_rows": int(df.dropna().shape[0]),
    }


def head_tail(df: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    return df.head(n), df.tail(n)


def numeric_summary(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Mean, median, mode, standard deviation, min and max per numeric column."""
    columns = columns if columns is not None else df.select_dtypes("number").columns.tolist()
    rows = []
    for col in columns:
        series = df[col].dropna()
        if series.empty:
            continue
        mode = series.mode()
        rows.append(
            {
                "Column": col,
                "Count": int(series.count()),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Mode": round(float(mode.iloc[0]), 4) if not mode.empty else np.nan,
                "Std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
                "Min": round(float(series.min()), 4),
                "Q1": round(float(series.quantile(0.25)), 4),
                "Q3": round(float(series.quantile(0.75)), 4),
                "Max": round(float(series.max()), 4),
                "Skew": round(float(series.skew()), 4) if len(series) > 2 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Missing values per column, worst first."""
    total = len(df)
    table = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Non-null": df.notna().sum().values,
        }
    )
    table["Complete %"] = (100 - table["Missing %"]).round(2)
    return table.sort_values("Missing", ascending=False).reset_index(drop=True)


def dtypes_table(profile: pd.DataFrame) -> pd.DataFrame:
    return profile[["Column", "Dtype", "Detected role", "Unique", "Sample values"]].copy()


def categorical_summary(
    df: pd.DataFrame, columns: list[str], top_n: int = 10
) -> pd.DataFrame:
    """Most frequent values of each categorical column, as one tidy table."""
    rows = []
    for col in columns:
        counts = df[col].dropna().astype(str).value_counts().head(top_n)
        for value, count in counts.items():
            rows.append(
                {
                    "Column": col,
                    "Value": value,
                    "Count": int(count),
                    "Share %": round(count / max(df[col].notna().sum(), 1) * 100, 2),
                }
            )
    return pd.DataFrame(rows)
