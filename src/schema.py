"""Automatic column-type detection.

The whole application is driven by the roles detected here: which columns can be
averaged, which can be counted, which are identifiers, which pack several choices
into one cell. No column name from any particular dataset appears in this file.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import (
    AUTO_DATETIME_MIN_SHARE,
    AUTO_NUMERIC_MIN_SHARE,
    ID_UNIQUE_RATIO,
    MAX_CATEGORICAL_CARDINALITY,
    MULTI_SELECT_MIN_SHARE,
    MULTI_SELECT_SEPARATOR,
)

ROLE_NUMERIC = "numeric"
ROLE_CATEGORICAL = "categorical"
ROLE_DATETIME = "datetime"
ROLE_ID = "identifier"
ROLE_TEXT = "free text"
ROLE_MULTI = "multi-select"
ROLE_RANGE = "range label"
ROLE_BOOLEAN = "boolean"

# A label such as "25-34 years old" or "1,000 to 4,999 employees".
RANGE_PATTERN = re.compile(r"\d+\s*(?:-|–|to)\s*\d+", re.IGNORECASE)


def _non_null(series: pd.Series) -> pd.Series:
    return series.dropna()


def numeric_share(series: pd.Series) -> float:
    """Share of non-missing values that parse as a number."""
    values = _non_null(series)
    if values.empty:
        return 0.0
    if pd.api.types.is_numeric_dtype(series):
        return 1.0
    text = values.astype(str).str.strip().str.replace(",", "", regex=False)
    parsed = pd.to_numeric(text, errors="coerce")
    return float(parsed.notna().mean())


DATE_HINT_PATTERN = re.compile(
    r"\d{1,4}\s*[-/\.]\s*\d{1,2}"          # 2024-05-01, 05/01/2024, 1.2.2024
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b",
    re.IGNORECASE,
)


def datetime_share(series: pd.Series) -> float:
    """Share of non-missing values that parse as a date.

    A cheap pattern check runs first: parsing every text column of a large file
    with the full date parser is the slowest step in the whole app, and most
    columns are plainly not dates.
    """
    values = _non_null(series)
    if values.empty:
        return 0.0
    if pd.api.types.is_datetime64_any_dtype(series):
        return 1.0
    if pd.api.types.is_numeric_dtype(series):
        return 0.0

    sample = values.astype(str).head(200)
    if not sample.str.contains(DATE_HINT_PATTERN).any():
        return 0.0
    parsed = pd.to_datetime(values.astype(str).head(2000), errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def multi_select_share(series: pd.Series) -> float:
    """Share of values that pack several choices separated by ';'."""
    values = _non_null(series)
    if values.empty:
        return 0.0
    text = values.astype(str)
    return float(text.str.contains(MULTI_SELECT_SEPARATOR, regex=False).mean())


def looks_like_range_label(series: pd.Series) -> bool:
    """True when most values are bands such as '25-34 years old'."""
    values = _non_null(series)
    if values.empty or len(values) < 10:
        return False
    text = values.astype(str)
    return float(text.str.contains(RANGE_PATTERN).mean()) >= 0.5


def is_identifier(series: pd.Series, name: str) -> bool:
    """True when a column is (almost) unique per row and so is an id."""
    values = _non_null(series)
    if len(values) < 10:
        return False
    ratio = values.nunique() / len(values)
    if ratio < ID_UNIQUE_RATIO:
        return False
    name_lower = name.lower()
    name_hint = any(
        token in name_lower
        for token in ("id", "code", "key", "uuid", "index", "respondent")
    )
    # A unique numeric measurement column (e.g. a timestamp) is not an id.
    return name_hint or not pd.api.types.is_numeric_dtype(series)


def detect_role(series: pd.Series, name: str) -> str:
    """Decide how a single column should be treated by the whole app."""
    if is_identifier(series, name):
        return ROLE_ID

    if pd.api.types.is_bool_dtype(series):
        return ROLE_BOOLEAN

    if pd.api.types.is_numeric_dtype(series):
        return ROLE_NUMERIC

    if pd.api.types.is_datetime64_any_dtype(series):
        return ROLE_DATETIME

    values = _non_null(series)
    if values.empty:
        return ROLE_TEXT

    # Order matters: dates before numbers (a year column parses as both).
    if datetime_share(series) >= AUTO_DATETIME_MIN_SHARE and not looks_like_range_label(series):
        text = values.astype(str)
        if text.str.match(r"^\d{4}$").mean() < 0.8:  # a plain year column stays numeric
            return ROLE_DATETIME

    if numeric_share(series) >= AUTO_NUMERIC_MIN_SHARE:
        return ROLE_NUMERIC

    if multi_select_share(series) >= MULTI_SELECT_MIN_SHARE:
        return ROLE_MULTI

    if looks_like_range_label(series):
        return ROLE_RANGE

    if values.nunique() <= MAX_CATEGORICAL_CARDINALITY:
        return ROLE_CATEGORICAL

    return ROLE_TEXT


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column with dtype, role, missing counts and a sample value."""
    rows = []
    total = len(df)
    for name in df.columns:
        series = df[name]
        role = detect_role(series, name)
        missing = int(series.isna().sum())
        sample_values = series.dropna().astype(str).unique()[:3]
        rows.append(
            {
                "Column": name,
                "Dtype": str(series.dtype),
                "Detected role": role,
                "Non-null": int(series.notna().sum()),
                "Missing": missing,
                "Missing %": round(missing / total * 100, 2) if total else 0.0,
                "Unique": int(series.nunique(dropna=True)),
                "Sample values": ", ".join(str(v)[:40] for v in sample_values),
            }
        )
    return pd.DataFrame(rows)


def columns_by_role(profile: pd.DataFrame, role: str) -> list[str]:
    return profile.loc[profile["Detected role"] == role, "Column"].tolist()


def numeric_columns(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> list[str]:
    profile = profile if profile is not None else column_profile(df)
    return [
        c
        for c in columns_by_role(profile, ROLE_NUMERIC)
        if pd.api.types.is_numeric_dtype(df[c])
    ]


def categorical_columns(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> list[str]:
    """Columns that make sense as a bar or pie chart category."""
    profile = profile if profile is not None else column_profile(df)
    return columns_by_role(profile, ROLE_CATEGORICAL) + columns_by_role(profile, ROLE_RANGE)


def multi_select_columns(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> list[str]:
    profile = profile if profile is not None else column_profile(df)
    return columns_by_role(profile, ROLE_MULTI)


def datetime_columns(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> list[str]:
    profile = profile if profile is not None else column_profile(df)
    return [
        c
        for c in columns_by_role(profile, ROLE_DATETIME)
        if pd.api.types.is_datetime64_any_dtype(df[c])
    ]


def id_columns(df: pd.DataFrame, profile: pd.DataFrame | None = None) -> list[str]:
    profile = profile if profile is not None else column_profile(df)
    return columns_by_role(profile, ROLE_ID)


def analyse_columns(df: pd.DataFrame) -> dict:
    """Convenience bundle used by every page."""
    profile = column_profile(df)
    return {
        "profile": profile,
        "numeric": numeric_columns(df, profile),
        "categorical": categorical_columns(df, profile),
        "multi_select": multi_select_columns(df, profile),
        "datetime": datetime_columns(df, profile),
        "ids": id_columns(df, profile),
    }


def auto_convert_types(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convert text columns that are really numbers or dates.

    Returns the converted frame plus a log of what changed. Identifiers and
    range labels are left untouched on purpose.
    """
    out = df.copy()
    log: list[str] = []
    profile = column_profile(out)

    for _, row in profile.iterrows():
        name, role = row["Column"], row["Detected role"]
        if role == ROLE_NUMERIC and not pd.api.types.is_numeric_dtype(out[name]):
            text = out[name].astype(str).str.strip().str.replace(",", "", regex=False)
            converted = pd.to_numeric(text, errors="coerce")
            before = int(out[name].notna().sum())
            after = int(converted.notna().sum())
            out[name] = converted
            log.append(
                f"'{name}': text -> number ({after}/{before} values converted, "
                f"{before - after} could not be parsed and became missing)"
            )
        elif role == ROLE_DATETIME and not pd.api.types.is_datetime64_any_dtype(out[name]):
            converted = pd.to_datetime(out[name], errors="coerce", format="mixed")
            if converted.notna().mean() >= 0.5:
                out[name] = converted
                log.append(f"'{name}': text -> datetime")
    return out, log


def memory_usage_mb(df: pd.DataFrame) -> float:
    return round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)


def missing_cells(df: pd.DataFrame) -> int:
    return int(df.isna().sum().sum())
