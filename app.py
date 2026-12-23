"""Automated Data Analysis & Visualization Platform - one file.

Run with:
    streamlit run app.py

A single Streamlit application that takes any CSV or Excel file and analyses it end to end:
overview, quality, cleaning, imputation with a reason per column, exploratory analysis,
charts, preprocessing, an optional model and export. Every column's role is detected from
its values, so nothing here knows the name of any column in any particular dataset.

The file is organised in 23 numbered sections, each with a banner. Read them in order: they
follow the path the data takes, from the uploaded bytes to the downloaded file.

    1 Settings            7 Imputation          13 One-click pass     19 Visualization
    2 Schema              8 EDA                 14 State and sidebar  20 Preprocessing
    3 Loading             9 Charts              15 Dashboard          21 Modelling (extra)
    4 Profiling          10 Preprocessing       16 Data Explorer      22 Export & Download
    5 Quality            11 Modelling (extra)   17 Data Cleaning      23 Entry point
    6 Cleaning           12 Report              18 Exploratory Analysis
"""

from __future__ import annotations

import io
import re
import zipfile
import numpy as np
import pandas as pd
import csv
from dataclasses import dataclass, field
import plotly.express as px
import plotly.graph_objects as go
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import ( accuracy_score, confusion_matrix, f1_score, mean_absolute_error, precision_score, r2_score, recall_score, roc_auc_score, roc_curve, )
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from datetime import datetime
import matplotlib
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import ( Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, )
import streamlit as st


# ====================================================================================================
# 1. SETTINGS: colours, markers, limits
# ====================================================================================================

APP_NAME = "Automated Data Analysis & Visualization Platform"
APP_SUBTITLE = "Upload any CSV or Excel file and analyse it end to end"

# Text values that mean "no answer" in survey exports. Kept conservative on
# purpose: real survey options such as "Prefer not to say" or "Not sure" are
# genuine answers and must NOT be turned into missing values.
DEFAULT_UNKNOWN_MARKERS = [
    "unknown",
    "n/a",
    "na",
    "not specified",
    "not available",
    "null",
    "nan",
    "none",
    "?",
]

# A column with more distinct values than this is treated as free text or an id
# rather than as a category we can chart.
MAX_CATEGORICAL_CARDINALITY = 50

# Separator used by survey exports to pack multiple choices into one cell.
MULTI_SELECT_SEPARATOR = ";"

# A column counts as multi-select when at least this share of its values
# contain the separator.
MULTI_SELECT_MIN_SHARE = 0.15

# An object column is converted to numeric automatically when at least this
# share of its non-missing values parse as numbers.
AUTO_NUMERIC_MIN_SHARE = 0.95

# An object column is converted to datetime when at least this share parses.
AUTO_DATETIME_MIN_SHARE = 0.90

# A column whose values are unique for at least this share of rows is treated as
# an identifier (ResponseId, user_id, ...). Identifiers are excluded from
# statistics and from duplicate detection on purpose.
ID_UNIQUE_RATIO = 0.98

# Values that survey exports use as "I don't know" sentinels in numeric fields.
SENTINEL_VALUES = [
    999,
    -999,
    9999,
    99999,
    999999,
    9999999,
    99999999,
    888888888,
    999999999,
    99999999999999,
]

PLOTLY_TEMPLATE = "plotly_dark"

PALETTE = [
    "#4CC9F0", "#F72585", "#B5179E", "#7209B7", "#3A0CA3",
    "#4361EE", "#4895EF", "#4CC9F0", "#56CFE1", "#72EFDD",
    "#80FFDB", "#FDE74C", "#FFB703", "#FB8500",
]

# Dark theme shared by the PDF report and the static figures.
DARK_BG = "#0E1117"
DARK_PANEL = "#161B22"
DARK_TEXT = "#E6EDF3"
DARK_MUTED = "#8B949E"
DARK_ACCENT = "#4CC9F0"
DARK_GOOD = "#2ECC71"
DARK_WARN = "#F1C40F"
DARK_BAD = "#E74C3C"

SECTIONS = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Analysis",
    "Visualization",
    "Preprocessing",
    "Modelling (extra)",
    "Export & Download",
]


# ====================================================================================================
# 2. SCHEMA: what kind of column is this?
# ====================================================================================================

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


def is_text_column(series: pd.Series) -> bool:
    """True for text columns on old and new pandas.

    pandas 2.x stores text as dtype `object`; pandas 3.x (and `future.infer_string`)
    gives it a dedicated `str` dtype, so `dtype == object` silently selects nothing
    there. `is_string_dtype` answers the question the code actually means to ask.
    """
    if series.dtype == object:
        return True                      # pandas 2.x text, including mixed object columns
    try:
        return bool(pd.api.types.is_string_dtype(series))   # pandas 3.x `str` dtype
    except Exception:  # noqa: BLE001 - an exotic dtype must not stop the analysis
        return False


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
    return pd.DataFrame(rows, columns=['Column', 'Dtype', 'Detected role', 'Non-null', 'Missing', 'Missing %', 'Unique', 'Sample values'])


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


# ====================================================================================================
# 3. LOADING: CSV and Excel in, bytes out
# ====================================================================================================

CSV_EXTENSIONS = {".csv", ".txt", ".tsv"}
EXCEL_EXTENSIONS = {".xlsx", ".xlsm", ".xls"}

ENCODINGS = ["utf-8-sig", "utf-8", "cp1256", "cp1252", "latin-1"]


@dataclass
class LoadResult:
    """What the loader hands back to the app."""

    df: pd.DataFrame
    filename: str
    sheet: str | None = None
    warnings: list[str] = field(default_factory=list)


class LoadError(Exception):
    """Raised when a file cannot be read at all, with a message for the user."""


def _extension(filename: str) -> str:
    name = filename.lower()
    dot = name.rfind(".")
    return name[dot:] if dot != -1 else ""


def is_excel(filename: str) -> bool:
    return _extension(filename) in EXCEL_EXTENSIONS


def list_sheets(file_bytes: bytes, filename: str) -> list[str]:
    """Return the sheet names of an Excel file (empty list for CSV)."""
    if not is_excel(filename):
        return []
    try:
        with pd.ExcelFile(io.BytesIO(file_bytes)) as book:
            return list(book.sheet_names)
    except Exception as exc:  # noqa: BLE001 - surfaced to the user as text
        raise LoadError(f"Could not open the Excel file: {exc}") from exc


def _sniff_separator(text: str) -> str:
    """Guess the delimiter of a CSV file from its first few lines."""
    sample = text[:8000]
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        # Fall back to the character that splits the header most evenly.
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {sep: first_line.count(sep) for sep in [",", ";", "\t", "|"]}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _read_csv(file_bytes: bytes, filename: str, warnings: list[str]) -> pd.DataFrame:
    """Read a delimited text file, trying several encodings."""
    last_error: Exception | None = None
    for encoding in ENCODINGS:
        try:
            text = file_bytes.decode(encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        separator = _sniff_separator(text)
        if encoding not in ("utf-8-sig", "utf-8"):
            warnings.append(f"File was decoded as {encoding}.")
        return pd.read_csv(
            io.StringIO(text),
            sep=separator,
            keep_default_na=True,
            na_values=["", "NA", "N/A", "null", "NULL", "None", "none"],
            low_memory=False,
        )
    raise LoadError(f"Could not decode the file with any known encoding ({last_error}).")


def _read_excel(
    file_bytes: bytes, filename: str, sheet: str | None, warnings: list[str]
) -> tuple[pd.DataFrame, str | None]:
    try:
        book = pd.ExcelFile(io.BytesIO(file_bytes))
    except Exception as exc:  # noqa: BLE001
        raise LoadError(f"Could not open the Excel file: {exc}") from exc

    chosen = sheet or book.sheet_names[0]
    if chosen not in book.sheet_names:
        raise LoadError(f"Sheet '{chosen}' is not in the file. Found: {book.sheet_names}")
    if sheet is None and len(book.sheet_names) > 1:
        warnings.append(
            f"The file has {len(book.sheet_names)} sheets; "
            f"'{chosen}' was loaded because it is the first one."
        )
    df = book.parse(chosen)
    return df, chosen


def load_dataframe(
    file_bytes: bytes, filename: str, sheet: str | None = None
) -> LoadResult:
    """Load an uploaded file into a DataFrame.

    The returned frame keeps the original column names and order. Cleaning of
    names, types and duplicates is a separate, logged step so the user can see
    what changed.
    """
    warnings: list[str] = []
    if not file_bytes:
        raise LoadError("The uploaded file is empty.")

    if is_excel(filename):
        df, used_sheet = _read_excel(file_bytes, filename, sheet, warnings)
    else:
        df = _read_csv(file_bytes, filename, warnings)
        used_sheet = None

    if df.empty:
        raise LoadError("The file was read but contains no rows.")

    # Drop columns and rows that are completely empty (common in Excel exports).
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        warnings.append(f"{len(empty_cols)} empty column(s) were removed.")

    df = df.dropna(how="all")

    # Duplicate header names break selection widgets, so make them unique.
    if df.columns.duplicated().any():
        df.columns = pd.io.common.dedup_names(df.columns, is_potential_duplicate=True)
        warnings.append("Duplicate column names were made unique.")

    df.columns = [str(c).strip() for c in df.columns]
    return LoadResult(df=df, filename=filename, sheet=used_sheet, warnings=warnings)


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame to UTF-8 CSV (BOM included so Excel opens Arabic)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "Data") -> bytes:
    """Serialise a DataFrame to a single-sheet .xlsx file."""
    buffer = io.BytesIO()
    safe_sheet = str(sheet_name)[:31] or "Data"
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name=safe_sheet)
    return buffer.getvalue()


# ====================================================================================================
# 4. PROFILING: overview and descriptive statistics
# ====================================================================================================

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
    return pd.DataFrame(rows, columns=['Column', 'Count', 'Mean', 'Median', 'Mode', 'Std', 'Min', 'Q1', 'Q3', 'Max', 'Skew'])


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


# ====================================================================================================
# 5. QUALITY: missing values, duplicates, formatting, anomalies
# ====================================================================================================

WHITESPACE_PATTERN = re.compile(r"\s{2,}")
SENTINEL_LIKE = re.compile(r"^9{3,}$|^8{6,}$")


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage for every column, worst first."""
    total = len(df)
    table = pd.DataFrame(
        {
            "Column": list(df.columns),
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
        }
    )
    table["Missing %"] = (table["Missing"] / total * 100).round(2)
    return table.sort_values("Missing %", ascending=False).reset_index(drop=True)


def duplicate_report(
    df: pd.DataFrame,
    ignore_columns: list[str] | None = None,
    min_filled_fields: int = 5,
) -> dict:
    """Find exact duplicates and near duplicates.

    A near duplicate is a row that matches another row on every column except the
    ignored ones (identifiers). A row must carry at least `min_filled_fields`
    answers to be compared, because two almost-empty rows are not evidence of a
    duplicated response.
    """
    ignore = set(ignore_columns or [])
    compare = [c for c in df.columns if c not in ignore]

    exact_mask = df.duplicated(keep="first")
    exact_count = int(exact_mask.sum())

    if compare:
        filled_fields = df[compare].notna().sum(axis=1)
        comparable = filled_fields >= min_filled_fields
        near_mask = df[compare].duplicated(keep="first") & comparable
        # Rows already caught as exact duplicates are not counted twice.
        near_mask = near_mask & ~exact_mask
        near_count = int(near_mask.sum())
    else:
        near_mask = pd.Series(False, index=df.index)
        near_count = 0

    return {
        "exact_count": exact_count,
        "exact_index": df.index[exact_mask].tolist()[:20],
        "near_count": near_count,
        "near_index": df.index[near_mask].tolist()[:20],
        "compared_columns": compare,
        "ignored_columns": sorted(ignore),
        "total_rows": len(df),
    }


def formatting_report(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Detect whitespace and letter-case inconsistencies in text columns."""
    if columns is None:
        columns = [
            c
            for c in df.columns
            if is_text_column(df[c]) and df[c].nunique(dropna=True) <= 5000
        ]
    rows = []
    for col in columns:
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        stripped = values.str.strip()
        collapsed = stripped.str.replace(WHITESPACE_PATTERN, " ", regex=True)
        keys = collapsed.str.lower()
        variant_groups = int((keys.value_counts() > 1).sum())
        affected = int((values != collapsed).sum())
        rows.append(
            {
                "Column": col,
                "Values with extra spaces": affected,
                "Case-variant groups": variant_groups,
                "Distinct (raw)": int(values.nunique()),
                "Distinct (normalised)": int(keys.nunique()),
                "Needs cleaning": bool(affected or variant_groups),
            }
        )
    # The columns exist even when nothing was found, so a caller can always ask for
    # them: an empty table used to come back with no columns at all and every
    # `table["Needs cleaning"]` after it raised a KeyError.
    return pd.DataFrame(rows, columns=["Column", "Values with extra spaces", "Case-variant groups",
                                       "Distinct (raw)", "Distinct (normalised)", "Needs cleaning"])


def canonical_spelling_map(series: pd.Series) -> dict[str, str]:
    """Map every lower-cased spelling to the most frequent original spelling.

    This is how 'EMPLOYED ' and ' employed ' both become 'Employed' instead of
    both becoming 'employed': the dataset's own most common spelling wins.
    """
    values = series.dropna().astype(str)
    cleaned = values.str.strip().str.replace(WHITESPACE_PATTERN, " ", regex=True)
    keys = cleaned.str.lower()
    most_common = cleaned.groupby(keys).agg(lambda s: s.value_counts().idxmax())
    return most_common.to_dict()


def normalise_text(
    df: pd.DataFrame,
    columns: list[str],
    canonical_case: bool = True,
    case_mode: str = "canonical",
) -> tuple[pd.DataFrame, list[dict]]:
    """Strip whitespace, collapse double spaces and unify letter case.

    case_mode: 'canonical' (most frequent spelling), 'lower', 'upper' or 'keep'.
    """
    out = df.copy()
    log: list[dict] = []
    for col in columns:
        if out[col].dtype != object:
            continue
        before = out[col].astype(str).copy()
        values = out[col].astype(str).where(out[col].notna())
        cleaned = values.str.strip().str.replace(WHITESPACE_PATTERN, " ", regex=True)
        if case_mode == "canonical":
            mapping = canonical_spelling_map(out[col])
            cleaned = cleaned.str.lower().map(mapping).fillna(cleaned)
        elif case_mode == "lower":
            cleaned = cleaned.str.lower()
        elif case_mode == "upper":
            cleaned = cleaned.str.upper()
        out[col] = cleaned.where(out[col].notna())
        changed = int((before.fillna("") != out[col].astype(str).fillna("")).sum())
        if changed:
            log.append(
                {
                    "step": "Text normalisation",
                    "column": col,
                    "detail": f"{changed} value(s) standardised (spaces and letter case)",
                    "cells_changed": changed,
                }
            )
    return out, log


def replace_unknown_markers(
    df: pd.DataFrame, markers: list[str], columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Turn markers such as 'Unknown' or 'N/A' into real missing values."""
    if not markers:
        return df.copy(), []
    out = df.copy()
    wanted = {m.strip().lower() for m in markers if str(m).strip()}
    log: list[dict] = []
    target = columns or [c for c in out.columns if is_text_column(out[c])]
    for col in target:
        if out[col].dtype != object:
            continue
        keys = out[col].astype(str).str.strip().str.lower()
        mask = keys.isin(wanted) & out[col].notna()
        count = int(mask.sum())
        if count:
            out.loc[mask, col] = np.nan
            log.append(
                {
                    "step": "Unknown markers -> missing",
                    "column": col,
                    "detail": f"{count} placeholder value(s) converted to missing",
                    "cells_changed": count,
                }
            )
    return out, log


def mixed_format_report(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Find values that break a column's dominant format.

    In a column of age bands ('25-34 years old') a bare number such as '42' is a
    format break: it cannot be counted with the bands and it is not a band. The
    same rule catches a text word inside a numeric-looking column.
    """
    if columns is None:
        columns = [c for c in df.columns if is_text_column(df[c])]

    rows = []
    for col in columns:
        values = df[col].dropna().astype(str)
        if len(values) < 20:
            continue
        total = len(values)
        share = values.value_counts() / total

        if looks_like_range_label(df[col]):
            dominant = "range label (e.g. 25-34)"
            pattern = re.compile(r"\d+\s*(?:-|–|to)\s*\d+", re.IGNORECASE)
            matches = values.str.contains(pattern)
            # Established answers such as "Prefer not to say" are frequent, so a
            # rare value that also breaks the pattern is the suspicious one.
            off = ~matches & (values.map(share) < 0.005)
        else:
            numeric_like = pd.to_numeric(values.str.strip(), errors="coerce").notna()
            numeric_share = numeric_like.mean()
            if numeric_share >= 0.95 or numeric_share <= 0.05:
                continue
            dominant = (
                "mostly numeric text"
                if numeric_share >= 0.5
                else "mostly words with numbers mixed in"
            )
            off = numeric_like if numeric_share < 0.5 else ~numeric_like

        bad_values = values[off]
        if len(bad_values):
            rows.append(
                {
                    "Column": col,
                    "Dominant format": dominant,
                    "Off-format values": int(len(bad_values)),
                    "Examples": ", ".join(map(str, bad_values.unique()[:6])),
                }
            )
    return pd.DataFrame(rows, columns=['Column', 'Dominant format', 'Off-format values', 'Examples'])


def numeric_anomaly_report(
    df: pd.DataFrame, columns: list[str] | None = None
) -> pd.DataFrame:
    """Flag impossible or sentinel numbers in numeric columns.

    Rules: negative values in a column that is otherwise positive, zeros in a
    column of positive amounts, survey sentinels such as 999 or 888888888, and
    values beyond a very loose upper bound (median + 20 x IQR).
    """
    if columns is None:
        columns = df.select_dtypes("number").columns.tolist()

    rows = []
    for col in columns:
        series = df[col].dropna()
        if series.empty or not np.issubdtype(series.dtype, np.number):
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        upper_bound = series.median() + 20 * iqr if iqr > 0 else np.inf
        lower_bound = series.median() - 20 * iqr if iqr > 0 else -np.inf

        negative = series[series < 0]
        zeros = series[(series == 0)] if series.median() > 0 else series.iloc[0:0]
        sentinel_mask = series.isin(SENTINEL_VALUES) | series.astype(str).str.match(
            SENTINEL_LIKE
        )
        sentinel = series[sentinel_mask]
        extreme = series[(series > upper_bound) | (series < lower_bound)]

        def _row(rule: str, found: pd.Series, note: str) -> None:
            if len(found):
                rows.append(
                    {
                        "Column": col,
                        "Rule": rule,
                        "Values": int(len(found)),
                        "Examples": ", ".join(
                            v for v in sorted({str(x) for x in found.unique()})[:5]
                        ),
                        "Why it matters": note,
                    }
                )

        _row("Negative value", negative, "A count, years or amount cannot be negative")
        _row("Zero value", zeros, "Zero usually means 'not reported' for a positive measure")
        _row("Survey sentinel", sentinel, "999-style codes are 'no answer', not measurements")
        _row(
            "Extreme value",
            extreme,
            f"Far outside the bulk of the data (median {series.median():,.0f})",
        )
    return pd.DataFrame(rows, columns=['Column', 'Rule', 'Values', 'Examples', 'Why it matters'])


def iqr_outlier_table(
    df: pd.DataFrame, columns: list[str] | None = None, factor: float = 1.5
) -> pd.DataFrame:
    """Count IQR outliers per numeric column and show the fences used."""
    if columns is None:
        columns = df.select_dtypes("number").columns.tolist()
    rows = []
    for col in columns:
        series = df[col].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - factor * iqr, q3 + factor * iqr
        count = int(((series < low) | (series > high)).sum())
        rows.append(
            {
                "Column": col,
                "Q1": round(float(q1), 4),
                "Q3": round(float(q3), 4),
                "IQR": round(float(iqr), 4),
                "Lower fence": round(float(low), 4),
                "Upper fence": round(float(high), 4),
                "Outliers": count,
                "Outlier %": round(count / len(series) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def type_issue_report(df: pd.DataFrame, skip_columns: list[str] | None = None) -> pd.DataFrame:
    """Columns stored as text that are really numbers or dates.

    Identifier columns are skipped: a numeric-looking id such as '12544' is a
    label, not a measurement.
    """
    skip = set(skip_columns or [])
    rows = []
    for col in df.columns:
        if df[col].dtype != object or col in skip:
            continue
        values = df[col].dropna().astype(str)
        if values.empty:
            continue
        as_number = pd.to_numeric(
            values.str.replace(",", "", regex=False).str.strip(), errors="coerce"
        )
        numeric_share = float(as_number.notna().mean())
        if numeric_share >= 0.9:
            rows.append(
                {
                    "Column": col,
                    "Problem": "Numbers stored as text",
                    "Share that parses": round(numeric_share * 100, 2),
                    "Unparseable values": int((~as_number.notna()).sum()),
                    "Fix": "Convert the column to a numeric type",
                }
            )
    return pd.DataFrame(rows)


def quality_score(report: dict) -> tuple[int, str]:
    """Turn the findings into a 0-100 score and a letter grade."""
    total_cells = max(report["overview"]["rows"] * report["overview"]["columns"], 1)
    score = 100.0

    missing_pct = report["overview"]["missing_pct"]
    score -= min(missing_pct * 0.6, 30)  # up to -30

    dup_pct = (
        (report["duplicates"]["exact_count"] + report["duplicates"]["near_count"])
        / max(report["overview"]["rows"], 1)
        * 100
    )
    score -= min(dup_pct * 3, 15)  # up to -15

    fmt = report["formatting"]
    if not fmt.empty:
        affected = int(fmt["Values with extra spaces"].sum())
        score -= min(affected / total_cells * 100 * 2, 15)

    anomalies = report["anomalies"]
    if not anomalies.empty:
        score -= min(int(anomalies["Values"].sum()) / total_cells * 100 * 5, 15)

    mixed = report["mixed_format"]
    if not mixed.empty:
        score -= min(int(mixed["Off-format values"].sum()) / total_cells * 100 * 5, 10)

    types = report["type_issues"]
    if not types.empty:
        score -= min(len(types) * 2, 10)

    score = max(0, min(100, round(score)))
    grade = (
        "A" if score >= 90 else
        "B" if score >= 80 else
        "C" if score >= 70 else
        "D" if score >= 60 else
        "F"
    )
    return score, grade


def findings(df: pd.DataFrame, report: dict) -> list[str]:
    """Plain-language summary lines for the dashboard and the PDF report."""
    out: list[str] = []
    ov = report["overview"]
    out.append(
        f"The dataset has {ov['rows']:,} rows and {ov['columns']} columns; "
        f"{ov['missing_pct']}% of all cells are empty."
    )
    if report["duplicates"]["exact_count"]:
        out.append(
            f"{report['duplicates']['exact_count']} exact duplicate row(s) were found."
        )
    if report["duplicates"]["near_count"]:
        out.append(
            f"{report['duplicates']['near_count']} near duplicate row(s) match on every "
            "column except the identifier."
        )
    fmt = report["formatting"]
    if not fmt.empty:
        dirty = fmt[fmt["Needs cleaning"]]
        if not dirty.empty:
            out.append(
                "Inconsistent formatting in "
                + ", ".join(dirty["Column"].head(6))
                + f" ({len(dirty)} column(s) affected)."
            )
    if not report["type_issues"].empty:
        out.append(
            "Columns stored as text but holding numbers: "
            + ", ".join(report["type_issues"]["Column"].head(6))
        )
    if not report["anomalies"].empty:
        out.append(
            f"{int(report['anomalies']['Values'].sum())} impossible or sentinel value(s) "
            "were detected in numeric columns."
        )
    if not report["mixed_format"].empty:
        out.append(
            "Values that break their column's format: "
            + ", ".join(report["mixed_format"]["Column"].head(6))
        )
    if not report["outliers"].empty:
        worst = report["outliers"].sort_values("Outliers", ascending=False).iloc[0]
        out.append(
            f"The most outlier-heavy numeric column is {worst['Column']} "
            f"({int(worst['Outliers'])} IQR outliers)."
        )
    return out


def build_quality_report(df: pd.DataFrame, profile: pd.DataFrame, overview: dict) -> dict:
    """Run every check once and return a single structure for the UI and PDF."""

    report = {
        "overview": overview,
        "missing": missing_table(df),
        "duplicates": duplicate_report(
            df, ignore_columns=profile.loc[profile["Detected role"] == ROLE_ID, "Column"].tolist()
        ),
        "formatting": formatting_report(
            df,
            [
                c
                for c in df.columns
                if is_text_column(df[c])
                and profile.set_index("Column").loc[c, "Detected role"] not in (ROLE_MULTI, ROLE_ID)
            ],
        ),
        "type_issues": type_issue_report(
            df, profile.loc[profile["Detected role"] == ROLE_ID, "Column"].tolist()
        ),
        "anomalies": numeric_anomaly_report(df),
        "mixed_format": mixed_format_report(df),
        "outliers": iqr_outlier_table(df),
    }
    score, grade = quality_score(report)
    report["score"] = score
    report["grade"] = grade
    report["findings"] = findings(df, report)
    return report


# ====================================================================================================
# 6. CLEANING: the operations, the plan and the log
# ====================================================================================================

@dataclass
class CleaningPlan:
    """Everything the user selected on the Data Cleaning page."""

    normalise_text: bool = True
    case_mode: str = "canonical"  # canonical | lower | upper | keep
    unknown_markers: list[str] = field(default_factory=list)
    repair_junk: bool = False  # placeholders such as '?', '-', '#N/A' become missing
    auto_convert_types: bool = True
    convert_columns: dict[str, str] = field(default_factory=dict)  # column -> target type
    impute: dict[str, str] = field(default_factory=dict)  # column -> strategy
    auto_impute: bool = True  # apply the imputation plan's defaults; nothing is left blank
    impute_values: dict[str, str] = field(default_factory=dict)  # column -> constant
    drop_rows_missing_pct: float | None = None  # drop rows above this % of missing
    drop_duplicates: bool = True
    drop_columns: list[str] = field(default_factory=list)
    outlier_action: str = "none"  # none | flag | drop | clip
    outlier_columns: list[str] = field(default_factory=list)
    outlier_factor: float = 1.5
    domain_rules: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)


def _log(step: str, detail: str, rows_before: int, rows_after: int, **extra) -> dict:
    entry = {
        "step": step,
        "detail": detail,
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
    }
    entry.update(extra)
    return entry


JUNK_PLACEHOLDERS = {
    "-", "--", "---", "?", "??", "n/a", "n.a.", "na", "none", "null", "nan",
    "#n/a", "#value!", ".", "..", "unknown?",
}


def repair_junk_values(
    df: pd.DataFrame, columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Turn placeholder junk ('?', '-', '#N/A') into real missing values.

    A dash in a text column is almost never a category: it is how a person
    writes "nothing here". Left alone it becomes its own category and shows up
    in every frequency table.
    """
    out = df.copy()
    log: list[dict] = []
    target = columns or [c for c in out.columns if is_text_column(out[c])]
    for col in target:
        if out[col].dtype != object:
            continue
        keys = out[col].astype(str).str.strip().str.lower()
        mask = keys.isin(JUNK_PLACEHOLDERS) & out[col].notna()
        count = int(mask.sum())
        if count:
            out.loc[mask, col] = np.nan
            log.append(
                {
                    "step": "Junk value repair",
                    "column": col,
                    "detail": f"{count} placeholder value(s) such as '?' or '-' set to missing",
                    "cells_changed": count,
                }
            )
    return out, log


def convert_column(series: pd.Series, target: str) -> pd.Series:
    """Convert one column to a target type, leaving unparseable values missing."""
    if target == "numeric":
        if pd.api.types.is_numeric_dtype(series):
            return series
        text = series.astype(str).str.strip().str.replace(",", "", regex=False)
        return pd.to_numeric(text, errors="coerce")
    if target == "datetime":
        if pd.api.types.is_datetime64_any_dtype(series):
            return series
        return pd.to_datetime(series, errors="coerce", format="mixed")
    if target == "category":
        return series.astype("category")
    if target == "text":
        return series.astype(str).where(series.notna())
    if target == "boolean":
        mapping = {
            "true": True, "yes": True, "1": True, "y": True,
            "false": False, "no": False, "0": False, "n": False,
        }
        return series.astype(str).str.strip().str.lower().map(mapping)
    return series


def impute_column(series: pd.Series, strategy: str, constant: str | None = None) -> pd.Series:
    """Fill missing values with one of the supported strategies."""
    if strategy == "none" or not series.isna().any():
        return series
    out = series.copy()

    if strategy == "drop rows":
        return out  # handled at frame level
    if strategy == "mean" and pd.api.types.is_numeric_dtype(out):
        return out.fillna(out.mean())
    if strategy == "median" and pd.api.types.is_numeric_dtype(out):
        return out.fillna(out.median())
    if strategy == "mode":
        mode = out.mode()
        return out.fillna(mode.iloc[0]) if not mode.empty else out
    if strategy == "constant":
        return out.fillna(constant if constant is not None else "Unknown")
    if strategy == "forward fill":
        return out.ffill().bfill()
    if strategy == "backward fill":
        return out.bfill().ffill()
    if strategy == "zero":
        return out.fillna(0)
    return out


def apply_domain_rules(
    df: pd.DataFrame, rules: dict[str, tuple[float | None, float | None]]
) -> tuple[pd.DataFrame, list[dict]]:
    """Set values outside a plausible range to missing.

    A range is the analyst's own knowledge ('work experience cannot be 120'), so
    it is passed in explicitly rather than guessed by the app.
    """
    out = df.copy()
    log: list[dict] = []
    for col, (low, high) in rules.items():
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        mask = pd.Series(False, index=out.index)
        if low is not None:
            mask |= out[col] < low
        if high is not None:
            mask |= out[col] > high
        count = int(mask.sum())
        if count:
            out.loc[mask, col] = np.nan
            log.append(
                {
                    "step": "Plausibility rule",
                    "column": col,
                    "detail": f"{count} value(s) outside [{low}, {high}] set to missing",
                    "cells_changed": count,
                }
            )
    return out, log


def flag_outliers(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> tuple[pd.DataFrame, list[dict]]:
    """Add an `is_outlier_<column>` flag for each numeric column."""
    out = df.copy()
    log: list[dict] = []
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        series = out[col]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        low, high = q1 - factor * iqr, q3 + factor * iqr
        flag_name = f"is_outlier_{col}"
        out[flag_name] = ((series < low) | (series > high)).astype(int)
        count = int(out[flag_name].sum())
        log.append(
            {
                "step": "IQR outlier flag",
                "column": col,
                "detail": f"{count} outlier(s) flagged in '{flag_name}' "
                          f"(fences {low:.2f} to {high:.2f})",
                "cells_changed": count,
            }
        )
    return out, log


def drop_outliers(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> tuple[pd.DataFrame, list[dict]]:
    """Remove rows that are outliers in any of the chosen columns."""
    out = df.copy()
    log: list[dict] = []
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        series = out[col]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        low, high = q1 - factor * iqr, q3 + factor * iqr
        before = len(out)
        out = out[(series >= low) & (series <= high) | series.isna()]
        removed = before - len(out)
        if removed:
            log.append(
                {
                    "step": "IQR outlier removal",
                    "column": col,
                    "detail": f"{removed} row(s) outside {low:.2f}-{high:.2f} removed",
                    "rows_before": before,
                    "rows_after": len(out),
                }
            )
    return out, log


def clip_outliers(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> tuple[pd.DataFrame, list[dict]]:
    """Cap outliers at the IQR fences instead of deleting the rows."""
    out = df.copy()
    log: list[dict] = []
    for col in columns:
        if col not in out.columns or not pd.api.types.is_numeric_dtype(out[col]):
            continue
        series = out[col]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0 or pd.isna(iqr):
            continue
        low, high = q1 - factor * iqr, q3 + factor * iqr
        changed = int(((series < low) | (series > high)).sum())
        out[col] = series.clip(lower=low, upper=high)
        if changed:
            log.append(
                {
                    "step": "IQR outlier capping",
                    "column": col,
                    "detail": f"{changed} value(s) capped to {low:.2f}-{high:.2f}",
                    "cells_changed": changed,
                }
            )
    return out, log


def drop_missing_rows(
    df: pd.DataFrame, max_missing_pct: float, columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Drop rows whose share of missing cells (over `columns`) exceeds a limit."""
    columns = columns or list(df.columns)
    if not columns:
        return df.copy(), []
    missing_ratio = df[columns].isna().mean(axis=1) * 100
    before = len(df)
    out = df[missing_ratio <= max_missing_pct]
    removed = before - len(out)
    log = []
    if removed:
        log.append(
            {
                "step": "Drop mostly-empty rows",
                "detail": f"{removed} row(s) with more than {max_missing_pct}% missing removed",
                "rows_before": before,
                "rows_after": len(out),
            }
        )
    return out, log


def apply_cleaning(
    df: pd.DataFrame,
    plan: CleaningPlan,
    profile: pd.DataFrame | None = None,
    edited_imputation_plan: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run the selected operations in a fixed, documented order."""

    profile = profile if profile is not None else column_profile(df)
    out = df.copy()
    log: list[dict] = []
    rows_at_start = len(out)

    # 1. Drop columns the user excluded.
    if plan.drop_columns:
        present = [c for c in plan.drop_columns if c in out.columns]
        if present:
            out = out.drop(columns=present)
            log.append(
                _log(
                    "Drop columns",
                    f"Removed {len(present)} column(s): {', '.join(present)}",
                    rows_at_start,
                    len(out),
                )
            )

    # 2. Text normalisation (spaces, then letter case).
    if plan.normalise_text:
        text_cols = [
            c
            for c in out.columns
            if is_text_column(out[c])
            and profile.set_index("Column").get("Detected role", {}).get(c) != "multi-select"
            and out[c].nunique(dropna=True) <= 5000
        ]
        if text_cols:
            before = out.copy()
            out, text_log = normalise_text(
                out, text_cols, case_mode=plan.case_mode
            )
            log.extend(text_log)
            if not text_log:
                log.append(
                    _log(
                        "Text normalisation",
                        "Checked every text column; nothing needed changing",
                        len(before),
                        len(out),
                    )
                )

    # 2b. Placeholder junk becomes missing values.
    if plan.repair_junk:
        out, junk_log = repair_junk_values(out)
        log.extend(junk_log)

    # 3. Unknown markers become missing values.
    if plan.unknown_markers:
        out, marker_log = replace_unknown_markers(out, plan.unknown_markers)
        log.extend(marker_log)

    # 4. Automatic and manual type conversion.
    if plan.auto_convert_types:
        out, type_log = auto_convert_types(out)
        for entry in type_log:
            log.append(_log("Type conversion", entry, len(out), len(out)))
    for col, target in plan.convert_columns.items():
        if col in out.columns:
            before_na = int(out[col].isna().sum())
            out[col] = convert_column(out[col], target)
            after_na = int(out[col].isna().sum())
            log.append(
                _log(
                    "Type conversion",
                    f"'{col}' -> {target} ({after_na - before_na:+d} missing values)",
                    len(out),
                    len(out),
                )
            )

    # 5. Plausibility rules before imputation, so bad values are not averaged in.
    if plan.domain_rules:
        out, rule_log = apply_domain_rules(out, plan.domain_rules)
        log.extend(rule_log)

    # 6. Duplicates before imputation, so a duplicate of a filled row is removed
    #    rather than filling its twin.
    if plan.drop_duplicates:
        before = len(out)
        out = out.drop_duplicates(keep="first")
        if len(out) < before:
            log.append(
                _log(
                    "Drop duplicates",
                    f"{before - len(out)} exact duplicate row(s) removed",
                    before,
                    len(out),
                )
            )

    # 7. Drop rows that are mostly empty.
    if plan.drop_rows_missing_pct is not None:
        out, drop_log = drop_missing_rows(out, plan.drop_rows_missing_pct)
        log.extend(drop_log)

    # 8. Imputation.
    for col, strategy in plan.impute.items():
        if col not in out.columns or strategy in (None, "none"):
            continue
        if strategy == "drop rows":
            before = len(out)
            out = out[out[col].notna()]
            if len(out) < before:
                log.append(
                    _log(
                        "Impute: drop rows",
                        f"{before - len(out)} row(s) removed for missing '{col}'",
                        before,
                        len(out),
                    )
                )
            continue
        filled_before = int(out[col].isna().sum())
        out[col] = impute_column(out[col], strategy, plan.impute_values.get(col))
        filled_after = int(out[col].isna().sum())
        if filled_before != filled_after:
            log.append(
                _log(
                    f"Impute: {strategy}",
                    f"'{col}': {filled_before - filled_after} missing value(s) filled",
                    len(out),
                    len(out),
                    cells_changed=filled_before - filled_after,
                )
            )

    # 8b. Automatic imputation: every column the plan can defend, with the reason
    #     recorded for each one. Manual choices above win: a column already
    #     handled by plan.impute is not filled twice.
    if plan.auto_impute:

        # The plan on screen wins: same columns, but the method the user picked.
        # Reasons and fill values are recomputed on the data being filled, because
        # cleaning changes the missing counts the plan was first built from.
        imputation_plan = build_imputation_plan(out)
        edited_plan = edited_imputation_plan
        if edited_plan is not None and not edited_plan.empty and not imputation_plan.empty:
            chosen = {str(row["Column"]): row for _, row in edited_plan.iterrows()}
            rows = []
            for _, row in imputation_plan.iterrows():
                picked = chosen.get(str(row["Column"]))
                merged = row.copy()
                if picked is not None:
                    merged["Method"] = picked["Method"]
                    if "Fill value" in picked and picked["Method"] == "constant":
                        merged["Fill value"] = picked["Fill value"]
                rows.append(merged)
            import pandas as pd

            imputation_plan = rebuild_plan_reasons(out, pd.DataFrame(rows))
        out, impute_log = apply_imputation(out, imputation_plan)
        summary = plan_summary(imputation_plan)
        log.append(
            _log(
                "Automatic imputation",
                f"{summary['filled']} column(s) filled ({summary['cells_filled']:,} cells), "
                f"{summary['left']} left missing with a stated reason",
                len(out),
                len(out),
                cells_changed=summary["cells_filled"],
            )
        )
        for entry in impute_log:
            log.append(
                _log(
                    f"Impute: {entry['method']}",
                    f"'{entry['column']}': {entry['filled']:,} value(s) filled with "
                    f"{entry['value']} - {entry['why']}",
                    len(out),
                    len(out),
                    cells_changed=entry["filled"],
                )
            )

    # 9. Outliers last, on the cleaned values.
    if plan.outlier_action == "flag" and plan.outlier_columns:
        out, out_log = flag_outliers(out, plan.outlier_columns, plan.outlier_factor)
        log.extend(out_log)
    elif plan.outlier_action == "drop" and plan.outlier_columns:
        out, out_log = drop_outliers(out, plan.outlier_columns, plan.outlier_factor)
        log.extend(out_log)
    elif plan.outlier_action == "clip" and plan.outlier_columns:
        out, out_log = clip_outliers(out, plan.outlier_columns, plan.outlier_factor)
        log.extend(out_log)

    # 10. Reset the index so the cleaned table reads 0..n-1.
    out = out.reset_index(drop=True)

    log.insert(
        0,
        _log(
            "Start",
            f"{rows_at_start:,} rows x {df.shape[1]} columns",
            rows_at_start,
            rows_at_start,
        ),
    )
    log.append(
        _log(
            "Finish",
            f"{len(out):,} rows x {out.shape[1]} columns "
            f"({int(out.isna().sum().sum()):,} missing cells left)",
            rows_at_start,
            len(out),
        )
    )
    return out, log


# ====================================================================================================
# 7. IMPUTATION: one method and one reason per column
# ====================================================================================================

METHOD_MEDIAN = "median"
METHOD_MEAN = "mean"
METHOD_MODE = "mode"
METHOD_CONSTANT = "constant"
METHOD_LEFT = "left missing"

# Above this share of missing values, filling the column would mean inventing
# more than half of it, so the column is left alone.
MAX_IMPUTABLE_SHARE = 50.0

# A categorical column is filled with its most frequent value only when few
# values are missing; otherwise the fill would flood one category.
MAX_MODE_SHARE_FOR_CATEGORICAL = 10.0

# A numeric column is treated as symmetric enough for the mean below this skew.
SYMMETRIC_SKEW = 0.5

CONSTANT_TEXT = "Not stated"


def _skew(series: pd.Series) -> float:
    values = series.dropna()
    if len(values) < 3:
        return 0.0
    try:
        return float(values.skew())
    except Exception:  # noqa: BLE001
        return 0.0


def recommend_method(
    series: pd.Series, role: str, missing_share: float, constant: str = CONSTANT_TEXT
) -> tuple[str, str, str]:
    """Return (method, constant_value, reason) for one column.

    Every column gets a method: the run must end with no blank cells. Two kinds of
    fill are allowed, and the plan says which one a column got:

    * an estimate (mean, median, mode) - a value computed from the answers that exist;
    * a label ("Not stated") - not a guess at the value, an explicit group that keeps
      the non-answer visible and keeps the column analysable.

    A number is never turned into a label: a numeric column stays numeric, because a
    text label there would end every count, mean and correlation on it.
    """
    if missing_share <= 0:
        return "none", "", "No missing values, nothing to fill."

    observed = series.dropna()
    # A numeric column can arrive as text (junk codes, stray spaces): coerce before deciding.
    numeric = (
        pd.to_numeric(series, errors="coerce")
        if pd.api.types.is_numeric_dtype(series) or role == "numeric"
        else None
    )
    is_numeric = numeric is not None and numeric.notna().sum() > 0

    if role == ROLE_ID:
        return METHOD_CONSTANT, constant, (
            "Identifier column: a placeholder label keeps every row addressable, and the "
            "column is never used in the analysis, so nothing is claimed about a person."
        )

    if role == ROLE_MULTI:
        return METHOD_CONSTANT, constant, (
            "Multi-select column: an empty cell means the respondent skipped the question, "
            f"not that the data is missing. A separate '{constant}' label keeps the blank "
            "visible instead of inventing people who use a technology they never named, "
            "and it is left out of the option counts."
        )

    if not is_numeric:
        values = observed.astype(str)
        cardinality = int(values.nunique())
        mode = values.mode()
        mode_share = float((values == mode.iloc[0]).mean() * 100) if not mode.empty else 0.0
        if missing_share <= MAX_MODE_SHARE_FOR_CATEGORICAL:
            return METHOD_MODE, "", (
                f"Categorical with {cardinality} values and only {missing_share:.1f}% missing: "
                f"filling with the most common value '{mode.iloc[0] if not mode.empty else ''}' "
                f"({mode_share:.1f}% of those who answered) keeps the distribution close to "
                "what it was."
            )
        return METHOD_CONSTANT, constant, (
            f"{missing_share:.1f}% missing across {cardinality} distinct values: too empty to "
            f"guess a value for, so the blanks carry an explicit '{constant}' label. That is a "
            "label, not an estimate: it says 'this person did not say', and it keeps every "
            "count on the column possible."
        )

    # Numeric: estimate from the values that exist, and say when the column is thin.
    thin = (
        f" {missing_share:.1f}% of the column was empty, so this is an estimate, not a "
        "measurement."
        if missing_share > MAX_IMPUTABLE_SHARE
        else ""
    )
    skew = _skew(numeric)
    if abs(skew) < SYMMETRIC_SKEW:
        return METHOD_MEAN, "", (
            f"Numeric and close to symmetric (skew {skew:+.2f}), so the mean sits near the "
            "middle of the distribution and is the natural fill." + thin
        )
    direction = "high" if skew > 0 else "low"
    return METHOD_MEDIAN, "", (
        f"Numeric and skewed {direction} (skew {skew:+.2f}): the mean is pulled by the tail, "
        "the median is not, so the median is the safer fill." + thin
    )


def fill_kind(method: str, role: str) -> str:
    """What kind of fill a method is, in the words the plan table shows."""
    if method in ("none", METHOD_LEFT):
        return "left blank"
    if method == METHOD_CONSTANT:
        return "label, not an estimate"
    if method == METHOD_MODE:
        return "estimate (most common value)"
    if method == METHOD_MEDIAN:
        return "estimate (median)"
    if method == METHOD_MEAN:
        return "estimate (mean)"
    return ""


def build_imputation_plan(
    df: pd.DataFrame, profile: pd.DataFrame | None = None, constant: str = CONSTANT_TEXT
) -> pd.DataFrame:
    """One row per column with a missing value: the chosen method and the reason."""
    profile = profile if profile is not None else column_profile(df)
    total = max(len(df), 1)
    rows = []
    for _, row in profile.iterrows():
        column = row["Column"]
        missing = int(df[column].isna().sum())
        share = missing / total * 100
        if missing == 0:
            continue
        method, value, reason = recommend_method(df[column], row["Detected role"], share, constant)
        series = df[column]
        rows.append(
            {
                "Column": column,
                "Type": row["Detected role"],
                "Missing": missing,
                "Missing %": round(share, 2),
                "Method": method,
                "Fill type": fill_kind(method, row["Detected role"]),
                "Fill value": value,
                "Why": reason,
                "Skew": round(_skew(series), 2) if pd.api.types.is_numeric_dtype(series) else None,
                "Distinct": int(series.nunique(dropna=True)),
            }
        )
    columns = ["Column", "Type", "Missing", "Missing %", "Method", "Fill type", "Fill value",
               "Why", "Skew", "Distinct"]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)[columns].sort_values("Missing %", ascending=False).reset_index(drop=True)


METHOD_CHOICES = [METHOD_MEDIAN, METHOD_MEAN, METHOD_MODE, METHOD_CONSTANT, METHOD_LEFT]


def reason_for_method(
    series: pd.Series,
    role: str,
    missing_share: float,
    method: str,
    constant: str = CONSTANT_TEXT,
) -> str:
    """Explain a method that may not be the recommended one.

    The user is allowed to overrule the recommendation, so the sentence has to
    follow the choice on screen: a column switched to mean must not still be
    described as a median fill.
    """
    values = series.dropna()
    if method in ("none", METHOD_LEFT):
        if role == ROLE_MULTI:
            return (
                "Left missing: an empty cell in a multi-select column means the respondent did "
                "not answer, so filling it would invent choices."
            )
        if missing_share > MAX_IMPUTABLE_SHARE:
            return (
                f"Left missing: {missing_share:.1f}% of the column is empty, so filling it would "
                "replace the real distribution with an invented one."
            )
        return f"Left missing by choice; the questions on this column use the {int(values.count()):,} answers that exist."

    if method == METHOD_MEDIAN:
        skew = _skew(series)
        note = "" if abs(skew) >= SYMMETRIC_SKEW else " Note: this column is close to symmetric, so the mean would be just as fair."
        return f"Median: the column is skewed ({skew:+.2f}), so the mean would be pulled by the tail and the median would not.{note}"
    if method == METHOD_MEAN:
        skew = _skew(series)
        if abs(skew) < SYMMETRIC_SKEW:
            return (
                f"Mean: with skew {skew:+.2f} the mean sits near the middle of the distribution, "
                "so it is a fair summary of a typical respondent."
            )
        return (
            f"Mean: skew {skew:+.2f} means this column is not symmetric, so the mean is pulled "
            "toward the tail — you chose it, but the median is usually the safer fill here."
        )
    if method == METHOD_MODE:
        mode = values.mode()
        share = float((values == mode.iloc[0]).mean() * 100) if not mode.empty else 0.0
        label = mode.iloc[0] if not mode.empty else "-"
        return f"Mode: '{label}' is the most common value ({share:.1f}% of those who answered), so filling keeps the shape of the column."
    if method == METHOD_CONSTANT:
        return (
            f"Constant '{constant}': the non-answers stay visible as their own group instead of "
            "being poured into an existing category."
        )
    return ""


def rebuild_plan_reasons(df: pd.DataFrame, plan: pd.DataFrame, constant: str = CONSTANT_TEXT) -> pd.DataFrame:
    """Recompute the reason and the fill value of every row from its current method."""
    out = plan.copy()
    if out.empty:
        return out
    reasons, values, kinds = [], [], []
    for _, row in out.iterrows():
        column, method = row["Column"], row["Method"]
        if column not in df.columns:
            reasons.append(row.get("Why", ""))
            values.append(row.get("Fill value", ""))
            kinds.append(row.get("Fill type", fill_kind(method, row.get("Type", ""))))
            continue
        series = df[column]
        share = float(series.isna().mean() * 100)
        reasons.append(reason_for_method(series, row["Type"], share, method, constant))
        if method == METHOD_CONSTANT:
            values.append(row.get("Fill value") or constant)
        elif method in (METHOD_MEDIAN, METHOD_MEAN, METHOD_MODE):
            filled = fill_value(series, method, constant)
            if isinstance(filled, (int, float, np.floating)):
                values.append(round(float(filled), 3))
            else:
                values.append("" if filled is None else str(filled))
        else:
            values.append("")
        kinds.append(fill_kind(method, row.get("Type", "")))
    out["Why"] = reasons
    out["Fill value"] = values
    out["Fill type"] = kinds
    return out


def fill_value(series: pd.Series, method: str, constant: str = CONSTANT_TEXT):
    """The single value used to fill a column."""
    values = series.dropna()
    if values.empty:
        return np.nan
    if method == METHOD_MEDIAN:
        return values.median()
    if method == METHOD_MEAN:
        return values.mean()
    if method == METHOD_MODE:
        mode = values.mode()
        return mode.iloc[0] if not mode.empty else np.nan
    if method == METHOD_CONSTANT:
        return constant
    return np.nan


def apply_imputation(
    df: pd.DataFrame, plan: pd.DataFrame, constant: str = CONSTANT_TEXT
) -> tuple[pd.DataFrame, list[dict]]:
    """Fill the columns the plan says to fill, and log every one of them."""
    out = df.copy()
    log: list[dict] = []
    for _, row in plan.iterrows():
        column, method = row["Column"], row["Method"]
        if column not in out.columns or method in ("none", METHOD_LEFT):
            continue
        before = int(out[column].isna().sum())
        if method in (METHOD_MEDIAN, METHOD_MEAN) and not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = pd.to_numeric(out[column], errors="coerce")
            before = int(out[column].isna().sum())
        value = row["Fill value"] if method == METHOD_CONSTANT else fill_value(out[column], method, constant)
        if value is None or (isinstance(value, float) and np.isnan(value)):
            # Nothing to estimate from (an empty column): fall back to the label so the
            # run still ends with no blanks, and say so.
            value = constant
            method = METHOD_CONSTANT
        out[column] = out[column].fillna(value)
        after = int(out[column].isna().sum())
        log.append(
            {
                "column": column,
                "method": method,
                "value": (
                    str(round(float(value), 3))
                    if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool)
                    else str(value)
                ),
                "filled": before - after,
                "why": row["Why"],
            }
        )
    return out, log


def plan_summary(plan: pd.DataFrame) -> dict:
    """Counts for the dashboard: how many columns filled, how many left, why."""
    if plan.empty:
        return {"columns": 0, "filled": 0, "left": 0, "cells_filled": 0}
    left = plan[plan["Method"].isin([METHOD_LEFT, "none"])]
    filled = plan[~plan["Method"].isin([METHOD_LEFT, "none"])]
    labels = filled[filled["Method"] == METHOD_CONSTANT]
    estimates = filled[filled["Method"] != METHOD_CONSTANT]
    return {
        "columns": int(len(plan)),
        "filled": int(len(filled)),
        "left": int(len(left)),
        "cells_filled": int(filled["Missing"].sum()),
        "cells_left": int(left["Missing"].sum()),
        "label_columns": int(len(labels)),
        "estimate_columns": int(len(estimates)),
    }


# ====================================================================================================
# 8. EDA: frequencies, grouping, correlation, tests
# ====================================================================================================

def frequency_table(series: pd.Series, top_n: int = 20, dropna: bool = True) -> pd.DataFrame:
    """Value counts with share and a running cumulative share."""
    values = series.dropna() if dropna else series
    counts = values.astype(str).value_counts().head(top_n)
    total = max(len(values), 1)
    table = pd.DataFrame(
        {
            "Value": counts.index.astype(str),
            "Count": counts.values,
        }
    )
    table["Share %"] = (table["Count"] / total * 100).round(2)
    table["Cumulative %"] = table["Share %"].cumsum().round(2)
    return table.reset_index(drop=True)


def groupby_aggregate(
    df: pd.DataFrame,
    by: str | list[str],
    target: str | None = None,
    aggs: list[str] | None = None,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Group rows and aggregate.

    With a numeric target the result is a mean/sum/... per group; without one it
    is a simple row count per group.
    """
    aggs = aggs or (["mean", "median", "count"] if target else ["count"])
    if target is None:
        result = df.groupby(by, dropna=False).size().reset_index(name="Rows")
        result = result.sort_values("Rows", ascending=False)
    else:
        if not pd.api.types.is_numeric_dtype(df[target]):
            raise ValueError(f"'{target}' is not numeric, so it cannot be aggregated.")
        usable = [a for a in aggs if a in {"mean", "median", "sum", "min", "max", "std", "count"}]
        result = (
            df.groupby(by, dropna=False)[target]
            .agg(usable)
            .reset_index()
            .sort_values(usable[0], ascending=False)
        )
        for col in result.columns:
            if result[col].dtype.kind == "f":
                result[col] = result[col].round(2)
    if top_n:
        result = result.head(top_n)
    return result.reset_index(drop=True)


def correlation_matrix(
    df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson"
) -> pd.DataFrame:
    """Correlation matrix of numeric columns."""
    columns = columns or df.select_dtypes("number").columns.tolist()
    columns = [c for c in columns if pd.api.types.is_numeric_dtype(df[c])]
    if len(columns) < 2:
        raise ValueError("Correlation needs at least two numeric columns.")
    return df[columns].corr(method=method, numeric_only=True).round(3)


def top_correlations(
    df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson", n: int = 10
) -> pd.DataFrame:
    """The strongest column pairs, ignoring the diagonal."""
    corr = correlation_matrix(df, columns, method)
    pairs = []
    cols = corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                pairs.append(
                    {"Column A": cols[i], "Column B": cols[j], "Correlation": round(float(value), 3)}
                )
    table = pd.DataFrame(pairs)
    if table.empty:
        return table
    table["Strength"] = table["Correlation"].abs()
    return table.sort_values("Strength", ascending=False).drop(columns="Strength").head(n).reset_index(drop=True)


def multi_select_frequency(
    df: pd.DataFrame, column: str, top_n: int = 15, separator: str = MULTI_SELECT_SEPARATOR
) -> pd.DataFrame:
    """Count each option inside a multi-select column.

    One cell can hold 'Python;SQL;Rust'; each option is counted once per
    respondent, so the percentages are 'share of respondents who use it'.
    """
    values = df[column].dropna().astype(str)
    # The imputation plan fills a skipped multi-select with a label. It is not an
    # option anybody chose, so it is counted separately and kept out of the shares.
    label = "Not stated"
    label_rows = int((values.str.strip().str.lower() == label.lower()).sum())
    values = values[values.str.strip().str.lower() != label.lower()]
    if values.empty:
        return pd.DataFrame(columns=["Option", "Count", "Share of respondents %"])
    exploded = (
        values.str.split(separator)
        .explode()
        .str.strip()
        .replace("", np.nan)
        .dropna()
    )
    counts = exploded.value_counts().head(top_n)
    respondents = len(values)
    table = pd.DataFrame(
        {
            "Option": counts.index,
            "Count": counts.values,
            "Share of respondents %": (counts.values / respondents * 100).round(2),
        }
    )
    return table.reset_index(drop=True)


def crosstab_table(
    df: pd.DataFrame, row_col: str, col_col: str, normalise: bool = True
) -> pd.DataFrame:
    """Cross-tabulation of two categorical columns."""
    table = pd.crosstab(df[row_col], df[col_col], dropna=True)
    if normalise and table.size:
        return (table.div(table.sum(axis=1), axis=0) * 100).round(2)
    return table


def relationship_summary(
    df: pd.DataFrame, x: str, y: str
) -> dict:
    """Describe the relationship between two columns with a suitable test.

    numeric vs numeric -> Pearson and Spearman correlation
    categorical vs numeric -> group means plus Kruskal-Wallis (or ANOVA) test
    categorical vs categorical -> chi-square test of independence
    """
    numeric_x = pd.api.types.is_numeric_dtype(df[x])
    numeric_y = pd.api.types.is_numeric_dtype(df[y])
    pair = df[[x, y]].dropna()
    result: dict = {"x": x, "y": y, "rows_used": int(len(pair))}

    if len(pair) < 10:
        result["note"] = "Not enough complete rows for a reliable test."
        return result

    try:
        from scipy import stats
    except Exception:  # pragma: no cover - scipy ships with seaborn/pandas stacks
        stats = None

    if numeric_x and numeric_y:
        result["type"] = "numeric vs numeric"
        result["pearson"] = round(float(pair[x].corr(pair[y], method="pearson")), 4)
        result["spearman"] = round(float(pair[x].corr(pair[y], method="spearman")), 4)
        if stats is not None:
            rho, p = stats.spearmanr(pair[x], pair[y])
            result["p_value"] = float(f"{p:.3g}") if p == p else None
        result["interpretation"] = _strength(result["pearson"])
        return result

    if numeric_x != numeric_y:
        cat, num = (y, x) if numeric_x else (x, y)
        result["type"] = "categorical vs numeric"
        groups = [g[num].dropna().values for _, g in pair.groupby(pair[cat].astype(str)) if len(g) > 1]
        summary = (
            pair.groupby(pair[cat].astype(str))[num]
            .agg(["count", "mean", "median"])
            .round(2)
            .sort_values("mean", ascending=False)
        )
        result["group_means"] = summary.reset_index().rename(columns={"index": cat})
        result["highest_mean_group"] = str(summary.index[0]) if len(summary) else None
        result["lowest_mean_group"] = str(summary.index[-1]) if len(summary) else None
        result["mean_gap"] = (
            round(float(summary["mean"].iloc[0] - summary["mean"].iloc[-1]), 2)
            if len(summary) > 1
            else 0.0
        )
        if stats is not None and len(groups) >= 2:
            try:
                h, p = stats.kruskal(*groups)
                result["test"] = "Kruskal-Wallis"
                result["p_value"] = float(f"{p:.3g}")
                result["significant"] = bool(p < 0.05)
            except Exception:
                pass
        return result

    result["type"] = "categorical vs categorical"
    table = pd.crosstab(pair[x].astype(str), pair[y].astype(str))
    if stats is not None and table.size:
        chi2, p, dof, _ = stats.chi2_contingency(table)
        result["test"] = "Chi-square"
        result["chi2"] = round(float(chi2), 2)
        result["dof"] = int(dof)
        result["p_value"] = float(f"{p:.3g}")
        result["significant"] = bool(p < 0.05)
    result["crosstab"] = table
    return result


def _strength(value: float) -> str:
    magnitude = abs(value)
    if magnitude >= 0.7:
        return "strong"
    if magnitude >= 0.4:
        return "moderate"
    if magnitude >= 0.2:
        return "weak"
    return "very weak"


def numeric_profile(df: pd.DataFrame, column: str) -> dict:
    """Distribution facts for one numeric column, used by the EDA page."""
    series = df[column].dropna()
    if series.empty:
        return {}
    return {
        "count": int(series.count()),
        "mean": round(float(series.mean()), 3),
        "median": round(float(series.median()), 3),
        "mode": round(float(series.mode().iloc[0]), 3) if not series.mode().empty else None,
        "std": round(float(series.std()), 3) if len(series) > 1 else 0.0,
        "min": round(float(series.min()), 3),
        "max": round(float(series.max()), 3),
        "q1": round(float(series.quantile(0.25)), 3),
        "q3": round(float(series.quantile(0.75)), 3),
        "skew": round(float(series.skew()), 3) if len(series) > 2 else 0.0,
    }


# ====================================================================================================
# 9. CHARTS: the seven Plotly figures
# ====================================================================================================

CHART_TYPES = [
    "Histogram",
    "Bar chart",
    "Pie chart",
    "Box plot",
    "Scatter plot",
    "Line chart",
    "Correlation heatmap",
]


def _theme(fig: go.Figure, title: str, x_title: str | None = None, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(text=title, font=dict(size=16, color=DARK_TEXT)),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=DARK_TEXT),
        colorway=PALETTE,
        margin=dict(l=60, r=30, t=60, b=60),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    if x_title:
        fig.update_xaxes(title_text=x_title, gridcolor="#2A2F3A")
    if y_title:
        fig.update_yaxes(title_text=y_title, gridcolor="#2A2F3A")
    return fig


def histogram(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
    colour_by: str | None = None,
    trim_outliers: bool = True,
) -> go.Figure:
    """Histogram of one numeric column.

    With trim_outliers the chart hides values beyond 1.5 x IQR so one impossible
    value (a 999 in a column of years) cannot flatten the whole picture. The
    caption says how many rows were hidden, so nothing is silently dropped.
    """
    data = df
    title = f"Distribution of {column}"
    if trim_outliers:
        series = df[column]
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr and iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            data = df[series.isna() | ((series >= low) & (series <= high))]
            if len(data) < len(df):
                title = (
                    f"Distribution of {column} "
                    f"({len(data):,} of {len(df):,} rows; {low:.1f} to {high:.1f})"
                )
    fig = px.histogram(
        data, x=column, nbins=bins, color=colour_by, color_discrete_sequence=PALETTE
    )
    return _theme(fig, title, column, "Rows")


def bar_chart(
    df: pd.DataFrame,
    column: str,
    top_n: int = 15,
    horizontal: bool = True,
    agg_column: str | None = None,
    agg_func: str = "mean",
) -> go.Figure:
    """Bar chart of the top categories, by count or by an aggregated measure."""
    if agg_column:
        grouped = (
            df.groupby(df[column].astype(str))[agg_column]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(top_n)
            .reset_index()
        )
        grouped.columns = [column, agg_func]
        y_values = agg_func
        title = f"{agg_func.title()} of {agg_column} by {column}"
    else:
        grouped = (
            df[column].astype(str).value_counts().head(top_n).reset_index()
        )
        grouped.columns = [column, "Count"]
        y_values = "Count"
        title = f"Most frequent {column} (top {top_n})"

    if horizontal:
        fig = px.bar(
            grouped.iloc[::-1], x=y_values, y=column, orientation="h",
            color=y_values, color_continuous_scale="Teal",
        )
        fig.update_layout(coloraxis_showscale=False)
        return _theme(fig, title, y_values, column)
    fig = px.bar(grouped, x=column, y=y_values, color=y_values, color_continuous_scale="Teal")
    fig.update_layout(coloraxis_showscale=False)
    return _theme(fig, title, column, y_values)


def pie_chart(df: pd.DataFrame, column: str, top_n: int = 10) -> go.Figure:
    counts = df[column].astype(str).value_counts().head(top_n).reset_index()
    counts.columns = [column, "Count"]
    fig = px.pie(counts, names=column, values="Count", hole=0.35,
                 color_discrete_sequence=PALETTE)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return _theme(fig, f"Share of {column}")


def box_plot(
    df: pd.DataFrame, y_column: str, x_column: str | None = None, points: str = "outliers"
) -> go.Figure:
    fig = px.box(
        df, y=y_column, x=x_column, color=x_column, points=points,
        color_discrete_sequence=PALETTE,
    )
    title = f"{y_column} by {x_column}" if x_column else f"Box plot of {y_column}"
    fig = _theme(fig, title, x_column or "", y_column)
    if x_column:
        fig.update_layout(showlegend=False)
    return fig


def scatter_plot(
    df: pd.DataFrame, x_column: str, y_column: str, colour_by: str | None = None,
    trendline: bool = False,
) -> go.Figure:
    fig = px.scatter(
        df, x=x_column, y=y_column, color=colour_by, opacity=0.65,
        color_discrete_sequence=PALETTE,
        trendline="ols" if trendline else None,
    )
    return _theme(fig, f"{y_column} vs {x_column}", x_column, y_column)


def line_chart(df: pd.DataFrame, x_column: str, y_column: str, colour_by: str | None = None) -> go.Figure:
    data = df.sort_values(x_column) if pd.api.types.is_numeric_dtype(df[x_column]) else df
    fig = px.line(data, x=x_column, y=y_column, color=colour_by,
                  color_discrete_sequence=PALETTE)
    return _theme(fig, f"{y_column} over {x_column}", x_column, y_column)


def heatmap(df: pd.DataFrame, columns: list[str] | None = None, method: str = "pearson") -> go.Figure:
    matrix = correlation_matrix(df, columns, method)
    fig = px.imshow(
        matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    return _theme(fig, f"{method.title()} correlation heatmap")


def missing_bar(missing_table: pd.DataFrame, top_n: int = 25) -> go.Figure:
    table = missing_table[missing_table["Missing"] > 0].head(top_n).iloc[::-1]
    fig = px.bar(
        table, x="Missing %", y="Column", orientation="h",
        color="Missing %", color_continuous_scale="Reds",
        hover_data=["Missing"],
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_yaxes(title_text="")
    return _theme(fig, "Missing values by column (%)", "Missing %", "")


def multi_select_bar(df: pd.DataFrame, column: str, top_n: int = 15) -> go.Figure:
    table = multi_select_frequency(df, column, top_n).iloc[::-1]
    fig = px.bar(
        table, x="Count", y="Option", orientation="h",
        color="Count", color_continuous_scale="Teal",
        hover_data=["Share of respondents %"],
    )
    fig.update_layout(coloraxis_showscale=False)
    return _theme(fig, f"{column}: options chosen (top {top_n})", "Respondents", "")


def figure_to_html(fig: go.Figure) -> str:
    """Self-contained HTML for downloading one chart."""
    return fig.to_html(include_plotlyjs="cdn", full_html=True)


# ====================================================================================================
# 10. PREPROCESSING: encoding and scaling
# ====================================================================================================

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


# ====================================================================================================
# 11. MODELLING (extra): train, compare, explain
# ====================================================================================================

MAX_CATEGORICAL_FOR_MODEL = 40
BAND_PATTERN = r"^\s*\d+\s*[-\u2013]\s*\d+"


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


# ====================================================================================================
# 12. REPORT: PDF and chart exports
# ====================================================================================================

matplotlib.use("Agg")


# --------------------------------------------------------------------------- #
# Static charts (matplotlib) used inside the PDF
# --------------------------------------------------------------------------- #


def _dark_axes(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(DARK_PANEL)
    ax.set_title(title, color=DARK_TEXT, fontsize=11, pad=8)
    ax.set_xlabel(xlabel, color=DARK_MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=DARK_MUTED, fontsize=8)
    ax.tick_params(colors=DARK_MUTED, labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#2A2F3A")


def _figure_to_image(fig, width_mm: float = 165) -> Image:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight",
                facecolor=DARK_BG)
    plt.close(fig)
    buffer.seek(0)
    img = Image(buffer)
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth = width_mm * mm
    img.drawHeight = width_mm * mm * ratio
    return img


def static_missing_chart(missing_table: pd.DataFrame, top_n: int = 15):
    table = missing_table[missing_table["Missing"] > 0].head(top_n)
    if table.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(table) + 1.2), facecolor=DARK_BG)
    ax.barh(table["Column"][::-1], table["Missing %"][::-1], color=PALETTE[1])
    _dark_axes(ax, "Missing values by column (%)", "Missing %")
    return _figure_to_image(fig)


def static_top_values(series: pd.Series, title: str, top_n: int = 12):
    counts = series.dropna().astype(str).value_counts().head(top_n)
    if counts.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(counts) + 1.2), facecolor=DARK_BG)
    labels = [str(v)[:38] for v in counts.index][::-1]
    ax.barh(labels, counts.values[::-1], color=PALETTE[0])
    _dark_axes(ax, title, "Rows")
    return _figure_to_image(fig)


def static_histogram(series: pd.Series, title: str):
    values = series.dropna()
    if values.empty:
        return None
    fig, ax = plt.subplots(figsize=(7, 3), facecolor=DARK_BG)
    ax.hist(values, bins=30, color=PALETTE[4], edgecolor=DARK_BG)
    _dark_axes(ax, title, "", "Rows")
    return _figure_to_image(fig)


def static_heatmap(corr: pd.DataFrame):
    if corr.empty or len(corr.columns) < 2:
        return None
    fig, ax = plt.subplots(figsize=(7, 6), facecolor=DARK_BG)
    image = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels([c[:16] for c in corr.columns], rotation=90, fontsize=6)
    ax.set_yticklabels([c[:16] for c in corr.index], fontsize=6)
    ax.set_title("Correlation heatmap", color=DARK_TEXT, fontsize=11)
    ax.tick_params(colors=DARK_MUTED)
    colour_bar = fig.colorbar(image, ax=ax, fraction=0.04)
    colour_bar.ax.tick_params(colors=DARK_MUTED, labelsize=6)
    return _figure_to_image(fig)


# --------------------------------------------------------------------------- #
# PDF document
# --------------------------------------------------------------------------- #


def _styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=20,
            textColor=colors.HexColor(DARK_TEXT), alignment=TA_LEFT, spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=13,
            textColor=colors.HexColor(DARK_ACCENT), spaceBefore=14, spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "body", parent=base["BodyText"], fontName="Helvetica", fontSize=9,
            textColor=colors.HexColor(DARK_TEXT), leading=13,
        ),
        "small": ParagraphStyle(
            "small", parent=base["BodyText"], fontName="Helvetica", fontSize=7.5,
            textColor=colors.HexColor(DARK_MUTED), leading=10,
        ),
    }


def _table_style(header_bg: str = DARK_PANEL) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor(DARK_ACCENT)),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(DARK_TEXT)),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor(DARK_BG)),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.HexColor(DARK_BG), colors.HexColor("#12161E")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#2A2F3A")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
    )


def _dataframe_table(df: pd.DataFrame, max_rows: int = 20) -> Table:
    frame = df.head(max_rows).copy()
    data = [list(frame.columns)] + frame.astype(str).values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(_table_style())
    return table


def _page_background(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.HexColor(DARK_BG))
    canvas.rect(0, 0, A4[0], A4[1], stroke=0, fill=1)
    canvas.setFillColor(colors.HexColor(DARK_MUTED))
    canvas.setFont("Helvetica", 7)
    canvas.drawString(18 * mm, 10 * mm, "Automated Data Analysis Platform")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(
    dataset_name: str,
    overview: dict,
    quality: dict,
    numeric_summary: pd.DataFrame,
    missing_table: pd.DataFrame,
    dtypes: pd.DataFrame,
    top_categories: dict[str, pd.Series],
    cleaning_log: list[dict] | None = None,
    correlation: pd.DataFrame | None = None,
    answers: list[tuple[str, str]] | None = None,
) -> bytes:
    """Assemble the analysis report and return the PDF bytes."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=18 * mm,
        title=f"Analysis report - {dataset_name}",
    )
    style = _styles()
    story: list = []

    story.append(Paragraph("Data Analysis Report", style["title"]))
    story.append(
        Paragraph(
            f"{dataset_name} &nbsp;|&nbsp; generated {datetime.now():%Y-%m-%d %H:%M}",
            style["small"],
        )
    )
    story.append(Spacer(1, 8))

    story.append(Paragraph("1. Dataset overview", style["h2"]))
    overview_rows = [
        ["Rows", f"{overview['rows']:,}"],
        ["Columns", f"{overview['columns']}"],
        ["Numeric columns", f"{overview['numeric_columns']}"],
        ["Categorical columns", f"{overview['categorical_columns']}"],
        ["Multi-select columns", f"{overview['multi_select_columns']}"],
        ["Missing cells", f"{overview['missing_cells']:,} ({overview['missing_pct']}%)"],
        ["Duplicate rows", f"{overview['duplicate_rows']:,}"],
        ["Memory", f"{overview['memory_mb']} MB"],
    ]
    overview_table = Table([["Measure", "Value"]] + overview_rows)
    overview_table.setStyle(_table_style())
    story.append(overview_table)

    story.append(Paragraph("2. Data quality", style["h2"]))
    story.append(
        Paragraph(
            f"Quality score: <b>{quality['score']}/100</b> (grade {quality['grade']}). "
            + " ".join(quality["findings"][:4]),
            style["body"],
        )
    )
    story.append(Spacer(1, 6))
    story.append(_dataframe_table(quality["missing"], max_rows=15))

    chart = static_missing_chart(quality["missing"])
    if chart is not None:
        story.append(Spacer(1, 8))
        story.append(chart)

    if not quality["anomalies"].empty:
        story.append(Paragraph("Impossible or sentinel values", style["h2"]))
        story.append(_dataframe_table(quality["anomalies"], max_rows=15))

    story.append(PageBreak())
    story.append(Paragraph("3. Column types", style["h2"]))
    story.append(_dataframe_table(dtypes, max_rows=40))

    if not numeric_summary.empty:
        story.append(Paragraph("4. Descriptive statistics", style["h2"]))
        story.append(_dataframe_table(numeric_summary, max_rows=20))

    if top_categories:
        story.append(PageBreak())
        story.append(Paragraph("5. Most frequent values", style["h2"]))
        for column, series in list(top_categories.items())[:4]:
            chart = static_top_values(series, f"Top values of {column}")
            if chart is not None:
                story.append(KeepTogether([chart, Spacer(1, 6)]))

    if correlation is not None and not correlation.empty:
        story.append(PageBreak())
        story.append(Paragraph("6. Correlation", style["h2"]))
        heat = static_heatmap(correlation)
        if heat is not None:
            story.append(heat)

    if cleaning_log:
        story.append(PageBreak())
        story.append(Paragraph("7. Cleaning log", style["h2"]))
        log_table = pd.DataFrame(cleaning_log)[
            [c for c in ["step", "detail"] if c in pd.DataFrame(cleaning_log).columns]
        ]
        story.append(_dataframe_table(log_table, max_rows=40))

    if answers:
        story.append(PageBreak())
        story.append(Paragraph("8. Analysis answers", style["h2"]))
        for question, answer in answers:
            story.append(Paragraph(f"<b>{question}</b>", style["body"]))
            story.append(Paragraph(answer, style["small"]))
            story.append(Spacer(1, 6))

    doc.build(story, onFirstPage=_page_background, onLaterPages=_page_background)
    return buffer.getvalue()


def build_figures_zip(figures: dict[str, str]) -> bytes:
    """Zip of chart HTML files, one per generated chart."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, html in figures.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in name)[:80]
            archive.writestr(f"{safe or 'chart'}.html", html)
    return buffer.getvalue()


# ====================================================================================================
# 13. ONE-CLICK PASS: detect, clean, impute, analyse
# ====================================================================================================

def _auto_log(step: str, detail: str, rows_before: int, rows_after: int, **extra) -> dict:
    entry = {
        "step": step,
        "detail": detail,
        "rows_before": int(rows_before),
        "rows_after": int(rows_after),
    }
    entry.update(extra)
    return entry


def _generic_domain_rules(df: pd.DataFrame, numeric: list[str]) -> dict:
    """A range rule only where the data itself makes a value impossible.

    A column that is otherwise positive and has a handful of negatives is
    holding impossible values (a negative salary, a negative number of years).
    The rule is derived from the column, not typed by hand, so it travels to any
    dataset.
    """
    rules: dict[str, tuple[float | None, float | None]] = {}
    candidates = list(numeric) + [c for c in df.columns if c not in numeric]
    for column in candidates:
        coerced = pd.to_numeric(df[column], errors="coerce")
        # A column of numbers stored as text (with a few "unknown" cells) is still a
        # number column: the rule has to reach it too.
        if coerced.notna().mean() < 0.9:
            continue
        series = coerced.dropna()
        if series.empty or len(series) < 20:
            continue
        negative_share = float((series < 0).mean())
        low = None
        if 0 < negative_share < 0.02 and series.median() > 0:
            low = 0.0
        # A maximum hundreds of times the 99th percentile is a typo or a placeholder
        # (999999999 in a salary column), not a real observation.
        high = None
        p99 = float(series.quantile(0.99))
        if p99 > 0 and float(series.max()) > 100 * p99:
            high = float(p99 * 100)
        if low is not None or high is not None:
            rules[column] = (low, high)
    return rules


def drop_near_duplicates(df: pd.DataFrame, id_columns: list[str]) -> tuple[pd.DataFrame, int]:
    """Remove rows identical on every non-id column that carry enough answers."""
    compare = [c for c in df.columns if c not in id_columns]
    if not compare:
        return df, 0
    filled = df[compare].notna().sum(axis=1)
    mask = df[compare].duplicated(keep="first") & (filled >= 5)
    return df[~mask].reset_index(drop=True), int(mask.sum())


def repair_implausible_numbers(frame: pd.DataFrame, steps: list) -> pd.DataFrame:
    """Set to missing the numbers the column itself says cannot be real.

    Two cases, both read off the column rather than typed by hand:

    * a maximum hundreds of times the 99th percentile is a placeholder or a typo
      (999999999 in a salary column), not an observation;
    * a handful of negatives in a column that is otherwise positive (a negative
      salary, a negative number of years).

    The values become missing here and the imputation step fills them like any other
    gap, so the analysis never averages a placeholder into a mean.
    """
    for column in frame.columns:
        series = pd.to_numeric(frame[column], errors="coerce")
        non_null = int(frame[column].notna().sum())
        if non_null == 0:
            continue
        # A numeric column is numeric even when most of it is missing; a text column
        # only counts if what it does hold is numbers.
        if not pd.api.types.is_numeric_dtype(frame[column]):
            if series.notna().sum() / non_null < 0.9:
                continue
        values = series.dropna()
        if len(values) < 20:
            continue
        p99 = float(values.quantile(0.99))
        if p99 > 0:
            cap = p99 * 100
            bad = series.notna() & (series > cap)
            count = int(bad.sum())
            if count:
                frame.loc[bad, column] = np.nan
                steps.append(_auto_log(
                    "Plausibility rule",
                    f"'{column}': {count} value(s) above {cap:,.0f} (100x the 99th percentile) "
                    "set to missing, then filled",
                    len(frame), len(frame)))
        negatives = series.notna() & (series < 0)
        if float((values < 0).mean()) < 0.02 and values.median() > 0 and int(negatives.sum()):
            count = int(negatives.sum())
            frame.loc[negatives, column] = np.nan
            steps.append(_auto_log(
                "Plausibility rule",
                f"'{column}': {count} negative value(s) in an otherwise positive column "
                "set to missing, then filled",
                len(frame), len(frame)))
    return frame


def repair_banded_columns(frame: pd.DataFrame, steps: list) -> pd.DataFrame:
    """A banded column (25-34, 45-54) must hold one of its bands.

    A bare number or a stray word in such a column is a bad value, not a category, so
    it becomes missing here and the imputation step fills it like any other gap. This
    is what keeps the analysis of age groups free of a "6" or a "999" band.
    """
    for column in frame.columns:
        series = frame[column]
        if not is_text_column(series):
            continue
        values = series.dropna().astype(str).str.strip()
        if values.empty:
            continue
        if values.str.match(BAND_PATTERN).mean() < 0.5:
            continue
        # Only a bare number is wrong here ("6", "999"); real answers such as
        # "Under 18 years old" or "Prefer not to answer" stay as their own category.
        as_number = pd.to_numeric(values.str.extract(r"^(-?\d+(?:\.\d+)?)$", expand=False),
                                  errors="coerce")
        numeric_rows = series.astype(str).str.strip().str.match(r"^-?\d+(?:\.\d+)?$")
        bad = series.notna() & numeric_rows
        count = int(bad.sum())
        if count:
            frame.loc[bad, column] = np.nan
            steps.append(
                _auto_log(
                    "Plausibility rule",
                    f"'{column}': {count} bare number(s) where a band was expected, set to missing and filled",
                    len(frame),
                    len(frame),
                )
            )
    return frame


def run_auto_pipeline(df: pd.DataFrame, impute: bool = True) -> dict:
    """Run detection, cleaning and imputation end to end.

    Returns a dictionary with the cleaned frame, a readable log, the skipped
    columns and a summary of the run.
    """
    original = df.copy()
    rows_start = len(original)
    steps: list[dict] = []
    skipped: list[dict] = []

    try:
        profile = analyse_columns(original)["profile"]
        groups = analyse_columns(original)
    except Exception as exc:  # noqa: BLE001
        return {
            "df": original,
            "log": [_auto_log("Detect", f"Could not profile the dataset: {exc}", rows_start, rows_start)],
            "skipped": [],
            "summary": {"failed": True},
        }

    steps.append(
        _auto_log(
            "Detect",
            f"{rows_start:,} rows x {original.shape[1]} columns; "
            f"{len(groups['numeric'])} numeric, {len(groups['categorical'])} categorical, "
            f"{len(groups['multi_select'])} multi-select, {len(groups['ids'])} identifier column(s)",
            rows_start,
            rows_start,
        )
    )

    # Quality findings, so the log starts with what was wrong.
    try:
        report = build_quality_report(original, profile, overview(original, profile))
        for line in report["findings"][:6]:
            steps.append(_auto_log("Found", line, rows_start, rows_start))
    except Exception as exc:  # noqa: BLE001
        skipped.append({"column": "-", "reason": f"quality checks: {exc}"})

    # Near duplicates first: they are a property of the raw file.
    working = original
    try:
        working, near = drop_near_duplicates(working, groups["ids"])
        if near:
            steps.append(
                _auto_log(
                    "Near duplicates",
                    f"{near} row(s) identical on every non-id column removed",
                    rows_start,
                    len(working),
                )
            )
    except Exception as exc:  # noqa: BLE001
        skipped.append({"column": "-", "reason": f"near duplicates: {exc}"})

    rules = _generic_domain_rules(working, groups["numeric"])
    if rules:
        steps.append(
            _auto_log(
                "Impossible values",
                "Negative values removed from "
                + ", ".join(f"'{c}'" for c in rules)
                + " (the column is otherwise positive)",
                len(working),
                len(working),
            )
        )

    plan = CleaningPlan(
        normalise_text=True,
        case_mode="canonical",
        repair_junk=True,
        unknown_markers=list(DEFAULT_UNKNOWN_MARKERS),
        auto_convert_types=True,
        drop_duplicates=True,
        domain_rules=rules,
        auto_impute=False,  # the imputation is applied here, so its plan can be reported
    )

    try:
        cleaned, cleaning_log = apply_cleaning(working, plan, profile)
        cleaned = repair_banded_columns(cleaned, steps)
        cleaned = repair_implausible_numbers(cleaned, steps)
        steps.extend(
            [
                _auto_log(
                    entry["step"],
                    entry["detail"] + (f" [{entry['column']}]" if entry.get("column") else ""),
                    entry.get("rows_before", len(working)),
                    entry.get("rows_after", len(cleaned)),
                )
                for entry in cleaning_log
                if entry["step"] not in ("Start", "Finish")
            ]
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "df": original,
            "log": steps + [_auto_log("Cleaning", f"Stopped: {exc}", rows_start, rows_start)],
            "skipped": skipped + [{"column": "-", "reason": f"cleaning: {exc}"}],
            "summary": {"failed": True},
        }

    # Imputation: build the plan on the cleaned frame, then apply it, so the log
    # can say how many columns were filled and how many were left, and why.
    final_plan = pd.DataFrame()
    try:
        final_plan = build_imputation_plan(cleaned)
        if not final_plan.empty and impute:
            filled_plan = final_plan[final_plan["Method"] != METHOD_LEFT]
            cleaned, impute_log = apply_imputation(cleaned, final_plan)
            for entry in impute_log:
                steps.append(
                    _auto_log(
                        f"Impute: {entry['method']}",
                        f"'{entry['column']}': {entry['filled']:,} value(s) filled with {entry['value']}",
                        len(cleaned),
                        len(cleaned),
                    )
                )
            left = final_plan[final_plan["Method"] == METHOD_LEFT]
            for _, row in left.iterrows():
                skipped.append({"column": row["Column"], "reason": row["Why"]})
    except Exception as exc:  # noqa: BLE001
        skipped.append({"column": "-", "reason": f"imputation: {exc}"})

    cells_before = int(original.isna().sum().sum())
    cells_after = int(cleaned.isna().sum().sum())
    summary = {
        "failed": False,
        "rows_before": rows_start,
        "rows_after": int(len(cleaned)),
        "columns_before": int(original.shape[1]),
        "columns_after": int(cleaned.shape[1]),
        "rows_removed": int(rows_start - len(cleaned)),
        "missing_before": cells_before,
        "missing_after": cells_after,
        "cells_filled": int(max(cells_before - cells_after, 0)),
        "columns_filled": int(
            (final_plan["Method"].ne(METHOD_LEFT)).sum() if not final_plan.empty else 0
        ),
        "columns_left": int((final_plan["Method"] == METHOD_LEFT).sum() if not final_plan.empty else 0),
        "estimate_columns": int((final_plan["Method"].isin([METHOD_MEAN, METHOD_MEDIAN, METHOD_MODE])).sum() if not final_plan.empty else 0),
        "label_columns": int((final_plan["Method"] == METHOD_CONSTANT).sum() if not final_plan.empty else 0),
        "steps": len(steps),
        "skipped": len(skipped),
    }
    steps.append(
        _auto_log(
            "Result",
            f"{summary['rows_before']:,} -> {summary['rows_after']:,} rows, "
            f"{cells_before:,} -> {cells_after:,} missing cells, "
            f"{summary['columns_filled']} column(s) filled "
            f"({summary['estimate_columns']} by estimate, {summary['label_columns']} by label), "
            f"{cells_after:,} cells still blank",
            rows_start,
            len(cleaned),
        )
    )
    return {"df": cleaned, "log": steps, "skipped": skipped, "summary": summary,
            "plan": final_plan}


# ====================================================================================================
# 14. STATE AND SIDEBAR: the frame every page reads
# ====================================================================================================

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

    data_dir = os.path.join(os.path.dirname(__file__), "data")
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


# ====================================================================================================
# 15. PAGE: Dashboard
# ====================================================================================================

def render_dashboard(df: pd.DataFrame) -> None:
    st.header("Dashboard")
    st.caption("An automatic health check of the loaded dataset. Nothing here needs to be configured.")

    profile = analyse_columns(df)
    ov = overview(df, profile["profile"])

    columns = st.columns(4)
    columns[0].metric("Rows", f"{ov['rows']:,}")
    columns[1].metric("Columns", f"{ov['columns']}")
    columns[2].metric("Missing cells", f"{ov['missing_pct']}%")
    columns[3].metric("Duplicate rows", f"{ov['duplicate_rows']:,}")

    columns = st.columns(4)
    columns[0].metric("Numeric columns", ov["numeric_columns"])
    columns[1].metric("Categorical columns", ov["categorical_columns"])
    columns[2].metric("Multi-select columns", ov["multi_select_columns"])
    columns[3].metric("Identifier columns", ov["identifier_columns"])

    # The quality report is expensive, so it is computed once and cached in state.
    if st.session_state.get("quality_raw") is None:
        with st.spinner("Running the data quality checks..."):
            st.session_state["quality_raw"] = build_quality_report(df, profile["profile"], ov)
    quality = st.session_state["quality_raw"]

    st.subheader("Data quality")
    left, right = st.columns([1, 3])
    left.metric("Quality score", f"{quality['score']}/100", f"grade {quality['grade']}")
    with right:
        for line in quality["findings"]:
            st.write(f"- {line}")

    st.subheader("Missing values")
    missing = missing_table(df)
    chart = missing_bar(missing)
    st.plotly_chart(chart, width="stretch")
    with st.expander("Missing values table"):
        st.dataframe(missing, width="stretch")

    st.subheader("Columns and detected types")
    st.dataframe(profile["profile"], width="stretch", height=320)

    st.subheader("First rows")
    st.dataframe(df.head(10), width="stretch")


# ====================================================================================================
# 16. PAGE: Data Explorer
# ====================================================================================================

def _apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    """Apply a list of user-built filters one after another."""
    out = df
    for rule in filters:
        column, operator, value = rule["column"], rule["operator"], rule["value"]
        if column not in out.columns:
            continue
        series = out[column]
        try:
            if operator == "==":
                out = out[series.astype(str).str.lower() == str(value).lower()]
            elif operator == "!=":
                out = out[series.astype(str).str.lower() != str(value).lower()]
            elif operator == ">":
                out = out[pd.to_numeric(series, errors="coerce") > float(value)]
            elif operator == ">=":
                out = out[pd.to_numeric(series, errors="coerce") >= float(value)]
            elif operator == "<":
                out = out[pd.to_numeric(series, errors="coerce") < float(value)]
            elif operator == "<=":
                out = out[pd.to_numeric(series, errors="coerce") <= float(value)]
            elif operator == "contains":
                out = out[series.astype(str).str.contains(str(value), case=False, na=False)]
            elif operator == "is missing":
                out = out[series.isna()]
            elif operator == "is not missing":
                out = out[series.notna()]
        except (ValueError, TypeError):
            st.warning(f"Filter on '{column}' could not be applied; it was skipped.")
    return out


def render_explorer(df: pd.DataFrame) -> None:
    st.header("Data Explorer")
    profile = analyse_columns(df)

    tab_shape, tab_roles, tab_types, tab_rows, tab_stats, tab_filter = st.tabs(
        ["Shape", "Column roles", "Columns & types", "First & last rows", "Descriptive statistics", "Filter rows"]
    )

    with tab_roles:
        st.caption(
            "How the app classified every column from its values. Every other page reads these "
            "roles, which is why nothing breaks when the dataset changes."
        )
        groups = {
            "Numeric (can be averaged and scaled)": profile["numeric"],
            "Categorical (can be counted and grouped)": profile["categorical"],
            "Multi-select (a;b;c, split before counting)": profile["multi_select"],
            "Datetime": profile["datetime"],
            "Identifier (excluded from statistics)": profile["ids"],
        }
        for label, columns in groups.items():
            st.write(f"**{label}** — {len(columns)}")
            st.write(", ".join(f"`{c}`" for c in columns) if columns else "_none in this dataset_")

    with tab_shape:
        left, right = st.columns(2)
        left.metric("Rows", f"{df.shape[0]:,}")
        left.metric("Columns", f"{df.shape[1]}")
        left.metric("Cells", f"{df.shape[0] * df.shape[1]:,}")
        right.metric("Numeric", len(profile["numeric"]))
        right.metric("Categorical", len(profile["categorical"]))
        right.metric("Multi-select", len(profile["multi_select"]))

        st.write("**Numeric columns**")
        st.write(", ".join(profile["numeric"]) or "none detected")
        st.write("**Categorical columns**")
        st.write(", ".join(profile["categorical"]) or "none detected")
        st.write("**Identifier columns** (excluded from statistics)")
        st.write(", ".join(profile["ids"]) or "none detected")

    with tab_types:
        st.dataframe(profile["profile"], width="stretch", height=420)
        st.caption(
            "The role column is what the rest of the app reads: numeric columns can be "
            "averaged, categorical columns can be counted, multi-select columns are "
            "split on ';' before counting."
        )

    with tab_rows:
        n = st.slider("Number of rows", 3, 50, 10)
        st.write("**First rows**")
        st.dataframe(df.head(n), width="stretch")
        st.write("**Last rows**")
        st.dataframe(df.tail(n), width="stretch")

    with tab_stats:
        summary = numeric_summary(df, profile["numeric"])
        if summary.empty:
            st.info("This dataset has no numeric columns.")
        else:
            st.dataframe(summary, width="stretch")
            st.caption(
                "Mean and median differ a lot when a column is skewed; the skew column "
                "shows how lopsided the distribution is."
            )

    with tab_filter:
        st.write("Build a filter, then apply it. The filtered rows can be downloaded.")
        filters = st.session_state.setdefault("explorer_filters", [])
        column = st.selectbox("Column", list(df.columns), key="filter_column")
        operator = st.selectbox(
            "Operator",
            ["==", "!=", ">", ">=", "<", "<=", "contains", "is missing", "is not missing"],
            key="filter_operator",
        )
        value = st.text_input("Value", key="filter_value")
        if st.button("Add filter"):
            filters.append({"column": column, "operator": operator, "value": value})
            st.session_state["explorer_filters"] = filters
            st.rerun()
        if filters:
            st.write("Active filters:")
            st.write(filters)
            if st.button("Clear filters"):
                st.session_state["explorer_filters"] = []
                st.rerun()

        filtered = _apply_filters(df, filters)
        st.caption(f"{len(filtered):,} of {len(df):,} rows match.")
        st.dataframe(filtered.head(200), width="stretch")
        st.download_button(
            "Download filtered rows (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_rows.csv",
            mime="text/csv",
        )


# ====================================================================================================
# 17. PAGE: Data Cleaning
# ====================================================================================================

def _plan_controls(df: pd.DataFrame, profile: pd.DataFrame) -> CleaningPlan:
    """Draw every control and return the plan the user built."""
    plan = CleaningPlan()
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    id_columns = profile.loc[profile["Detected role"] == "identifier", "Column"].tolist()
    multi_columns = profile.loc[profile["Detected role"] == "multi-select", "Column"].tolist()
    text_columns = [
        c for c in df.columns
        if is_text_column(df[c]) and c not in id_columns and c not in multi_columns
    ]

    with st.expander("1. Columns to drop", expanded=False):
        plan.drop_columns = st.multiselect("Drop these columns", list(df.columns), key="drop_cols")

    with st.expander("2. Text formatting", expanded=True):
        plan.normalise_text = st.checkbox(
            "Strip spaces and unify letter case in text columns", value=True, key="norm_text"
        )
        plan.case_mode = st.selectbox(
            "Letter case",
            ["canonical", "lower", "upper", "keep"],
            help=(
                "canonical keeps the most frequent spelling in the column, so "
                "'EMPLOYED ' and ' employed ' both become 'Employed'."
            ),
            key="case_mode",
        )
        if text_columns:
            preview = formatting_report(df, text_columns)
            st.dataframe(preview, width="stretch", height=200)

    with st.expander("3. Missing-value markers", expanded=False):
        markers = st.text_input(
            "Values that mean 'no answer' (comma separated)",
            value=", ".join(st.session_state.get("unknown_markers", DEFAULT_UNKNOWN_MARKERS)),
            key="marker_input",
        )
        plan.unknown_markers = [m.strip() for m in markers.split(",") if m.strip()]
        st.caption(
            "These are converted to real missing values. Genuine survey options such as "
            "'Prefer not to say' should stay in the list only if you treat them as no answer."
        )
        plan.repair_junk = st.checkbox(
            "Also repair placeholder junk ('?', '-', '#N/A')", value=True, key="repair_junk"
        )

    with st.expander("4. Data types", expanded=False):
        plan.auto_convert_types = st.checkbox(
            "Convert text columns that hold numbers or dates", value=True, key="auto_types"
        )
        convert_cols = st.multiselect("Force these columns to another type", list(df.columns), key="conv_cols")
        target = st.selectbox("Target type", ["numeric", "datetime", "category", "text", "boolean"], key="conv_target")
        if convert_cols:
            plan.convert_columns = {c: target for c in convert_cols}

    with st.expander("5. Implausible values", expanded=False):
        st.caption(
            "Set a plausible range for a numeric column; values outside it become missing "
            "instead of skewing the average."
        )
        rule_col = st.selectbox("Column", ["(none)"] + numeric, key="rule_col")
        if rule_col != "(none)":
            low = st.number_input("Minimum allowed", value=float(df[rule_col].min()), key="rule_low")
            high = st.number_input("Maximum allowed", value=float(df[rule_col].max()), key="rule_high")
            if st.checkbox("Apply this range", value=True, key="rule_on"):
                plan.domain_rules = {rule_col: (low, high)}

        anomalies = numeric_anomaly_report(df)
        if not anomalies.empty:
            st.dataframe(anomalies, width="stretch", height=200)

        mixed = mixed_format_report(df)
        if not mixed.empty:
            st.write("**Values that break their column's format**")
            st.dataframe(mixed, width="stretch", height=160)

    with st.expander("6. Duplicates", expanded=True):
        dups = duplicate_report(df, id_columns)
        st.write(
            f"Exact duplicate rows: **{dups['exact_count']}** - "
            f"near duplicates on every non-id column: **{dups['near_count']}**"
        )
        plan.drop_duplicates = st.checkbox("Remove exact duplicate rows", value=True, key="drop_dups")

    with st.expander("7. Rows with too much missing data", expanded=False):
        use_threshold = st.checkbox("Drop rows above a missing-data limit", value=False, key="use_thr")
        if use_threshold:
            plan.drop_rows_missing_pct = st.slider("Maximum missing % per row", 0, 100, 70, key="thr")

    with st.expander("8. Missing-value handling", expanded=True):
        strategy = st.selectbox(
            "Strategy",
            ["none", "mean", "median", "mode", "constant", "forward fill", "backward fill", "zero", "drop rows"],
            key="impute_strategy",
        )
        impute_cols = st.multiselect("Apply to columns", list(df.columns), key="impute_cols")
        constant = st.text_input("Constant value (for the constant strategy)", value="Unknown", key="impute_const")
        if impute_cols and strategy != "none":
            plan.impute = {c: strategy for c in impute_cols}
            plan.impute_values = {c: constant for c in impute_cols}
        st.caption(
            "Mean and median only apply to numeric columns. 'drop rows' removes the row "
            "instead of filling it."
        )

    with st.expander("8b. Automatic imputation (every column, with a reason)", expanded=False):
        st.caption(
            "Every column gets a method chosen from its own statistics, and the run ends with no "
            "blank cells: median or mean for numbers (median when the column is skewed), the most "
            "common value for a categorical column with little missing data, and an explicit "
            "'Not stated' label for a multi-select list or a column too empty to estimate. A label "
            "is not a guess at the value — it keeps the non-answer visible as its own group."
        )

        auto_plan = build_imputation_plan(df, profile)
        if auto_plan.empty:
            st.info("No missing values in this dataset.")
        else:
            st.write(
                "These defaults are already filled in and Apply runs them, so doing nothing is a "
                "valid path. Change any method and the reason and the fill value follow your choice; "
                "Apply uses exactly what is on screen."
            )
            editable = auto_plan[["Column", "Type", "Missing", "Missing %", "Method", "Fill type", "Fill value"]].copy()
            # One text column, or the table mixes floats and strings and the grid fails to render_cleaning.
            editable["Fill value"] = editable["Fill value"].astype(str)
            edited = st.data_editor(
                editable,
                width="stretch",
                height=320,
                hide_index=True,
                disabled=["Column", "Type", "Missing", "Missing %", "Fill type"],
                column_config={
                    "Method": st.column_config.SelectboxColumn(
                        "Method", options=METHOD_CHOICES, required=True,
                        help="The recommendation is the default; change it and the reason follows.",
                    ),
                },
                key="imputation_editor",
            )
            edited = rebuild_plan_reasons(df, edited)
            edited["Fill value"] = edited["Fill value"].astype(str)
            st.write("**Chosen method and reason** — this is exactly what Apply will do:")
            st.dataframe(edited[["Column", "Method", "Fill type", "Fill value", "Why"]],
                         width="stretch", height=260)
            summary = plan_summary(edited)
            st.write(
                f"{summary['columns']} column(s) with missing values: "
                f"{summary['filled']} will be filled ({summary['cells_filled']:,} cells) — "
                f"{summary['estimate_columns']} by estimate, {summary['label_columns']} by a label — "
                f"{summary['left']} left blank on purpose."
            )
            plan.auto_impute = st.checkbox(
                "Apply this imputation plan (on by default — untick to keep the blanks)",
                value=True,
                key="auto_impute",
            )
            st.session_state["edited_imputation_plan"] = edited if plan.auto_impute else None

    with st.expander("9. Outliers (IQR method)", expanded=True):
        plan.outlier_action = st.selectbox(
            "Action", ["none", "flag", "drop", "clip"], key="out_action",
            help="flag adds a 0/1 column, drop removes the row, clip caps the value at the fence.",
        )
        plan.outlier_columns = st.multiselect("Columns", numeric, key="out_cols")
        plan.outlier_factor = st.slider("IQR factor", 0.5, 3.0, 1.5, 0.1, key="out_factor")
        outliers = iqr_outlier_table(df, numeric, plan.outlier_factor)
        if not outliers.empty:
            st.dataframe(outliers, width="stretch", height=200)

    return plan


def render_cleaning(df: pd.DataFrame) -> None:
    st.header("Data Cleaning")
    st.caption(
        "Choose the operations, apply them once, and read the log: every step reports how "
        "many rows and cells it changed."
    )
    profile = analyse_columns(df)["profile"]
    plan = _plan_controls(df, profile)

    if st.button("Apply cleaning", type="primary"):
        with st.spinner("Cleaning..."):
            cleaned, log = apply_cleaning(
                df, plan, profile,
                edited_imputation_plan=st.session_state.get("edited_imputation_plan"),
            )
        st.session_state["df_clean"] = cleaned

        bump_data_version()
        st.session_state["cleaning_log"] = log
        st.session_state["quality_clean"] = None
        st.session_state["quality_raw"] = None
        st.success(
            f"Cleaning finished: {len(df):,} rows -> {len(cleaned):,} rows, "
            f"{df.shape[1]} -> {cleaned.shape[1]} columns."
        )

    log = st.session_state.get("cleaning_log") or []
    if log:
        st.subheader("Cleaning log")
        st.dataframe(pd.DataFrame(log), width="stretch")
        cleaned = st.session_state.get("df_clean")
        if cleaned is not None:
            st.subheader("Before and after")
            left, right = st.columns(2)
            with left:
                st.write("**Before**")
                st.write(overview(df, analyse_columns(df)["profile"]))
            with right:
                st.write("**After**")
                st.write(overview(cleaned, analyse_columns(cleaned)["profile"]))
            st.dataframe(cleaned.head(20), width="stretch")


# ====================================================================================================
# 18. PAGE: Exploratory Analysis
# ====================================================================================================

def render_eda(df: pd.DataFrame) -> None:
    st.header("Exploratory Data Analysis")
    profile = analyse_columns(df)
    numeric, categorical = profile["numeric"], profile["categorical"]
    multi = profile["multi_select"]

    tab_stats, tab_freq, tab_group, tab_corr, tab_rel, tab_target = st.tabs(
        ["Statistics", "Frequency", "Group by", "Correlation", "Relationships", "Target analysis"]
    )

    with tab_stats:
        summary = numeric_summary(df, numeric)
        if summary.empty:
            st.info("No numeric columns detected in this dataset.")
        else:
            st.dataframe(summary, width="stretch")
            column = st.selectbox("Detail for one column", numeric, key="stat_col")
            detail = numeric_profile(df, column)
            if detail:
                st.dataframe(
                    pd.DataFrame(
                        [{"Measure": k.replace("_", " ").title(), "Value": v} for k, v in detail.items()]
                    ),
                    width="stretch",
                    hide_index=True,
                )
                trim = st.checkbox("Hide extreme values in the chart", value=True, key="eda_trim")
                st.plotly_chart(histogram(df, column, trim_outliers=trim), width="stretch")

    with tab_freq:
        if not categorical:
            st.info("No categorical columns detected.")
        else:
            column = st.selectbox("Column", categorical, key="freq_col")
            top_n = st.slider("How many values", 5, 50, 15, key="freq_top")
            table = frequency_table(df[column], top_n)
            st.dataframe(table, width="stretch")
            st.plotly_chart(bar_chart(df, column, top_n=top_n), width="stretch")

        if multi:
            st.subheader("Multi-select columns")
            column = st.selectbox("Multi-select column", multi, key="multi_col")
            top_n = st.slider("How many options", 5, 40, 15, key="multi_top")
            table = multi_select_frequency(df, column, top_n)
            st.dataframe(table, width="stretch")
            st.plotly_chart(multi_select_bar(df, column, top_n), width="stretch")

    with tab_group:
        group_col = st.selectbox("Group by", list(df.columns), key="group_col")
        target = st.selectbox("Measure (optional)", ["(count rows)"] + numeric, key="group_target")
        aggs = st.multiselect("Aggregations", ["mean", "median", "sum", "min", "max", "std"], default=["mean"], key="group_aggs")
        if st.button("Run group by"):
            try:
                if target == "(count rows)":
                    table = groupby_aggregate(df, group_col, None)
                else:
                    table = groupby_aggregate(df, group_col, target, aggs or ["mean"])
                st.dataframe(table, width="stretch", height=400)
                if target != "(count rows)":
                    st.plotly_chart(
                        bar_chart(df, group_col, top_n=20, agg_column=target, agg_func=(aggs or ["mean"])[0]),
                        width="stretch",
                    )
            except ValueError as exc:
                st.error(str(exc))

    with tab_corr:
        if len(numeric) < 2:
            st.info("Correlation needs at least two numeric columns.")
        else:
            chosen = st.multiselect("Columns", numeric, default=numeric[: min(8, len(numeric))], key="corr_cols")
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"], key="corr_method")
            if len(chosen) >= 2:
                matrix = correlation_matrix(df, chosen, method)
                st.plotly_chart(heatmap(df, chosen, method), width="stretch")
                st.dataframe(matrix, width="stretch")
                st.write("**Strongest pairs**")
                st.dataframe(top_correlations(df, chosen, method), width="stretch")

    with tab_target:
        st.caption(
            "Pick the column you care about, and the app runs the right test between it and "
            "every other column, then ranks them. This is the fastest way to see what actually "
            "moves the thing you are explaining."
        )
        target = st.selectbox("Target column", list(df.columns), key="target_analysis")
        limit = st.slider("Columns to test", 5, 40, 20, key="target_limit")
        if st.button("Analyse against the target"):
            rows = []
            for column in [c for c in df.columns if c != target][:limit]:
                try:
                    outcome = relationship_summary(df, column, target)
                except Exception:  # noqa: BLE001 - one bad column must not stop the sweep
                    continue
                if not outcome:
                    continue
                statistic = outcome.get("pearson", outcome.get("h", outcome.get("chi2")))
                rows.append(
                    {
                        "Column": column,
                        "Comparison": outcome.get("type", ""),
                        "Test": outcome.get("test", "correlation"),
                        "Statistic": round(float(statistic), 3) if isinstance(statistic, (int, float)) else None,
                        "p value": outcome.get("p_value"),
                        "Reads as": outcome.get("interpretation", "")
                        or ("significant" if outcome.get("significant") else "not significant"),
                    }
                )
            table = pd.DataFrame(rows, columns=["Column", "Missing", "Missing %", "Non-null"])
            if table.empty:
                st.info("Nothing usable to compare against this target.")
            else:
                table = table.sort_values("p value", na_position="last")
                st.dataframe(table, width="stretch")
                st.caption(
                    "A small p value means the difference is unlikely to be chance; it says nothing "
                    "about how large it is. Read the 'Reads as' column together with the numbers on "
                    "the Relationships tab."
                )

    with tab_rel:
        st.caption("Pick any two columns; the app chooses a suitable test for their types.")
        left, right = st.columns(2)
        first = left.selectbox("First column", list(df.columns), key="rel_x")
        second = right.selectbox("Second column", list(df.columns), index=min(1, len(df.columns) - 1), key="rel_y")
        if st.button("Analyse relationship"):
            result = relationship_summary(df, first, second)
            st.write({k: v for k, v in result.items() if k != "group_means" and k != "crosstab"})
            if "group_means" in result:
                st.dataframe(result["group_means"], width="stretch")
            if "crosstab" in result:
                st.write("**Cross-tabulation (row %)**")
                st.dataframe(crosstab_table(df, first, second), width="stretch")


# ====================================================================================================
# 19. PAGE: Visualization
# ====================================================================================================

def render_visualization(df: pd.DataFrame) -> None:
    st.header("Visualization")
    st.caption("Every chart is interactive: zoom, hover, and download the image from the toolbar.")
    profile = analyse_columns(df)
    numeric, categorical = profile["numeric"], profile["categorical"]
    chart_type = st.selectbox("Chart type", CHART_TYPES)

    figure = None

    if chart_type == "Histogram":
        if not numeric:
            st.info("A histogram needs a numeric column.")
        else:
            column = st.selectbox("Column", numeric)
            bins = st.slider("Bins", 5, 100, 30)
            colour_by = st.selectbox("Split by (optional)", ["(none)"] + categorical)
            trim = st.checkbox("Hide extreme values so the shape is visible", value=True)
            figure = histogram(
                df, column, bins, None if colour_by == "(none)" else colour_by, trim
            )

    elif chart_type == "Bar chart":
        column = st.selectbox("Category column", list(df.columns))
        measure = st.selectbox("Measure", ["(count rows)"] + numeric)
        top_n = st.slider("Top categories", 5, 40, 15)
        horizontal = st.checkbox("Horizontal bars", value=True)
        if measure == "(count rows)":
            figure = bar_chart(df, column, top_n, horizontal)
        else:
            agg_func = st.selectbox("Aggregation", ["mean", "median", "sum", "min", "max"])
            figure = bar_chart(df, column, top_n, horizontal, measure, agg_func)

    elif chart_type == "Pie chart":
        column = st.selectbox("Category column", list(df.columns))
        top_n = st.slider("Number of slices", 3, 20, 8)
        figure = pie_chart(df, column, top_n)

    elif chart_type == "Box plot":
        if not numeric:
            st.info("A box plot needs a numeric column.")
        else:
            y_column = st.selectbox("Numeric column", numeric)
            x_column = st.selectbox("Group by (optional)", ["(none)"] + categorical)
            figure = box_plot(df, y_column, None if x_column == "(none)" else x_column)

    elif chart_type == "Scatter plot":
        if len(numeric) < 2:
            st.info("A scatter plot needs two numeric columns.")
        else:
            left, right = st.columns(2)
            x_column = left.selectbox("X axis", numeric)
            y_column = right.selectbox("Y axis", numeric, index=1)
            colour_by = st.selectbox("Colour by (optional)", ["(none)"] + categorical)
            trendline = st.checkbox("Add a trend line", value=False)
            figure = scatter_plot(
                df, x_column, y_column, None if colour_by == "(none)" else colour_by, trendline
            )

    elif chart_type == "Line chart":
        x_column = st.selectbox("X axis", list(df.columns))
        if not numeric:
            st.info("A line chart needs a numeric Y column.")
        else:
            y_column = st.selectbox("Y axis", numeric)
            colour_by = st.selectbox("Colour by (optional)", ["(none)"] + categorical)
            figure = line_chart(df, x_column, y_column, None if colour_by == "(none)" else colour_by)

    elif chart_type == "Correlation heatmap":
        if len(numeric) < 2:
            st.info("The heatmap needs at least two numeric columns.")
        else:
            chosen = st.multiselect("Columns", numeric, default=numeric[: min(10, len(numeric))])
            method = st.selectbox("Method", ["pearson", "spearman", "kendall"])
            if len(chosen) >= 2:
                figure = heatmap(df, chosen, method)

    if figure is not None:
        st.plotly_chart(figure, width="stretch")
        name = f"{chart_type} - {st.session_state.get('dataset_name', 'dataset')}"
        figures = st.session_state.setdefault("figures", {})
        figures[name] = figure_to_html(figure)
        left, right = st.columns(2)
        left.download_button(
            "Download this chart (HTML)",
            data=figure_to_html(figure).encode("utf-8"),
            file_name=f"{chart_type.lower().replace(' ', '_')}.html",
            mime="text/html",
        )
        try:
            right.download_button(
                "Download this chart (PNG)",
                data=figure.to_image(format="png", scale=2),
                file_name=f"{chart_type.lower().replace(' ', '_')}.png",
                mime="image/png",
            )
        except Exception:  # noqa: BLE001 - PNG export needs kaleido and a browser engine
            right.caption("PNG export is unavailable on this machine; the HTML chart still works.")
        st.caption(f"{len(figures)} chart(s) saved in this session; the Export page can download all of them.")


# ====================================================================================================
# 20. PAGE: Preprocessing
# ====================================================================================================

def render_preprocessing(df: pd.DataFrame) -> None:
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


# ====================================================================================================
# 21. PAGE: Modelling (extra)
# ====================================================================================================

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


def render_modeling(df: pd.DataFrame) -> None:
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


# ====================================================================================================
# 22. PAGE: Export & Download
# ====================================================================================================

def render_export(df: pd.DataFrame) -> None:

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


# ====================================================================================================
# 23. ENTRY POINT: which page to draw
# ====================================================================================================

def _requested_section() -> str | None:
    """Allow deep links such as ?section=Data%20Cleaning."""
    try:
        value = st.query_params.get("section")
    except Exception:  # noqa: BLE001 - older Streamlit versions
        return None
    return value if value in SECTIONS else None

VIEWS = {
    "Dashboard": render_dashboard,
    "Data Explorer": render_explorer,
    "Data Cleaning": render_cleaning,
    "Exploratory Analysis": render_eda,
    "Visualization": render_visualization,
    "Preprocessing": render_preprocessing,
    "Modelling (extra)": render_modeling,
    "Export & Download": render_export,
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
