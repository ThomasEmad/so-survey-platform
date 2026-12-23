"""Data-quality detection.

Every check is written against the shape of the data, never against a column
name, so the same report works on any uploaded dataset. The checks answer the
questions a reviewer asks first: what is missing, what is duplicated, what is
formatted inconsistently, what cannot be trusted as a number.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import MAX_CATEGORICAL_CARDINALITY, SENTINEL_VALUES
from .schema import ROLE_ID, ROLE_MULTI, looks_like_range_label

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
            if df[c].dtype == object and df[c].nunique(dropna=True) <= 5000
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
    return pd.DataFrame(rows)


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
    target = columns or [c for c in out.columns if out[c].dtype == object]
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
        columns = [c for c in df.columns if df[c].dtype == object]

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
    return pd.DataFrame(rows)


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
                            str(v) for v in sorted(found.unique())[:5]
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
    return pd.DataFrame(rows)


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
    from .profiling import missing_table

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
                if df[c].dtype == object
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
