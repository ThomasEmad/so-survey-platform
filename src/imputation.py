"""Automatic imputation with a stated reason for every column.

Two ideas live here:

1. `recommend_method` decides how a column should be filled from facts about the
   column itself (type, how much is missing, how skewed it is, how many distinct
   values it has), so the app can propose a plan for any dataset it has never
   seen.
2. `build_imputation_plan` turns that into a table a person can read and defend:
   column, type, missing count and share, the method, and the sentence that
   explains why that method and not another.

The rule set is deliberately conservative. Imputation invents data, so a column
is only filled when the fill can be defended; the rest are left missing with the
reason recorded rather than quietly filled to make the table look complete.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    ROLE_ID,
    ROLE_MULTI,
    column_profile,
)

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

    The reason is written for a reader who will be asked "why that method?".
    """
    if missing_share <= 0:
        return "none", "", "No missing values, nothing to fill."

    if role == ROLE_ID:
        return METHOD_LEFT, "", (
            "Identifier column: filling it would create duplicate or fake keys."
        )

    if role == ROLE_MULTI:
        return METHOD_LEFT, "", (
            "Multi-select column: an empty cell means the respondent did not answer "
            "this question, not that the data is missing. Filling it would invent "
            "people who use a technology they never named."
        )

    if missing_share > MAX_IMPUTABLE_SHARE:
        return METHOD_LEFT, "", (
            f"{missing_share:.1f}% missing: filling more than half the column would "
            "replace the real distribution with an invented one, so it stays missing "
            "and every question on it is answered by the people who did answer."
        )

    is_numeric = pd.api.types.is_numeric_dtype(series)

    if is_numeric:
        skew = _skew(series)
        if abs(skew) < SYMMETRIC_SKEW:
            return METHOD_MEAN, "", (
                f"Numeric and close to symmetric (skew {skew:+.2f}), so the mean sits "
                "near the middle of the distribution and is the natural fill."
            )
        direction = "high" if skew > 0 else "low"
        return METHOD_MEDIAN, "", (
            f"Numeric and skewed {direction} (skew {skew:+.2f}): the mean is pulled by "
            "the tail, the median is not, so the median is the safer fill."
        )

    # Categorical / ordinal / range label
    values = series.dropna().astype(str)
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

    kind = "Categorical" if cardinality <= 50 else "Text"
    return METHOD_CONSTANT, constant, (
        f"{kind} with {cardinality} distinct values and {missing_share:.1f}% missing: filling "
        f"with the most common value would push one category to "
        f"{(mode_share * (100 - missing_share) / 100 + missing_share):.0f}% of the column. "
        f"A separate '{constant}' group keeps the real answers untouched and leaves the "
        "non-answers visible as their own group."
    )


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
                "Fill value": value,
                "Why": reason,
                "Skew": round(_skew(series), 2) if pd.api.types.is_numeric_dtype(series) else None,
                "Distinct": int(series.nunique(dropna=True)),
            }
        )
    columns = ["Column", "Type", "Missing", "Missing %", "Method", "Fill value", "Why", "Skew", "Distinct"]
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
        note = "" if abs(skew) < SYMMETRIC_SKEW else " Note: this column is skewed, so the median is usually the safer fill."
        return f"Mean: with skew {skew:+.2f} the mean sits near the middle of the distribution.{note}"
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
    reasons, values = [], []
    for _, row in out.iterrows():
        column, method = row["Column"], row["Method"]
        if column not in df.columns:
            reasons.append(row.get("Why", ""))
            values.append(row.get("Fill value", ""))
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
    out["Why"] = reasons
    out["Fill value"] = values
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
        value = row["Fill value"] if method == METHOD_CONSTANT else fill_value(out[column], method, constant)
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
    return {
        "columns": int(len(plan)),
        "filled": int(len(filled)),
        "left": int(len(left)),
        "cells_filled": int(filled["Missing"].sum()),
        "cells_left": int(left["Missing"].sum()),
    }
