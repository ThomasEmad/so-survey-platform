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
