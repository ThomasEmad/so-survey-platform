"""Cleaning operations.

Each operation is a small pure function: it takes a DataFrame, returns a new one
and appends a log entry saying exactly what it changed. The app composes them in
a fixed order through `apply_cleaning`, which is what makes the cleaning
reproducible and explainable.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .quality import normalise_text, replace_unknown_markers
from .schema import auto_convert_types, column_profile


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
    target = columns or [c for c in out.columns if out[c].dtype == object]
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
    df: pd.DataFrame, plan: CleaningPlan, profile: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, list[dict]]:
    """Run the selected operations in a fixed, documented order."""
    from .quality import formatting_report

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
            if out[c].dtype == object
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
        from .imputation import apply_imputation, build_imputation_plan, plan_summary, rebuild_plan_reasons

        import streamlit as st

        # The plan on screen wins: same columns, but the method the user picked.
        # Reasons and fill values are recomputed on the data being filled, because
        # cleaning changes the missing counts the plan was first built from.
        imputation_plan = build_imputation_plan(out)
        edited_plan = st.session_state.get("edited_imputation_plan")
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
