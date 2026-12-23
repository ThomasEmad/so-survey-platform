"""One click: run the whole recommended pipeline on whatever was uploaded.

The manual pages let a person choose every step. This module is the other half:
press one button and the dataset goes through detection, cleaning and imputation
with the recommended choice at every point, and comes out with a log that says
what was done and what was deliberately left alone.

Two rules shape it:
  * every step is wrapped, so a column that cannot be processed is skipped and
    reported instead of taking the whole run down;
  * it always starts from the original data, so pressing the button twice gives
    the same result rather than cleaning the cleaned data again.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .cleaning import CleaningPlan, apply_cleaning
from .config import DEFAULT_UNKNOWN_MARKERS
from .imputation import (
    METHOD_CONSTANT,
    METHOD_LEFT,
    METHOD_MEAN,
    METHOD_MEDIAN,
    METHOD_MODE,
    apply_imputation,
    build_imputation_plan,
    plan_summary,
)
from .profiling import overview
from .quality import build_quality_report, duplicate_report
from .schema import analyse_columns, column_profile


def _log(step: str, detail: str, rows_before: int, rows_after: int, **extra) -> dict:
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
    for column in numeric:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty or len(series) < 20:
            continue
        negative_share = float((series < 0).mean())
        if 0 < negative_share < 0.02 and series.median() > 0:
            rules[column] = (0, None)
    return rules


def drop_near_duplicates(df: pd.DataFrame, id_columns: list[str]) -> tuple[pd.DataFrame, int]:
    """Remove rows identical on every non-id column that carry enough answers."""
    compare = [c for c in df.columns if c not in id_columns]
    if not compare:
        return df, 0
    filled = df[compare].notna().sum(axis=1)
    mask = df[compare].duplicated(keep="first") & (filled >= 5)
    return df[~mask].reset_index(drop=True), int(mask.sum())


def run_auto_pipeline(df: pd.DataFrame) -> dict:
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
            "log": [_log("Detect", f"Could not profile the dataset: {exc}", rows_start, rows_start)],
            "skipped": [],
            "summary": {"failed": True},
        }

    steps.append(
        _log(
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
            steps.append(_log("Found", line, rows_start, rows_start))
    except Exception as exc:  # noqa: BLE001
        skipped.append({"column": "-", "reason": f"quality checks: {exc}"})

    # Near duplicates first: they are a property of the raw file.
    working = original
    try:
        working, near = drop_near_duplicates(working, groups["ids"])
        if near:
            steps.append(
                _log(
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
            _log(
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
        steps.extend(
            [
                _log(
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
            "log": steps + [_log("Cleaning", f"Stopped: {exc}", rows_start, rows_start)],
            "skipped": skipped + [{"column": "-", "reason": f"cleaning: {exc}"}],
            "summary": {"failed": True},
        }

    # Imputation: build the plan on the cleaned frame, then apply it, so the log
    # can say how many columns were filled and how many were left, and why.
    final_plan = pd.DataFrame()
    try:
        final_plan = build_imputation_plan(cleaned)
        if not final_plan.empty:
            filled_plan = final_plan[final_plan["Method"] != METHOD_LEFT]
            cleaned, impute_log = apply_imputation(cleaned, final_plan)
            for entry in impute_log:
                steps.append(
                    _log(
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
        _log(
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
    return {"df": cleaned, "log": steps, "skipped": skipped, "summary": summary}
