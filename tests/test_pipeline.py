"""End-to-end pipeline test on datasets the app was not built on.

Run with:  python tests/test_pipeline.py

For every dataset the test walks the same path a user walks in the interface:
load -> profile -> quality report -> clean -> analyse -> chart -> preprocess ->
export. Any exception fails the run, which is how the "works on a new dataset"
requirement is checked.
"""
from __future__ import annotations

import io
import os
import sys
import traceback

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from app import CleaningPlan, apply_cleaning
from app import (
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    load_dataframe,
)
from app import build_feature_matrix, label_encode, one_hot_encode, scale_columns
from app import (
    bar_chart,
    box_plot,
    build_pdf_report,
    build_quality_report,
    correlation_matrix,
    frequency_table,
    groupby_aggregate,
    figure_to_html,
    heatmap,
    histogram,
    line_chart,
    pie_chart,
    scatter_plot,
    multi_select_frequency,
    relationship_summary,
    missing_table,
    numeric_summary,
    overview,
)
from app import build_quality_report
from app import build_figures_zip, build_pdf_report
from app import analyse_columns, auto_convert_types

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def load_file(path: str) -> tuple[pd.DataFrame, str]:
    with open(path, "rb") as handle:
        data = handle.read()
    result = load_dataframe(data, os.path.basename(path))
    df, _ = auto_convert_types(result.df)
    return df, result.filename


def run_dataset(name: str, df: pd.DataFrame) -> list[str]:
    """Exercise every module on one dataset and return a list of check lines."""
    checks: list[str] = []
    profile = analyse_columns(df)
    ov = overview(df, profile["profile"])
    checks.append(f"overview: {ov['rows']}x{ov['columns']}, {ov['missing_pct']}% missing")

    quality = build_quality_report(df, profile["profile"], ov)
    checks.append(f"quality: score {quality['score']} grade {quality['grade']}")

    plan = CleaningPlan(
        normalise_text=True,
        unknown_markers=["unknown", "n/a", "not specified"],
        auto_convert_types=True,
        drop_duplicates=True,
        outlier_action="flag",
        outlier_columns=profile["numeric"][:2],
    )
    if profile["numeric"]:
        column = profile["numeric"][0]
        plan.impute = {column: "median"}
    if profile["categorical"]:
        plan.impute[profile["categorical"][0]] = "mode"
    cleaned, log = apply_cleaning(df, plan, profile["profile"])
    checks.append(f"cleaning: {len(df)} -> {len(cleaned)} rows, {len(log)} log entries")

    if profile["numeric"]:
        summary = numeric_summary(cleaned, profile["numeric"])
        assert not summary.empty, "numeric summary came back empty"
        checks.append(f"stats: {len(summary)} numeric columns summarised")

    if profile["categorical"]:
        column = profile["categorical"][0]
        table = frequency_table(cleaned[column], 10)
        assert not table.empty, "frequency table empty"
        groupby_aggregate(cleaned, column, None)
        checks.append(f"frequency: {len(table)} values for {column}")

    if profile["multi_select"]:
        column = profile["multi_select"][0]
        table = multi_select_frequency(cleaned, column, 10)
        assert not table.empty, "multi-select frequency empty"
        checks.append(f"multi-select: {len(table)} options for {column}")

    if len(profile["numeric"]) >= 2:
        corr = correlation_matrix(cleaned, profile["numeric"][:5])
        assert corr.shape[0] >= 2
        relationship_summary(cleaned, profile["numeric"][0], profile["numeric"][1])
        checks.append(f"correlation: {corr.shape[0]}x{corr.shape[1]} matrix")

    if profile["numeric"] and profile["categorical"]:
        relationship_summary(cleaned, profile["categorical"][0], profile["numeric"][0])
        checks.append("relationship: categorical vs numeric")

    # Charts: build every type the brief asks for, where the data allows it.
    figures = {}
    if profile["numeric"]:
        column = profile["numeric"][0]
        figures["histogram"] = histogram(cleaned, column)
        figures["box"] = box_plot(cleaned, column)
    if profile["categorical"]:
        column = profile["categorical"][0]
        figures["bar"] = bar_chart(cleaned, column)
        figures["pie"] = pie_chart(cleaned, column)
    if len(profile["numeric"]) >= 2:
        figures["scatter"] = scatter_plot(cleaned, profile["numeric"][0], profile["numeric"][1])
        figures["heatmap"] = heatmap(cleaned, profile["numeric"][:5])
    figures["line"] = line_chart(cleaned, cleaned.columns[0], profile["numeric"][0]) if profile["numeric"] else None
    figures = {k: v for k, v in figures.items() if v is not None}
    html = {name: figure_to_html(fig) for name, fig in figures.items()}
    assert all(len(value) > 1000 for value in html.values()), "a chart produced empty HTML"
    checks.append(f"charts: {len(figures)} types built ({', '.join(sorted(figures))})")

    if profile["categorical"]:
        label_encoded, mapping = label_encode(cleaned, profile["categorical"][:1])
        assert mapping, "label encoding produced no mapping"
        one_hot, created = one_hot_encode(cleaned, profile["categorical"][:1])
        assert created, "one-hot encoding created no columns"
        checks.append(f"encoding: label map + {len(created)} one-hot columns")
    if profile["numeric"]:
        standard, _ = scale_columns(cleaned, profile["numeric"][:2], "standard")
        minmax, _ = scale_columns(cleaned, profile["numeric"][:2], "minmax")
        assert standard.shape[1] == minmax.shape[1] > cleaned.shape[1], "scaling added no columns"
        assert standard.shape[0] == cleaned.shape[0], "scaling changed the row count"
        features, steps = build_feature_matrix(
            cleaned,
            profile["numeric"][:2],
            profile["categorical"][:1],
            profile["categorical"][:1],
            "standard",
        )
        assert features.shape[1] >= 1, "feature matrix has no columns"
        checks.append(f"scaling + features: {features.shape[1]} features")

    csv_bytes = dataframe_to_csv_bytes(cleaned)
    excel_bytes = dataframe_to_excel_bytes(cleaned)
    assert len(csv_bytes) > 100 and len(excel_bytes) > 1000
    zip_bytes = build_figures_zip(html)
    assert len(zip_bytes) > 1000
    checks.append(f"export: csv {len(csv_bytes)//1024} KB, xlsx {len(excel_bytes)//1024} KB, zip {len(zip_bytes)//1024} KB")

    pdf = build_pdf_report(
        dataset_name=name,
        overview=ov,
        quality=quality,
        numeric_summary=numeric_summary(cleaned, profile["numeric"]),
        missing_table=missing_table(cleaned),
        dtypes=profile["profile"][["Column", "Dtype", "Detected role", "Unique"]],
        top_categories={c: cleaned[c] for c in profile["categorical"][:2]},
        cleaning_log=log,
        correlation=correlation_matrix(cleaned, profile["numeric"][:6]) if len(profile["numeric"]) >= 2 else None,
    )
    assert pdf[:4] == b"%PDF", "the report is not a PDF"
    checks.append(f"report: {len(pdf)//1024} KB PDF")
    return checks


def synthetic_messy() -> pd.DataFrame:
    """A deliberately awkward file: mixed types, spaces, duplicates, semicolons."""
    rng = np.random.default_rng(7)
    rows = 300
    return pd.DataFrame(
        {
            "Ticket ID": [f"T-{i}" for i in range(rows)],
            " Region ": rng.choice([" North", "north ", "SOUTH", "South "], rows),
            "amount": [str(round(rng.gamma(2, 50), 2)) for _ in range(rows)],
            "status": rng.choice(["open", "Open", "closed", "Unknown"], rows),
            "tags": rng.choice(["a;b", "b;c", "a", "", "c;d;e"], rows),
            "created": pd.date_range("2024-01-01", periods=rows, freq="6h").astype(str),
            "score": rng.normal(50, 15, rows).round(1),
            "notes": [None if i % 7 == 0 else f"note {i}" for i in range(rows)],
        }
    )


def main() -> int:
    datasets: list[tuple[str, pd.DataFrame]] = []

    bundled = os.path.join(DATA_DIR, "so_survey_2026.csv")
    if os.path.exists(bundled):
        datasets.append(("bundled Stack Overflow sample", load_file(bundled)[0]))

    for extra in ["tips.csv", "titanic.csv", "flights.csv", "penguins.csv", "iris.csv"]:
        path = os.path.join("/tmp", extra)
        if os.path.exists(path):
            try:
                datasets.append((extra, load_file(path)[0]))
            except Exception as exc:  # noqa: BLE001
                print(f"[FAIL] could not load {extra}: {exc}")

    datasets.append(("synthetic messy file", synthetic_messy()))

    failures = 0
    for name, df in datasets:
        try:
            checks = run_dataset(name, df)
            print(f"\n[PASS] {name}")
            for line in checks:
                print(f"    - {line}")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"\n[FAIL] {name}")
            traceback.print_exc()

    # Edge cases: a file with one column and a file with no numeric columns.
    edge_cases = {
        "single column": pd.DataFrame({"only": ["a", "b", "a"]}),
        "no numeric": pd.DataFrame({"x": ["a", "b", "c"], "y": ["p", "q", "p"]}),
        "all empty": pd.DataFrame({"x": [np.nan] * 5, "y": [np.nan] * 5}),
    }
    for name, df in edge_cases.items():
        try:
            profile = analyse_columns(df)
            ov = overview(df, profile["profile"])
            build_quality_report(df, profile["profile"], ov)
            cleaned, _ = apply_cleaning(df, CleaningPlan(), profile["profile"])
            print(f"[PASS] edge case: {name} ({cleaned.shape[0]}x{cleaned.shape[1]})")
        except Exception:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] edge case: {name}")
            traceback.print_exc()

    print(f"\n{'ALL DATASETS PASSED' if failures == 0 else str(failures) + ' FAILURE(S)'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
