"""Prove the imputation plan is editable in the real interface, not only in the code.

Run with:  python tests/test_imputation_plan_ui.py

What it does, through Streamlit's AppTest (the same path the browser takes):

1. loads the bundled Stack Overflow dataset,
2. opens the Data Cleaning page and reads the plan the app recommends,
3. changes two columns' methods in the plan table,
4. ticks "Apply this imputation plan" and presses "Apply cleaning",
5. checks that the log and the cleaned data use the changed methods, not the defaults.

If the interface ignored the edits, step 5 fails.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.imputation import (  # noqa: E402
    METHOD_CONSTANT,
    METHOD_MEAN,
    METHOD_MEDIAN,
    METHOD_MODE,
    build_imputation_plan,
)
from src.schema import analyse_columns  # noqa: E402


def find_button(app, label):
    for button in app.button:
        if button.label == label:
            return button
    raise AssertionError(f"button {label!r} not found")


def main() -> int:
    app = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app.run()
    if app.exception:
        print("[FAIL] the app crashed on start")
        for exception in app.exception:
            print(exception.value)
        return 1
    app.button[0].click().run()  # "Load the bundled dataset"
    app.sidebar.radio[0].set_value("Data Cleaning").run()
    if app.exception:
        print("[FAIL] the Data Cleaning page crashed")
        for exception in app.exception:
            print(exception.value)
        return 1

    df = app.session_state["df_raw"]
    profile = analyse_columns(df)["profile"]
    default_plan = build_imputation_plan(df, profile)
    print(f"dataset: {app.session_state['dataset_name']}  {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"plan: {len(default_plan)} columns with missing values\n")

    # Two columns whose default we change to something else, so the result can
    # only come from the edit: one numeric, one that is filled with a constant.
    numeric_row = next(
        i for i, row in default_plan.iterrows()
        if row["Method"] in (METHOD_MEDIAN, METHOD_MEAN) and row["Missing"] > 0
    )
    constant_row = next(
        i for i, row in default_plan.iterrows()
        if row["Method"] == METHOD_CONSTANT and row["Missing"] > 0
    )
    numeric_col = default_plan.loc[numeric_row, "Column"]
    constant_col = default_plan.loc[constant_row, "Column"]
    numeric_new = METHOD_MEAN if default_plan.loc[numeric_row, "Method"] == METHOD_MEDIAN else METHOD_MEDIAN
    constant_new = METHOD_MODE if default_plan.loc[constant_row, "Method"] == METHOD_CONSTANT else METHOD_CONSTANT

    print("changes made in the plan table:")
    print(f"  {numeric_col}: {default_plan.loc[numeric_row, 'Method']} -> {numeric_new}"
          f"  ({default_plan.loc[numeric_row, 'Missing']:,} missing)")
    print(f"  {constant_col}: {default_plan.loc[constant_row, 'Method']} -> {constant_new}"
          f"  ({default_plan.loc[constant_row, 'Missing']:,} missing)\n")

    editor_state = {
        "edited_rows": {int(numeric_row): {"Method": numeric_new},
                        int(constant_row): {"Method": constant_new}},
        "added_rows": [],
        "deleted_rows": [],
    }

    def rerun_with_edits():
        # AppTest hands a widget state to the next run only, so it is set again
        # before every run; a browser keeps it in the session instead.
        app.session_state["imputation_editor"] = dict(editor_state)
        app.session_state["auto_impute"] = True
        app.run()

    rerun_with_edits()
    if app.exception:
        print("[FAIL] the page crashed after the methods were changed")
        for exception in app.exception:
            print(exception.value)
        return 1

    plan_used = app.session_state["edited_imputation_plan"]
    if plan_used is None:
        print("[FAIL] the plan was not captured when the box was ticked")
        return 1
    print("plan captured for Apply:")
    for _, row in plan_used[plan_used["Column"].isin([numeric_col, constant_col])].iterrows():
        print(f"  {row['Column']:<12} {row['Method']:<9} fill={row['Fill value']}")
        print(f"      why: {row['Why']}")
    print()

    # Same edits plus the tick, then the button press, all in the next run.
    app.session_state["imputation_editor"] = dict(editor_state)
    app.checkbox(key="auto_impute").check()
    find_button(app, "Apply cleaning").click().run()
    if app.exception:
        print("[FAIL] Apply cleaning crashed")
        for exception in app.exception:
            print(exception.value)
        return 1

    log = app.session_state["cleaning_log"]
    cleaned = app.session_state["df_clean"]
    summary_entry = next((e for e in log if e.get("step") == "Automatic imputation"), None)
    per_column = [e for e in log if str(e.get("step", "")).startswith("Impute:")]
    if summary_entry is None or not per_column:
        print("[FAIL] the log has no imputation entries")
        return 1

    print("log, summary line:")
    print(f"  {summary_entry['step']}: {summary_entry['detail']}")
    print("log, one line per column (only the two we changed are shown):")
    shown = 0
    for entry in per_column:
        if f"'{numeric_col}'" in entry["detail"] or f"'{constant_col}'" in entry["detail"]:
            print(f"  {entry['step']}: {entry['detail']}")
            shown += 1
    if shown != 2:
        print(f"  (found {shown} of the 2 changed columns)")
    print()

    numeric_line = next((e for e in per_column if f"'{numeric_col}'" in e["detail"]), None)
    constant_line = next((e for e in per_column if f"'{constant_col}'" in e["detail"]), None)

    failures = []
    if numeric_line is None or numeric_line["step"] != f"Impute: {numeric_new}":
        failures.append(f"the log does not say {numeric_col} used {numeric_new}")
    if constant_line is None or constant_line["step"] != f"Impute: {constant_new}":
        failures.append(f"the log does not say {constant_col} used {constant_new}")

    # The cleaned data itself must carry the changed fills.
    if cleaned[numeric_col].isna().any():
        failures.append(f"{numeric_col} still has missing values after a fill method")
    if cleaned[constant_col].isna().any():
        failures.append(f"{constant_col} still has missing values after a fill method")

    if numeric_line is not None:
        value_text = numeric_line["detail"].split("filled with ", 1)[-1].split(" - ", 1)[0]
        try:
            value = float(value_text.replace(",", ""))
        except ValueError:
            value = None
        if value is not None:
            hits = int(((cleaned[numeric_col].astype(float) - value).abs() < 1e-3).sum())
            print(f"'{numeric_col}' rows equal to {value} (3 decimals) in the cleaned data: {hits:,}")
            if hits == 0:
                failures.append(f"no row of {numeric_col} carries the logged fill value")

    if constant_line is not None:
        mode_value = constant_line["detail"].split("filled with ", 1)[-1].split(" - ", 1)[0]
        hits = int((cleaned[constant_col].astype(str) == mode_value).sum())
        print(f"'{constant_col}' rows equal to {mode_value!r} in the cleaned data: {hits:,}")
        if hits == 0:
            failures.append(f"no row of {constant_col} carries the logged fill value")

    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nTHE EDITED PLAN IS WHAT THE APP APPLIED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
