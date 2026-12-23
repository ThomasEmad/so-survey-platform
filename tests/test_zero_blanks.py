"""The run must end with no blank cells: count them, per column, after a real Apply.

Run with:  python tests/test_zero_blanks.py

Two paths are checked through Streamlit's AppTest, the same path the browser takes:
"Apply cleaning" with the defaults untouched, and the one-click automatic pass.
The survey data is the one the project was built on; tips and penguins are files it
has never seen.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import pandas as pd  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.auto_pipeline import run_auto_pipeline  # noqa: E402


def find_button(app, label):
    for button in app.button:
        if button.label == label:
            return button
    raise AssertionError(f"button {label!r} not found")


def report(label: str, frame: pd.DataFrame) -> bool:
    nulls = frame.isna().sum()
    total = int(nulls.sum())
    dirty = nulls[nulls > 0]
    print(f"{label}: {frame.shape[0]:,} rows x {frame.shape[1]} columns | blank cells: {total}")
    if total:
        print("  columns still blank:")
        for column, count in dirty.items():
            print(f"    {column}: {count}")
    return total == 0


def apply_cleaning_in_app(app: AppTest, label: str) -> bool:
    app.sidebar.radio[0].set_value("Data Cleaning").run()
    if app.exception:
        print(f"[FAIL] {label}: the page crashed")
        for exception in app.exception:
            print("   ", exception.value)
        return False
    find_button(app, "Apply cleaning").click().run()
    if app.exception:
        print(f"[FAIL] {label}: Apply cleaning crashed")
        for exception in app.exception:
            print("   ", exception.value)
        return False
    return report(f"{label} / Apply cleaning with the defaults", app.session_state["df_clean"])


def main() -> int:
    ok = True

    # 1. The bundled survey dataset, defaults untouched.
    app = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app.run()
    app.button[0].click().run()
    ok &= apply_cleaning_in_app(app, "survey")

    # 2. Files the app has never seen, loaded straight into the session.
    for name in ("tips.csv", "penguins.csv"):
        other = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
        other.run()
        other.session_state["df_raw"] = pd.read_csv(os.path.join(ROOT, "data", "demo", name))
        other.session_state["dataset_name"] = name
        other.session_state["df_clean"] = None
        other.run()
        ok &= apply_cleaning_in_app(other, name)

    # 3. The one-click automatic pass, same datasets.
    for path in ("data/so_survey_2026.csv", "data/demo/tips.csv", "data/demo/penguins.csv"):
        frame = pd.read_csv(os.path.join(ROOT, path))
        result = run_auto_pipeline(frame)
        ok &= report(f"{os.path.basename(path)} / automatic pass", result["df"])

    print("\nZERO BLANKS EVERYWHERE" if ok else "\nSTILL BLANK CELLS LEFT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
