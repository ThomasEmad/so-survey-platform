"""The download must be the data as it stands now, proved on the bytes.

Run with:  python tests/test_export_fresh.py

Every download button in the app is captured as it is rendered — the same bytes the
browser would receive — and then parsed back:

* after the one-click automatic pass,
* after "Apply cleaning" with the plan untouched,
* after a manual change to the plan.

For each one the file's own row count, blank count and a known imputed value are
checked, so an old frame or a cached payload fails the test.
"""
from __future__ import annotations

import io
import os
import sys

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit.delta_generator import DeltaGenerator  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CAPTURED: dict[str, bytes] = {}
_original = DeltaGenerator.download_button


def _spy(self, label, data=None, file_name=None, **kwargs):
    if file_name:
        CAPTURED[file_name] = data
    return _original(self, label, data=data, file_name=file_name, **kwargs)


# st.download_button is bound at import, so the module attribute needs its own wrapper;
# column.download_button resolves through the class.
_original_module = st.download_button


def _spy_module(label, data=None, file_name=None, **kwargs):
    if file_name:
        CAPTURED[file_name] = data
    return _original_module(label, data=data, file_name=file_name, **kwargs)


DeltaGenerator.download_button = _spy
st.download_button = _spy_module


def find_button(app, prefix):
    for button in app.button:
        if button.label.startswith(prefix):
            return button
    raise AssertionError(f"button {prefix!r} not found")


def check_csv(label: str, expect_rows: int) -> bool:
    raw = CAPTURED.get("cleaned_dataset.csv")
    if not raw:
        print(f"[FAIL] {label}: no CSV was offered")
        return False
    frame = pd.read_csv(io.BytesIO(raw))
    blank = int(frame.isna().sum().sum())
    not_stated = int((frame["Country"].astype(str) == "Not stated").sum()) if "Country" in frame else 0
    print(f"{label} / cleaned_dataset.csv: {len(frame):,} rows x {frame.shape[1]} columns, "
          f"{blank} blank cells, {not_stated:,} 'Not stated' rows in Country, {len(raw):,} bytes")
    ok = len(frame) == expect_rows and blank == 0 and not_stated > 0
    if not ok:
        print(f"  [FAIL] expected {expect_rows} rows, 0 blanks, some 'Not stated' rows")
    return ok


def check_excel(label: str, expect_rows: int) -> bool:
    raw = CAPTURED.get("cleaned_dataset.xlsx")
    if not raw:
        print(f"[FAIL] {label}: no Excel file was offered")
        return False
    frame = pd.read_excel(io.BytesIO(raw))
    blank = int(frame.isna().sum().sum())
    print(f"{label} / cleaned_dataset.xlsx: {len(frame):,} rows x {frame.shape[1]} columns, "
          f"{blank} blank cells, {len(raw):,} bytes")
    ok = len(frame) == expect_rows and blank == 0
    if not ok:
        print(f"  [FAIL] expected {expect_rows} rows and 0 blanks")
    return ok


def check_report(label: str) -> bool:
    raw = CAPTURED.get("analysis_report.pdf")
    if not raw:
        print(f"[FAIL] {label}: no PDF report was offered")
        return False
    header = raw[:5]
    print(f"{label} / analysis_report.pdf: {len(raw):,} bytes, starts with {header!r}")
    return header == b"%PDF-"


def main() -> int:
    ok = True

    # ---- path 1: the one-click automatic pass
    app = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app.run()
    app.button[0].click().run()
    find_button(app, "Run the full automatic pass").click().run()
    cleaned = app.session_state["df_clean"]
    app.sidebar.radio[0].set_value("Export & Download").run()
    ok &= check_csv("automatic pass", len(cleaned))
    ok &= check_excel("automatic pass", len(cleaned))
    find_button(app, "Generate PDF report").click().run()
    if app.exception:
        print("[FAIL] the report run raised:", [str(e.value)[:200] for e in app.exception])
    app.run()  # the download button for a generated file renders on the next run
    print("captured:", sorted(CAPTURED))
    ok &= check_report("automatic pass")

    # ---- path 2: Apply cleaning with the plan untouched
    CAPTURED.clear()
    app2 = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app2.run()
    app2.button[0].click().run()
    app2.sidebar.radio[0].set_value("Data Cleaning").run()
    find_button(app2, "Apply cleaning").click().run()
    applied = app2.session_state["df_clean"]
    app2.sidebar.radio[0].set_value("Export & Download").run()
    ok &= check_csv("Apply cleaning", len(applied))
    ok &= check_excel("Apply cleaning", len(applied))

    # ---- path 3: a manual change to the plan, then Apply
    CAPTURED.clear()
    app3 = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app3.run()
    app3.button[0].click().run()
    app3.sidebar.radio[0].set_value("Data Cleaning").run()
    from src.imputation import build_imputation_plan
    from src.schema import column_profile

    plan = build_imputation_plan(app3.session_state["df_raw"], column_profile(app3.session_state["df_raw"]))
    row = next(i for i, r in plan.iterrows() if r["Method"] in ("median", "mean"))
    column = plan.loc[row, "Column"]
    app3.session_state["imputation_editor"] = {
        "edited_rows": {int(row): {"Method": "constant"}},
        "added_rows": [],
        "deleted_rows": [],
    }
    app3.session_state["auto_impute"] = True
    find_button(app3, "Apply cleaning").click().run()
    changed = app3.session_state["df_clean"]
    labels = int((changed[column].astype(str) == "Not stated").sum())
    print(f"manual change: {column} switched to the 'Not stated' label -> {labels:,} labelled rows")
    app3.sidebar.radio[0].set_value("Export & Download").run()
    ok &= check_csv("manual change", len(changed))
    raw = CAPTURED.get("cleaned_dataset.csv") or b""
    frame = pd.read_csv(io.BytesIO(raw)) if raw else pd.DataFrame()
    if labels and (frame.get(column) is not None) and len(frame):
        in_file = int((frame[column].astype(str) == "Not stated").sum())
        print(f"  the downloaded file carries {in_file:,} labelled rows in {column}")
        ok &= in_file == labels
    else:
        ok = False

    DeltaGenerator.download_button = _original
    st.download_button = _original_module
    print("\nDOWNLOADS ARE THE CURRENT FRAME" if ok else "\nA DOWNLOAD DID NOT MATCH THE CURRENT FRAME")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
