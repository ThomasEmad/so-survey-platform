"""Render every page of the app headlessly and fail on any exception.

Run with:  python tests/test_app_pages.py

This is the check that the interface itself works, not just the functions behind
it: Streamlit's AppTest runs app.py the way the browser would.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")

from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import SECTIONS  # noqa: E402


def main() -> int:
    app = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app.run()
    if app.exception:
        print("[FAIL] the app crashed on start")
        for exception in app.exception:
            print(exception.value)
        return 1
    print("[PASS] welcome screen renders")

    # Load the bundled dataset through the welcome button.
    app.button[0].click().run()
    if app.exception:
        print("[FAIL] loading the bundled dataset crashed")
        for exception in app.exception:
            print(exception.value)
        return 1
    print("[PASS] bundled dataset loads")

    failures = 0
    for section in SECTIONS:
        app.sidebar.radio[0].set_value(section).run()
        if app.exception:
            failures += 1
            print(f"[FAIL] {section}")
            for exception in app.exception:
                print(f"    {exception.value}")
        else:
            print(f"[PASS] {section}")

    # A second pass on a small, very different dataset through session state.
    import pandas as pd

    app2 = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300)
    app2.run()
    app2.session_state["df_raw"] = pd.read_csv("/tmp/tips.csv")
    app2.session_state["dataset_name"] = "tips.csv"
    app2.session_state["df_clean"] = None
    app2.run()
    for section in SECTIONS:
        app2.sidebar.radio[0].set_value(section).run()
        if app2.exception:
            failures += 1
            print(f"[FAIL] tips.csv / {section}")
            for exception in app2.exception:
                print(f"    {exception.value}")
        else:
            print(f"[PASS] tips.csv / {section}")

    print("\nALL PAGES RENDERED" if not failures else f"\n{failures} PAGE FAILURE(S)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
