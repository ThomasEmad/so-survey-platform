"""Take a screenshot of every section of the running app.

Used to check the interface visually, not only programmatically.
Run:  python scripts/shots.py [base_url] [output_dir]
"""
from __future__ import annotations

import subprocess
import sys
import time
import urllib.parse
import urllib.request

from playwright.sync_api import sync_playwright

SECTIONS = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "Exploratory Analysis",
    "Visualization",
    "Preprocessing",
    "Export & Download",
]


def wait_for_server(url: str, timeout: float = 90.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(url, timeout=3) as response:
                if response.status == 200:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(1.5)
    return False


def main() -> int:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8501"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "/downloads"

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 1200})
        for section in SECTIONS:
            url = f"{base}/?demo=1&section={urllib.parse.quote(section)}"
            page.goto(url, wait_until="load", timeout=60000)
            page.wait_for_timeout(7000)
            # Charts need a moment after the dataframe arrives.
            page.wait_for_timeout(2500)
            safe = section.lower().replace(" ", "_").replace("&", "and")
            path = f"{out_dir}/app_{safe}.png"
            page.screenshot(path=path, full_page=True)
            print(f"saved {path}")
        browser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
