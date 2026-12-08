"""
BUG-1 headless browser test (Playwright + installed Chrome).

Starts app_enhanced.py on port 8051 if it isn't already running, opens the Live Prediction tab, selects
participant 5 and then 7 in the real UI, checks that the shown participant, HR/respr inputs and prediction
change, and saves docs/screenshots/live_prediction_p5.png and live_prediction_p7.png.

    .venv\\Scripts\\python tests\\test_live_prediction_browser.py [--url http://127.0.0.1:8051]
"""
import argparse
import os
import re
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright, expect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "docs", "screenshots")


def port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def select_dropdown(page, dropdown_id, value):
    """Pick an exact option in a Dash dcc.Dropdown (react-select)."""
    page.click(f"#{dropdown_id} .Select-control")
    page.keyboard.type(str(value))
    page.locator(f"#{dropdown_id} .VirtualizedSelectOption").filter(
        has_text=re.compile(rf"^{re.escape(str(value))}$")).first.click()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8051")
    a = ap.parse_args()
    port = int(a.url.rsplit(":", 1)[1].split("/")[0])
    server = None
    if not port_open(port):
        print(f"starting app_enhanced.py on port {port} …")
        env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg", ENHANCED_PORT=str(port))
        server = subprocess.Popen([sys.executable, os.path.join(ROOT, "app_enhanced.py")], cwd=ROOT, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            if port_open(port):
                break
            time.sleep(1)
    os.makedirs(SHOTS, exist_ok=True)
    fails = 0

    def check(name, cond, info=""):
        nonlocal fails
        print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")
        fails += 0 if cond else 1

    seen = {}
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1250})
            page.goto(f"{a.url}/?tab=live", wait_until="networkidle")
            expect(page.locator("#single-pid")).to_contain_text("Participant 2 ", timeout=60_000)
            seen[2] = (page.input_value("#in-hr"), page.input_value("#in-rr"), page.inner_text("#single-out"))
            print("initial (default participant 2):", seen[2][:2])

            for pid in (5, 7):
                select_dropdown(page, "in-pid", pid)
                expect(page.locator("#single-pid")).to_contain_text(f"Participant {pid} ", timeout=30_000)
                expect(page.locator("#reading-note")).to_contain_text(f"participant {pid}'s real reading",
                                                                      timeout=30_000)
                page.wait_for_load_state("networkidle")
                hr, rr, out = page.input_value("#in-hr"), page.input_value("#in-rr"), page.inner_text("#single-out")
                seen[pid] = (hr, rr, out)
                shot = os.path.join(SHOTS, f"live_prediction_p{pid}.png")
                page.screenshot(path=shot, full_page=False)
                print(f"participant {pid}: HR={hr} respr={rr} | " + " | ".join(out.splitlines()[:3]))
                print(f"   screenshot -> {os.path.relpath(shot, ROOT)}")

            check("participant shown changes 2 -> 5 -> 7",
                  all(f"Participant {p} " in seen[p][2] for p in (2, 5, 7)))
            check("HR/respr inputs change with participant", len({seen[p][:2] for p in (2, 5, 7)}) == 3,
                  str({p: seen[p][:2] for p in seen}))
            check("prediction output text changes", len({seen[p][2] for p in (2, 5, 7)}) == 3)

            # manual input still works: type a new HR and press Enter -> output changes
            before = page.inner_text("#single-out")
            page.fill("#in-hr", "135")
            page.press("#in-hr", "Enter")
            expect(page.locator("#single-out")).to_contain_text("HR 135", timeout=30_000)
            check("manual HR entry updates the prediction", page.inner_text("#single-out") != before)

            # "Upload CSV" sub-tab: changing the participant dropdown re-analyses immediately
            page.get_by_text("Upload CSV (participant recording)").click()
            select_dropdown(page, "test-pid", 7)
            expect(page.locator("#csv-out")).to_contain_text("participant 7", timeout=60_000)
            check("CSV tab re-analyses on participant change", True)
            browser.close()
    finally:
        if server:
            server.terminate()
    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
