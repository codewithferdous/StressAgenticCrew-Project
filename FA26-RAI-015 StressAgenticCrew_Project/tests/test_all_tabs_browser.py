"""
Full browser re-test (Playwright + installed Chrome) of BOTH running interfaces.

Needs both apps running (original :8050, enhanced :8051). Opens every enhanced tab, checks for visible content and
browser-console errors, runs the Live Prediction + 'Upload CSV' flow, clicks 'Generate AI clinical report' and
checks the result box (either a running/progress box or a clear error – never nothing), and screenshots everything
to docs/screenshots/retest_*.png.

    .venv\\Scripts\\python tests\\test_all_tabs_browser.py [--expect-ollama down|up]
"""
import argparse
import os
import sys

from playwright.sync_api import sync_playwright, expect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(ROOT, "docs", "screenshots")
TABS = {"overview": "Multi-agent architecture", "paper": "Table 2", "repro": "Model comparison",
        "compare": "Side-by-side table", "cv": "Extension – not part of the original paper", "live": "Single reading"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enhanced", default="http://127.0.0.1:8051")
    ap.add_argument("--original", default="http://127.0.0.1:8050")
    ap.add_argument("--expect-ollama", choices=["down", "up"], default="down")
    a = ap.parse_args()
    os.makedirs(SHOTS, exist_ok=True)
    fails = 0

    def check(name, cond, info=""):
        nonlocal fails
        print(f"[{'ok' if cond else 'FAIL'}] {name} {info}", flush=True)
        fails += 0 if cond else 1

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1400, "height": 1100})
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))

        for tab, marker in TABS.items():
            errors.clear()
            page.goto(f"{a.enhanced}/?tab={tab}", wait_until="networkidle")
            try:
                expect(page.locator("#tab-content")).to_contain_text(marker, timeout=60_000)
                ok = True
            except AssertionError:
                ok = False
            page.wait_for_load_state("networkidle")
            n_graphs = page.locator("#tab-content .js-plotly-plot").count()
            shot = os.path.join(SHOTS, f"retest_{tab}.png")
            page.screenshot(path=shot, full_page=True)
            check(f"enhanced tab '{tab}'", ok and not errors,
                  f"({n_graphs} charts) " + ("console errors: " + "; ".join(errors[:3]) if errors else ""))

        # Live Prediction: CSV sub-tab analysis, then the AI report button
        page.goto(f"{a.enhanced}/?tab=live", wait_until="networkidle")
        expect(page.locator("#single-pid")).to_contain_text("Participant", timeout=60_000)
        page.get_by_text("Upload CSV (participant recording)").click()
        page.click("#btn-use-test")
        expect(page.locator("#csv-out")).to_contain_text("participant 5", timeout=60_000)
        check("built-in test data analysed (participant 5)", "ABNORMAL" in page.inner_text("#csv-out"))
        page.click("#btn-report")
        if a.expect_ollama == "down":
            expect(page.locator("#report-error")).to_be_visible(timeout=60_000)
            msg = page.inner_text("#report-error")
            check("report with Ollama stopped -> clear red error", "not running" in msg and "ollama serve" in msg,
                  msg.replace("\n", " ")[:160])
        else:
            expect(page.locator("#report-running, #report-error, #report-done").first).to_be_visible(timeout=60_000)
            page.wait_for_timeout(20_000)
            check("report started -> live status box", page.locator("#report-running").count() == 1,
                  page.inner_text("#report-out").replace("\n", " ")[:200])
        page.locator("#report-out").scroll_into_view_if_needed()
        page.screenshot(path=os.path.join(SHOTS, f"retest_report_ollama_{a.expect_ollama}.png"), full_page=True)

        # original dashboard still serves its unchanged layout
        errors.clear()
        page.goto(a.original, wait_until="networkidle")
        expect(page.locator("h1")).to_have_text("Stress Analysis Dashboard", timeout=30_000)
        page.screenshot(path=os.path.join(SHOTS, "retest_original_8050.png"), full_page=True)
        check("original dashboard :8050 renders", page.locator("#train-model-button").count() == 1 and not errors,
              "; ".join(errors[:3]))
        browser.close()
    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
