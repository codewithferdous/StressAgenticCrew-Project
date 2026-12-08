"""
Headless end-to-end test of the ENHANCED dashboard (app_enhanced.py) through Dash's callback API.
Requires the app to be running (default http://127.0.0.1:8051).

    python tests/test_enhanced_dashboard.py [--url URL] [--report]
"""
import argparse
import json
import sys

import requests

TABS = ["overview", "paper", "repro", "compare", "cv", "live"]


def post(url, payload):
    r = requests.post(f"{url}/_dash-update-component", json=payload, timeout=900)
    if r.status_code not in (200, 204):
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:1500]}")
    return r.json()["response"] if r.status_code == 200 else None


def find_text(obj, needle):
    return needle in json.dumps(obj, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8051")
    ap.add_argument("--report", action="store_true", help="also test AI report generation (needs mistral)")
    a = ap.parse_args()
    fails = 0

    def check(name, cond, info=""):
        nonlocal fails
        print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")
        fails += 0 if cond else 1

    html = requests.get(a.url, timeout=10)
    check("GET /", html.status_code == 200)
    layout = requests.get(f"{a.url}/_dash-layout", timeout=10).json()
    check("badge 'Enhanced Version (Our Contribution)'", find_text(layout, "Enhanced Version (Our Contribution)"))

    for tab in TABS:
        resp = post(a.url, {"output": "tab-content.children", "outputs": {"id": "tab-content", "property": "children"},
                            "inputs": [{"id": "tabs", "property": "active_tab", "value": tab}],
                            "changedPropIds": ["tabs.active_tab"], "state": []})
        content = resp["tab-content"]["children"]
        size = len(json.dumps(content))
        check(f"tab '{tab}' renders", size > 500 and not find_text(content, "Traceback"), f"({size:,} bytes)")
        if tab == "cv":
            check("  CV tab labelled as extension", find_text(content, "Extension – not part of the original paper"))
        if tab in ("repro", "compare"):
            check(f"  {tab}: contains metrics", find_text(content, "Precision") or find_text(content, "precision"))

    for scheme in ["stratified_k5", "stratified_k10", "group_k5"]:
        resp = post(a.url, {"output": "cv-box.figure", "outputs": {"id": "cv-box", "property": "figure"},
                            "inputs": [{"id": "cv-scheme", "property": "value", "value": scheme},
                                       {"id": "cv-metric", "property": "value", "value": "f1"}],
                            "changedPropIds": ["cv-scheme.value"], "state": []})
        check(f"CV box plot {scheme}", len(resp["cv-box"]["figure"]["data"]) >= 1,
              f"({len(resp['cv-box']['figure']['data'])} models)")

    # BUG-1 fix: model / HR / respr / participant / minute are Inputs of predict_single (not States any more)
    for model in ["RandomForest", "RandomForest_HR_respr_only", "AdaBoost"]:
        outs = {}
        for pid in (2, 5, 7):
            try:
                resp = post(a.url, {"output": "single-out.children",
                                    "outputs": {"id": "single-out", "property": "children"},
                                    "inputs": [{"id": "btn-predict", "property": "n_clicks", "value": None},
                                               {"id": "live-model", "property": "value", "value": model},
                                               {"id": "in-hr", "property": "value", "value": 105},
                                               {"id": "in-rr", "property": "value", "value": 16},
                                               {"id": "in-pid", "property": "value", "value": pid},
                                               {"id": "in-min", "property": "value", "value": 20}],
                                    "changedPropIds": ["in-pid.value"], "state": []})
                outs[pid] = json.dumps(resp)
            except Exception as e:
                outs[pid] = "ERROR " + str(e)[:300]
        check(f"single prediction {model} for P2/P5/P7",
              all("Confidence" in o and f"Participant {p} " in o for p, o in outs.items()),
              next((o for o in outs.values() if o.startswith("ERROR")), ""))

    # participant change loads that participant's real HR/respr
    vals = {}
    for pid in (2, 5, 7):
        resp = post(a.url, {"output": "..in-hr.value...in-rr.value...in-pid.value...in-min.value...reading-note.children..",
                            "outputs": [{"id": i, "property": p} for i, p in [("in-hr", "value"), ("in-rr", "value"),
                                        ("in-pid", "value"), ("in-min", "value"), ("reading-note", "children")]],
                            "inputs": [{"id": "btn-sample", "property": "n_clicks", "value": None},
                                       {"id": "in-pid", "property": "value", "value": pid},
                                       {"id": "in-min", "property": "value", "value": 10}],
                            "changedPropIds": ["in-pid.value"], "state": []})
        vals[pid] = (resp["in-hr"]["value"], resp["in-rr"]["value"])
    check("participant change fills real HR/respr", len(set(vals.values())) == 3, str(vals))

    print("[info] CSV/test-set analysis is exercised by tests/test_enhanced_functions.py (direct calls)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
