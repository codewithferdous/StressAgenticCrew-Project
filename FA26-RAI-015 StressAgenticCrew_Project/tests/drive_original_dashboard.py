"""
Headless end-to-end check of the ORIGINAL dashboard (unmodified file).

Talks to a running instance (default http://127.0.0.1:8050) through Dash's
callback endpoint exactly like the browser does:
    upload CSV -> Train Model -> Test Model (one or more participants)
[-> optional manual LLM report].

Usage:
    python tests/drive_original_dashboard.py [--url URL] [--participants 2 3] [--report]
"""
import argparse
import base64
import json
import os
import sys
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "StressAgenticCrew-main", "Improved_All_Combined_hr_rsp_binary.csv")


def call(url, output, outputs, inputs, state, changed):
    payload = {"output": output, "outputs": outputs, "inputs": inputs,
               "changedPropIds": changed, "state": state}
    t = time.time()
    r = requests.post(f"{url}/_dash-update-component", json=payload, timeout=3600)
    dt = time.time() - t
    if r.status_code == 204:
        return None, dt
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code} for {output}: {r.text[:2000]}")
    return r.json()["response"], dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8050")
    ap.add_argument("--participants", nargs="+", type=int, default=[2])
    ap.add_argument("--report", action="store_true", help="also click 'Manually Generate LLM Report'")
    a = ap.parse_args()

    assert requests.get(a.url, timeout=10).status_code == 200, "dashboard not reachable"
    print(f"[ok] {a.url} reachable")

    # 1) Upload
    contents = "data:text/csv;base64," + base64.b64encode(open(CSV, "rb").read()).decode()
    resp, dt = call(a.url, "dataset-store.data", {"id": "dataset-store", "property": "data"},
                    [{"id": "upload-dataset", "property": "contents", "value": contents}],
                    [{"id": "upload-dataset", "property": "filename", "value": os.path.basename(CSV)}],
                    ["upload-dataset.contents"])
    dataset = resp["dataset-store"]["data"]
    print(f"[ok] upload: {len(dataset)} records stored ({dt:.1f}s)")

    # 2) Train
    resp, dt = call(a.url,
                    "..training-output.children...model-agent-store.data...participant-dropdown.options..",
                    [{"id": "training-output", "property": "children"},
                     {"id": "model-agent-store", "property": "data"},
                     {"id": "participant-dropdown", "property": "options"}],
                    [{"id": "train-model-button", "property": "n_clicks", "value": 1}],
                    [{"id": "dataset-store", "property": "data", "value": dataset}],
                    ["train-model-button.n_clicks"])
    print(f"[ok] train ({dt:.1f}s):\n" + resp["training-output"]["children"])
    agent_data = resp["model-agent-store"]["data"]
    options = resp["participant-dropdown"]["options"]
    print(f"[ok] dropdown has {len(options)} participants: {[o['value'] for o in options][:40]}")

    # 3) Test participants
    for pid in a.participants:
        try:
            resp, dt = call(a.url, "..testing-output.children...test-results-store.data..",
                            [{"id": "testing-output", "property": "children"},
                             {"id": "test-results-store", "property": "data"}],
                            [{"id": "test-model-button", "property": "n_clicks", "value": 1}],
                            [{"id": "participant-dropdown", "property": "value", "value": pid},
                             {"id": "model-agent-store", "property": "data", "value": agent_data}],
                            ["test-model-button.n_clicks"])
            res = resp["test-results-store"]["data"]
            print(f"[ok] test participant {pid} ({dt:.1f}s): {res['descriptive_analysis']} -> {res['abnormal_patterns']}")
            print("     status:", res["status"].replace("\n", " | "))
            last = (pid, res)
        except Exception as e:
            print(f"[FAIL] test participant {pid}: {str(e)[:600]}")
            last = None

    # 4) Manual report
    if a.report and last:
        pid, res = last
        try:
            resp, dt = call(a.url, "report-output.children", {"id": "report-output", "property": "children"},
                            [{"id": "generate-report-button", "property": "n_clicks", "value": 1}],
                            [{"id": "test-results-store", "property": "data", "value": res},
                             {"id": "participant-dropdown", "property": "value", "value": pid}],
                            ["generate-report-button.n_clicks"])
            print(f"[ok] manual report for {pid} ({dt:.1f}s)")
        except Exception as e:
            print(f"[FAIL] manual report: {str(e)[:600]}")


if __name__ == "__main__":
    sys.exit(main())
