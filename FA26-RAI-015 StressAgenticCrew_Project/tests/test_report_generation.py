"""
BUG-2 test – AI clinical report generation must finish, or fail with a clear message (never spin forever).

Uses the SAME code path as the "Generate AI clinical report" button (start_report_job -> background thread ->
original ClinicalSummaryAgent -> ReportLab PDF), and polls the job like the UI does.

    .venv\\Scripts\\python tests\\test_report_generation.py --mode full    [--length 300] [--timeout 3600] [--model mistral]
    .venv\\Scripts\\python tests\\test_report_generation.py --mode timeout [--timeout 30]   # deliberately too short
    .venv\\Scripts\\python tests\\test_report_generation.py --mode down    # run while Ollama is STOPPED
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import app_enhanced as A  # noqa: E402

fails = 0


def check(name, cond, info=""):
    global fails
    print(f"[{'ok' if cond else 'FAIL'}] {name} {info}", flush=True)
    fails += 0 if cond else 1


def participant_store(pid=5, model="RandomForest"):
    d = A.X_TEST[A.X_TEST.ID == pid].copy()
    d["Label_B"] = A.Y_TEST.loc[d.index].values
    df, summ = A.analyse_df(d, model)
    dd = df[df.ID == pid]
    return {"participant": pid, "model": model, "source_kind": "test", "summary": summ[0],
            "hr": dd.sort_values("time")[["time", "HR", "respr", "Predicted_Label", "Actual_Label"]].to_dict("list")}


def wait_job(jid, limit):
    """Poll like the UI (every 1.5 s through poll_report) and print a progress line every 30 s."""
    t0, last = time.time(), -30
    while True:
        view, poll_disabled, _ = A.poll_report(0, jid)
        job = A._jobs[jid]
        if job["state"] != "running":
            return job, str(view)
        if time.time() - last >= 30:
            last = time.time()
            print(f"   … {time.time() - t0:5.0f} s | {job['stage'][:70]} | {A._llm_progress_line(job)}", flush=True)
        if time.time() - t0 > limit:
            return job, str(view)
        time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "timeout", "down"], default="full")
    ap.add_argument("--model", default=A.DEFAULT_LLM)
    ap.add_argument("--length", type=int, default=300, help="num_predict (0 = no limit)")
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--participant", type=int, default=5)
    a = ap.parse_args()

    ok, msg, names = A.ollama_check(a.model)
    print(f"health check: ok={ok} | {msg}")
    store = participant_store(a.participant)

    if a.mode == "down":
        check("health check says Ollama is not running", not ok and "not running" in msg, msg)
        jid, err = A.start_report_job(store, a.model, a.length, a.timeout or 60)
        check("no job started, clear error returned instead", jid is None and err and "ollama serve" in err, str(err))
        view = str(A.manual_report(1, store, a.model, a.length, a.timeout or 60)[2])
        check("UI shows a red error (not a spinner)", "report-error" in view and "Spinner" not in view)
        print("UI message:", err)
    else:
        check("health check ok", ok, msg)
        check("missing model detected",
              not A.ollama_check("no-such-model-xyz")[0] and "ollama pull" in A.ollama_check("no-such-model-xyz")[1])
        if not ok:
            print("FAILURES:", fails + 1)
            return 1
        timeout = a.timeout or (30 if a.mode == "timeout" else 3600)
        t0 = time.time()
        jid, err = A.start_report_job(store, a.model, a.length, timeout)
        check("job started in background", jid is not None, str(err))
        jid2, err2 = A.start_report_job(store, a.model, a.length, timeout)
        check("second job refused while one runs", jid2 is None and "already" in (err2 or ""))
        job, view = wait_job(jid, timeout + 120)
        took = time.time() - t0
        if a.mode == "timeout":
            check("job ended with an error (no endless spinner)", job["state"] == "error", job["state"])
            check("stopped close to the time limit", took < timeout + 90, f"{took:.0f} s for a {timeout} s limit")
            check("message explains the timeout", "time limit" in (job.get("error") or "") or
                  "timeout" in (job.get("error") or ""), job.get("error"))
            check("UI shows the red error box", "report-error" in view)
        else:
            check("job finished", job["state"] == "done", job.get("error") or "")
            if job["state"] == "done":
                r = job["result"]
                check("PDF saved", os.path.exists(r["pdf"]), r["pdf"])
                check("LLM text not empty", len(r["llm"].split()) > 20, f"{len(r['llm'].split())} words")
                longest = max(r["llm"].splitlines(), key=len)[:60]   # str(view) escapes newlines, so use one line
                check("UI shows the text", "report-text" in view and longest in view, repr(longest))
                print(f"\nTIME: total {r['seconds_total']:.0f} s, LLM {r['seconds_llm']:.0f} s, "
                      f"{job.get('tokens')} tokens, first word after {job.get('first_token_s') or 0:.0f} s, "
                      f"{job.get('tokens', 0) / max(r['seconds_llm'] - (job.get('first_token_s') or 0), 1):.2f} tok/s")
                print("PDF:", r["pdf"])
                print("--- LLM text (start) ---\n" + r["llm"][:600])
    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
