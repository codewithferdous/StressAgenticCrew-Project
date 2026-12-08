"""
Direct (in-process) tests of the enhanced dashboard's prediction / CSV-analysis / report logic.

    python tests/test_enhanced_functions.py [--report]
"""
import argparse
import io
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import pandas as pd  # noqa: E402
import app_enhanced as A  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    fails = 0

    def check(name, cond, info=""):
        nonlocal fails
        print(f"[{'ok' if cond else 'FAIL'}] {name} {info}")
        fails += 0 if cond else 1

    # every tab builder runs
    for t in ["overview", "paper", "repro", "compare", "cv", "live"]:
        try:
            A.tab_content(t)
            check(f"tab builder {t}", True)
        except Exception as e:
            check(f"tab builder {t}", False, repr(e))

    # random sample loader
    hr, rr, pid, minute, _ = A.load_sample(1)
    check("load random test sample", 30 < hr < 220 and pid in A.PARTICIPANTS, f"HR={hr} RR={rr} P={pid} min={minute}")

    # single predictions
    for m in ["RandomForest", "RandomForest_HR_respr_only", "AdaBoost"]:
        out = A.predict_single(1, m, 105, 16, 5, 20)
        s = str(out)
        check(f"predict_single {m}", "Confidence" in s or "not available" in s)

    # dashboard logic on test-set rows must equal the reproduction results
    pp = pd.read_csv(os.path.join(ROOT, "results", "per_participant_results.csv"))
    for pid in [3, 5, 22]:
        d = A.X_TEST[A.X_TEST.ID == pid].copy()
        d["Label_B"] = A.Y_TEST.loc[d.index].values
        df, summ = A.analyse_df(d, "RandomForest")
        ref = pp[(pp.model == "RandomForest") & (pp.participant == pid)].iloc[0]
        same = abs(summ[0]["stress_percentage"] - ref.stress_percentage) < 1e-9 and summ[0]["abnormal"] == ref.abnormal_reproduced
        check(f"analyse_df participant {pid} == reproduce.py", same,
              f"stress {summ[0]['stress_percentage']:.2f}% thr {summ[0]['dynamic_threshold']:.2f}% abnormal={summ[0]['abnormal']}")
        A.render_analysis(df, summ, "RandomForest", "test")

    # CSV upload path: build a CSV like a user would, without labels
    d = A.DFC[A.DFC.ID == 7][["ID", "HR", "respr", "time"]].head(600)
    buf = io.StringIO()
    d.to_csv(buf, index=False)
    up = pd.read_csv(io.StringIO(buf.getvalue()))
    df, summ = A.analyse_df(up, "RandomForest")
    check("CSV without labels", "accuracy" not in summ[0] and summ[0]["n"] == 600)
    df, summ = A.analyse_df(up[["HR", "respr"]], "RandomForest_HR_respr_only")
    check("CSV with only HR+respr (physio model)", summ[0]["n"] == 600)
    try:
        A.analyse_df(up[["HR", "respr"]], "RandomForest")
        check("missing columns rejected", False)
    except ValueError:
        check("missing columns rejected", True)

    ok, msg = A.ollama_status()
    print(f"[info] Ollama: {msg}")
    if a.report:
        d = A.X_TEST[A.X_TEST.ID == 5].copy()
        d["Label_B"] = A.Y_TEST.loc[d.index].values
        df, summ = A.analyse_df(d, "RandomForest")
        dd = df[df.ID == 5]
        store = {"participant": 5, "model": "RandomForest", "summary": summ[0],
                 "hr": dd.sort_values("time")[["time", "HR", "respr", "Predicted_Label", "Actual_Label"]].to_dict("list")}
        out = str(A.make_report(store))
        check("AI report", ("Report generated" in out) if ok else ("not generated" in out), out[:200])
    print("FAILURES:", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
