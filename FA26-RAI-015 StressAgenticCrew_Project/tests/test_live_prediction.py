"""
BUG-1 regression test – Live Prediction must change when the participant / inputs change.

Checks (in-process, no server needed):
  1. Dash wiring: participant, minute, model, HR and respr are real *Inputs* of the prediction callback
     (the bug was that they were only States, so the screen kept showing participant 2).
  2. Choosing participant 2 / 5 / 7 loads each participant's OWN real HR/respr from the dataset.
  3. For every model, the prediction + confidence are printed, and the confidence equals the
     predict_proba of the selected saved model (recomputed independently here).
  4. Several manual HR/respr values give different probabilities.
  5. The CSV/built-in analysis really filters by participant_id (matches results/per_participant_results.csv).

    .venv\\Scripts\\python tests\\test_live_prediction.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import app_enhanced as A  # noqa: E402

PARTICIPANTS = [2, 5, 7]
MODELS = ["RandomForest", "AdaBoost", "RandomForest_HR_respr_only"]
MINUTE = 10
fails = 0


def check(name, cond, info=""):
    global fails
    print(f"  [{'ok' if cond else 'FAIL'}] {name} {info}")
    fails += 0 if cond else 1


def independent_proba(model_name, feats):
    """Re-load the saved model from disk and compute P(stress) without using the app's code."""
    m = joblib.load(os.path.join(ROOT, "models", f"{model_name}.joblib"))
    X = pd.DataFrame([feats])[A.model_features(model_name)]
    return float(m.predict_proba(X)[0, 1])


print("\n1) Dash wiring of the prediction callback")
cb = next(v for k, v in A.app.callback_map.items() if "single-out.children" in k and "allow_duplicate" not in k)
inputs = {f"{i['id']}.{i['property']}" for i in cb["inputs"]}
for need in ["in-pid.value", "in-min.value", "live-model.value", "in-hr.value", "in-rr.value"]:
    check(f"{need} is an Input (not just State)", need in inputs)
cb = next(v for k, v in A.app.callback_map.items() if k.startswith("..csv-out.children"))
inputs = {f"{i['id']}.{i['property']}" for i in cb["inputs"]}
check("CSV tab: test-pid.value is an Input", "test-pid.value" in inputs)
check("CSV tab: live-model.value is an Input", "live-model.value" in inputs)

print(f"\n2) Real readings per participant (minute {MINUTE})")
readings = {}
for pid in PARTICIPANTS:
    row = A.reading_at(pid, MINUTE)
    readings[pid] = (float(row.HR), round(float(row.respr), 2))
    check(f"participant {pid}: row belongs to participant", int(row.ID) == pid,
          f"HR={row.HR:g} respr={row.respr:.2f} actual={int(row.Label_B)}")
check("HR/respr differ between participants", len(set(readings.values())) == len(PARTICIPANTS), str(readings))

print("\n3) Prediction per model and participant (participant's real reading)")
print(f"  {'model':28s} {'P':>3s} {'ID':>4s} {'HR':>7s} {'respr':>7s} {'time':>12s}  prediction   conf   =proba?")
results = {}
for model in MODELS:
    if A.get_model(model) is None:
        print(f"  [skip] {model} not available")
        continue
    for pid in PARTICIPANTS:
        hr, rr = readings[pid]
        r = A.predict_reading(model, hr, rr, pid, MINUTE)
        f = r["features"]
        p_ind = independent_proba(model, {"ID": float(pid), "HR": hr, "respr": rr,
                                          "time": float(A.P_RANGE.loc[pid, "min"] + MINUTE * 60)})
        same = abs(p_ind - r["p_stress"]) < 1e-12
        results[(model, pid)] = r
        print(f"  {model:28s} {pid:>3d} {f.get('ID', '-')!s:>4s} {f['HR']:>7.2f} {f['respr']:>7.2f} "
              f"{f.get('time', float('nan')):>12.0f}  {'STRESS  ' if r['stress'] else 'BASELINE'}   "
              f"{r['confidence'] * 100:5.1f}%  {'yes' if same else 'NO'}")
        if not same:
            check(f"{model} P{pid} confidence == predict_proba", False)
        # the UI card must name the selected participant (bug: it always said "participant 2")
        ui = str(A.predict_single(1, model, hr, rr, pid, MINUTE))
        if f"Participant {pid} " not in ui:
            check(f"UI card shows participant {pid}", False)
    outs = {(round(results[(model, p)]["p_stress"], 6)) for p in PARTICIPANTS}
    check(f"{model}: output changes between participants", len(outs) > 1, f"P(stress) values: {sorted(outs)}")

print("\n4) Manual HR / respr values (participant 5, minute 20)")
for model in MODELS:
    if A.get_model(model) is None:
        continue
    ps = []
    for hr, rr in [(60, 10), (85, 13), (110, 17), (140, 22)]:
        r = A.predict_reading(model, hr, rr, 5, 20)
        ps.append(r["p_stress"])
        print(f"  {model:28s} P5 HR={hr:>3} respr={rr:>2} -> {'STRESS  ' if r['stress'] else 'BASELINE'} "
              f"P(stress)={r['p_stress']:.3f} conf={r['confidence'] * 100:.1f}%")
    check(f"{model}: manual inputs change the probability", len(set(round(p, 6) for p in ps)) > 1)

print("\n5) Built-in test-set analysis is filtered by participant (dashboard 'Upload CSV' tab)")
pp = pd.read_csv(os.path.join(ROOT, "results", "per_participant_results.csv"))
for pid in PARTICIPANTS:
    d = A.X_TEST[A.X_TEST.ID == pid].copy()
    d["Label_B"] = A.Y_TEST.loc[d.index].values
    df, summ = A.analyse_df(d, "RandomForest")
    s = summ[0]
    ref = pp[(pp.model == "RandomForest") & (pp.participant == pid)].iloc[0]
    check(f"participant {pid}", s["participant"] == pid and s["n"] == ref.test_total
          and abs(s["stress_percentage"] - ref.stress_percentage) < 1e-9,
          f"n={s['n']} stress={s['stress_percentage']:.2f}% thr={s['dynamic_threshold']:.2f}% "
          f"{'ABNORMAL' if s['abnormal'] else 'normal'} acc={s['accuracy'] * 100:.2f}%")

print("\nFAILURES:", fails)
sys.exit(1 if fails else 0)
