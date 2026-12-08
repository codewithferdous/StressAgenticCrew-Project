"""
Headless reproduction of the StressAgenticCrew pipeline
(Iqbal, Curry & Ullah, "Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew").

FAITHFUL to the original code (StressAgenticCrew-main/Multi-agent_Healthcare_Crew_dashboard.py):
  * df.dropna(); drop 'Labels'; X = all remaining columns except Label_B  -> [ID, HR, respr, time]
  * train_test_split(X, y, test_size=0.2, random_state=42)   (random, sample-wise, not stratified)
  * metrics: accuracy_score, classification_report, confusion_matrix
  * per-participant dynamic threshold exactly as ModelAgent.test_participant()

Models:
  * RandomForest  n_estimators=100, random_state=42      -> ORIGINAL CODE
  * AdaBoost      n_estimators=50000, random_state=42    -> ADDED FROM PAPER DESCRIPTION
      (not in the repository; paper Sect. 4.2 gives n_estimators=50,000 and random_state=42;
       everything else = scikit-learn defaults; plugged into the exact same pipeline slot)

Nothing here is tuned. Extra metrics not reported in the paper (ROC-AUC, macro/weighted
averages) are computed for information and labelled as such.

Usage:
    python reproduction/reproduce.py                 # RF + AdaBoost(50000)
    python reproduction/reproduce.py --models rf     # only RF
    python reproduction/reproduce.py --no-verify     # skip cross-check against original ModelAgent
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import joblib
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "StressAgenticCrew-main")
CSV = os.path.join(REPO, "Improved_All_Combined_hr_rsp_binary.csv")
ORIG_SCRIPT = os.path.join(REPO, "Multi-agent_Healthcare_Crew_dashboard.py")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
MODELS_DIR = os.path.join(ROOT, "models")

SEED = 42  # from the original code / paper

# Table 2 of the paper (normal/abnormal participant lists)
PAPER_ABNORMAL = {
    "RandomForest": {3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34},
    "AdaBoost": {5, 6, 7, 8, 10, 11, 15, 33},
}

MODEL_SPECS = {
    "rf": dict(name="RandomForest", source="original code",
               factory=lambda: RandomForestClassifier(n_estimators=100, random_state=SEED)),
    "adaboost": dict(name="AdaBoost", source="added from paper description (Sect. 4.2)",
                     factory=lambda: AdaBoostClassifier(n_estimators=50000, random_state=SEED)),
}


# ---------------------------------------------------------------- original pipeline
def load_data(path=CSV):
    return pd.read_csv(path)


def original_split(df):
    """Exactly the preprocessing + split of ModelAgent.train_model()."""
    df = df.dropna()
    if "Labels" in df.columns:
        df = df.drop("Labels", axis=1)
    X = df.drop("Label_B", axis=1)
    y = df["Label_B"]
    return train_test_split(X, y, test_size=0.2, random_state=42)


def participant_threshold(participant_data):
    """Exactly the dynamic-threshold logic of ModelAgent.test_participant()."""
    participant_data = participant_data.sort_values("time")
    n = len(participant_data)
    if n < 3:
        first_section = participant_data
    else:
        section_size = n // 3
        first_section = participant_data.iloc[:section_size]
    historical_mean_first = first_section["Predicted_Label"].mean() * 100
    buffer = 0
    dynamic_threshold = historical_mean_first + buffer
    stress_percentage = (participant_data["Predicted_Label"].sum() / n) * 100
    return stress_percentage, dynamic_threshold, stress_percentage > dynamic_threshold


# ---------------------------------------------------------------- helpers
def load_original_module():
    spec = importlib.util.spec_from_file_location("original_dashboard", ORIG_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep original repo folder untouched (no __pycache__)
    spec.loader.exec_module(mod)  # safe: app.run_server is behind __main__ guard
    sys.dont_write_bytecode = _dwb
    return mod


def plot_cm(cm, title, path):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    labels = np.array([[f"{v:,}\n({v / cm.sum():.1%})" for v in row] for row in cm])
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["Baseline (0)", "Stress (1)"], yticklabels=["Baseline (0)", "Stress (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_model(key, X_train, X_test, y_train, y_test, save_model=True):
    spec = MODEL_SPECS[key]
    name = spec["name"]
    clf = spec["factory"]()
    print(f"\n=== {name} ({spec['source']}) : {clf} ===", flush=True)
    t0 = time.time()
    clf.fit(X_train, y_train)
    fit_s = time.time() - t0
    print(f"    fit time {fit_s:.1f}s", flush=True)

    y_pred_train = clf.predict(X_train)
    y_pred = clf.predict(X_test)
    proba = clf.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    row = {
        "model": name,
        "source": spec["source"],
        "params": json.dumps({k: v for k, v in clf.get_params().items()
                              if k in ("n_estimators", "random_state", "algorithm", "learning_rate",
                                       "max_depth", "max_features", "criterion")}),
        "n_estimators_fitted": len(getattr(clf, "estimators_", [])),
        "features": "|".join(X_train.columns),
        "n_train": len(X_train), "n_test": len(X_test),
        "train_accuracy": accuracy_score(y_train, y_pred_train),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro"),
        "recall_macro": recall_score(y_test, y_pred, average="macro"),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted"),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted"),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
        "roc_auc_not_in_paper": roc_auc_score(y_test, proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "fit_seconds": round(fit_s, 1),
    }
    print(classification_report(y_test, y_pred, digits=4))
    print(f"    train acc {row['train_accuracy']:.4f} | test acc {row['test_accuracy']:.4f}")

    # Per-participant (exactly as the dashboard's Test button)
    test_data = X_test.copy()
    test_data["Actual_Label"] = y_test.values
    test_data["Predicted_Label"] = y_pred
    test_data["Proba_Stress"] = proba
    pp = []
    for pid in sorted(test_data["ID"].unique()):
        d = test_data[test_data["ID"] == pid]
        sp, thr, abnormal = participant_threshold(d)
        pp.append({
            "model": name, "participant": int(pid),
            "test_total": len(d), "test_stressed_actual": int(d["Actual_Label"].sum()),
            "accuracy": accuracy_score(d["Actual_Label"], d["Predicted_Label"]),
            "precision": precision_score(d["Actual_Label"], d["Predicted_Label"], zero_division=0),
            "recall": recall_score(d["Actual_Label"], d["Predicted_Label"], zero_division=0),
            "f1": f1_score(d["Actual_Label"], d["Predicted_Label"], zero_division=0),
            "stress_percentage": sp, "dynamic_threshold": thr,
            "margin": sp - thr,
            "abnormal_reproduced": bool(abnormal),
            "abnormal_paper": int(pid) in PAPER_ABNORMAL[name],
        })
    pp = pd.DataFrame(pp)
    pp["agrees_with_paper"] = pp["abnormal_reproduced"] == pp["abnormal_paper"]
    ab = pp.loc[pp.abnormal_reproduced, "participant"].tolist()
    row.update({
        "n_abnormal": len(ab), "n_participants": len(pp),
        "abnormal_share": len(ab) / len(pp),
        "abnormal_ids": " ".join(map(str, ab)),
        "normal_ids": " ".join(map(str, pp.loc[~pp.abnormal_reproduced, "participant"])),
        "pattern_agreement_with_paper": f"{int(pp.agrees_with_paper.sum())}/{len(pp)}",
    })
    print(f"    abnormal ({len(ab)}): {ab}")
    print(f"    agreement with Table 2: {row['pattern_agreement_with_paper']}")

    plot_cm(cm, f"{name} – test set (n={len(y_test):,})", os.path.join(FIGS, f"cm_{name}.png"))
    if save_model:
        os.makedirs(MODELS_DIR, exist_ok=True)
        joblib.dump(clf, os.path.join(MODELS_DIR, f"{name}.joblib"), compress=3)
    return row, pp, test_data


def verify_against_original(df, X_test, rf_pred):
    """Run the untouched ModelAgent.train_model() and check it gives identical predictions."""
    print("\n=== Cross-check with ORIGINAL ModelAgent.train_model() ===", flush=True)
    mod = load_original_module()
    agent = mod.ModelAgent()
    res = agent.train_model(df.copy())
    same_idx = agent.test_data.index.equals(X_test.index)
    same_pred = np.array_equal(agent.test_data["Predicted_Label"].values, rf_pred)
    print(f"    original accuracy {res['accuracy']:.6f}; same test rows: {same_idx}; identical predictions: {same_pred}")
    return {"original_accuracy": res["accuracy"], "same_test_rows": same_idx, "identical_predictions": same_pred}


def split_check(pp_all):
    """Compare per-participant test-set sizes with the authors' PDF reports."""
    ref_path = os.path.join(ROOT, "reference_reports", "reports_summary.csv")
    if not os.path.exists(ref_path):
        return None
    ref = pd.read_csv(ref_path).dropna(subset=["test_total"])
    ref["classifier"] = ref["classifier"].replace({"RF": "RandomForest"})
    ours = pp_all.rename(columns={"model": "classifier"})[["classifier", "participant", "test_total", "test_stressed_actual"]]
    m = ref.merge(ours, on=["classifier", "participant"], suffixes=("_report", "_reproduced"))
    m["counts_match"] = (m.test_total_report == m.test_total_reproduced) & \
                        (m.test_stressed_actual_report == m.test_stressed_actual_reproduced)
    m.to_csv(os.path.join(RESULTS, "split_check_vs_reports.csv"), index=False)
    print(f"\n=== Split check vs authors' reports: {int(m.counts_match.sum())}/{len(m)} participants match exactly ===")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf", "adaboost"], choices=list(MODEL_SPECS))
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip models that already have results + a saved model (used by run_all)")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    if a.skip_existing:
        path = os.path.join(RESULTS, "reproduced_results.csv")
        done = set(pd.read_csv(path).model) if os.path.exists(path) else set()
        a.models = [k for k in a.models if not (MODEL_SPECS[k]["name"] in done and
                    os.path.exists(os.path.join(MODELS_DIR, f"{MODEL_SPECS[k]['name']}.joblib")))]
        if not a.models:
            print("All models already reproduced (results/reproduced_results.csv) - nothing to do. "
                  "Run without --skip-existing to recompute.")
            return
        print(f"Models still to run: {a.models}")

    df = load_data()
    X_train, X_test, y_train, y_test = original_split(df)
    print(f"Data: {len(df)} rows -> {len(X_train)+len(X_test)} after dropna; "
          f"train {len(X_train)}, test {len(X_test)}; features {list(X_train.columns)}")

    rows, pps, env = [], [], {}
    for key in a.models:
        row, pp, test_data = run_model(key, X_train, X_test, y_train, y_test)
        rows.append(row)
        pps.append(pp)
        if key == "rf" and not a.no_verify:
            env["verification"] = verify_against_original(df, X_test, test_data["Predicted_Label"].values)

    out = pd.DataFrame(rows)
    # merge with existing results so models can be run separately
    path = os.path.join(RESULTS, "reproduced_results.csv")
    if os.path.exists(path):
        old = pd.read_csv(path)
        out = pd.concat([old[~old.model.isin(out.model)], out], ignore_index=True)
    out.to_csv(path, index=False)

    pp_all = pd.concat(pps, ignore_index=True)
    pp_path = os.path.join(RESULTS, "per_participant_results.csv")
    if os.path.exists(pp_path):
        old = pd.read_csv(pp_path)
        pp_all = pd.concat([old[~old.model.isin(pp_all.model)], pp_all], ignore_index=True)
    pp_all.to_csv(pp_path, index=False)
    split_check(pp_all)

    import sklearn, platform
    env.update({"python": platform.python_version(), "sklearn": sklearn.__version__,
                "pandas": pd.__version__, "numpy": np.__version__, "seed": SEED,
                "run_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    with open(os.path.join(RESULTS, f"run_info_{'_'.join(a.models)}.json"), "w") as f:
        json.dump(env, f, indent=2, default=str)
    print(f"\nSaved: {path}\n       {pp_path}\n       {FIGS}")


if __name__ == "__main__":
    sys.exit(main())
