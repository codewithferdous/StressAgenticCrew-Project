"""
EXTENSION – NOT PART OF THE ORIGINAL PAPER.

K-fold cross-validation of the StressAgenticCrew models, using exactly the original
preprocessing (dropna, drop 'Labels', features = every column except Label_B ->
[ID, HR, respr, time]) and the original model settings (RF 100 trees / AdaBoost 50,000
estimators, random_state=42).

Schemes
  * stratified_k5   StratifiedKFold(n_splits=5,  shuffle=True, random_state=42)  - sample-wise
  * stratified_k10  StratifiedKFold(n_splits=10, shuffle=True, random_state=42)  - sample-wise
  * group_k5        GroupKFold(n_splits=5) with groups = participant ID          - subject-wise
    (no participant appears in both train and test -> tests generalisation to NEW people)

Extra diagnostic model (extension, clearly labelled):
  * RandomForest_HR_respr_only : same RF, but only the physiological features HR + respr
    (removes ID and time, which can identify "who" and "when" rather than "how stressed").

Each fold is cached in results/cv_cache/ so the (long) AdaBoost runs can be resumed.

Usage:
    python extensions/cross_validation.py                       # everything
    python extensions/cross_validation.py --models rf rf_physio # fast models only
    python extensions/cross_validation.py --jobs 4              # parallel folds
    python extensions/cross_validation.py --summarize           # only rebuild CSV/plots from cache
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "StressAgenticCrew-main", "Improved_All_Combined_hr_rsp_binary.csv")
RESULTS = os.path.join(ROOT, "results")
FIGS = os.path.join(RESULTS, "figures")
CACHE = os.path.join(RESULTS, "cv_cache")
SEED = 42
LABEL = "Extension – not part of original paper"

MODELS = {
    "rf": ("RandomForest", None,
           lambda: RandomForestClassifier(n_estimators=100, random_state=SEED)),
    "adaboost": ("AdaBoost", None,
                 lambda: AdaBoostClassifier(n_estimators=50000, random_state=SEED)),
    "rf_physio": ("RandomForest_HR_respr_only", ["HR", "respr"],
                  lambda: RandomForestClassifier(n_estimators=100, random_state=SEED)),
}
SCHEMES = ["stratified_k5", "stratified_k10", "group_k5"]
# AdaBoost (50,000 estimators) costs ~75 min per fold on a 4-core laptop. By decision of the project owner the
# 10-fold scheme is skipped for AdaBoost by default (RF shows 5- and 10-fold give the same result). --full runs it.
SKIP_BY_DEFAULT = {("adaboost", "stratified_k10")}


def load_xy():
    """Original preprocessing (identical to ModelAgent.train_model)."""
    df = pd.read_csv(CSV).dropna()
    if "Labels" in df.columns:
        df = df.drop("Labels", axis=1)
    X = df.drop("Label_B", axis=1)
    y = df["Label_B"]
    return X.reset_index(drop=True), y.reset_index(drop=True)


def folds(scheme, X, y):
    if scheme == "stratified_k5":
        return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    if scheme == "stratified_k10":
        return list(StratifiedKFold(10, shuffle=True, random_state=SEED).split(X, y))
    if scheme == "group_k5":
        return list(GroupKFold(n_splits=5).split(X, y, groups=X["ID"]))
    raise ValueError(scheme)


def cache_path(model_key, scheme, k):
    return os.path.join(CACHE, f"{model_key}__{scheme}__fold{k}.json")


def run_fold(model_key, scheme, k, tr, te, X, y):
    path = cache_path(model_key, scheme, k)
    if os.path.exists(path):
        return json.load(open(path))
    name, cols, factory = MODELS[model_key]
    Xs = X if cols is None else X[cols]
    t0 = time.time()
    clf = factory().fit(Xs.iloc[tr], y.iloc[tr])
    pred_te = clf.predict(Xs.iloc[te])
    pred_tr = clf.predict(Xs.iloc[tr])
    res = {
        "model": name, "model_key": model_key, "scheme": scheme, "fold": k,
        "features": "|".join(Xs.columns),
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "test_participants": " ".join(map(str, sorted(X["ID"].iloc[te].astype(int).unique())))
        if scheme.startswith("group") else "",
        "train_accuracy": accuracy_score(y.iloc[tr], pred_tr),
        "accuracy": accuracy_score(y.iloc[te], pred_te),
        "precision": precision_score(y.iloc[te], pred_te, zero_division=0),
        "recall": recall_score(y.iloc[te], pred_te, zero_division=0),
        "f1": f1_score(y.iloc[te], pred_te, zero_division=0),
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(CACHE, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)
    print(f"  done {name:28s} {scheme:15s} fold {k}: acc={res['accuracy']:.4f} f1={res['f1']:.4f} "
          f"({res['seconds']}s)", flush=True)
    return res


def summarize():
    rows = [json.load(open(os.path.join(CACHE, f))) for f in sorted(os.listdir(CACHE)) if f.endswith(".json")] \
        if os.path.isdir(CACHE) else []
    if not rows:
        print("no cached folds yet")
        return None
    folds_df = pd.DataFrame(rows).sort_values(["model", "scheme", "fold"])
    folds_df.insert(0, "label", LABEL)
    folds_df.to_csv(os.path.join(RESULTS, "cv_folds.csv"), index=False)

    expected = {"stratified_k5": 5, "stratified_k10": 10, "group_k5": 5}
    out = []
    for (m, s), g in folds_df.groupby(["model", "scheme"]):
        r = {"label": LABEL, "model": m, "scheme": s, "features": g.features.iloc[0],
             "folds_done": len(g), "folds_expected": expected[s],
             "complete": len(g) == expected[s]}
        for met in ["accuracy", "precision", "recall", "f1", "train_accuracy"]:
            r[f"{met}_mean"] = g[met].mean()
            r[f"{met}_std"] = g[met].std(ddof=1) if len(g) > 1 else np.nan
            r[met] = f"{g[met].mean()*100:.2f} ± {(g[met].std(ddof=1) if len(g) > 1 else 0)*100:.2f}"
        out.append(r)
    summary = pd.DataFrame(out)
    summary.to_csv(os.path.join(RESULTS, "cv_results.csv"), index=False)
    boxplots(folds_df)
    print(summary[["model", "scheme", "folds_done", "accuracy", "precision", "recall", "f1"]].to_string(index=False))
    return summary


def boxplots(folds_df):
    os.makedirs(FIGS, exist_ok=True)
    metrics = ["accuracy", "precision", "recall", "f1"]
    for scheme, g in folds_df.groupby("scheme"):
        models = sorted(g.model.unique())
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=False)
        for ax, met in zip(axes, metrics):
            data = [g[g.model == m][met].values * 100 for m in models]
            ax.boxplot(data, tick_labels=[m.replace("_", "\n") for m in models], showmeans=True)
            ax.set_title(met.capitalize())
            ax.set_ylabel("%")
            ax.grid(alpha=.3)
            ax.tick_params(axis="x", labelsize=8)
        fig.suptitle(f"Cross-validation: {scheme}  ({LABEL})", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"cv_boxplot_{scheme}.png"), dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf", "rf_physio", "adaboost"], choices=list(MODELS))
    ap.add_argument("--schemes", nargs="+", default=SCHEMES, choices=SCHEMES)
    ap.add_argument("--jobs", type=int, default=1, help="folds trained in parallel")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--full", action="store_true", help="also run AdaBoost stratified 10-fold (~10 h)")
    a = ap.parse_args()
    os.makedirs(FIGS, exist_ok=True)
    if a.summarize:
        summarize()
        return
    X, y = load_xy()
    print(f"{LABEL}\nData {X.shape}, features {list(X.columns)}; {X['ID'].nunique()} participants")
    tasks = []
    for m in a.models:
        for s in a.schemes:
            if (m, s) in SKIP_BY_DEFAULT and not a.full:
                print(f"skipping {m} / {s} (use --full to include)")
                continue
            for k, (tr, te) in enumerate(folds(s, X, y)):
                if not os.path.exists(cache_path(m, s, k)):
                    tasks.append((m, s, k, tr, te))
    print(f"{len(tasks)} folds to run with {a.jobs} parallel job(s)", flush=True)
    Parallel(n_jobs=a.jobs, verbose=0)(delayed(run_fold)(m, s, k, tr, te, X, y) for m, s, k, tr, te in tasks)
    summarize()


if __name__ == "__main__":
    sys.exit(main())
