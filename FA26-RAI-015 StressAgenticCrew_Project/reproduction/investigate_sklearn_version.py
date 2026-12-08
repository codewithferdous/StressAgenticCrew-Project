"""
INVESTIGATION (not a replacement for the main reproduction): does the scikit-learn version explain
the AdaBoost difference (paper train 90 % / test 82 % vs ours 80.6 % / 80.5 % with sklearn 1.6.1)?

Background: scikit-learn 1.6 (Dec 2024) changed AdaBoostClassifier's default algorithm from 'SAMME.R'
to 'SAMME' (SAMME.R removed). The authors generated their AdaBoost reports in March 2025; with
sklearn <= 1.5 the *default* AdaBoost would have been SAMME.R.

This script uses only pandas/numpy/scikit-learn, runs the identical original pipeline with whatever
sklearn is installed, and leaves every setting at its default (n_estimators=50000, random_state=42).
Run it with an interpreter that has scikit-learn 1.5.2, e.g.
    <venv_sk15>/python reproduction/investigate_sklearn_version.py --models rf adaboost
Output: results/investigation_sklearn<version>.csv and ..._per_participant.csv
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "StressAgenticCrew-main", "Improved_All_Combined_hr_rsp_binary.csv")
RES = os.path.join(ROOT, "results")
PAPER_ABNORMAL = {"RandomForest": {3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34},
                  "AdaBoost": {5, 6, 7, 8, 10, 11, 15, 33}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["rf", "adaboost"])
    a = ap.parse_args()
    df = pd.read_csv(CSV).dropna()
    df = df.drop("Labels", axis=1)
    X, y = df.drop("Label_B", axis=1), df["Label_B"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    tag = sklearn.__version__.replace(".", "")
    rows, pps = [], []
    for key in a.models:
        clf = (RandomForestClassifier(n_estimators=100, random_state=42) if key == "rf"
               else AdaBoostClassifier(n_estimators=50000, random_state=42))
        name = "RandomForest" if key == "rf" else "AdaBoost"
        t = time.time()
        clf.fit(X_train, y_train)
        fit_s = time.time() - t
        pr, ptr = clf.predict(X_test), clf.predict(X_train)
        row = {"sklearn": sklearn.__version__, "model": name,
               "algorithm": getattr(clf, "algorithm", ""), "n_estimators_fitted": len(clf.estimators_),
               "train_accuracy": accuracy_score(y_train, ptr), "test_accuracy": accuracy_score(y_test, pr),
               "precision": precision_score(y_test, pr), "recall": recall_score(y_test, pr),
               "f1": f1_score(y_test, pr), "fit_seconds": round(fit_s, 1)}
        td = X_test.copy()
        td["A"], td["P"] = y_test.values, pr
        ab = []
        for pid, d in td.groupby("ID"):
            d = d.sort_values("time")
            n = len(d)
            first = d.iloc[: n // 3] if n >= 3 else d
            sp, thr = d["P"].sum() / n * 100, first["P"].mean() * 100
            pps.append({"sklearn": sklearn.__version__, "model": name, "participant": int(pid),
                        "accuracy": accuracy_score(d["A"], d["P"]), "stress_percentage": sp,
                        "dynamic_threshold": thr, "abnormal": sp > thr,
                        "abnormal_paper": int(pid) in PAPER_ABNORMAL[name]})
            if sp > thr:
                ab.append(int(pid))
        pp = pd.DataFrame([p for p in pps if p["model"] == name])
        row.update({"n_abnormal": len(ab), "abnormal_ids": " ".join(map(str, ab)),
                    "pattern_agreement_with_paper": f"{int((pp.abnormal == pp.abnormal_paper).sum())}/{len(pp)}"})
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"investigation_sklearn{tag}.csv"), index=False)
    pd.DataFrame(pps).to_csv(os.path.join(RES, f"investigation_sklearn{tag}_per_participant.csv"), index=False)


if __name__ == "__main__":
    main()
