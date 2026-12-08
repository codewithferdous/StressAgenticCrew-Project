"""
Phase 5 – Paper vs Reproduced comparison.

Inputs : results/paper_results.csv, results/reproduced_results.csv, results/per_participant_results.csv
Outputs: results/comparison_table.csv          (Paper | Reproduced | Difference, every model & metric)
         results/pattern_comparison.csv        (Table 2 normal/abnormal lists vs reproduced)
         results/figures/paper_vs_reproduced.png, results/figures/pattern_margin_<model>.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(RES, "figures")

METRICS = ["train_accuracy", "test_accuracy", "precision", "recall", "f1", "n_abnormal", "abnormal_share"]
NICE = {"train_accuracy": "Training accuracy", "test_accuracy": "Test accuracy", "precision": "Precision",
        "recall": "Recall", "f1": "F1-score", "n_abnormal": "# abnormal participants",
        "abnormal_share": "Share abnormal"}
PERCENT = {"train_accuracy", "test_accuracy", "precision", "recall", "f1", "abnormal_share"}


ADA15 = "AdaBoost_sklearn1.5.2_SAMME.R"


def load_reproduced():
    """Main results (pinned env, sklearn 1.6.1) + the version investigation row (sklearn 1.5.2)."""
    rep = pd.read_csv(os.path.join(RES, "reproduced_results.csv"))
    inv_p = os.path.join(RES, "investigation_sklearn152.csv")
    if os.path.exists(inv_p):
        inv = pd.read_csv(inv_p)
        inv = inv[inv.model == "AdaBoost"].copy()
        if len(inv):
            inv["model"] = ADA15
            inv["source"] = "investigation: same pipeline, scikit-learn 1.5.2 (default algorithm SAMME.R)"
            inv["abnormal_share"] = inv.n_abnormal / 34
            rep = pd.concat([rep, inv], ignore_index=True)
    return rep


def build():
    paper = pd.read_csv(os.path.join(RES, "paper_results.csv"))
    rep = load_reproduced()
    rows = []
    for model in ["RandomForest", "AdaBoost", ADA15]:
        r = rep[rep.model == model]
        if r.empty:
            continue
        for m in METRICS:
            p = paper[(paper.model == ("AdaBoost" if model == ADA15 else model)) & (paper.metric == m)]
            pv = p.value.iloc[0] if len(p) and pd.notna(p.value.iloc[0]) else np.nan
            rv = r[m].iloc[0] if len(r) and m in r else np.nan
            diff = rv - pv if pd.notna(pv) and pd.notna(rv) else np.nan
            rows.append({
                "model": model, "metric": m, "metric_name": NICE[m],
                "paper": pv, "reproduced": rv, "difference": diff,
                "difference_pp": diff * 100 if m in PERCENT and pd.notna(diff) else np.nan,
                "paper_source": p.source.iloc[0] if len(p) else "",
                "reproduced_source": r.source.iloc[0] if len(r) else "not run yet",
            })
    comp = pd.DataFrame(rows)
    comp.to_csv(os.path.join(RES, "comparison_table.csv"), index=False)
    return comp, rep


def pattern_table():
    pp = pd.read_csv(os.path.join(RES, "per_participant_results.csv"))
    inv_p = os.path.join(RES, "investigation_sklearn152_per_participant.csv")
    if os.path.exists(inv_p):
        inv = pd.read_csv(inv_p)
        inv = inv[inv.model == "AdaBoost"].copy()
        inv["model"] = ADA15
        inv = inv.rename(columns={"abnormal": "abnormal_reproduced"})
        inv["margin"] = inv.stress_percentage - inv.dynamic_threshold
        inv["agrees_with_paper"] = inv.abnormal_reproduced == inv.abnormal_paper
        pp = pd.concat([pp, inv], ignore_index=True)
    out = pp[["model", "participant", "stress_percentage", "dynamic_threshold", "margin",
              "abnormal_paper", "abnormal_reproduced", "agrees_with_paper"]]
    out.to_csv(os.path.join(RES, "pattern_comparison.csv"), index=False)
    for model, g in out.groupby("model"):
        g = g.sort_values("participant")
        fig, ax = plt.subplots(figsize=(12, 4))
        colors = ["#2a9d8f" if a else "#e76f51" for a in g.agrees_with_paper]
        ax.bar(g.participant.astype(str), g.margin, color=colors)
        ax.axhline(0, color="k", lw=.8)
        for x, (_, rr) in enumerate(g.iterrows()):
            ax.text(x, rr.margin + (0.25 if rr.margin >= 0 else -0.6), "P" if rr.abnormal_paper else "",
                    ha="center", fontsize=7)
        ax.set_xlabel("Participant")
        ax.set_ylabel("stress % − dynamic threshold (pp)")
        ax.set_title(f"{model}: margin to dynamic threshold (>0 = abnormal). Green = agrees with Table 2, "
                     f"red = disagrees; 'P' = abnormal in paper")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGS, f"pattern_margin_{model}.png"), dpi=130)
        plt.close(fig)
    return out


def bar_chart(comp):
    mets = ["train_accuracy", "test_accuracy", "precision", "recall", "f1"]
    models = [m for m in ["RandomForest", "AdaBoost", ADA15] if comp[(comp.model == m)].reproduced.notna().any()]
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 4.5), squeeze=False)
    for ax, model in zip(axes[0], models):
        c = comp[(comp.model == model) & comp.metric.isin(mets)].set_index("metric").loc[mets]
        x = np.arange(len(mets))
        w = .38
        pb = ax.bar(x - w / 2, c.paper * 100, w, label="Paper", color="#8d99ae")
        rb = ax.bar(x + w / 2, c.reproduced * 100, w, label="Reproduced", color="#264653")
        for bars in (pb, rb):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, (h if np.isfinite(h) else 0) + .5,
                        f"{h:.1f}" if np.isfinite(h) else "n/r", ha="center", fontsize=8)
        ax.set_xticks(x, [NICE[m] for m in mets], rotation=15)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        ax.set_title(model)
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=.3)
    fig.suptitle("Paper vs Reproduced (n/r = not reported in paper)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "paper_vs_reproduced.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(FIGS, exist_ok=True)
    comp, _ = build()
    pattern_table()
    bar_chart(comp)
    pd.set_option("display.width", 200)
    print(comp[["model", "metric_name", "paper", "reproduced", "difference_pp"]].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
