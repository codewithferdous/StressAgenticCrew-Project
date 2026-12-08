# Phase 5 – Reproduction Report

Scripts: `reproduction/reproduce.py` (pipeline), `reproduction/compare.py` (comparison), `reproduction/investigate_sklearn_version.py` (version investigation).
Results: `results/reproduced_results.csv`, `results/paper_results.csv`, `results/comparison_table.csv`, `results/per_participant_results.csv`, `results/pattern_comparison.csv`, `results/split_check_vs_reports.csv`.
Figures: `results/figures/paper_vs_reproduced.png`, `cm_RandomForest.png`, `cm_AdaBoost.png`, `pattern_margin_*.png`.

## 1. Same dataset, preprocessing, models, split and metrics – confirmed

| Item | Paper / original code | Reproduction | Evidence |
|---|---|---|---|
| Dataset | Stress-Predict, `Improved_All_Combined_hr_rsp_binary.csv` | Same file, read unchanged | 112,472 rows after `dropna`, 34 participants |
| Preprocessing | `dropna()`, drop `Labels`, features = all except `Label_B` | Identical code (`original_split()`) | Features `ID, HR, respr, time` |
| Split | `train_test_split(test_size=0.2, random_state=42)` | Identical | Same 22,495 test rows |
| Random Forest | `n_estimators=100, random_state=42` | Identical | **Predictions identical** to the untouched `ModelAgent.train_model()` (cross-checked in `reproduce.py`) |
| AdaBoost | Paper: `n_estimators=50,000, random_state=42` (not in repo) | `AdaBoostClassifier(n_estimators=50000, random_state=42)`, all else default – **added from paper description** | All 50,000 estimators fitted (no early stop) |
| Metrics | accuracy, precision, recall, F1 (+ train score, Table 2) | Same + confusion matrix, ROC-AUC (labelled "not in paper") | `results/reproduced_results.csv` |
| Dynamic threshold | `ModelAgent.test_participant()` | Same code (`participant_threshold()`), run for all 34 participants | `results/per_participant_results.csv` |

**Strongest evidence that the split is the authors' split:** each of the authors' 29 PDF reports quotes the participant's number of test measurements and stressed measurements (e.g. P3: 658 / 184). Our split reproduces these counts exactly for **28 / 28** reports that state them (20 RF + 8 AdaBoost; `results/split_check_vs_reports.csv`).

**Evidence that our RF is the authors' RF:** the per-participant accuracies quoted in the 18 RF reports that state one (0.98–1.00) match ours to two decimals in **18 / 18** cases.

## 2. Paper vs Reproduced

| Model | Metric | Paper | Reproduced | Difference |
|---|---|---|---|---|
| Random Forest (original code) | Training accuracy | 99.00 % | 100.00 % | +1.00 pp |
| Random Forest (original code) | Test accuracy | 97.00 % | 99.20 % | +2.20 pp |
| Random Forest (original code) | Precision | 97.00 % | 98.87 % | +1.87 pp |
| Random Forest (original code) | Recall | 97.00 % | 98.68 % | +1.68 pp |
| Random Forest (original code) | F1-score | 97.00 % | 98.77 % | +1.77 pp |
| Random Forest (original code) | # abnormal participants | 18 | 18 | +0 |
| Random Forest (original code) | Share abnormal | 52.90 % | 52.94 % | +0.04 pp |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | Training accuracy | 90.00 % | 80.64 % | -9.36 pp |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | Test accuracy | 82.00 % | 80.52 % | -1.48 pp |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | Precision | n/r | 79.61 % | – |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | Recall | n/r | 54.28 % | – |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | F1-score | n/r | 64.55 % | – |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | # abnormal participants | 8 | 14 | +6 |
| AdaBoost – sklearn 1.6.1, SAMME (pinned env) | Share abnormal | 23.50 % | 41.18 % | +17.68 pp |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | Training accuracy | 90.00 % | 90.12 % | +0.12 pp |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | Test accuracy | 82.00 % | 89.64 % | +7.64 pp |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | Precision | n/r | 86.00 % | – |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | Recall | n/r | 81.58 % | – |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | F1-score | n/r | 83.73 % | – |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | # abnormal participants | 8 | 8 | +0 |
| AdaBoost – sklearn 1.5.2, SAMME.R (investigation) | Share abnormal | 23.50 % | 23.53 % | +0.03 pp |

pp = percentage points. n/r = not reported in the paper.

![Paper vs reproduced](../results/figures/paper_vs_reproduced.png)

### Normal / abnormal participant patterns (Table 2)

| | Paper abnormal | Reproduced abnormal | Agreement (34 participants) |
|---|---|---|---|
| Random Forest | 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34 (18) | 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 18, 20, 21, 24, 26, 33, 34 (18) | 30 / 34 |
| AdaBoost (sklearn 1.6.1, SAMME) | 5, 6, 7, 8, 10, 11, 15, 33 (8) | 4, 6, 7, 10, 12, 13, 15, 16, 19, 20, 23, 24, 25, 35 (14) | 20 / 34 |
| AdaBoost (sklearn 1.5.2, SAMME.R) | 5, 6, 7, 8, 10, 11, 15, 33 (8) | 5, 6, 7, 8, 10, 11, 15, 33 (8) | **34 / 34** |

## 3. Explanation of every difference

### 3.1 RF test accuracy 99.2 % vs 97 % (+2.2 pp), and precision/recall/F1 ≈ 98.7–98.9 % vs "97 %"
- **Not randomness, not data, not split.** Data, split and predictions are identical to the original code, and the authors' own reports show the same per-participant accuracies as ours (18/18). Running the authors' unchanged dashboard prints "Test Accuracy: 0.99".
- So the authors' code gives ~99 %. The paper's "97 %" (Table 2 and Sect. 5.1 "average 97 % across all metrics") cannot be produced by the repository code. Possible explanations, none confirmable from the paper: a different, earlier run or data version; a different averaging (e.g. an average over participants of a metric we cannot identify); or rounding/reporting choices. **This is documented, not "fixed".**
- Precision/recall/F1 are given in the paper only as "average 97 %", so they inherit the same discrepancy. We report the positive (stress) class; macro and weighted averages are in `reproduced_results.csv` (weighted F1 99.2 %).

### 3.2 RF training accuracy 100 % vs 99 % (+1.0 pp)
The original code never computes a training score. We compute `accuracy(y_train, predict(X_train))`, which for fully grown trees is ~100 % (one error in 89,977 samples). The authors' 99 % may be rounded down or computed differently (e.g. out-of-bag); this is not specified.

### 3.3 RF normal/abnormal patterns: 30/34 agree, same count (18)
The four disagreeing participants (3, 6, 16, 25) all lie within **±0.8 pp** of their personal threshold (`results/figures/pattern_margin_RandomForest.png`). Each participant's first third holds ~220 test samples, so **a single changed prediction moves the threshold by ~0.45 pp**. Anything that changes one or two predictions can flip these four decisions. We checked scikit-learn 1.5.2 vs 1.6.1: RF results are **bit-identical** (same 99.20 %, same 18 abnormal, same 30/34), so the flips are not caused by those versions. They must come from a run detail we cannot see, such as an older sklearn release, a different machine, or a different dashboard session (each "Train Model" click retrains). Every participant with a clear margin agrees with the paper. The decision rule is therefore reproduced, but it is fragile near the threshold.

### 3.4 AdaBoost (added from the paper description – not in the repository)
- Test accuracy **80.5 % vs 82 %** (−1.5 pp): close.
- Training accuracy **80.6 % vs 90 %** (−9.4 pp): a large gap.
- Abnormal participants **14 vs 8**, agreement 20/34.
- The split is still the authors' split (8/8 AdaBoost report counts match), but the per-participant accuracies in their AdaBoost reports are slightly *higher* than ours (P5 0.89 vs 0.85; P6 0.88 vs 0.86; P8 0.86 vs 0.84). So **the authors' AdaBoost model itself was different**.
- **Main cause – scikit-learn version / default algorithm.** scikit-learn 1.6 (Dec 2024) changed `AdaBoostClassifier`'s default from **SAMME.R** (real-valued, uses class probabilities) to **SAMME** (discrete), and removed SAMME.R. The repository gives no version. The authors made their AdaBoost reports in March 2025, and an environment with sklearn ≤ 1.5 would have used SAMME.R "by default". Investigation result:


| AdaBoost, identical pipeline | sklearn 1.6.1 – SAMME (our pinned env) | sklearn 1.5.2 – SAMME.R (default before 1.6) | Paper |
|---|---|---|---|
| Training accuracy | 80.64 % | **90.12 %** | 90 % |
| Test accuracy | 80.52 % | 89.64 % | 82 % |
| Precision / Recall / F1 (stress) | 79.6 / 54.3 / 64.5 % | 86.0 / 81.6 / 83.7 % | n/r |
| Abnormal participants | 14 (20/34 agree) | **5, 6, 7, 8, 10, 11, 15, 33 (34/34 agree)** | 5, 6, 7, 8, 10, 11, 15, 33 |
| Per-participant accuracy P5 / P6 / P8 (authors' reports: 0.89 / 0.88 / 0.86) | 0.85 / 0.86 / 0.84 | **0.891 / 0.876 / 0.856** | – |
| Fit time | 2,809 s | 4,336 s | – |

  (`results/investigation_sklearn152.csv`, `..._per_participant.csv`; script `reproduction/investigate_sklearn_version.py`, run in a separate throw-away venv with scikit-learn 1.5.2. Random Forest is bit-identical in both versions.)

  **Conclusion:** with scikit-learn 1.5.2 the authors' AdaBoost is reproduced exactly: the training score (90 %), **all 34** normal/abnormal decisions of Table 2, and the per-participant accuracies quoted in their reports. The difference in our pinned environment is therefore caused by the **library's default algorithm**, not by data, split, randomness or our code. We keep the sklearn 1.6.1 result as the "pinned environment" row (we didn't switch environments to chase the paper's numbers) and report the 1.5.2 result next to it as the explanation.

  **Remaining gap – test accuracy:** with the authors' setup, the code gives **89.6 %**, not the paper's 82 %. This mirrors RF (code 99.2 % vs paper 97 %). For both models, the paper's "testing score" is lower than what the published code produces on the published data, and no standard metric we computed matches both paper values. This is documented as an unexplained reporting difference.

- Also unspecified in the paper: base estimator (default: decision stump, depth 1) and learning rate (default 1.0). We used defaults and did not tune.
- The AdaBoost normal/abnormal decisions differ more than RF's because AdaBoost's per-participant predictions are much noisier (accuracy 64–92 %), so stress % vs first-third threshold changes more between model variants. Several participants (e.g. 6 and 10) have a first-third predicted stress of 0 %, so any predicted stress later triggers "abnormal".

### 3.5 Share of participants with reports: abstract "61 %"
Table 2 gives 18/34 = 52.9 % (RF) and 8/34 = 23.5 % (AdaBoost); we reproduce 52.9 % for RF. The abstract's 61 % matches neither and cannot be derived from the code or Table 2. It is probably a reporting inconsistency.

### 3.6 Things that are NOT reasons
- **Randomness:** all seeds are fixed (split and models, `random_state=42`). Re-running gives bit-identical results.
- **Data differences:** test-set composition matches the authors' reports exactly.
- **Our own changes:** none. The original file is unmodified (SHA-256 in `docs/original_file_sha256.txt`); only environment variables were set to stop Windows crashes (`docs/fixes_log.md`).

## 4. Verdict

| Aspect | Status |
|---|---|
| Pipeline (data, preprocessing, split, RF, metrics, dynamic threshold, agents) | **Reproduced exactly** – identical predictions to the original code; split identical to the authors' reports |
| RF accuracy | Code gives **99.2 %** (identical on sklearn 1.5.2 and 1.6.1), matching the authors' own per-participant reports; the paper's 97 % is not reproducible from the code |
| RF normal/abnormal list | **30/34** agree; same number (18); differences only at the threshold boundary |
| AdaBoost | Pinned env (sklearn 1.6.1): test 80.5 % vs 82 %, training 80.6 % vs 90 %, 20/34 patterns. With the authors' likely sklearn ≤ 1.5 (SAMME.R): training 90.1 % and **34/34 patterns reproduced exactly**; test 89.6 % vs the paper's 82 % (§3.4) |
| Multi-agent behaviour | Model Agent → threshold → Clinical Summary Agent (Mistral via Ollama → PDF) works as described (LLM step requires `ollama pull mistral`) |
