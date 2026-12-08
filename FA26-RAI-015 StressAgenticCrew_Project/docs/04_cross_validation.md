# Phase 6 – K-Fold Cross-Validation

> **Extension – not part of the original paper.** Everything here is our own addition. It uses the *same* data, preprocessing (`dropna`, drop `Labels`, features = `ID, HR, respr, time`) and model settings (RF 100 trees, AdaBoost 50,000 estimators, `random_state=42`) as the original code. Nothing was tuned.

Script: `extensions/cross_validation.py` · Results: `results/cv_results.csv` (mean ± std), `results/cv_folds.csv` (every fold) · Figures: `results/figures/cv_boxplot_{stratified_k5,stratified_k10,group_k5}.png` · Dashboard tab "Cross-Validation (Extension)".

## 1. What was run

| Scheme | How | Question it answers |
|---|---|---|
| `stratified_k5` | `StratifiedKFold(5, shuffle=True, random_state=42)` on samples | Is the single 80/20 hold-out result stable, or was it a lucky split? |
| `stratified_k10` | `StratifiedKFold(10, shuffle=True, random_state=42)` | Same, with smaller test folds |
| `group_k5` | `GroupKFold(5)`, groups = participant `ID` (34 participants → 6–7 per fold) | Does the model work on **people it has never seen**? |

Models: **Random Forest** (original code), **AdaBoost** (n_estimators = 50,000, added from the paper), and, as a diagnostic, **RF with HR + respr only** (same RF, without the `ID` and `time` features).

## 2. Results (mean ± std over folds, %)

| Model | Scheme | Folds | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| RandomForest | `stratified_k5` | 5 | 99.10 ± 0.05 | 98.74 ± 0.18 | 98.52 ± 0.14 | 98.63 ± 0.08 |
| RandomForest | `stratified_k10` | 10 | 99.15 ± 0.09 | 98.83 ± 0.24 | 98.58 ± 0.22 | 98.71 ± 0.13 |
| RandomForest | `group_k5` | 5 | 60.26 ± 1.22 | 23.62 ± 2.03 | 10.03 ± 4.21 | 13.83 ± 4.42 |
| AdaBoost | `stratified_k5` | 5 | 80.42 ± 0.25 | 80.24 ± 0.68 | 53.30 ± 0.34 | 64.06 ± 0.43 |
| AdaBoost | `group_k5` | 5 | 58.80 ± 2.78 | 5.13 ± 4.54 | 1.52 ± 1.62 | 2.31 ± 2.37 |
| RandomForest_HR_respr_only | `stratified_k5` | 5 | 74.31 ± 0.34 | 63.05 ± 0.65 | 52.01 ± 0.50 | 57.00 ± 0.53 |
| RandomForest_HR_respr_only | `stratified_k10` | 10 | 74.57 ± 0.36 | 63.51 ± 0.72 | 52.48 ± 0.50 | 57.47 ± 0.55 |
| RandomForest_HR_respr_only | `group_k5` | 5 | 59.54 ± 2.96 | 35.94 ± 4.68 | 29.36 ± 2.30 | 32.25 ± 3.02 |
| AdaBoost | `stratified_k10` | – | *skipped (see note)* | | | |

*Note:* AdaBoost `stratified_k10` was **skipped by decision of the project owner**: each AdaBoost fold (50,000 estimators) takes ~75 min on a 4-core laptop, and the RF results show that 5- and 10-fold give the same mean. It can be run with `python extensions/cross_validation.py --models adaboost --full`. AdaBoost CV uses the pinned scikit-learn **1.6.1** (default algorithm SAMME), i.e. the same environment as the main AdaBoost reproduction row (80.52 % test), not the sklearn 1.5.2 / SAMME.R investigation row (see `docs/03_reproduction_report.md` §3.3).

Original 80/20 hold-out (Phase 4) for reference: RF accuracy 99.20 %, precision 98.87 %, recall 98.68 %, F1 98.77 %. AdaBoost (sklearn 1.6.1 / SAMME): accuracy 80.52 %, precision 79.6 %, recall 54.3 %, F1 64.5 %.

Majority-class baseline (always predict "no stress"): **67.3 %** accuracy, F1 = 0.

## 3. Consistency with the original train/test result

- **Sample-wise stratified CV reproduces the hold-out almost exactly.** RF: 99.10 ± 0.05 % (5-fold) and 99.15 ± 0.09 % (10-fold) vs 99.20 % on the original split. The fold-to-fold standard deviation is below 0.1 pp. So the original single split was **not a lucky split**: under the same sampling assumption the result is very stable and reliable. AdaBoost behaves the same way: 80.42 ± 0.25 % (5-fold) vs 80.52 % on the original split, F1 64.06 ± 0.43 % vs 64.5 % — again a stable, non-lucky split.
- k = 5 and k = 10 give practically the same means. Training on 90 % instead of 80 % of the samples changes nothing measurable.

## 4. Participant-wise GroupKFold – checking subject leakage

**Why it matters.** The original split draws random *seconds* from all recordings. Every participant therefore appears in both train and test, and each test sample has neighbours one second earlier and later in the training set. On top of that, the features include the participant `ID` and the absolute Unix `time`. The stress tasks happen in fixed time blocks for each person, so a decision tree can learn rules like "participant 12, between 10:04 and 10:11 → stress" without using physiology at all. This is **subject (and temporal) leakage**: the test set measures how well the model *memorises recordings it has already seen*, not how well it detects stress in a new person. A real monitoring system will always meet new patients, so participant-wise evaluation is the realistic test.

**Result.** With whole participants held out:

| RF fold | Test participants | Accuracy | Recall (stress) | F1 (stress) |
|---|---|---|---|---|
| 0 | 7 8 14 25 26 27 29 | 61.3 % | 7.3 % | 11.0 % |
| 1 | 11 13 17 19 20 22 34 | 58.8 % | 11.2 % | 15.2 % |
| 2 | 2 3 6 18 24 32 | 60.3 % | 9.5 % | 13.6 % |
| 3 | 4 5 9 16 23 28 30 | 59.2 % | 16.6 % | 20.5 % |
| 4 | 10 12 15 21 31 33 35 | 61.6 % | 5.6 % | 8.9 % |
| **mean ± std** | | **60.3 ± 1.2 %** | **10.0 ± 4.2 %** | **13.8 ± 4.4 %** |

- Accuracy falls from **99 % to 60 %**, *below* the 67.3 % majority baseline, and the model finds only **~10 % of stress samples**. Every fold behaves the same way (std 1.2 pp), so this is systematic, not bad luck.
- The **HR + respr only** RF tells the same story from the other side. With sample-wise CV it reaches only **74.3 %** (F1 57 %) instead of 99 %, so about 25 pp of the original accuracy comes from the `ID`/`time` features rather than from physiology. On new participants it also gets ~60 % accuracy, but with a clearly better stress F1 (32 % vs 14 %), because it can't overfit identity/time.
- Training accuracy is ~100 % in every scheme, which also signals overfitting to the training recordings.

**AdaBoost collapses even further on unseen participants:** 58.80 ± 2.78 % accuracy, recall 1.52 ± 1.62 %, F1 2.31 ± 2.37 %. It predicts "no stress" for almost every sample of a new person, so its accuracy is *below* the 67.3 % overall majority-class baseline and it detects only ~1–2 % of stressed samples. What it learns from the sample-wise split therefore does not transfer to new people.

## 5. Interpretation – how reliable are the paper's numbers?

1. **Reproducible and stable: yes.** Under the paper's own evaluation design (random sample-wise split), RF's ~99 % is consistently reproduced across 15 different folds, and AdaBoost's ~80 % (sklearn 1.6.1) across 5 folds.
2. **Generalisable to new people: no.** Under participant-wise validation, RF performs no better than (in fact worse than) always guessing "no stress". The very high scores depend on (a) the `ID` and `time` features and (b) the sample-wise split, both taken from the original code (the paper does not describe either).
3. **Effect on the agentic system.** The dynamic threshold and the Clinical Summary Agent run on the model's predictions. For a *new* patient those predictions would be mostly "no stress", so abnormal patterns would rarely be detected. The agentic workflow itself (threshold → autonomous report) is unaffected, but its clinical usefulness depends on a classifier that generalises across subjects.
4. **Suggestions (not implemented, to keep the reproduction faithful):** drop `ID`/`time` as features; use subject-wise (leave-one-subject-out) evaluation; add per-participant baseline normalisation (the paper mentions "normalising", but the code has none) and windowed HRV/respiration features.
