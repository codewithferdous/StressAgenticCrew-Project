# Phase 1 – Paper Analysis

**Paper:** *Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew*
**Authors:** Talha Iqbal, Edward Curry, Ihsan Ullah (University of Galway)
**Venue:** International Journal of Computational Intelligence Systems (2026) 19:95, DOI 10.1007/s44196-026-01215-0
**Source file:** `StressAgenticCrew-main/paper/Reserach Article Agentic AI System for Stress Monitoring A Multi-agent.pdf` (14 pages)
**Code link given in paper:** https://github.com/italha-d/StressAgenticCrew

> Note on paths: the actual folder layout is `StressAgenticCrew-main/` (not `StressAgenticCrew/`) and the paper sits in `StressAgenticCrew-main/paper/`, not `./paper.pdf`.

---

## 1. Problem

Chronic stress is linked to major causes of death (hypertension, diabetes, CVD, stroke, suicide). Existing detection relies on self-reports or infrequent clinical assessment (not timely, not personalised), and conventional AI systems are static and produce false positives. The paper proposes an **agentic, multi-agent system** that:

1. Continuously monitors stress from wearable signals in (near) real time.
2. Uses a **dynamic, personalised threshold** based on each person's own baseline to flag *abnormal* stress patterns.
3. Autonomously triggers an LLM agent that writes a **clinical PDF report** when abnormal stress is detected.

## 2. Dataset

**Stress-Predict dataset** (Iqbal et al., *Sensors* 2022; GitHub `italha-d/Stress-Predict-Dataset`).

| Parameter (Table 1) | Value |
|---|---|
| Sample size | 35 participants |
| Demographics | 25 women, 10 men |
| Mean age | 32 (± 8.2) years |
| Study duration | 1 h |
| Data collected | ~50–55 min |
| Physiological signals | Heart rate and respiratory rate |
| Number of samples | 3308 per participant |

- Device: Empatica E4 wrist-worn watch (PPG sensor).
- Protocol (Fig. 2): Stroop Colour Word Test, Trier Social Stress Test (TSST), Hyperventilation Provocation Test, separated by 5-min rest periods (baseline). PSS and STAI questionnaires for self-reported stress.
- Labels: each sample annotated **stress / non-stress (baseline)** → binary classification.
- Note: Table 2 lists participant IDs **2–35** (34 IDs). Participant 1 never appears in the results, although the paper says 35 participants.

## 3. Preprocessing, features, windowing, labelling

What the paper states (Sect. 4.3, model agent):
- The model agent handles raw HR and respiratory-rate input "by **cleaning, normalising**, and preparing it for the model training and testing".
- Inputs to the classifier: **heart rate and respiratory rate** (2 features). No other features (HRV, statistics, frequency features) are described.
- Labels: binary stress vs. baseline (from the dataset's protocol annotations).

What the paper does **not** specify (must be taken from the code in Phase 2):
- Exact cleaning steps (NaN handling, outlier removal).
- Normalisation method (z-score, min-max, per participant or global?).
- Any **windowing / segmentation** – none described; samples appear to be used point-wise.
- Sampling rate / resampling of HR and respiration.

## 4. Machine-learning models

| Model | Stated hyperparameters (Sect. 4.2) | Notes |
|---|---|---|
| Random Forest (RF) | `n_estimators = 100`, `random_state = 42` | Selected as primary classifier |
| AdaBoost | `n_estimators = 50,000` (as printed), `random_state = 42` | "50,000" is unusual – possibly a typo (e.g. 50 or 500). Must be checked against the code. |

- Library: scikit-learn (Sect. 5.2).
- **No other models** (no XGBoost, SVM, neural nets, etc.) are used or reported in the paper. So reproduction covers exactly RF and AdaBoost.
- All other hyperparameters are unspecified → assume scikit-learn defaults unless the code says otherwise.

## 5. Train/test split and evaluation

- **Split strategy: not stated.** No train/test ratio, no statement of whether the split is random sample-wise, stratified, or by participant. Table 2's caption says "classification of **test set participants**", and lists all 34 participant IDs, which suggests the model is tested per participant (each participant's test data is classified and checked against the threshold) — exact procedure must come from the code.
- Seed: `random_state = 42` (given for the models; the split seed is not stated).
- **Metrics:** accuracy, precision, recall, F1-score (Sect. 5.1). Only aggregate percentages are given: "training score" and "testing score" in Table 2, and "average score of 97% across all the performance metrics" for RF. No per-class metrics, no ROC-AUC.
- Confusion matrices: generated per participant inside the PDF reports (Sect. 5.2, Fig. 6/7), but no numeric confusion matrix is printed in the paper.

## 6. Dynamic thresholding (abnormal stress detection)

From Sect. 4.3 and 6.1.2:
- During testing, the model agent predicts stress for each sample and computes a **stress percentage** (share of samples predicted as stress).
- The participant's input signal is **divided into three sections**; the dynamic threshold is computed from the **first section's stress profile** (personal baseline).
- A participant is flagged as **abnormal** "when the calculated stress percentage surpasses the dynamic threshold (i.e., when **more than one-third** of the input signal is classified as stressed)". Abnormal → clinical summary agent is triggered automatically.
- The two descriptions (first-section-based threshold vs. "more than one-third") are not fully consistent; the exact formula must be read from the code.
- Sect. 6.1.3 describes a **memory/self-reflection** module (rolling history of stress percentages) as something that "can"/"could" be added — i.e. described conceptually, not reported as evaluated.

## 7. Agentic / multi-agent architecture

Two agents (Fig. 1):

| Agent | Role |
|---|---|
| **Model Agent** | Core analytical engine. Loads raw HR/respiration data, cleans & normalises it, trains the RF/AdaBoost classifier, predicts stress on test data, computes stress percentage, computes the personalised dynamic threshold, and **autonomously triggers** the Clinical Summary Agent when the threshold is exceeded. |
| **Clinical Summary Agent** | Builds a structured prompt (descriptive analysis + classification outcome + abnormal patterns), sends it to a local LLM (**Mistral via Ollama API**), receives a ~1000-word clinical report (summary, interpretations, abnormal patterns & correlated diseases, recommendations), and compiles it into a **PDF with ReportLab**, including the confusion matrix and actual-vs-predicted HR/respiration plots (blue = baseline, red = stress). Saved to local disk. |

Implementation stack (Sect. 5.2): scikit-learn, Matplotlib, Seaborn, **Dash** web interface (upload dataset, train button, test button, manual "generate report" button – Fig. 5), Ollama + Mistral (local LLM, for data privacy), ReportLab.

Pipeline: Empatica E4 → HR & respiration → Model Agent (classification + adaptive threshold) → if stress > threshold → Clinical Summary Agent → PDF report; otherwise passive logging/continued monitoring.

## 8. All reported results

| # | Source in paper | Item | Random Forest | AdaBoost |
|---|---|---|---|---|
| 1 | Table 2 | Training score | **99%** | **90%** |
| 2 | Table 2 | Testing score | **97%** | **82%** |
| 3 | Abstract | Binary classification accuracy (average) | **97%** | **82%** |
| 4 | Sect. 5.1 | Average across accuracy, precision, recall, F1 | **97%** | not given separately (only 82% testing score) |
| 5 | Table 2 | Participants with **normal** pattern | 2, 6, 8, 13, 16, 17, 19, 22, 23, 27, 28, 29, 30, 31, 32, 35 (**16**) | 2, 3, 4, 9, 12, 13, 14, 16–32, 34, 35 (**26**) |
| 6 | Table 2 | Participants with **abnormal** pattern (report generated) | 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34 (**18**) | 5, 6, 7, 8, 10, 11, 15, 33 (**8**) |
| 7 | Abstract | Share of participants for whom reports were generated | **61%** (classifier not specified) | – |

Derived (our calculation, not printed in the paper): RF abnormal share = 18/34 = **52.9%**; AdaBoost = 8/34 = **23.5%**.

Figures with results (qualitative only, no numbers): Fig. 6 (actual vs. predicted HR/respiration for RF), Fig. 7 (sample generated report), Fig. 5 (dashboard screenshot).

## 9. Ambiguities and inconsistencies to keep in mind for reproduction

1. **Train/test split** not described (ratio, stratification, sample- vs. participant-wise, split seed).
2. **"Training/testing score"** – metric not named explicitly; most likely accuracy.
3. **Precision/recall/F1** for RF are only given as "average 97% across all metrics"; for AdaBoost not given at all.
4. **AdaBoost n_estimators = 50,000** looks like a possible typo.
5. **61% reports** (abstract) does not match Table 2 (52.9% for RF, 23.5% for AdaBoost).
6. **Dynamic threshold** is described two ways (first-section baseline vs. fixed one-third).
7. **Preprocessing** ("cleaning, normalising") and any windowing not specified.
8. Participant 1 missing from the results (34 of 35 participants).
9. Paper uses only RF and AdaBoost – **no XGBoost or other models** need to be added for faithful reproduction.

All of these will be checked against the actual code in Phase 2.
