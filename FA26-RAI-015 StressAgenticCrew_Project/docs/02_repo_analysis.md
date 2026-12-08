# Phase 2 – Repository Analysis

Repository: `StressAgenticCrew-main/` (from https://github.com/italha-d/StressAgenticCrew). **Nothing in this folder has been modified.**

## 1. Files in the repository

| File / folder | What it is |
|---|---|
| `Multi-agent_Healthcare_Crew_dashboard.py` (534 lines) | The **only code file**. Dash web app containing both agents (ModelAgent, ClinicalSummaryAgent) and the UI. |
| `Improved_All_Combined_hr_rsp_binary.csv` | Dataset (see §4). |
| `README.md` | Library list, expected CSV format, citations. No versions, no `requirements.txt`. |
| `LICENSE` | Licence file. |
| `paper/…pdf` | The paper. |
| `Figure/` | 35 PNGs `participant_<id>_individual_plot.png` (stress vs non-stress signal per participant) + `participant_5_analysis_plots.png`. Pre-made plots; **no code in the repo produces them**. The `.0` in names (`2.0`, `3.0`) shows IDs were read as floats (pandas does this because of the 42 empty rows). |
| `RF_Reports_*.rar`, `Adaboost_Reports_*.rar` (8 archives) | Supplementary PDF clinical reports — extracted to `reference_reports/` (see §8). |

## 2. Code structure and data flow (step by step)

The file defines two classes and a Dash app with three callbacks.

1. **Start-up** – `python Multi-agent_Healthcare_Crew_dashboard.py` opens a browser at `http://127.0.0.1:8050` and calls `app.run_server(debug=True, host="127.0.0.1", port=8050)` (port **hard-coded**).
2. **Upload** (`store_dataset` callback) – user drops a CSV; it is decoded and the *whole* dataframe is stored in the browser (`dcc.Store`, `to_dict('records')`).
3. **Train Model button** (`train_model` callback → `ModelAgent.train_model`):
   1. `df.dropna()` – removes the 42 empty rows.
   2. Drops the text column `Labels` (e.g. `S2B`, `S2S`).
   3. `X = df.drop('Label_B')` → **features = `ID`, `HR`, `respr`, `time`** (4 columns). `y = Label_B`.
   4. `train_test_split(X, y, test_size=0.2, random_state=42)` – **random, sample-wise, not stratified, not grouped by participant**.
   5. `RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)`.
   6. Predicts on the test set, computes `accuracy_score` and `classification_report` (precision/recall/F1 per class). Only "Test Accuracy: x.xx" is shown in the UI.
   7. The test set (with `Actual_Label`, `Predicted_Label`) is put in a `dcc.Store`; the participant dropdown is filled with the IDs present in the test set.
4. **Test Model button** (`test_model` → `ModelAgent.test_participant(id)`):
   1. Takes that participant's rows **from the 20 % test set**, sorted by `time`.
   2. Descriptive text: total test measurements, actual stressed count, non-stressed count.
   3. Per-participant `classification_report` and `confusion_matrix`.
   4. Saves 3 PNGs to the current directory: confusion matrix, HR vs time, respiration vs time (12×12 in at **800 dpi** → 9600×9600 px each, slow).
   5. **Dynamic threshold:** split the participant's (time-sorted) test rows into 3 equal sections; `threshold = mean(Predicted_Label in first third) × 100` (+ buffer 0); `stress_percentage = mean(Predicted_Label over all rows) × 100`.
   6. If `stress_percentage > threshold` → **abnormal** → automatically creates a `ClinicalSummaryAgent`, calls the LLM and writes the PDF.
5. **"Mannually Generate LLM Report" button** (`generate_report`) – forces report generation for the last tested participant (this is how the three "NOAbnormal" reports were made).
6. **ClinicalSummaryAgent**:
   - `ollama.Client()` (default `http://localhost:11434`), model `"mistral"`; `max_tokens = 1000` is defined but **never passed** to the LLM.
   - Prompt contains descriptive analysis + classification report + abnormal-pattern text, and asks for 4 sections (Clinical Report, Classification Results, Abnormal Patterns, Recommendations).
   - Parses sections by header lines ending in `:` and builds a PDF with ReportLab (`LLM_Report_Participant_<id>.pdf` in the current directory) including the 3 PNGs.
   - The UI "Download Report" link points to `/<file>.pdf`, which Dash does not serve → the link gives 404 (the PDF itself is saved correctly on disk). Original behaviour; noted, not fixed.

## 3. Models actually implemented

| Model | In code? | Parameters | Split | Seed | Metrics |
|---|---|---|---|---|---|
| Random Forest | **Yes** | `n_estimators=100, random_state=42`, rest scikit-learn defaults | 80/20 random sample-wise | 42 (split and model) | accuracy (shown), classification report (precision/recall/F1 per class), per-participant confusion matrix |
| AdaBoost | **No** – not in the repo | – | – | – | – |
| Others (XGBoost etc.) | No (also not in the paper) | – | – | – | – |

**Evidence that AdaBoost used the same pipeline:** the AdaBoost reports (generated 24–25 Mar 2025) quote *exactly* the same per-participant test-set sizes as the RF reports (28 Feb 2025), e.g. P5 652/217, P7 671/210, P11 659/239, P15 694/211, P33 620/216. So the authors swapped the classifier inside the same script (same features, same `train_test_split(test_size=0.2, random_state=42)`). In Phase 4 AdaBoost will be added as `AdaBoostClassifier(n_estimators=..., random_state=42)` in exactly that slot, marked "added from paper description".

## 4. Dataset facts (measured)

| Item | Value |
|---|---|
| Rows | 112,514 lines; **42 completely empty rows** → 112,472 usable rows |
| Columns | `ID, HR, respr, time, Label_B, Labels` (README says `participant_id`, but the code and data use `ID`) |
| Participants | **34** (IDs 2–35; participant 1 absent) |
| Rows per participant | 3,028 – 3,566; **mean = 112,472 / 34 = 3,308.0** → this is the paper's "3308 samples per participant" (an average, not a fixed number) |
| Label_B | 0 (baseline) = 75,657 (67.3 %); 1 (stress) = 36,815 (32.7 %) |
| HR | 49 – 146.8 bpm (mean 80.2) |
| respr | 5.2 – 18.2 breaths/min (mean 12.5) |
| time | Unix timestamps (1 Hz), Feb–Mar 2022 |
| Duplicates | none |

## 5. Paper vs Code checklist

| Item (from Phase 1) | Paper | Code | Status |
|---|---|---|---|
| Dataset | Stress-Predict, 35 participants | CSV with 34 participants | **Differs** (34 vs 35; participant 1 missing in both code data and paper results) |
| Samples per participant | 3308 | mean 3308.0, range 3028–3566 | **Matches** (paper figure is an average) |
| Cleaning | "cleaning" | `dropna()` only | Matches (minimal) |
| Normalisation | "normalising" | **none** | **Differs** – no scaling anywhere |
| Features | HR, respiratory rate | **ID, HR, respr, time** | **Differs** – participant ID and Unix timestamp are used as features |
| Windowing | not described | none (point-wise, 1 sample = 1 second) | Matches (none) |
| Labels | binary stress/baseline | `Label_B` (0/1) | Matches |
| RF hyperparameters | 100 trees, rs 42 | `n_estimators=100, random_state=42` | **Matches** |
| AdaBoost | 50,000 estimators, rs 42 | not implemented | **Missing** (must be added) |
| Train/test split | not stated | 80/20 random, `random_state=42`, not stratified | Code defines it (paper silent) |
| Training score (99 % / 90 %) | reported | **not computed** anywhere | **Missing** – we will compute `accuracy on X_train` |
| Testing score (97 % / 82 %) | reported | `accuracy_score` on test set | Matches (metric = accuracy) |
| Precision / recall / F1 | "avg 97 %" | `classification_report` (printed per class) | Matches (computed, not displayed in UI) |
| Confusion matrix | in reports | per participant, PNG | Matches |
| Dynamic threshold | first-section baseline / "more than one-third stressed" | abnormal if **overall predicted stress % > predicted stress % of first third of the participant's test rows** | Matches the "first section" description; the "more than one-third" wording is **not** what the code does |
| Normal/abnormal participant lists | Table 2 | produced one participant at a time via the UI | Reproducible (loop over all participants headless) |
| Model Agent | train, predict, threshold, trigger | `ModelAgent` class | Matches |
| Clinical Summary Agent | Ollama Mistral, ~1000 words, ReportLab PDF with figures | `ClinicalSummaryAgent`; `max_tokens=1000` unused | Matches (word limit not enforced) |
| Manual report button | yes (Fig. 5) | yes | Matches |
| Memory / self-reflection module | described as possible ("can/could") | **not implemented** | Missing (paper presents it as conceptual) |
| Matplotlib/Seaborn/Dash | yes | yes | Matches |

## 6. Important observation: likely data leakage (documented, NOT changed)

Two features make the task much easier than "detect stress from HR and breathing":
- **`time`** – each participant's stress tasks happen in fixed, contiguous time blocks. With `ID` + `time`, a tree can learn "participant X between 10:05 and 10:12 = stress" without looking at physiology.
- **Random sample-wise split** – neighbouring seconds of the same recording land in both train and test, so the test set is not truly unseen.

This probably explains the very high RF accuracy (per-participant reports quote 0.98–1.00). **Per the golden rule, the reproduction keeps these features and this split exactly as in the code.** The impact will be quantified in Phase 6 (GroupKFold by participant) as an extension, clearly labelled as not part of the paper.

## 7. Dependencies and external requirements

No `requirements.txt` and no versions in the repo. Imports used:

| Package | Used for | Version notes |
|---|---|---|
| dash | UI | `app.run_server(...)` was **removed in Dash 3.0** → needs Dash 2.x, or a fix to `app.run(...)` (to be logged in `docs/fixes_log.md`) |
| pandas, numpy | data | any recent |
| scikit-learn | RF, split, metrics | Code dated Feb 2025 → sklearn 1.6.x era |
| matplotlib, seaborn | plots | any recent |
| reportlab | PDF | any recent |
| ollama (Python client) | LLM | `response.response` attribute access needs **ollama-python ≥ 0.4** |
| joblib | imported, unused | – |

Unused imports: `textwrap`, `matplotlib.patches`, `matplotlib.lines`, `joblib`, `reportlab.pdfgen.canvas` (harmless).

External: **Ollama server** running locally on port 11434 with the **`mistral`** model pulled (`ollama pull mistral`). Without it, Train/Test still work, but testing an "abnormal" participant crashes when the agent tries to call the LLM (no fallback in the original code).

Environment check (this PC): Python 3.12.3 system install; system numpy/pandas are currently **broken** (`numpy._core.multiarray failed to import`) → a clean venv is needed (Phase 3). Ollama CLI 0.40.16 is installed.

## 8. Reference reports (`reference_reports/`)

All 8 archives extracted (29 PDFs, one per participant):

| Archive | Classifier | Participants | Trigger |
|---|---|---|---|
| RF_Reports_Abnormal_1–5 | RF | 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34 (**18**) | automatic (abnormal) |
| RF_Reports_NOAbnormal | RF | 22, 28, 31 (3) | manual button (normal) |
| Adaboost_Reports_Abnormal_1–2 | AdaBoost | 5, 6, 7, 8, 10, 11, 15, 33 (**8**) | automatic (abnormal) |

- The RF and AdaBoost abnormal lists match **Table 2 exactly**.
- Each PDF has the 4 LLM sections + confusion matrix + HR and respiration plots.
- `reference_reports/reports_summary.csv` lists each report's per-participant **test-set size and actual stressed count**, which come from the deterministic split, so they are an exact check for Phase 4. Accuracy values quoted inside the reports are LLM-paraphrased (RF: 0.98–1.00, AdaBoost: 0.86–0.89) and only indicative.
- Derived: abnormal share RF 18/34 = 52.9 %, AdaBoost 8/34 = 23.5 % – neither equals the abstract's 61 %.
