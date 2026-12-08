# StressAgenticCrew – Reproduction & Extension

Reproduction of **"Agentic AI System for Stress Monitoring: A Multi-agent Healthcare Crew"** (Iqbal, Curry & Ullah, *Int. J. Computational Intelligence Systems* 2026, 19:95) and two extensions: **K-fold / participant-wise cross-validation** and an **improved dashboard**.

The original code (`StressAgenticCrew-main/`) is **not modified** (SHA-256 in `docs/original_file_sha256.txt`). All new work lives in separate files and folders.

---

## 1. Setup (once)

Requirements: Windows/Linux/macOS, **Python 3.12**, and **Ollama** (only for the AI clinical reports).

```bat
:: Windows (cmd / PowerShell), in this folder
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
```bash
# Linux / macOS
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
- `requirements.txt` pins versions from the time the original code was written (Feb 2025), notably **Dash 2.18.2**, because the original uses `app.run_server()`, which Dash 3 removed. `requirements-lock.txt` is the full freeze.
- AI reports: install Ollama, then `ollama pull mistral` (~4 GB). Everything except report generation works without it.

## 2. The two interfaces (demo)

| | Command | URL |
|---|---|---|
| **ORIGINAL** (untouched) | `run_original.bat`  ·  `./run_original.sh` | http://127.0.0.1:8050 |
| **IMPROVED** (our contribution) | `run_enhanced.bat`  ·  `./run_enhanced.sh` | http://127.0.0.1:8051 |

Both can run **at the same time** in two terminals. Manual equivalents (from this folder):
```bat
:: original – launched from outputs\original_dashboard so its PNG/PDF files don't go into the repo
set PYTHONUTF8=1 & set MPLBACKEND=Agg
cd outputs\original_dashboard & ..\..\.venv\Scripts\python ..\..\StressAgenticCrew-main\Multi-agent_Healthcare_Crew_dashboard.py

:: enhanced
.venv\Scripts\python app_enhanced.py
```
`PYTHONUTF8=1` and `MPLBACKEND=Agg` work around two Windows crashes in the original without editing it (see `docs/fixes_log.md`).

**Everything in one go:** `run_all.bat` / `./run_all.sh`. It runs reproduction → comparison → cross-validation (re-using existing results), then opens both interfaces.

Demo script for the teacher: `docs/05_old_vs_new_interface.md`.

## 3. Running each part

| Step | Command | Output | Time |
|---|---|---|---|
| Reproduction (RF + AdaBoost, original pipeline) | `python reproduction/reproduce.py` (`--models rf` for RF only) | `results/reproduced_results.csv`, `results/per_participant_results.csv`, `results/split_check_vs_reports.csv`, `results/figures/cm_*.png`, `models/*.joblib` | RF ~30 s; AdaBoost (50,000 estimators) ~1 h |
| Paper vs Reproduced | `python reproduction/compare.py` | `results/comparison_table.csv`, `results/pattern_comparison.csv`, `results/figures/paper_vs_reproduced.png`, `pattern_margin_*.png` | seconds |
| sklearn-version investigation | `python reproduction/investigate_sklearn_version.py` in a venv with scikit-learn 1.5.2 | `results/investigation_sklearn152*.csv` | ~75 min |
| Cross-validation (Extension) | `python extensions/cross_validation.py --jobs 4` (`--models rf rf_physio` for the fast models; `--full` adds AdaBoost 10-fold, ~10 h) | `results/cv_results.csv`, `results/cv_folds.csv`, `results/figures/cv_boxplot_*.png` (folds cached in `results/cv_cache/`, resumable) | RF ~5 min; AdaBoost 5-fold + group ~4 h with 4 jobs |
| Tests | see §6 | console | |

Always use the venv's Python (`.venv\Scripts\python` on Windows, `.venv/bin/python` elsewhere).

## 4. Folder structure

```
StressAgenticCrew-main/        original repository (unchanged): code, dataset, paper, .rar reports
reference_reports/             extracted .rar archives (29 original PDF reports) + reports_summary.csv
reproduction/
  reproduce.py                 headless re-run of the exact original pipeline (RF + AdaBoost)
  compare.py                   paper vs reproduced tables and charts
  investigate_sklearn_version.py  same pipeline on any sklearn version (AdaBoost SAMME.R check)
extensions/
  cross_validation.py          Stratified 5/10-fold + GroupKFold (Extension – not in paper)
app_enhanced.py                improved Dash dashboard (port 8051)
assets_enhanced/style.css      its stylesheet
results/                       all CSV results (paper_results, reproduced_results, comparison_table, cv_results, ...)
results/figures/               confusion matrices, comparison bars, CV box plots
models/                        saved trained models (joblib)
docs/
  00_environment_setup.md      Phase 3
  01_paper_analysis.md         Phase 1
  02_repo_analysis.md          Phase 2
  03_reproduction_report.md    Phase 5
  04_cross_validation.md       Phase 6
  05_old_vs_new_interface.md   Phase 9 (feature table, screenshots, demo script)
  fixes_log.md                 every workaround, with reasons
  screenshots/                 screenshots of both interfaces
tests/                         end-to-end tests for both dashboards + screenshot script
outputs/                       files produced while the dashboards run (plots, PDF reports, logs)
run_original.* run_enhanced.* run_all.*   launchers (.bat for Windows, .sh for bash)
requirements.txt  requirements-lock.txt
```

## 5. Results summary

Full details: `docs/03_reproduction_report.md` (reproduction) and `docs/04_cross_validation.md` (extension).

**Reproduction (original 80/20 split, `random_state=42`)**

| Model | Paper train / test | Reproduced train / test | Table 2 normal/abnormal agreement |
|---|---|---|---|
| Random Forest (original code) | 99 % / 97 % | 99.997 % / **99.20 %** (P 98.9, R 98.7, F1 98.8) | 30 / 34 (disagreements all within ±0.8 pp of the threshold) |
| AdaBoost, sklearn 1.6.1 (pinned env, SAMME) | 90 % / 82 % | 80.64 % / 80.52 % (F1 64.5) | 20 / 34 |
| AdaBoost, sklearn 1.5.2 (SAMME.R, *investigation*) | 90 % / 82 % | **90.12 %** / 89.64 % (F1 83.7) | **34 / 34** |

- The split is reproduced exactly: test-set sizes match the authors' 28 PDF reports 28/28, and RF per-participant accuracies match 18/18.
- RF predictions are identical to the original `ModelAgent` and identical on sklearn 1.5.2 and 1.6.1.
- AdaBoost depends on the sklearn version: 1.6 changed the default algorithm from SAMME.R to SAMME. With sklearn 1.5.2 (`reproduction/investigate_sklearn_version.py`) the paper's 90 % training accuracy and all 34 Table 2 decisions are reproduced, so the authors most likely used sklearn ≤ 1.5.
- Not explained: the paper's *test* scores (97 %, 82 %) are lower than what the authors' code produces for both models (99.2 %, 89.6 %).

**Cross-validation (Extension – not part of the paper)**

| Model | Stratified 5-fold | Stratified 10-fold | GroupKFold by participant (new people) |
|---|---|---|---|
| Random Forest | 99.10 ± 0.05 % | 99.15 ± 0.09 % | 60.26 ± 1.22 % (F1 13.8) |
| AdaBoost (sklearn 1.6.1) | 80.42 ± 0.25 % | skipped (`--full`) | 58.80 ± 2.78 % (F1 2.3) |
| RF, HR + respr only (diagnostic) | 74.31 ± 0.34 % | 74.57 ± 0.36 % | 59.54 ± 2.96 % (F1 32.3) |

- The original split is **not a lucky split**: sample-wise CV gives the same numbers with tiny variance.
- The models do **not generalise to new participants**: accuracy drops to ~60 % (below the 67.3 % "always no stress" baseline). This is because of the `ID`/`time` features plus the sample-wise split, both of which come from the original design.

**Interface:** the original dashboard (port 8050) runs unchanged; the enhanced dashboard (port 8051) adds 6 tabs: overview, paper results, reproduced results, paper vs reproduced, CV, and live prediction with an optional Ollama report.

## 6. Tests

```bat
:: with both apps running
.venv\Scripts\python tests\drive_original_dashboard.py --participants 2 22     :: original: upload → train → test
.venv\Scripts\python tests\test_enhanced_dashboard.py                          :: enhanced: every tab via HTTP
.venv\Scripts\python tests\test_enhanced_functions.py [--report]               :: enhanced: prediction/CSV/report logic
.venv\Scripts\python tests\test_all_tabs_browser.py [--expect-ollama up|down]   :: both apps in headless Chrome + screenshots
.venv\Scripts\python tests\test_live_prediction.py                             :: BUG-1: participants 2/5/7, manual values
.venv\Scripts\python tests\test_live_prediction_browser.py                     :: BUG-1 in the real UI (starts :8051 if needed)
.venv\Scripts\python tests\test_report_generation.py --mode full|timeout|down  :: BUG-2: AI report, time limit, Ollama stopped
```
Browser tests need Google Chrome (Playwright uses the installed one).

## 7. Known limitations

- **AdaBoost is not in the original repository.** It was added from the paper's description (n_estimators = 50,000, random_state = 42, sklearn defaults) in the same pipeline slot. Its training is slow (~47 min fit; CV ~5–6 h on a 4-core laptop).
- **Library versions.** The authors' exact versions are unknown. We pinned versions from Feb–Mar 2025. scikit-learn 1.6 changed AdaBoost's default algorithm (SAMME.R → SAMME), which affects AdaBoost results ; with sklearn 1.5.2 the paper's AdaBoost results are reproduced (see `docs/03_reproduction_report.md`).
- **Subject leakage in the original design.** The features include participant `ID` and Unix `time`, and the split is random sample-wise. Results are therefore not representative for new patients (participant-wise CV ≈ 60 % accuracy). We kept this unchanged for faithfulness and quantified it in the extension.
- **The paper's 97 % RF accuracy is not what the code produces** (99.2 %). The per-participant accuracies in the authors' own reports match ours, so the 97 % may come from a different run or rounding/averaging not described in the paper.
- **The normal/abnormal decision is fragile.** Several participants sit within ±1 pp of their dynamic threshold, so one or two changed predictions flip the decision.
- **AI reports need Ollama + `mistral`.** LLM output is non-deterministic, so generated reports will not match the authors' PDFs word-for-word. Tested end-to-end in the enhanced app: a 300-token report took ~5 min on the development laptop (CPU only, 8 GB RAM; the 1000-token default can take 10–40 min there). The enhanced app shows live progress and stops with a clear message after the time limit (default 900 s, set in the UI or with `REPORT_TIMEOUT_S`). On a PC with little free RAM, close other programs or choose a smaller model (e.g. `ollama pull llama3.2:3b`, then pick it in the "LLM model" list). The original dashboard has no time limit (unchanged).
- **Enhanced live prediction** uses the original 4-feature models, so a manual reading needs a participant ID and a session minute. The physiology-only model (our extension) avoids this but is much less accurate (~74 % sample-wise).
- The paper's memory/self-reflection module is described only conceptually and is not implemented in either dashboard.
