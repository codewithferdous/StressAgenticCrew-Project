# Old vs New Interface

Two independent web apps run from the same virtual environment and can run **at the same time** (tested):

| | ORIGINAL interface | IMPROVED interface (Our Contribution) |
|---|---|---|
| File | `StressAgenticCrew-main/Multi-agent_Healthcare_Crew_dashboard.py` (**unmodified**, SHA-256 in `docs/original_file_sha256.txt`) | `app_enhanced.py` |
| Start (Windows) | `run_original.bat` | `run_enhanced.bat` |
| Start (Git Bash / Linux / macOS) | `./run_original.sh` | `./run_enhanced.sh` |
| Manual command | `cd outputs\original_dashboard` then `..\..\.venv\Scripts\python ..\..\StressAgenticCrew-main\Multi-agent_Healthcare_Crew_dashboard.py` | `.venv\Scripts\python app_enhanced.py` |
| URL | http://127.0.0.1:8050 | http://127.0.0.1:8051 |

The original hard-codes port 8050, which is the port we want for it, so no port wrapper is needed. The launcher only sets two environment variables (`PYTHONUTF8=1`, `MPLBACKEND=Agg`, see `docs/fixes_log.md` #1 and #5) and starts it from `outputs/original_dashboard/` so its PNG/PDF files don't land in the repo. Its code, UI and behaviour are unchanged.

## Screenshots

| Original (port 8050) | Enhanced – Overview (port 8051) |
|---|---|
| ![original](screenshots/original_dashboard.png) | ![overview](screenshots/enhanced_1_overview.png) |

Enhanced tabs: [Paper results](screenshots/enhanced_2_paper.png) · [Reproduced](screenshots/enhanced_3_reproduced.png) · [Paper vs Reproduced](screenshots/enhanced_4_compare.png) · [Cross-validation](screenshots/enhanced_5_cv.png) · [Live prediction](screenshots/enhanced_6_live.png)

Screenshots are re-generated with `tests/take_screenshots.sh` while both apps are running.

## Feature comparison

| Feature | Original | Enhanced |
|---|---|---|
| Look & layout | Plain HTML, browser-default fonts, one long page | Bootstrap layout, header with **"Enhanced Version (Our Contribution)"** badge, 6 tabs, cards, consistent colour palette |
| Data loading | User must upload the 5 MB CSV every time | Dataset loaded automatically at start-up |
| Training | "Train Model" button retrains RF every time (~25 s) | Uses saved models from the reproduction run; results instantly available |
| Models | Random Forest only | Random Forest (original), AdaBoost (added from paper, 50,000 estimators), RF HR+respr only (extension) |
| Metrics shown | Only "Test Accuracy: 0.99" (2 decimals); per-participant classification report as text | Accuracy, Precision, Recall, F1 (+ training accuracy, macro/weighted F1, ROC-AUC) as metric cards for every model |
| Confusion matrix | Per participant, 9600×9600 px PNG, ~12 s per click | Interactive Plotly heatmap for the whole test set, plus per participant on demand |
| Paper's numbers | Not shown | Tab "Original Paper Results": Table 2, every reported value with its source |
| Paper vs reproduction | Not available | Side-by-side table with colour-coded differences, grouped bars, per-participant normal/abnormal agreement chart |
| Robustness check | None | Tab "Cross-Validation (Extension)": stratified 5/10-fold and participant-wise GroupKFold, mean ± std, box plots, clearly labelled as our addition |
| Architecture explanation | None | Overview tab: multi-agent diagram (sensor → Model Agent → dynamic threshold → Clinical Summary Agent) and dataset statistics |
| Prediction for new input | Only for participants in the test set | Live prediction: single reading (HR, respr, participant, minute) with probability gauge and confidence, or upload a CSV recording |
| Dynamic threshold | Computed, shown only as text | Visualised: stress % vs personal threshold, shaded "first third" baseline window on the signal plot |
| AI clinical report | Original ClinicalSummaryAgent; crashes if Mistral missing; download link gives 404 | **Same original ClinicalSummaryAgent class** (imported, unchanged; same prompt and model `mistral`); auto-trigger when abnormal (optional switch) or manual button; clear message if Ollama/Mistral missing; working "Download PDF" button |
| Stability on Windows | Tk backend crash and emoji print crash without launcher env vars | No GUI backend used; no crashes in testing |
| Deep links | – | `http://127.0.0.1:8051/?tab=cv` etc. |

## Demo script (≈ 10 minutes)

**Before the demo** (5 min earlier): run `ollama serve` (if Ollama isn't already running) and make sure `ollama list` shows `mistral`. Then double-click `run_original.bat` and `run_enhanced.bat`. Two browser windows open.

### Part 1 – Original interface (http://127.0.0.1:8050), ~4 min
1. "This is the authors' original dashboard, unchanged." Point out the plain layout: upload box and three buttons.
2. Drag `StressAgenticCrew-main/Improved_All_Combined_hr_rsp_binary.csv` into the upload box.
3. Click **Train Model**. After ~25 s it shows only *"Test Accuracy: 0.99"* and no other metrics.
4. Select participant **5** in the dropdown and click **Test Model** (~12 s). Show the classification report text and the small plots. Participant 5 exceeds the dynamic threshold, so the **Clinical Summary Agent automatically generates a PDF** with Mistral (~1–2 min). The PDF is saved in `outputs/original_dashboard/`. Open it there (the in-app download link is broken in the original).
5. Select participant **2** and click Test Model: "No abnormal stress pattern detected → no report". This shows the agent's autonomy.
6. Limitations to mention: one model, accuracy only, the paper's numbers aren't visible, no validation.

### Part 2 – Enhanced interface (http://127.0.0.1:8051), ~6 min
1. Point to the yellow **"Enhanced Version (Our Contribution)"** badge.
2. **Overview**: the multi-agent architecture diagram and the dataset (34 participants, 112,472 samples, 33% stress).
3. **Original Paper Results**: Table 2 exactly as published (RF 97%, AdaBoost 82%).
4. **Reproduced Results**: metric cards for Accuracy/Precision/Recall/F1, the confusion matrix, and the per-participant table. Say: "the split is reproduced exactly – test-set sizes match the authors' own PDF reports for every participant".
5. **Paper vs Reproduced**: colour-coded differences. RF is +2.2 pp higher than the paper; the 4 normal/abnormal disagreements are borderline cases right at 0 in the margin chart.
6. **Cross-Validation (Extension)**: the key finding. Sample-wise CV gives ~99% (stable), but **GroupKFold on unseen participants drops to ~60%, below the 67% majority baseline**. Explain: the model uses participant ID and timestamp features plus a random sample-wise split, so it learns "who/when" rather than "stress".
7. **Live Prediction**:
   - Click "Load a random real test sample", then **Predict**: the gauge shows the probability and confidence.
   - Switch the model to "RF – HR + respr only" and enter HR 110 / respr 17 to show a purely physiological prediction.
   - Open "Upload CSV" and click "Use built-in test-set data of participant 5": the signal plot shows the shaded baseline third, stress % vs threshold, and ABNORMAL.
   - Click **Generate AI clinical report**: the same original agent writes the PDF, and **Download PDF** works.
8. Close: "same methods, faithfully reproduced, plus validation and a much clearer interface".
