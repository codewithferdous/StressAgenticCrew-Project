# Fixes Log

Rule: the original file `StressAgenticCrew-main/Multi-agent_Healthcare_Crew_dashboard.py` is **never edited**. Only blocking problems are worked around, from outside the file, and every one is listed here.

| # | Date | Problem | Where | Fix | Changes code/results? |
|---|---|---|---|---|---|
| 1 | 2026-11-22 | `UnicodeEncodeError: 'charmap' codec can't encode character '✅'` at start-up. The script prints a ✅ emoji; on Windows, when stdout is not a UTF-8 console (redirected output, some terminals), Python uses cp1252 and crashes before the server starts. | original script line 532 | Run Python in UTF-8 mode via the environment variable `PYTHONUTF8=1` (set in all launch scripts). | No – original file untouched; no effect on computations. |
| 2 | 2026-11-22 | `app.run_server()` was removed in Dash 3.0 → would raise an error on current Dash. | original script line 535 | Pinned `dash==2.18.2` in `requirements.txt` (the Dash version current when the code was written). | No – original file untouched. |
| 3 | 2026-11-22 | System Python's numpy/pandas broken (`numpy._core.multiarray failed to import`). | environment | Isolated virtual environment `.venv/`. | No. |
| 4 | 2026-11-22 | Original saves PNG/PDF files into the *current working directory*. Running it from the repo folder would add files to the original repo. | original script (cwd-relative paths) | Start the original from `outputs/original_dashboard/` as working directory. | No – same behaviour, files just land in a separate folder. |

| 5 | 2026-11-22 | Original dashboard **process crashes** some time after "Test Model": `RuntimeError: main thread is not in main loop` / `Tcl_AsyncDelete: async handler deleted by the wrong thread`. The original never selects a matplotlib backend; on Windows matplotlib picks the Tk GUI backend, which is not thread-safe inside Flask/Dash worker threads (figures are garbage-collected in a different thread). Intermittent – first runs worked, a later run died after testing participant 22. | original script (implicit `import matplotlib.pyplot`) | Environment variable `MPLBACKEND=Agg` (non-GUI backend) in all launch scripts. The original only *saves* figures (`savefig`) and never shows them, so the output files are identical. | No – original file untouched; same PNGs/PDFs. |

## Known original-code issues that were deliberately NOT fixed (behaviour preserved)
- "Download Report" link points to `/<file>.pdf`, which Dash does not serve (404). The PDF is still saved on disk.
- Testing an *abnormal* participant (or clicking "Mannually Generate LLM Report") requires Ollama + `mistral`; without it the callback raises an exception (no fallback in the original).
- With `debug=True`, the Werkzeug reloader runs the script twice, so `webbrowser.open()` opens two browser tabs.
- Plots are saved at 800 dpi (9600×9600 px), so each "Test Model" click takes ~12 s.

## Enhanced dashboard bug fixes (`app_enhanced.py` only – original file and all ML methodology/results unchanged)

### #6 (2026-11-25) BUG 1 – Live Prediction always shows the same result ("participant 2")
- **Symptom:** In *Live Prediction → Single reading*, choosing participant 5 and then 7 changed nothing; the result card kept saying "participant 2".
- **Root cause (UI wiring, not the model):**
  1. `predict_single` (old line ~658) took the participant dropdown `in-pid`, the minute, the model and HR/respr only as `State`s of the *Predict* button. In Dash a `State` never triggers a callback, so changing the dropdown did not re-run the prediction, and the old card from the default participant (`PARTICIPANTS[0]` = **2**) stayed on screen.
  2. HR and respr were fixed manual values (85 / 13) that never came from the chosen participant. The participant therefore only changed the `ID`/`time` features. With the "RF – HR + respr only" model the output could never change at all, because that model ignores ID/time.
  3. *Upload CSV* sub-tab: the participant dropdown `test-pid` and the model were also only `State`s, so the old analysis stayed visible until the button was clicked again.
  - Checked and **not** a cause: no `lru_cache`/global result cache; component ids matched; no hard-coded row index; `dcc.Store` is written only after analysis; the confidence already came from `predict_proba` of the selected saved model. Called directly, `predict_single` gave different results for participants 2/5/7 (RF: 80.0 % baseline / 52.0 % stress / 77.0 % baseline), which proves the model side was fine.
- **Original dashboard:** it uses the same click-to-run pattern on purpose (participant dropdown = `State` of "Test Model"), and pressing Test Model does use the new participant. This is the original's design, documented and not changed.
- **Fix (`app_enhanced.py`):**
  - `fill_reading` (line ~759): participant/minute changes now load that participant's **real** HR/respr from the dataset (`reading_at`, line ~738, nearest row to the chosen minute) and show the actual label. The "random test sample" button is merged into this callback.
  - `predict_single` (line ~775): button, model, HR, respr, participant and minute are now all `Input`s, so the result updates immediately. The card shows "Participant N · minute M", "Confidence x % (predict_proba)", and a note when the HR+respr-only model ignores the participant. The prediction itself lives in the pure function `predict_reading` (line ~745); the model, features and threshold 0.5 are unchanged.
  - HR/respr inputs use `debounce=True` (update on Enter/blur, not on every keystroke).
  - `analyse` (line ~888): `test-pid` and `live-model` are `Input`s. A model change re-runs the last analysis (built-in or uploaded).
- **How tested:** `tests/test_live_prediction.py` (wiring check, participants 2/5/7 × 3 models, manual HR/respr values, confidence recomputed independently from the saved `.joblib`, per-participant analysis vs `results/per_participant_results.csv`). `tests/test_live_prediction_browser.py` (Playwright + Chrome: selects participants 5 and 7 in the real UI → `docs/screenshots/live_prediction_p5.png`, `live_prediction_p7.png`).
- **Results (2026-11-25):** `test_live_prediction.py` → 0 failures. Real readings at minute 10: P2 HR 70.08 / respr 10.62, P5 86.77 / 11.13, P7 69.97 / 14.01. RF P(stress) 0.08 / 0.00 / 0.00, HR+respr-only 0.06 / 0.21 / 0.17; every confidence equals `predict_proba` of the reloaded `.joblib`. Browser test → 0 failures (participant label, HR/respr and prediction change 2 → 5 → 7; manual HR entry and the CSV sub-tab update too). `tests/test_enhanced_dashboard.py` updated to the new Input wiring (it still sent the old States).
- Note: the saved AdaBoost (sklearn 1.6.1, SAMME) gives P(stress) ≈ 0.48–0.52 for almost every input – this is the model itself, not the UI.

### #7 (2026-11-25) BUG 2 – "Generate AI clinical report" never finishes (20+ min, no result, no error)
- **Symptom:** after clicking *Generate AI clinical report*, the page waited 20+ minutes with nothing generated and no message.
- **Measured on this PC:** Ollama 0.40.18 running, `mistral:latest` (7.2B, Q4_K_M, 4.4 GB) installed, `ollama ps` → **100 % CPU** (Intel i5-1334U, integrated graphics only). RAM 7.7 GB with only ~0.5 GB free and 4.3 GB already in the page file, so the ~5 GB model does not fit and gets swapped. `ollama run mistral "Say hello in one sentence"`: **74 s** (cold). The same through the app's Python client (`ollama` 0.4.7), warm: 39 s, generation **0.40 tokens/s** (normal CPU speed for this model is ~3–10). With Chrome + both dashboards open it dropped to ~0.1 tokens/s.
- **Root cause:**
  1. **No timeout:** the original `ClinicalSummaryAgent` uses `ollama.Client()`, whose httpx timeout is `None`, so a slow generation waits forever and the UI can never show an error. At 0.4 tokens/s the original's ~1000-token report needs ~40+ min, which matches the "20+ minutes, nothing".
  2. **No feedback:** the old request was non-streaming, so nothing was visible until the very end (working and stuck looked identical).
  3. **False "Ollama not running":** the 3 s health-check timeout was too short on this low-memory PC. The first `/api/tags` call after idle took 2.4 s (Ollama's own process had been swapped out) and could exceed 3 s, and that `ReadTimeout` was reported as "not running".
  - Checked and **not** a cause: URL/host (`http://localhost:11434`) and model name (`mistral` ↔ `mistral:latest`) are correct; exceptions were already logged, not swallowed; ReportLab works (the PDF is built in < 2 s after the LLM answers).
- **Original dashboard:** has the same no-timeout behaviour (its callback blocks until Ollama answers). Documented, not changed.
- **Fix (`app_enhanced.py` only; the original agent's prompt, section parsing and PDF code are reused unchanged):**
  - `_limited_client` (line ~944) + `ReportTimeout` (line ~936): the agent's client now **streams internally** and still gives the original code one final `.response`. This gives a real **total time limit** (`REPORT_TIMEOUT_S`, default **900 s**, editable in the UI), live progress (tokens, tokens/s, time left, partial text) and a clean stop (closing the stream makes Ollama stop generating). The HTTP read timeout uses the same value, so it also fires if Ollama sends nothing at all.
  - `build_report` (line ~1006): progress callback, a terminal heartbeat every 30 s (`report[P5]: 78 tokens after 153 s`), and a "loading the model / reading the prompt" state before the first word.
  - `_llm_progress_line` / `_running_view` (lines ~1104/1119): spinner, elapsed time vs timeout, progress bar, token speed, "Text so far". `_error_view` shows any partial text after a timeout.
  - `_explain_error` (line ~984): clear messages for time limit, connection refused, connection lost, model not installed.
  - `ollama_check` (line ~148): 10 s timeout (`OLLAMA_CHECK_TIMEOUT_S`); "refused" (= not running → `ollama serve`) and "slow to answer" are now different messages. `llm_options` (line ~176) no longer says "mistral (not installed)" when Ollama is only unreachable.
  - Already present from the earlier session and kept: background thread (the UI is never blocked; one report at a time), status polling every 1.5 s, model picker (default mistral), length limit `num_predict` (default 1000 = the original agent's `max_tokens`).
  - Why 900 s and not 180 s: on this PC even the short 300-token report needed 297 s, so a 180 s default would *always* fail with mistral here. 900 s is enough for the 1000-token report when the PC is not short of RAM; the value can be changed in the UI or with `REPORT_TIMEOUT_S`.
- **How tested** (`tests/test_report_generation.py`, same code path as the button: background job + `poll_report`):
  - `--mode full --length 300`: **report generated in 297 s** (LLM 295 s, first word after 15 s, 300 tokens, 188 words) → `outputs/enhanced_dashboard/reports/LLM_Report_Participant_5_RandomForest_20261125_113049.pdf` (3 pages, plots included). A second click while one runs is refused. (One check failed because of a bug in the *test* – `str()` escapes newlines; fixed and re-verified.)
  - `--mode timeout --timeout 30`: stopped after 40 s with the red time-limit message.
  - Ollama stopped (`ollama app` + `ollama` processes ended), `--mode down` → 0 failures: no job started, red error "Ollama is not running … run: ollama serve". Same in the real browser (`docs/screenshots/retest_report_ollama_down.png`).
  - Browser with timeout 60 s typed into the UI: running box with elapsed time, then the red error after 67 s, button usable again (`docs/screenshots/report_running_progress.png`, `report_timeout_error.png`).
  - Ollama was restarted afterwards.
- **Full re-test:** `tests/test_all_tabs_browser.py` (new): every enhanced tab renders with no browser-console errors, the original on :8050 renders, both run at the same time (`docs/screenshots/retest_*.png`). `test_enhanced_dashboard.py`, `test_enhanced_functions.py`, `drive_original_dashboard.py --participants 2 22` → all ok. Original file SHA-256 unchanged.
