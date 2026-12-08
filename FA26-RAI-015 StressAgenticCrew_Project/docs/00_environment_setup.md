# Phase 3 – Environment Setup

## Python virtual environment
- Location: `.venv/` (project root, next to `StressAgenticCrew-main/`)
- Python 3.12.3 (system interpreter `C:\Python312\python.exe`)
- Created with: `python -m venv .venv`
- Activate: Windows `.venv\Scripts\activate` · Git Bash/Linux/macOS `source .venv/Scripts/activate` (Windows) or `source .venv/bin/activate` (Linux/macOS)
- Install: `pip install -r requirements.txt`

## Files
- `requirements.txt` – direct dependencies, pinned.
- `requirements-lock.txt` – full `pip freeze` (55 packages) for exact re-creation.

## Version choices (and why)
The repo has no requirements file or versions. The code was written Feb 2025 (file header) and the reports were generated Feb–Mar 2025, so versions were pinned to releases from that period:

| Package | Version | Reason |
|---|---|---|
| dash | 2.18.2 | Last Dash 2.x. Original code calls `app.run_server()`, which **Dash 3.0 removed** → keeping 2.x lets the original run **unmodified** |
| scikit-learn | 1.6.1 | Current release in Feb–Mar 2025 (affects RF/AdaBoost internals and results) |
| pandas 2.2.3 / numpy 2.2.3 | | Feb 2025 releases |
| matplotlib 3.10.0 / seaborn 0.13.2 / reportlab 4.3.1 | | Feb 2025 releases |
| ollama (Python client) | 0.4.7 | Code uses `response.response` (typed response objects) → needs ≥ 0.4 |
| plotly 5.24.1, dash-bootstrap-components 1.7.1 | | Added for our enhanced dashboard (compatible with Dash 2.18) |

Verification: all imports succeed, `pip check` → "No broken requirements found", `dash.Dash.run_server` exists.

## Problems encountered and fixes
1. **System Python's numpy/pandas broken** (`ImportError: numpy._core.multiarray failed to import`). Not fixed in the system install; avoided entirely by using the isolated venv.
2. **Slow network (~50 KB/s)** – install took ~25 min. No errors; no fix needed.
3. No other install errors.

## Ollama
- Ollama 0.40.16 installed and the server **is running** on `http://localhost:11434`.
- Installed models: `qwen3.5:0.8b`, `phi4-mini`, `SmolLM3-3B`. **`mistral` is NOT installed.**
- Required action (user): `ollama pull mistral` (~4.1 GB). Check with `ollama list`.
- Without Mistral: training/testing works, but the automatic report for an "abnormal" participant fails (original code has no fallback). The reproduction script (Phase 4) does not need the LLM for metrics.
