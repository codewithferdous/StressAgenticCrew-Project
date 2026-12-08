"""
Enhanced StressAgenticCrew dashboard  –  "Enhanced Version (Our Contribution)".

Runs on http://127.0.0.1:8051 (the ORIGINAL dashboard keeps port 8050; both can run at once).
The original file StressAgenticCrew-main/Multi-agent_Healthcare_Crew_dashboard.py is NOT modified;
its ClinicalSummaryAgent class is imported and reused unchanged for AI report generation.

Tabs: Overview · Original Paper Results · Reproduced Results · Paper vs Reproduced ·
      Cross-Validation (Extension) · Live Prediction
"""
import base64
import datetime
import importlib.util
import io
import logging
import os
import shutil
import sys
import threading
import time
import uuid

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import dash_bootstrap_components as dbc
from dash import ALL, Dash, Input, Output, State, dash_table, dcc, html, no_update, ctx
import joblib

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(ROOT, "StressAgenticCrew-main")
CSV = os.path.join(REPO, "Improved_All_Combined_hr_rsp_binary.csv")
ORIG_SCRIPT = os.path.join(REPO, "Multi-agent_Healthcare_Crew_dashboard.py")
RES = os.path.join(ROOT, "results")
MODELS_DIR = os.path.join(ROOT, "models")
OUT = os.path.join(ROOT, "outputs", "enhanced_dashboard")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "reproduction"))
import reproduce as rp  # noqa: E402  (original pipeline helpers, read-only)

PORT = int(os.environ.get("ENHANCED_PORT", 8051))

# AI report settings (BUG-2 fix) – all can be overridden with environment variables
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_LLM = os.environ.get("REPORT_MODEL", "mistral")                 # the original agent's model
REPORT_TIMEOUT_S = int(os.environ.get("REPORT_TIMEOUT_S", 900))         # TOTAL time limit for one report's LLM call (s)
REPORT_NUM_PREDICT = int(os.environ.get("REPORT_NUM_PREDICT", 1000))    # 0 = no limit (original behaviour)
OLLAMA_CHECK_TIMEOUT_S = int(os.environ.get("OLLAMA_CHECK_TIMEOUT_S", 10))  # health check only
LENGTH_OPTS = [{"label": "~1000 tokens ≈ 750 words (original agent's max_tokens)", "value": 1000},
               {"label": "~600 tokens ≈ 450 words", "value": 600},
               {"label": "~300 tokens ≈ 225 words (fast)", "value": 300},
               {"label": "No limit (original code: max_tokens never passed)", "value": 0}]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger("enhanced")
logging.getLogger("httpx").setLevel(logging.WARNING)

# ------------------------------------------------------------------ palette (validated categorical order)
C = {"rf": "#2a78d6", "ada": "#eb6834", "phys": "#1baf7a", "paper": "#898781",
     "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
     "good": "#0ca30c", "warn": "#fab219", "crit": "#d03b3b", "surface": "#fcfcfb"}
ADA15 = "AdaBoost_sklearn1.5.2_SAMME.R"
MODEL_COLOR = {"RandomForest": C["rf"], "AdaBoost": C["ada"], "RandomForest_HR_respr_only": C["phys"],
               ADA15: "#6250d6"}
MODEL_LABEL = {"RandomForest": "Random Forest", "AdaBoost": "AdaBoost",
               "RandomForest_HR_respr_only": "RF (HR + respr only)",
               ADA15: "AdaBoost (sklearn 1.5.2 / SAMME.R)"}
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def style_fig(fig, height=360, title=None):
    fig.update_layout(template="plotly_white", height=height, font=dict(family=FONT, size=12, color=C["ink2"]),
                      margin=dict(l=50, r=20, t=80 if title else 20, b=40),
                      title=dict(text=title, y=0.97, yanchor="top", x=0.02) if title else None,
                      paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                      hoverlabel=dict(font_family=FONT))
    fig.update_xaxes(gridcolor=C["grid"], linecolor="#c3c2b7")
    fig.update_yaxes(gridcolor=C["grid"], linecolor="#c3c2b7")
    return fig


# ------------------------------------------------------------------ data
DF = pd.read_csv(CSV)
DFC = DF.dropna().copy()
DFC["ID"] = DFC["ID"].astype(int)
PARTICIPANTS = sorted(DFC["ID"].unique())
P_RANGE = DFC.groupby("ID")["time"].agg(["min", "max"])
X_TRAIN, X_TEST, Y_TRAIN, Y_TEST = rp.original_split(DF)


def read_csv_safe(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def pct(v, d=1):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v * 100:.{d}f}%"


# ------------------------------------------------------------------ models (lazy)
_models, _mlock = {}, threading.Lock()


def get_model(name):
    with _mlock:
        if name in _models:
            return _models[name]
        path = os.path.join(MODELS_DIR, f"{name}.joblib")
        if name == "RandomForest_HR_respr_only" and not os.path.exists(path):
            from sklearn.ensemble import RandomForestClassifier
            m = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_TRAIN[["HR", "respr"]], Y_TRAIN)
            os.makedirs(MODELS_DIR, exist_ok=True)
            joblib.dump(m, path, compress=3)
        if not os.path.exists(path):
            return None
        _models[name] = joblib.load(path)
        return _models[name]


def model_features(name):
    return ["HR", "respr"] if name == "RandomForest_HR_respr_only" else ["ID", "HR", "respr", "time"]


# ------------------------------------------------------------------ original agent (imported, unchanged)
_orig = None


def original_module():
    global _orig
    if _orig is None:
        spec = importlib.util.spec_from_file_location("original_dashboard", ORIG_SCRIPT)
        _orig = importlib.util.module_from_spec(spec)
        _dwb, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # keep original repo folder untouched (no __pycache__)
        spec.loader.exec_module(_orig)
        sys.dont_write_bytecode = _dwb
    return _orig


def _same_model(installed, wanted):
    """'mistral' matches 'mistral:latest' (and any tag); a tagged name must match exactly."""
    return installed == wanted or (":" not in wanted and installed.split(":")[0] == wanted)


def ollama_check(llm_model=None):
    """Health check. Returns (ok, message, installed_model_names).

    10 s timeout: on a PC that is short of RAM the Ollama server itself can be swapped out and need a few seconds to
    answer, which a 3 s limit wrongly reported as 'not running'. 'Refused' (not running) and 'slow' are told apart.
    """
    llm_model = llm_model or DEFAULT_LLM
    try:
        import httpx
        import ollama
        names = [m.model for m in ollama.Client(host=OLLAMA_HOST, timeout=OLLAMA_CHECK_TIMEOUT_S).list().models]
    except Exception as e:  # noqa: BLE001
        if isinstance(e, httpx.TimeoutException):
            return False, (f"Ollama at {OLLAMA_HOST} is running but did not answer within {OLLAMA_CHECK_TIMEOUT_S} s "
                           "(busy, or the PC is short of memory). Wait a moment, then click 'Check Ollama again'."), []
        return False, (f"Ollama is not running / not reachable at {OLLAMA_HOST} ({type(e).__name__}). Start it (open "
                       f"the Ollama app, or run: ollama serve), then click 'Check Ollama again'."), []
    if not any(_same_model(n, llm_model) for n in names):
        return False, (f"Ollama is running, but the model '{llm_model}' is not installed → run:  ollama pull {llm_model}"
                       + (f"   (installed: {', '.join(names)})" if names else "")), names
    return True, f"Ollama running at {OLLAMA_HOST} · '{llm_model}' available", names


def ollama_status():
    ok, msg, _ = ollama_check(DEFAULT_LLM)
    return ok, msg


def llm_options(names):
    opts = [{"label": n + ("  (original agent's model)" if _same_model(n, DEFAULT_LLM) else ""), "value": n}
            for n in sorted(names)]
    if not any(_same_model(n, DEFAULT_LLM) for n in names):
        # empty list = Ollama could not be asked, so we don't know whether the model is installed
        opts.insert(0, {"label": f"{DEFAULT_LLM}  ({'not installed' if names else 'Ollama not reachable'})",
                        "value": DEFAULT_LLM})
    return opts


def default_llm_value(names):
    return next((n for n in names if _same_model(n, DEFAULT_LLM)), DEFAULT_LLM)


# ================================================================== UI helpers
def kpi(title, value, sub=None, color=None):
    return dbc.Card(dbc.CardBody([
        html.Div(title, className="kpi-title"),
        html.Div(value, className="kpi-value", style={"color": color} if color else None),
        html.Div(sub, className="kpi-sub") if sub else None,
    ]), className="kpi-card h-100")


def section(title, *children, subtitle=None):
    return html.Div([html.H5(title, className="section-title"),
                     html.P(subtitle, className="section-sub") if subtitle else None, *children],
                    className="section")


def ext_banner():
    return dbc.Alert([html.Strong("Extension – not part of the original paper. "),
                      "These results are our own addition, produced with the same data, preprocessing and model "
                      "settings as the original code."], color="warning", className="ext-banner")


def table(df, id_, style_cond=None, page_size=None):
    extra = {"page_size": page_size} if page_size else {"page_action": "none"}
    return dash_table.DataTable(
        id=id_, data=df.to_dict("records"), columns=[{"name": c, "id": c} for c in df.columns],
        style_table={"overflowX": "auto"}, sort_action="native", **extra,
        style_data={"whiteSpace": "normal", "height": "auto"},
        style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px 10px", "textAlign": "left",
                    "border": "none", "borderBottom": f"1px solid {C['grid']}"},
        style_header={"fontWeight": 600, "backgroundColor": "#f3f2ee", "color": C["ink"]},
        style_data_conditional=style_cond or [])


def metric_cards(row, color):
    items = [("Accuracy", row.get("test_accuracy")), ("Precision", row.get("precision")),
             ("Recall", row.get("recall")), ("F1-score", row.get("f1"))]
    return dbc.Row([dbc.Col(kpi(t, pct(v, 2), color=color), xs=6, md=3, className="mb-2") for t, v in items])


def cm_figure(row, title):
    cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]], dtype=int)
    tot = cm.sum()
    text = [[f"{v:,}<br>({v / tot:.1%})" for v in r] for r in cm]
    fig = go.Figure(go.Heatmap(z=cm, x=["Pred. baseline (0)", "Pred. stress (1)"],
                               y=["Actual baseline (0)", "Actual stress (1)"], text=text,
                               texttemplate="%{text}", colorscale=[[0, "#cde2fb"], [1, "#184f95"]],
                               showscale=False, hovertemplate="%{y} / %{x}: %{z:,}<extra></extra>"))
    fig.update_traces(textfont=dict(color="#ffffff"))
    fig.update_yaxes(autorange="reversed")
    return style_fig(fig, 300, title)


# ================================================================== TAB 1 – Overview
def arch_box(title, lines, cls):
    return html.Div([html.Div(title, className="arch-title"),
                     html.Ul([html.Li(l) for l in lines])], className=f"arch-box {cls}")


def tab_overview():
    per = DFC.groupby("ID")["Label_B"].agg(total="size", stress="sum").reset_index()
    per["baseline"] = per.total - per.stress
    fig = go.Figure()
    fig.add_bar(x=per.ID.astype(str), y=per.baseline, name="Baseline (0)", marker_color=C["rf"],
                hovertemplate="Participant %{x}<br>Baseline: %{y:,}<extra></extra>")
    fig.add_bar(x=per.ID.astype(str), y=per.stress, name="Stress (1)", marker_color=C["ada"],
                hovertemplate="Participant %{x}<br>Stress: %{y:,}<extra></extra>")
    fig.update_layout(barmode="stack", bargap=0.25, xaxis_title="Participant ID", yaxis_title="Samples (1 per second)")
    style_fig(fig, 330)

    arch = html.Div([
        arch_box("Wearable sensor", ["Empatica E4 (PPG)", "Heart rate (HR)", "Respiratory rate (respr)"], "a-input"),
        html.Div("→", className="arch-arrow"),
        arch_box("Agent 1 · Model Agent", ["Clean data (dropna)", "Train RF / AdaBoost",
                                           "Predict stress per sample", "Stress % per participant"], "a-agent"),
        html.Div("→", className="arch-arrow"),
        arch_box("Dynamic threshold", ["Baseline = predicted stress %", "in first third of signal",
                                       "Abnormal if overall % > baseline"], "a-decision"),
        html.Div("→", className="arch-arrow"),
        arch_box("Agent 2 · Clinical Summary Agent", ["Prompt → Mistral (Ollama, local)",
                                                       "~1000-word clinical report", "PDF via ReportLab"], "a-agent2"),
    ], className="arch-flow")

    return html.Div([
        section("Project", html.P([
            "Reproduction and extension of ", html.Em("“Agentic AI System for Stress Monitoring: A Multi-agent "
                                                      "Healthcare Crew”"),
            " (Iqbal, Curry & Ullah, Int. J. Computational Intelligence Systems, 2026). A Model Agent classifies "
            "stress from wearable heart-rate and respiration signals and, when a participant's stress exceeds a "
            "personalised dynamic threshold, autonomously triggers a Clinical Summary Agent that writes a PDF report "
            "with a local LLM."])),
        dbc.Row([
            dbc.Col(kpi("Participants", f"{len(PARTICIPANTS)}", "IDs 2–35 (paper: 35)"), md=3, xs=6, className="mb-2"),
            dbc.Col(kpi("Samples", f"{len(DFC):,}", f"≈ {len(DFC) / len(PARTICIPANTS):,.0f} per participant"),
                    md=3, xs=6, className="mb-2"),
            dbc.Col(kpi("Stress share", pct(DFC.Label_B.mean()), "Label_B = 1"), md=3, xs=6, className="mb-2"),
            dbc.Col(kpi("Model features", "ID · HR · respr · time", "as in the original code"), md=3, xs=6,
                    className="mb-2"),
        ]),
        section("Multi-agent architecture", arch,
                subtitle="If the threshold is not exceeded, no report is generated (a manual report button exists)."),
        section("Dataset – samples per participant", dcc.Graph(figure=fig, config={"displaylogo": False}),
                subtitle="Stress-Predict dataset, Empatica E4, 1 Hz. Stroop, TSST and hyperventilation tasks with "
                         "rest periods."),
    ])


# ================================================================== TAB 2 – Paper results
def tab_paper():
    paper = read_csv_safe("paper_results.csv")
    t2 = pd.DataFrame([
        {"Classifier": "Random Forest", "Training score": "99%", "Testing score": "97%",
         "Normal participants": "2, 6, 8, 13, 16, 17, 19, 22, 23, 27, 28, 29, 30, 31, 32, 35 (16)",
         "Abnormal participants": "3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 18, 20, 21, 24, 25, 26, 33, 34 (18)"},
        {"Classifier": "AdaBoost", "Training score": "90%", "Testing score": "82%",
         "Normal participants": "2, 3, 4, 9, 12, 13, 14, 16–32, 34, 35 (26)",
         "Abnormal participants": "5, 6, 7, 8, 10, 11, 15, 33 (8)"}])
    mets = ["train_accuracy", "test_accuracy", "precision", "recall", "f1"]
    names = ["Training acc.", "Test acc.", "Precision", "Recall", "F1"]
    fig = go.Figure()
    for model, col in [("RandomForest", C["rf"]), ("AdaBoost", C["ada"])]:
        vals = [paper[(paper.model == model) & (paper.metric == m)].value.iloc[0] * 100
                if len(paper[(paper.model == model) & (paper.metric == m)].value.dropna()) else None for m in mets]
        fig.add_bar(x=names, y=vals, name=MODEL_LABEL[model], marker_color=col,
                    text=[f"{v:.0f}%" if v is not None else "n/r" for v in vals], textposition="outside",
                    hovertemplate="%{x}: %{y:.0f}%<extra>" + MODEL_LABEL[model] + "</extra>")
    fig.update_layout(barmode="group", bargap=0.3, yaxis=dict(range=[0, 110], title="%"))
    style_fig(fig, 340)
    disp = paper.copy()
    disp["value"] = disp.apply(lambda r: "not reported" if pd.isna(r.value) else
                               (f"{r.value * 100:.1f}%" if r.metric not in ("n_abnormal", "n_normal") else
                                f"{int(r.value)}"), axis=1)
    return html.Div([
        dbc.Alert("Numbers on this tab are copied exactly from the paper. n/r = not reported.", color="secondary"),
        section("Table 2 – Performance summary and participant patterns", table(t2, "paper-t2")),
        section("Reported metrics", dcc.Graph(figure=fig, config={"displaylogo": False}),
                subtitle="Sect. 5.1: RF “achieved an average score of 97% across all the performance metrics (accuracy, "
                         "precision, recall and F1)”. AdaBoost only has training/testing scores."),
        section("All reported values (with source)", table(disp, "paper-all")),
        section("Hyperparameters stated in the paper", html.Ul([
            html.Li("Random Forest: n_estimators = 100, random_state = 42"),
            html.Li("AdaBoost: n_estimators = 50,000 (as printed), random_state = 42"),
            html.Li("Train/test split, preprocessing details and normalisation: not specified in the paper")])),
    ])


# ================================================================== TAB 3 – Reproduced
def tab_reproduced():
    rep = read_csv_safe("reproduced_results.csv")
    pp = read_csv_safe("per_participant_results.csv")
    if rep.empty:
        return dbc.Alert("No reproduced results yet – run: python reproduction/reproduce.py", color="danger")
    blocks = []
    for _, r in rep.iterrows():
        col = MODEL_COLOR.get(r.model, C["rf"])
        blocks.append(section(
            f"{MODEL_LABEL.get(r.model, r.model)}  ·  {r.source}",
            metric_cards(r, col),
            dbc.Row([
                dbc.Col(dcc.Graph(figure=cm_figure(r, f"Confusion matrix – test set (n={int(r.n_test):,})"),
                                  config={"displaylogo": False}), md=6),
                dbc.Col(html.Div([
                    html.Table([html.Tbody([
                        html.Tr([html.Td("Training accuracy"), html.Td(pct(r.train_accuracy, 2))]),
                        html.Tr([html.Td("Test accuracy"), html.Td(pct(r.test_accuracy, 2))]),
                        html.Tr([html.Td("Macro F1 / Weighted F1"), html.Td(f"{pct(r.f1_macro, 2)} / {pct(r.f1_weighted, 2)}")]),
                        html.Tr([html.Td("ROC-AUC (not in paper)"), html.Td(f"{r.roc_auc_not_in_paper:.4f}")]),
                        html.Tr([html.Td("Train / test samples"), html.Td(f"{int(r.n_train):,} / {int(r.n_test):,}")]),
                        html.Tr([html.Td("Estimators fitted"), html.Td(f"{int(r.n_estimators_fitted):,}")]),
                        html.Tr([html.Td("Fit time"), html.Td(f"{r.fit_seconds:,.0f} s")]),
                        html.Tr([html.Td("Abnormal participants"), html.Td(f"{int(r.n_abnormal)} / {int(r.n_participants)}: {r.abnormal_ids}")]),
                        html.Tr([html.Td("Agreement with Table 2"), html.Td(r.pattern_agreement_with_paper)]),
                    ])], className="kv-table")]), md=6),
            ])))
    # model comparison
    mets = ["test_accuracy", "precision", "recall", "f1"]
    names = ["Accuracy", "Precision", "Recall", "F1"]
    fig = go.Figure()
    for _, r in rep.iterrows():
        fig.add_bar(x=names, y=[r[m] * 100 for m in mets], name=MODEL_LABEL.get(r.model, r.model),
                    marker_color=MODEL_COLOR.get(r.model), text=[f"{r[m] * 100:.1f}" for m in mets],
                    textposition="outside", hovertemplate="%{x}: %{y:.2f}%<extra>%{fullData.name}</extra>")
    fig.update_layout(barmode="group", bargap=0.3, yaxis=dict(range=[0, 110], title="%"))
    style_fig(fig, 320)
    ppt = pd.DataFrame()
    if not pp.empty:
        ppt = pp[["model", "participant", "test_total", "test_stressed_actual", "accuracy", "f1",
                  "stress_percentage", "dynamic_threshold", "abnormal_reproduced", "abnormal_paper"]].copy()
        for c in ["accuracy", "f1"]:
            ppt[c] = (ppt[c] * 100).round(2)
        for c in ["stress_percentage", "dynamic_threshold"]:
            ppt[c] = ppt[c].round(2)
        ppt["abnormal_reproduced"] = ppt.abnormal_reproduced.map({True: "abnormal", False: "normal"})
        ppt["abnormal_paper"] = ppt.abnormal_paper.map({True: "abnormal", False: "normal"})
    sc = read_csv_safe("split_check_vs_reports.csv")
    split_msg = (f"Per-participant test-set sizes match the authors' own PDF reports for "
                 f"{int(sc.counts_match.sum())}/{len(sc)} report(s) → the original 80/20 split "
                 f"(random_state=42) is reproduced exactly.") if not sc.empty else ""
    return html.Div([
        dbc.Alert([html.Strong("Exact original pipeline. "), "Features ID, HR, respr, time; dropna; "
                   "train_test_split(test_size=0.2, random_state=42). ", split_msg], color="info"),
        section("Model comparison (test set)", dcc.Graph(figure=fig, config={"displaylogo": False})),
        *blocks,
        *investigation_block(),
        section("Per-participant results (dashboard 'Test Model' logic for every participant)",
                table(ppt, "pp-table", page_size=12,
                      style_cond=[{"if": {"filter_query": "{abnormal_reproduced} != {abnormal_paper}"},
                                   "backgroundColor": "#fdecea"}]) if not ppt.empty else html.Div(),
                subtitle="Rows highlighted in red disagree with the paper's Table 2."),
    ])


def investigation_block():
    inv = read_csv_safe("investigation_sklearn152.csv")
    if inv.empty or not (inv.model == "AdaBoost").any():
        return []
    r = inv[inv.model == "AdaBoost"].iloc[0]
    return [section(
        "AdaBoost – library-version investigation (scikit-learn 1.5.2, default algorithm SAMME.R)",
        metric_cards(r, MODEL_COLOR[ADA15]),
        html.Table([html.Tbody([
            html.Tr([html.Td("Training accuracy"), html.Td(f"{pct(r.train_accuracy, 2)}  (paper: 90%)")]),
            html.Tr([html.Td("Test accuracy"), html.Td(f"{pct(r.test_accuracy, 2)}  (paper: 82%)")]),
            html.Tr([html.Td("Abnormal participants"), html.Td(f"{int(r.n_abnormal)}: {r.abnormal_ids}")]),
            html.Tr([html.Td("Agreement with Table 2"), html.Td(r.pattern_agreement_with_paper)]),
        ])], className="kv-table"),
        subtitle="Same data, split, features and settings; only the scikit-learn version differs. This reproduces the "
                 "authors' AdaBoost (training score and every normal/abnormal decision). The saved AdaBoost model used "
                 "for live prediction and CV is the sklearn 1.6.1 (SAMME) one from our pinned environment.")]


# ================================================================== TAB 4 – Paper vs Reproduced
def tab_compare():
    comp = read_csv_safe("comparison_table.csv")
    pp = read_csv_safe("pattern_comparison.csv")
    if comp.empty:
        return dbc.Alert("Run: python reproduction/compare.py", color="danger")
    perc = {"train_accuracy", "test_accuracy", "precision", "recall", "f1", "abnormal_share"}
    t = comp.copy()
    t["Paper"] = t.apply(lambda r: "n/r" if pd.isna(r.paper) else (f"{r.paper * 100:.1f}%" if r.metric in perc else f"{r.paper:.0f}"), axis=1)
    t["Reproduced"] = t.apply(lambda r: "pending" if pd.isna(r.reproduced) else (f"{r.reproduced * 100:.2f}%" if r.metric in perc else f"{r.reproduced:.0f}"), axis=1)
    t["Difference"] = t.apply(lambda r: "–" if pd.isna(r.difference) else (f"{r.difference * 100:+.2f} pp" if r.metric in perc else f"{r.difference:+.0f}"), axis=1)
    t["absdiff"] = t.apply(lambda r: abs(r.difference * 100) if r.metric in perc and pd.notna(r.difference) else (abs(r.difference) if pd.notna(r.difference) else -1), axis=1)
    t["model"] = t.model.map(lambda m: MODEL_LABEL.get(m, m))
    t = t.rename(columns={"model": "Model", "metric_name": "Metric"})[["Model", "Metric", "Paper", "Reproduced", "Difference", "absdiff"]]
    cond = [{"if": {"filter_query": "{absdiff} >= 5", "column_id": "Difference"}, "backgroundColor": "#fbe0e0", "fontWeight": 600},
            {"if": {"filter_query": "{absdiff} >= 1 && {absdiff} < 5", "column_id": "Difference"}, "backgroundColor": "#fff3cd"},
            {"if": {"filter_query": "{absdiff} >= 0 && {absdiff} < 1", "column_id": "Difference"}, "backgroundColor": "#e3f4e3"}]
    tbl = dash_table.DataTable(
        data=t.to_dict("records"), columns=[{"name": c, "id": c} for c in t.columns if c != "absdiff"],
        style_cell={"fontFamily": FONT, "fontSize": 13, "padding": "6px 10px", "border": "none",
                    "borderBottom": f"1px solid {C['grid']}", "textAlign": "left"},
        style_header={"fontWeight": 600, "backgroundColor": "#f3f2ee"}, style_data_conditional=cond)

    graphs = []
    mets = ["train_accuracy", "test_accuracy", "precision", "recall", "f1"]
    names = ["Training acc.", "Test acc.", "Precision", "Recall", "F1"]
    cmp_models = [m for m in ["RandomForest", "AdaBoost", ADA15] if (comp.model == m).any()]
    for model in cmp_models:
        c = comp[comp.model == model].set_index("metric").reindex(mets)
        fig = go.Figure()
        fig.add_bar(x=names, y=c.paper * 100, name="Paper", marker_color=C["paper"],
                    text=[f"{v:.1f}" if pd.notna(v) else "n/r" for v in c.paper * 100], textposition="outside",
                    hovertemplate="%{x}: %{y:.2f}%<extra>Paper</extra>")
        fig.add_bar(x=names, y=c.reproduced * 100, name="Reproduced", marker_color=MODEL_COLOR[model],
                    text=[f"{v:.1f}" if pd.notna(v) else "pending" for v in c.reproduced * 100], textposition="outside",
                    hovertemplate="%{x}: %{y:.2f}%<extra>Reproduced</extra>")
        fig.update_layout(barmode="group", bargap=0.3, yaxis=dict(range=[0, 112], title="%"))
        graphs.append(dbc.Col(dcc.Graph(figure=style_fig(fig, 330, MODEL_LABEL[model]),
                                        config={"displaylogo": False}), md=12 // len(cmp_models)))
    margin_graphs = []
    if not pp.empty:
        for model, g in pp.groupby("model"):
            g = g.sort_values("participant")
            colors = [C["good"] if a else C["crit"] for a in g.agrees_with_paper]
            fig = go.Figure(go.Bar(
                x=g.participant.astype(str), y=g.margin, marker_color=colors,
                customdata=np.stack([g.abnormal_paper.map({True: "abnormal", False: "normal"}),
                                     g.abnormal_reproduced.map({True: "abnormal", False: "normal"}),
                                     g.stress_percentage.round(2), g.dynamic_threshold.round(2)], axis=1),
                hovertemplate="Participant %{x}<br>stress %{customdata[2]}% vs threshold %{customdata[3]}%"
                              "<br>margin %{y:.2f} pp<br>paper: %{customdata[0]} · reproduced: %{customdata[1]}"
                              "<extra></extra>"))
            fig.add_hline(y=0, line_color=C["ink2"], line_width=1)
            fig.update_layout(xaxis_title="Participant", yaxis_title="stress % − threshold (pp)")
            agree = int(g.agrees_with_paper.sum())
            margin_graphs.append(section(
                f"{MODEL_LABEL[model]}: normal/abnormal decision vs Table 2 – {agree}/{len(g)} agree",
                dcc.Graph(figure=style_fig(fig, 300), config={"displaylogo": False}),
                subtitle="Bar > 0 → abnormal (report triggered). Green ✓ = same decision as the paper, red ✗ = "
                         "different. " + ("Disagreements sit very close to 0, where 1–2 changed predictions flip the decision."
                         if (g[~g.agrees_with_paper].margin.abs() < 1).all() else
                         "Disagreements are large here: the sklearn version changes the model itself (see note above).")))
    version_note = dbc.Alert([html.Strong("Why two AdaBoost rows? "),
        "AdaBoost is not in the original repository; it was added from the paper (n_estimators=50,000, random_state=42). "
        "scikit-learn 1.6 changed AdaBoost's default algorithm from SAMME.R to SAMME. Our pinned environment (1.6.1) gives "
        "the first row. Re-running the identical pipeline with scikit-learn 1.5.2 (default SAMME.R) reproduces the paper's "
        "training score (90%) and ALL 34 normal/abnormal decisions of Table 2, so the authors most likely used sklearn ≤ 1.5."],
        color="info")
    return html.Div([
        version_note,
        section("Side-by-side table", tbl,
                subtitle="Difference colouring: green < 1 pp · amber 1–5 pp · red ≥ 5 pp. "
                         "See docs/03_reproduction_report.md for the explanation of every difference."),
        section("Paper vs Reproduced – grouped bars", dbc.Row(graphs)),
        *margin_graphs,
    ])


# ================================================================== TAB 5 – CV
def tab_cv():
    cvs = read_csv_safe("cv_results.csv")
    folds = read_csv_safe("cv_folds.csv")
    rep = read_csv_safe("reproduced_results.csv")
    if cvs.empty:
        return html.Div([ext_banner(), dbc.Alert("Run: python extensions/cross_validation.py", color="danger")])
    scheme_names = {"stratified_k5": "Stratified 5-fold", "stratified_k10": "Stratified 10-fold",
                    "group_k5": "GroupKFold (by participant, k=5)"}
    disp = cvs.copy()
    disp["Scheme"] = disp.scheme.map(scheme_names)
    disp["Model"] = disp.model.map(lambda m: MODEL_LABEL.get(m, m))
    disp["Folds"] = disp.folds_done.astype(str) + "/" + disp.folds_expected.astype(str)
    disp = disp[["Model", "Scheme", "Folds", "accuracy", "precision", "recall", "f1"]].rename(
        columns={"accuracy": "Accuracy % (mean ± std)", "precision": "Precision %", "recall": "Recall %", "f1": "F1 %"})

    # hold-out vs CV bar (accuracy)
    fig = go.Figure()
    order = ["holdout", "stratified_k5", "stratified_k10", "group_k5"]
    xnames = ["Original 80/20 hold-out", "Stratified 5-fold", "Stratified 10-fold", "GroupKFold (new people)"]
    for model in ["RandomForest", "AdaBoost", "RandomForest_HR_respr_only"]:
        y, e = [], []
        for s in order:
            if s == "holdout":
                r = rep[rep.model == model]
                y.append(r.test_accuracy.iloc[0] * 100 if len(r) else None)
                e.append(0)
            else:
                r = cvs[(cvs.model == model) & (cvs.scheme == s)]
                y.append(r.accuracy_mean.iloc[0] * 100 if len(r) else None)
                e.append(r.accuracy_std.iloc[0] * 100 if len(r) and pd.notna(r.accuracy_std.iloc[0]) else 0)
        if all(v is None for v in y):
            continue
        fig.add_bar(x=xnames, y=y, name=MODEL_LABEL[model], marker_color=MODEL_COLOR[model],
                    error_y=dict(type="data", array=e, color=C["ink2"], thickness=1.2),
                    text=[f"{v:.1f}" if v is not None else "" for v in y], textposition="outside",
                    hovertemplate="%{x}: %{y:.2f}%<extra>%{fullData.name}</extra>")
    fig.add_hline(y=DFC.Label_B.eq(0).mean() * 100, line_dash="dot", line_color=C["muted"],
                  annotation_text="majority class: always predict 'baseline' = 67.3%",
                  annotation_position="top right", annotation_font_color=C["ink2"])
    if not ((cvs.model == "AdaBoost") & (cvs.scheme == "stratified_k10")).any():
        fig.add_annotation(x="Stratified 10-fold", y=6, text="AdaBoost<br>skipped<br>(compute cost)",
                           showarrow=False, font=dict(size=10, color=C["muted"]))
    fig.update_layout(barmode="group", bargap=0.25, yaxis=dict(range=[0, 112], title="Accuracy %"))
    style_fig(fig, 380)

    return html.Div([
        ext_banner(),
        section("Hold-out vs cross-validation (accuracy, mean ± std)", dcc.Graph(figure=fig, config={"displaylogo": False}),
                subtitle="Sample-wise CV agrees with the original hold-out (very stable, tiny std). Subject-wise "
                         "GroupKFold – testing on participants never seen in training – collapses to around or below the "
                         "majority-class line: the high scores rely on the same participants/time windows being in both "
                         "train and test (ID and time features + random sample-wise split)."),
        section("Summary table", table(disp, "cv-table")),
        section("Fold-level distribution",
                dbc.Row([dbc.Col(dcc.Dropdown(id="cv-scheme", value="stratified_k10", clearable=False,
                                              options=[{"label": v, "value": k} for k, v in scheme_names.items()]), md=4),
                         dbc.Col(dcc.Dropdown(id="cv-metric", value="accuracy", clearable=False,
                                              options=[{"label": m.capitalize(), "value": m}
                                                       for m in ["accuracy", "precision", "recall", "f1"]]), md=3)],
                        className="mb-2"),
                dcc.Graph(id="cv-box", config={"displaylogo": False}),
                subtitle="Each dot = one fold. Box = interquartile range; line = median."),
        section("Why GroupKFold matters", html.Ul([
            html.Li("A random sample-wise split puts neighbouring seconds of the same recording into both train and "
                    "test sets, so the test set is not truly unseen."),
            html.Li("The original features include participant ID and the Unix timestamp. Together they tell the model "
                    "'who' and 'when' – the stress tasks happen at fixed times – instead of 'how stressed'."),
            html.Li("GroupKFold keeps every participant entirely in train or entirely in test. This is the realistic "
                    "setting for monitoring a new patient, and shows how well the model would generalise."),
        ])),
    ])


# ================================================================== TAB 6 – Live prediction
def tab_live():
    model_opts = [{"label": "Random Forest (original code)", "value": "RandomForest"},
                  {"label": "AdaBoost (added from paper)", "value": "AdaBoost",
                   "disabled": not os.path.exists(os.path.join(MODELS_DIR, "AdaBoost.joblib"))},
                  {"label": "RF – HR + respr only (extension)", "value": "RandomForest_HR_respr_only"}]
    ok, msg, names = ollama_check()
    last = _jobs.get(_last_job["id"]) if _last_job["id"] else None
    running = bool(last and last["state"] == "running")
    return html.Div([
        dbc.Alert([html.Strong("Note: "), "the original models use 4 features – participant ID, HR, respr and the "
                   "timestamp. For a manual prediction you therefore also choose a participant and a moment in their "
                   "session. The 'HR + respr only' model (our extension) needs only the two physiological signals."],
                  color="secondary"),
        dbc.Row([dbc.Col(html.Label("Model"), md=2),
                 dbc.Col(dcc.Dropdown(id="live-model", options=model_opts, value="RandomForest", clearable=False), md=5)],
                className="mb-3 align-items-center"),
        dbc.Tabs([
            dbc.Tab(label="Single reading", tab_id="single", children=html.Div([
                dbc.Row([
                    # BUG-1 fix: debounce -> predict on Enter/blur, not on every keystroke
                    dbc.Col([html.Label("Heart rate (bpm)"),
                             dbc.Input(id="in-hr", type="number", value=85, min=30, max=220, step=0.1,
                                       debounce=True)], md=3),
                    dbc.Col([html.Label("Respiratory rate (breaths/min)"),
                             dbc.Input(id="in-rr", type="number", value=13, min=2, max=40, step=0.1,
                                       debounce=True)], md=3),
                    dbc.Col([html.Label("Participant ID"),
                             dcc.Dropdown(id="in-pid", options=[{"label": str(p), "value": p} for p in PARTICIPANTS],
                                          value=PARTICIPANTS[0], clearable=False)], md=2),
                    dbc.Col([html.Label("Minute into session"),
                             dcc.Slider(id="in-min", min=0, max=60, step=0.5, value=10,
                                        marks={i: str(i) for i in range(0, 61, 10)},
                                        tooltip={"placement": "bottom"})], md=4),
                ], className="mb-3"),
                html.Div(id="reading-note", className="mb-2"),
                dbc.Button("Predict", id="btn-predict", color="primary", className="me-2"),
                dbc.Button("Load a random real test sample", id="btn-sample", color="secondary", outline=True),
                html.Div(id="single-out", className="mt-3"),
            ], className="pt-3")),
            dbc.Tab(label="Upload CSV (participant recording)", tab_id="csv", children=html.Div([
                dcc.Upload(id="live-upload", children=html.Div(["Drag & drop or ", html.A("select a CSV"),
                                                                " – columns ID, HR, respr, time (Label_B optional)"]),
                           className="upload-box", multiple=False),
                dbc.Row([dbc.Col(dbc.Button("Use built-in test-set data of participant →", id="btn-use-test",
                                            color="secondary", outline=True, size="sm"), width="auto"),
                         dbc.Col(dcc.Dropdown(id="test-pid", options=[{"label": str(p), "value": p} for p in PARTICIPANTS],
                                              value=5, clearable=False, style={"width": "110px"}), width="auto"),
                         dbc.Col(html.Small("(changing the participant or the model re-analyses automatically)",
                                            className="text-muted"), width="auto")],
                        className="mt-2 g-2 align-items-center"),
                dbc.Checklist(id="auto-report", options=[{"label": " Auto-generate AI clinical report when abnormal "
                                                                   "(original agent behaviour)", "value": "auto"}],
                              value=[], switch=True, className="mt-3"),
                html.Div(id="csv-out", className="mt-3"),
            ], className="pt-3")),
        ], id="live-tabs", active_tab="single"),
        html.Hr(),
        section("AI clinical report (Clinical Summary Agent – original code, Mistral via Ollama)",
                dbc.Alert(msg, color="success" if ok else "warning", id="ollama-msg"),
                dbc.Row([
                    dbc.Col([html.Label("LLM model"),
                             dcc.Dropdown(id="llm-model", options=llm_options(names), value=default_llm_value(names),
                                          clearable=False)], md=3),
                    dbc.Col([html.Label("Max report length"),
                             dcc.Dropdown(id="llm-length", options=LENGTH_OPTS, value=REPORT_NUM_PREDICT,
                                          clearable=False)], md=5),
                    dbc.Col([html.Label("Timeout (s)"),
                             dbc.Input(id="llm-timeout", type="number", value=REPORT_TIMEOUT_S, min=30, max=7200,
                                       step=30)], md=2),
                    dbc.Col(dbc.Button("Check Ollama again", id="btn-ollama-check", color="secondary", outline=True,
                                       size="sm"), md=2, className="align-self-end"),
                ], className="mb-3 g-2"),
                dbc.Button("Generate AI clinical report for the analysed participant", id="btn-report",
                           color="dark", disabled=running),
                html.Div(id="report-out", className="mt-3"),
                dcc.Interval(id="report-poll", interval=1500, disabled=not running),
                dcc.Store(id="report-job", data=_last_job["id"]),   # re-attach to a running/finished job after tab switch
                dcc.Download(id="report-dl")),
        dcc.Store(id="analysis-store"),
    ])


def tab_content(tab):
    return {"overview": tab_overview, "paper": tab_paper, "repro": tab_reproduced, "compare": tab_compare,
            "cv": tab_cv, "live": tab_live}[tab]()


# ================================================================== app + layout
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
           assets_folder=os.path.join(ROOT, "assets_enhanced"), title="Stress Monitoring – Enhanced",
           suppress_callback_exceptions=True)

app.layout = html.Div([
    dcc.Location(id="url"),
    html.Header(dbc.Container([
        html.Div([
            html.Div([html.Div("Agentic AI Stress Monitoring", className="brand"),
                      html.Div("Multi-agent Healthcare Crew · reproduction & extension", className="brand-sub")]),
            html.Span("Enhanced Version (Our Contribution)", className="badge-contrib"),
        ], className="d-flex justify-content-between align-items-center flex-wrap gap-2"),
    ], fluid="lg"), className="app-header"),
    dbc.Container([
        dbc.Tabs([
            dbc.Tab(label="Overview", tab_id="overview"),
            dbc.Tab(label="Original Paper Results", tab_id="paper"),
            dbc.Tab(label="Reproduced Results", tab_id="repro"),
            dbc.Tab(label="Paper vs Reproduced", tab_id="compare"),
            dbc.Tab(label="Cross-Validation (Extension)", tab_id="cv"),
            dbc.Tab(label="Live Prediction", tab_id="live"),
        ], id="tabs", active_tab="overview", className="main-tabs"),
        dcc.Loading(html.Div(id="tab-content", className="pt-3 pb-5"), type="circle"),
    ], fluid="lg"),
    html.Footer(dbc.Container("Original paper: Iqbal, Curry & Ullah (2026), IJCIS 19:95 · original code: "
                              "github.com/italha-d/StressAgenticCrew · original dashboard runs separately on port 8050",
                              fluid="lg"), className="app-footer"),
])


@app.callback(Output("tab-content", "children"), Input("tabs", "active_tab"))
def render_tab(tab):
    return tab_content(tab)


@app.callback(Output("tabs", "active_tab"), Input("url", "search"), prevent_initial_call=False)
def tab_from_url(search):
    """Deep links, e.g. http://127.0.0.1:8051/?tab=cv"""
    from urllib.parse import parse_qs
    tab = parse_qs((search or "").lstrip("?")).get("tab", [None])[0]
    return tab if tab in ("overview", "paper", "repro", "compare", "cv", "live") else no_update


@app.callback(Output("cv-box", "figure"), Input("cv-scheme", "value"), Input("cv-metric", "value"))
def cv_box(scheme, metric):
    folds = read_csv_safe("cv_folds.csv")
    fig = go.Figure()
    g = folds[folds.scheme == scheme] if not folds.empty else folds
    for model in ["RandomForest", "AdaBoost", "RandomForest_HR_respr_only"]:
        d = g[g.model == model] if not g.empty else g
        if d.empty:
            continue
        fig.add_box(y=d[metric] * 100, name=MODEL_LABEL[model], marker_color=MODEL_COLOR[model],
                    boxpoints="all", jitter=0.4, pointpos=0, line_width=1.5,
                    customdata=d.fold, hovertemplate="fold %{customdata}: %{y:.2f}%<extra>%{fullData.name}</extra>")
    fig.update_layout(yaxis_title=f"{metric.capitalize()} %", showlegend=False)
    return style_fig(fig, 360)


# ---------------------------------------------------------------- single prediction
# BUG-1 fix (see docs/fixes_log.md #6). Before: participant / minute / model / HR / respr were only `State`s of the
# Predict button, so changing the participant changed nothing on screen ("participant 2" = default stayed), and HR/respr
# never came from the chosen participant. Now (a) choosing a participant or minute fills HR/respr with that participant's
# REAL reading from the dataset, and (b) every input is an `Input` of predict_single, so the result updates immediately.
def load_sample(n=None):
    """Random real row of the original 20 % test set -> (HR, respr, participant, minute, note)."""
    i = np.random.default_rng().integers(len(X_TEST))
    row = X_TEST.iloc[i]
    pid = int(row.ID)
    minute = round((row.time - P_RANGE.loc[pid, "min"]) / 60 * 2) / 2
    actual = int(Y_TEST.iloc[i])
    note = dbc.Alert(f"Loaded test-set sample #{X_TEST.index[i]} (participant {pid}, minute {minute}) – actual label: "
                     f"{'STRESS (1)' if actual else 'BASELINE (0)'}. The prediction below updates automatically.",
                     color="light", className="py-2 mb-0")
    return float(row.HR), round(float(row.respr), 2), pid, minute, note


def reading_at(pid, minute):
    """The participant's real dataset row closest to `minute` minutes after their first sample."""
    d = DFC[DFC.ID == int(pid)]
    t = P_RANGE.loc[int(pid), "min"] + float(minute or 0) * 60
    return d.loc[(d.time - t).abs().idxmin()]


def predict_reading(model_name, hr, rr, pid, minute):
    """One prediction with the selected saved model. Confidence comes from that model's predict_proba."""
    m = get_model(model_name)
    t = P_RANGE.loc[int(pid), "min"] + (minute or 0) * 60
    X = pd.DataFrame([{"ID": float(pid), "HR": float(hr), "respr": float(rr), "time": float(t)}])[model_features(model_name)]
    p = float(m.predict_proba(X)[0, 1])
    stress = p >= 0.5
    return {"features": X.iloc[0].to_dict(), "p_stress": p, "stress": stress, "label": int(stress),
            "confidence": p if stress else 1 - p}


@app.callback(Output("in-hr", "value"), Output("in-rr", "value"), Output("in-pid", "value"), Output("in-min", "value"),
              Output("reading-note", "children"),
              Input("btn-sample", "n_clicks"), Input("in-pid", "value"), Input("in-min", "value"))
def fill_reading(n, pid, minute):
    if ctx.triggered_id == "btn-sample":
        return load_sample(n)
    if pid is None:
        return no_update, no_update, no_update, no_update, no_update
    row = reading_at(pid, minute)
    note = dbc.Alert([f"HR {row.HR:g} bpm and respr {row.respr:.2f}/min are participant {int(pid)}'s real reading at "
                      f"minute {minute} (actual label: {'STRESS (1)' if int(row.Label_B) else 'BASELINE (0)'}). ",
                      html.Em("You can overwrite them with manual values (press Enter).")],
                     color="light", className="py-2 mb-0")
    return float(row.HR), round(float(row.respr), 2), no_update, no_update, note


@app.callback(Output("single-out", "children"), Input("btn-predict", "n_clicks"),
              Input("live-model", "value"), Input("in-hr", "value"), Input("in-rr", "value"),
              Input("in-pid", "value"), Input("in-min", "value"))
def predict_single(n, model_name, hr, rr, pid, minute):
    if hr is None or rr is None or pid is None:
        return dbc.Alert("Please enter heart rate, respiratory rate and participant.", color="danger")
    m = get_model(model_name)
    if m is None:
        return dbc.Alert(f"Model {model_name} not available yet – run reproduction/reproduce.py.", color="danger")
    pid = int(pid)
    r = predict_reading(model_name, hr, rr, pid, minute)
    p, stress, conf = r["p_stress"], r["stress"], r["confidence"]
    color = C["crit"] if stress else C["good"]
    gauge = go.Figure(go.Indicator(mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 34}},
                                   title={"text": "P(stress)"},
                                   gauge={"axis": {"range": [0, 100]}, "bar": {"color": color, "thickness": 0.3},
                                          "threshold": {"line": {"color": C["ink2"], "width": 2}, "value": 50},
                                          "bgcolor": "#f3f2ee"}))
    style_fig(gauge, 230)
    return dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div("Prediction", className="kpi-title"),
            html.Div(("⚠ STRESS" if stress else "✓ BASELINE / NO STRESS"), className="kpi-value",
                     style={"color": color}),
            html.Div(f"Participant {pid} · minute {minute}", className="kpi-sub", id="single-pid",
                     style={"fontWeight": 600}),
            html.Div(f"Confidence {conf * 100:.1f}%  (predict_proba)  ·  model: {MODEL_LABEL[model_name]}",
                     className="kpi-sub"),
            html.Div(f"Input: HR {hr} bpm, respr {rr}/min" +
                     (" – this model uses only HR + respr, so the participant/minute do not change its output"
                      if model_name.endswith("only") else f", participant {pid}, minute {minute}"),
                     className="kpi-sub"),
        ]), className="kpi-card h-100"), md=5),
        dbc.Col(dcc.Graph(figure=gauge, config={"displaylogo": False}), md=7),
    ])


# ---------------------------------------------------------------- CSV analysis
def analyse_df(df, model_name):
    """Predict every row and apply the ORIGINAL per-participant dynamic-threshold logic."""
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
    m = get_model(model_name)
    if m is None:
        raise RuntimeError(f"Model {model_name} not available yet")
    df = df.dropna(subset=["HR", "respr"]).copy()
    need = model_features(model_name)
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"CSV is missing column(s): {miss}")
    df["Predicted_Label"] = m.predict(df[need])
    df["Proba_Stress"] = m.predict_proba(df[need])[:, 1]
    has_label = "Label_B" in df.columns
    if has_label:
        df["Actual_Label"] = df["Label_B"].astype(int)
    if "time" not in df.columns:
        df["time"] = np.arange(len(df))
    if "ID" not in df.columns:
        df["ID"] = 0
    out = []
    for pid, d in df.groupby("ID"):
        sp, thr, ab = rp.participant_threshold(d)
        r = {"participant": int(pid), "n": len(d), "stress_percentage": sp, "dynamic_threshold": thr, "abnormal": bool(ab)}
        if has_label:
            r["accuracy"] = accuracy_score(d.Actual_Label, d.Predicted_Label)
            r["report"] = classification_report(d.Actual_Label, d.Predicted_Label, zero_division=0)
            r["cm"] = confusion_matrix(d.Actual_Label, d.Predicted_Label, labels=[0, 1]).tolist()
            r["stressed_actual"] = int(d.Actual_Label.sum())
        out.append(r)
    return df, out


def render_analysis(df, summary, model_name, source):
    first = summary[0]
    d = df[df.ID == first["participant"]].sort_values("time")
    tmin = (d.time - d.time.min()) / 60
    fig = go.Figure()
    for lab, col, name in [(0, C["rf"], "Predicted baseline"), (1, C["crit"], "Predicted stress")]:
        s = d.Predicted_Label == lab
        fig.add_scatter(x=tmin[s], y=d.HR[s], mode="markers", name=name, marker=dict(color=col, size=6, opacity=.75),
                        hovertemplate="min %{x:.1f}<br>HR %{y}<extra>" + name + "</extra>")
    n3 = len(d) // 3
    if n3:
        fig.add_vrect(x0=tmin.iloc[0], x1=tmin.iloc[n3 - 1], fillcolor="#f0efec", opacity=0.6, line_width=0,
                      annotation_text="first third → personal baseline", annotation_position="top left")
    fig.update_layout(xaxis_title="Minutes from first sample", yaxis_title="Heart rate (bpm)")
    style_fig(fig, 330)
    rows = pd.DataFrame([{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()
                          if k not in ("report", "cm")} for s in summary])
    cards = [
        dbc.Col(kpi("Stress percentage", f"{first['stress_percentage']:.2f}%", f"participant {first['participant']}"), md=3, xs=6),
        dbc.Col(kpi("Dynamic threshold", f"{first['dynamic_threshold']:.2f}%", "first third of the signal"), md=3, xs=6),
        dbc.Col(kpi("Pattern", "ABNORMAL" if first["abnormal"] else "NORMAL",
                    "report triggered" if first["abnormal"] else "no report needed",
                    color=C["crit"] if first["abnormal"] else C["good"]), md=3, xs=6),
        dbc.Col(kpi("Accuracy vs labels", pct(first.get("accuracy"), 2) if "accuracy" in first else "no labels",
                    f"{first['n']} samples"), md=3, xs=6),
    ]
    return html.Div([
        html.P(f"Source: {source} · model: {MODEL_LABEL[model_name]}", className="section-sub"),
        dbc.Row(cards, className="mb-2 g-2"),
        dcc.Graph(figure=fig, config={"displaylogo": False}),
        table(rows, "csv-summary") if len(rows) > 1 else html.Div(),
        html.Pre(first.get("report", ""), className="report-pre") if first.get("report") else html.Div(),
    ])


# BUG-1 fix: the participant dropdown (test-pid) and the model are now Inputs, so changing them re-analyses at once
# (before, they were States and the old participant's result stayed on screen until the button was clicked again).
@app.callback(Output("csv-out", "children"), Output("analysis-store", "data"),
              Output("report-job", "data", allow_duplicate=True),
              Output("report-poll", "disabled", allow_duplicate=True),
              Input("live-upload", "contents"), Input("btn-use-test", "n_clicks"),
              Input("test-pid", "value"), Input("live-model", "value"),
              State("live-upload", "filename"), State("auto-report", "value"), State("analysis-store", "data"),
              State("llm-model", "value"), State("llm-length", "value"), State("llm-timeout", "value"),
              prevent_initial_call=True)
def analyse(contents, n_test, test_pid, model_name, filename, auto, prev, llm_model, llm_len, llm_timeout):
    trig = ctx.triggered_id
    if trig == "live-model":  # model changed: re-run the last analysis (if any) with the new model
        if not prev:
            return no_update, no_update, no_update, no_update
        trig = "live-upload" if prev.get("source_kind") == "upload" else "btn-use-test"
    try:
        if trig == "live-upload":
            if contents is None:
                return no_update, no_update, no_update, no_update
            raw = base64.b64decode(contents.split(",", 1)[1])
            df = pd.read_csv(io.StringIO(raw.decode("utf-8")))
            source, kind = f"uploaded file {filename}", "upload"
        else:
            d = X_TEST[X_TEST.ID == test_pid].copy()
            d["Label_B"] = Y_TEST.loc[d.index].values
            df = d
            source, kind = f"original 20% test-set rows of participant {test_pid}", "test"
        df, summary = analyse_df(df, model_name)
    except Exception as e:  # noqa: BLE001
        log.exception("CSV analysis failed")
        return dbc.Alert(f"Could not analyse data: {e}", color="danger"), None, no_update, no_update
    first = summary[0]
    d = df[df.ID == first["participant"]]
    store = {"participant": first["participant"], "model": model_name, "source_kind": kind,
             "summary": {k: v for k, v in first.items()},
             "hr": d.sort_values("time")[["time", "HR", "respr", "Predicted_Label"] +
                                         (["Actual_Label"] if "Actual_Label" in d else [])].to_dict("list")}
    job_id, poll_disabled = no_update, no_update
    if auto and "auto" in auto and first["abnormal"]:  # original agent behaviour: auto-trigger when abnormal
        jid, _ = start_report_job(store, llm_model, llm_len, llm_timeout)
        if jid:
            job_id, poll_disabled = jid, False
    return render_analysis(df, summary, model_name, source), store, job_id, poll_disabled


# ---------------------------------------------------------------- AI report (original ClinicalSummaryAgent)
# BUG-2 fix (see docs/fixes_log.md #7). Before: the original agent's `ollama.Client()` has NO timeout and the call ran
# inside the Dash callback, so on a slow CPU-only PC the spinner turned for 20+ minutes with no feedback and no error.
# Now: the report runs in a background thread (one at a time), the UI polls its status every 1.5 s, the Ollama client
# streams internally with a TOTAL deadline (live token count + partial text in the UI; Ollama stops when we give up),
# an optional output-length limit (num_predict) can be set, the model can be chosen (default mistral), and every
# step / error is logged in the terminal. The original agent's prompt, section parsing and PDF layout are unchanged.
_report_lock = threading.Lock()
_jobs, _jobs_lock = {}, threading.Lock()
_last_job = {"id": None}


class ReportTimeout(Exception):
    """The LLM did not finish within the total time limit (streaming deadline)."""

    def __init__(self, seconds, tokens, partial):
        super().__init__(f"no complete answer after {seconds} s ({tokens} tokens generated)")
        self.seconds, self.tokens, self.partial = seconds, tokens, partial


def _limited_client(timeout, num_predict, progress=None):
    """ollama.Client for the ORIGINAL agent (its prompt is passed through untouched).

    - adds options.num_predict (output-length limit) when chosen;
    - streams internally, so `timeout` is a real TOTAL deadline (model load + prompt + generation), the UI can show
      live progress via `progress(tokens, text, elapsed_s, first_token_s)`, and leaving the stream closes the HTTP
      connection, which makes Ollama stop generating. The original agent still receives one object with `.response`.
    - the HTTP read timeout (same value) also fires if Ollama sends nothing at all.
    """
    import ollama
    from types import SimpleNamespace

    class _Client(ollama.Client):
        def generate(self, *a, **kw):
            if num_predict:
                kw["options"] = {**(kw.get("options") or {}), "num_predict": int(num_predict)}
            if kw.get("stream"):
                return super().generate(*a, **kw)
            kw["stream"] = True
            t0, parts, n, first = time.time(), [], 0, None
            stream = super().generate(*a, **kw)
            try:
                for ch in stream:
                    if ch.response:
                        first = first if first is not None else time.time() - t0
                        parts.append(ch.response)
                        n += 1
                    if progress:
                        progress(n, "".join(parts), time.time() - t0, first)
                    if ch.done:
                        break
                    if time.time() - t0 > timeout:
                        raise ReportTimeout(timeout, n, "".join(parts))
            finally:
                getattr(stream, "close", lambda: None)()  # closes the connection -> Ollama stops generating
            return SimpleNamespace(response="".join(parts), eval_count=n)

    return _Client(host=OLLAMA_HOST, timeout=timeout)


def _explain_error(e, timeout, llm_model):
    """Turn low-level exceptions into a message a user can act on."""
    import httpx
    import ollama
    if isinstance(e, ReportTimeout):
        return (f"'{llm_model}' did not finish within the {timeout} s time limit ({e.tokens} tokens written so far), "
                "so generation was stopped. On this PC the model runs on the CPU and is slow when RAM is short. "
                "Choose a shorter 'Max length', raise the timeout, close other programs, or pick a smaller installed "
                "model (e.g. ollama pull llama3.2:3b).")
    if isinstance(e, httpx.TimeoutException):
        return (f"'{llm_model}' did not finish within the {timeout} s timeout, so the request was stopped. "
                "On this PC the model runs on the CPU. Choose a shorter 'Max length', raise the timeout, "
                "or pick a smaller installed model.")
    if isinstance(e, (ConnectionError, httpx.ConnectError)):
        return f"Could not connect to Ollama at {OLLAMA_HOST}. Start Ollama (open the Ollama app or run: ollama serve)."
    if isinstance(e, httpx.TransportError):
        return f"Lost the connection to Ollama during generation ({type(e).__name__}). Was Ollama stopped?"
    if isinstance(e, ollama.ResponseError) and "not found" in str(e).lower():
        return f"Model '{llm_model}' is not installed in Ollama → run: ollama pull {llm_model}"
    return f"{type(e).__name__}: {e}"


def build_report(store, llm_model=None, num_predict=None, timeout=None, job=None):
    """Plots -> original ClinicalSummaryAgent (LLM) -> original PDF builder. Returns a dict with paths, text and times."""
    llm_model = llm_model or DEFAULT_LLM
    timeout = int(timeout or REPORT_TIMEOUT_S)
    t_start = time.time()

    def stage(txt):
        log.info("report[P%s]: %s", store["participant"], txt)
        if job is not None:
            job["stage"] = txt

    s, pid = store["summary"], store["participant"]
    d = pd.DataFrame(store["hr"])
    stressed = s.get("stressed_actual", int(d.Predicted_Label.sum()))
    descriptive = (f"Total measurements: {s['n']}. Stressed measurements: {stressed}. "
                   f"Non-stressed: {s['n'] - stressed}.")
    abnormal_txt = "Abnormal stress pattern detected." if s["abnormal"] else "No abnormal stress pattern detected."
    report = s.get("report") or "Ground-truth labels not provided; predicted stress percentage " \
                                f"{s['stress_percentage']:.2f}% vs dynamic threshold {s['dynamic_threshold']:.2f}%."
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    rdir = os.path.join(OUT, "reports")
    os.makedirs(rdir, exist_ok=True)
    imgs = []
    tt = (d.time - d.time.min()) / 60
    if "Actual_Label" in d and s.get("cm"):
        fig, ax = plt.subplots(figsize=(5, 4))
        import seaborn as sns
        sns.heatmap(np.array(s["cm"]), annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title(f"Confusion Matrix for Participant {pid}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        p = os.path.join(rdir, f"cm_{pid}_{stamp}.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        imgs.append(p)
    for col, lab in [("HR", "Heart Rate"), ("respr", "Respiratory Rate")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        for v, c in [(0, "blue"), (1, "red")]:
            sel = d.Predicted_Label == v
            ax.scatter(tt[sel], d[col][sel], color=c, s=8, label=f"Predicted {v}")
        ax.set_title(f"Participant {pid} - {lab} vs. Time")
        ax.set_xlabel("Minutes")
        ax.set_ylabel(lab)
        ax.legend()
        p = os.path.join(rdir, f"{col}_{pid}_{stamp}.png")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        imgs.append(p)
    with _report_lock:
        agent = original_module().ClinicalSummaryAgent()  # unchanged original agent: same prompt / parsing / PDF
        agent.model = llm_model                            # default 'mistral' = the original agent's model
        last_log = [0.0]

        def progress(tokens, text, elapsed, first):
            if job is not None:
                job.update(tokens=tokens, partial=text, first_token_s=first, llm_elapsed=elapsed)
            if tokens and elapsed - last_log[0] >= 30:  # terminal heartbeat every 30 s
                last_log[0] = elapsed
                log.info("report[P%s]: %d tokens after %.0f s", pid, tokens, elapsed)

        agent.client = _limited_client(timeout, num_predict, progress)
        results = {"descriptive_analysis": descriptive, "classification_report": report,
                   "abnormal_patterns": abnormal_txt, "plot_images": imgs}
        stage(f"Waiting for '{llm_model}' (max length: {num_predict or 'no limit'} tokens, timeout {timeout} s)…")
        if job is not None:  # show "loading the model / reading the prompt" until the first word arrives
            job.update(tokens=0, partial="", first_token_s=None, llm_elapsed=0)
        t0 = time.time()
        llm = agent.generate_llm_report(results)
        t_llm = time.time() - t0
        stage(f"LLM answered after {t_llm:.0f} s ({len(llm.split())} words). Building PDF with ReportLab…")
        pdf_cwd = agent.generate_pdf_report(results, llm, pid)  # saved in cwd by original code
        final = os.path.join(rdir, f"LLM_Report_Participant_{pid}_{store['model']}_{stamp}.pdf")
        shutil.move(pdf_cwd, final)
    total = time.time() - t_start
    log.info("report[P%s]: DONE in %.0f s (LLM %.0f s) -> %s", pid, total, t_llm, final)
    return {"pdf": final, "llm": llm, "seconds_llm": t_llm, "seconds_total": total, "participant": pid,
            "llm_model": llm_model, "num_predict": num_predict}


def _done_view(res):
    return html.Div([
        dbc.Alert([html.Strong(f"Report for participant {res['participant']} generated in {res['seconds_total']:.0f} s "),
                   f"(LLM '{res['llm_model']}': {res['seconds_llm']:.0f} s, {len(res['llm'].split())} words). "
                   f"Saved to {os.path.relpath(res['pdf'], ROOT)}"], color="success", id="report-done"),
        dbc.Button("Download PDF", id={"type": "dl", "index": res["pdf"]}, color="primary", size="sm"),
        html.Details([html.Summary("LLM text"), html.Pre(res["llm"], className="report-pre", id="report-text")],
                     open=True, className="mt-2"),
    ])


def _error_view(msg, pid=None, partial=None):
    return dbc.Alert([html.Strong("AI report not generated" + (f" for participant {pid}" if pid else "") + ": "), msg,
                      html.Details([html.Summary("Text generated before it stopped"),
                                    html.Pre(partial[-3000:], className="report-pre")], className="mt-2")
                      if partial else None],
                     color="danger", id="report-error")


def _llm_progress_line(job):
    """Live LLM status: loading/reading prompt, or tokens written + speed + rough time left."""
    n, el, first = job.get("tokens", 0), job.get("llm_elapsed", 0), job.get("first_token_s")
    if "llm_elapsed" not in job:
        return ""
    if not n:
        return "Loading the model and reading the prompt (no words yet – this step alone can take minutes on a CPU)…"
    gen_s = el - (first or 0)
    rate = (n - 1) / gen_s if n > 1 and gen_s > 0 else 0   # speed after the first word (= generation speed)
    msg = f"{n} tokens written" + (f" · {rate:.2f} tokens/s" if rate else "") + f" (first word after {first:.0f} s)"
    if job.get("num_predict") and rate > 0:
        msg += f" · ≈ {max(0, job['num_predict'] - n) / rate:.0f} s left at most"
    return msg


def _running_view(job):
    el = time.time() - job["started"]
    partial = job.get("partial", "")
    return dbc.Alert([
        html.Div([dbc.Spinner(size="sm", spinner_class_name="me-2"),
                  html.Strong(f"Generating report for participant {job['participant']} with '{job['llm']}' … "),
                  f"{el:.0f} s elapsed (timeout {job['timeout']} s)"]),
        html.Div(job["stage"], className="small mt-1"),
        html.Div(_llm_progress_line(job), className="small", id="report-progress"),
        html.Details([html.Summary("Text so far"), html.Pre(partial[-3000:], className="report-pre")],
                     className="mt-1") if partial else None,
        dbc.Progress(value=min(100, el / job["timeout"] * 100), className="mt-2", style={"height": "6px"}),
        html.Small("The LLM runs locally on this PC's CPU, which can take several minutes. You can use other tabs "
                   "meanwhile.",
                   className="text-muted"),
    ], color="info", id="report-running")


def make_report(store, llm_model=None, num_predict=None, timeout=None):
    """Synchronous version (used by tests): health check + build_report, returns the UI block."""
    llm_model = llm_model or DEFAULT_LLM
    ok, msg, _ = ollama_check(llm_model)
    if not ok:
        return dbc.Alert(["AI report not generated: ", msg], color="warning")
    try:
        return _done_view(build_report(store, llm_model, num_predict, timeout))
    except Exception as e:  # noqa: BLE001
        log.exception("report generation failed")
        return _error_view(_explain_error(e, timeout or REPORT_TIMEOUT_S, llm_model), store.get("participant"))


def _run_job(job, store):
    try:
        job["result"] = build_report(store, job["llm"], job["num_predict"], job["timeout"], job)
        job["state"] = "done"
    except Exception as e:  # noqa: BLE001
        log.exception("report[P%s]: FAILED", job["participant"])  # full traceback in the terminal
        job["error"], job["state"] = _explain_error(e, job["timeout"], job["llm"]), "error"
    job["finished"] = time.time()


def start_report_job(store, llm_model=None, num_predict=None, timeout=None):
    """Health check, then start the report in a background thread. Returns (job_id, None) or (None, error message)."""
    llm_model = llm_model or DEFAULT_LLM
    timeout = int(timeout or REPORT_TIMEOUT_S)
    ok, msg, _ = ollama_check(llm_model)
    if not ok:
        log.warning("report not started: %s", msg)
        return None, msg
    with _jobs_lock:
        running = [j for j in _jobs.values() if j["state"] == "running"]
        if running:
            return None, (f"A report for participant {running[0]['participant']} is already being generated – "
                          "please wait for it to finish.")
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "state": "running", "started": time.time(), "participant": store["participant"],
               "llm": llm_model, "num_predict": int(num_predict or 0), "timeout": timeout, "stage": "Starting…"}
        _jobs[jid] = job
        _last_job["id"] = jid
    log.info("report[P%s]: job %s started (model=%s, num_predict=%s, timeout=%ss)",
             job["participant"], jid, llm_model, job["num_predict"] or "none", timeout)
    threading.Thread(target=_run_job, args=(job, store), daemon=True, name=f"report-{jid}").start()
    return jid, None


@app.callback(Output("report-job", "data", allow_duplicate=True), Output("report-poll", "disabled", allow_duplicate=True),
              Output("report-out", "children", allow_duplicate=True),
              Input("btn-report", "n_clicks"), State("analysis-store", "data"),
              State("llm-model", "value"), State("llm-length", "value"), State("llm-timeout", "value"),
              prevent_initial_call=True)
def manual_report(n, store, llm_model, llm_len, llm_timeout):
    if not store:
        return no_update, no_update, dbc.Alert("First analyse a participant in the 'Upload CSV' tab "
                                               "(or use the built-in test data).", color="info")
    jid, err = start_report_job(store, llm_model, llm_len, llm_timeout)
    if jid is None:
        return no_update, no_update, _error_view(err, store["participant"])
    return jid, False, _running_view(_jobs[jid])


@app.callback(Output("report-out", "children"), Output("report-poll", "disabled"), Output("btn-report", "disabled"),
              Input("report-poll", "n_intervals"), Input("report-job", "data"))
def poll_report(n, jid):
    job = _jobs.get(jid) if jid else None
    if job is None:
        return no_update, True, False
    if job["state"] == "running" and time.time() - job["started"] > job["timeout"] + 60:
        # safety net: HTTP timeout should already have fired; never let the UI spin forever
        log.error("report[P%s]: no answer %ss after the timeout – giving up", job["participant"], 60)
        job["error"], job["state"] = _explain_error(__import__("httpx").ReadTimeout(""), job["timeout"], job["llm"]), "error"
    if job["state"] == "running":
        return _running_view(job), False, True
    if job["state"] == "done":
        return _done_view(job["result"]), True, False
    return _error_view(job["error"], job["participant"], job.get("partial")), True, False


@app.callback(Output("ollama-msg", "children"), Output("ollama-msg", "color"), Output("llm-model", "options"),
              Input("btn-ollama-check", "n_clicks"), State("llm-model", "value"), prevent_initial_call=True)
def recheck_ollama(n, llm_model):
    ok, msg, names = ollama_check(llm_model or DEFAULT_LLM)
    return msg, ("success" if ok else "warning"), llm_options(names)


@app.callback(Output("report-dl", "data"), Input({"type": "dl", "index": ALL}, "n_clicks"), prevent_initial_call=True)
def download_report(clicks):
    if not clicks or not any(clicks) or not isinstance(ctx.triggered_id, dict):
        return no_update
    path = ctx.triggered_id["index"]
    return dcc.send_file(path) if os.path.exists(path) else no_update


if __name__ == "__main__":
    print(f"\nEnhanced dashboard (Our Contribution) running at http://127.0.0.1:{PORT}\n", flush=True)
    app.run(debug=False, host="127.0.0.1", port=PORT)
