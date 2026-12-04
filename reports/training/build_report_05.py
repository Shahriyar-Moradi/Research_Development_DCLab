"""Build Training Round 1, report 5 (the last two days, 3-4 December 2026) as a dashboard-style page and its PDF.

    python3 reports/training/build_report_05.py [--pdf]

The words are written here; every number on the charts is read from the stage 2 run folder at build time (the pool
check's prediction files, never `test_y.parquet`), so running it again after the preview finishes redraws the charts.
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "training_records" / "training_bundle" / "round1" / "runs" / "table_text" / "stage2"
MEANINGS = json.loads((ROOT / "research/table-text-classifier/experiments/stage2/label_meanings.json").read_text())
OUT = HERE / "2026-12-04_round1_report_05.html"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
FIT, CHECK = 50, 250

SHORT = {
    "openml/46951": "Pumpkin seeds", "openml/42493": "Airline delays", "openml/819": "Delta elevators",
    "kaggle/arunbhuta/credit-analysis-probability-of-default": "Credit default",
    "kaggle/sonalshinde123/customer-churn-prediction-dataset": "Customer churn", "openml/46929": "Give me some credit",
    "openml/44448": "Synthetic (rl)", "openml/46932": "HELOC credit", "kaggle/shriyashjagtap/stroke-diagnosis-and-health-metrics-data": "Stroke",
    "kaggle/lalit7881/loan-risk-analysis-dataset": "Loan risk ⚠", "kaggle/larsen0966/sba-loans-case-data-set": "SBA loans ⚠",
    "openml/1222": "Letter challenge", "openml/44417": "Higgs boson", "openml/761": "CPU activity ⚠",
    "kaggle/prakharrathi25/insurance-company-dataset": "Insurance renewal",
    "kaggle/isandeep06/customer-churn-prediction-dataset-1m": "Churn 1M", "openml/976": "Japanese vowels",
    "openml/46430": "Vehicle loan default", "openml/143": "Congress vote", "openml/46517": "Home equity loan",
    "kaggle/kaggle/sf-salaries": "SF salaries", "openml/43439": "Appointment no-show",
    "kaggle/jackdaoud/marketing-data": "Marketing response", "kaggle/mmhlamisa/member-conversion-data-raw-professional": "Member conversion",
    "kaggle/aliiihussain/titanic-survival-prediction-dataset": "Titanic", "openml/46956": "Seismic bumps",
    "kaggle/mehmetsabrikunt/internet-service-churn": "Internet churn", "openml/46298": "Grid stability",
    "openml/923": "Soil", "openml/728": "Supreme court", "kaggle/adrianvinueza/gym-customers-features-and-churn": "Gym churn",
}
ARMS = {  # label, colour, marker; the goal arm is the one strong colour, the baselines a neutral family
    "cross_tuned_50": ("GLiNER cross, tuned (goal)", "#4338ca", "diamond"),
    "base_tuned_50": ("GLiNER base, tuned", "#a5b4fc", "circle"),
    "cross_zero": ("GLiNER cross, not tuned", "#c4b5fd", "circle"),
    "tabicl": ("TabICL", "#0f766e", "square"),
    "random_forest": ("Random forest", "#64748b", "square"),
    "logistic": ("Logistic regression", "#94a3b8", "square"),
    "boosting": ("Boosting", "#cbd5e1", "square"),
}


# ------------------------------------------------------------------ numbers (pool rows only)
def auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def pool_table() -> pd.DataFrame:
    rows = []
    for t in json.loads((RUN / "manifest.json").read_text())["test_tables"]:
        d, o = RUN / "tests" / t.replace("/", "__"), RUN / "pool_check" / t.replace("/", "__")
        info = json.loads((d / "info.json").read_text())
        y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[FIT:min(CHECK, info["pool"])]
        r = {"table": t}
        for f in o.glob("*.json"):
            r[f.stem] = auc(y, np.array(json.loads(f.read_text())))
        rows.append(r)
    return pd.DataFrame(rows).set_index("table")


def boot(d: np.ndarray, n: int = 5000) -> tuple[float, float]:
    r = np.random.default_rng(0)
    m = [d[r.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------ charts (SVG)
def mark(kind: str, x: float, y: float, colour: str, title: str, r: float = 6.5) -> str:
    t = f"<title>{html.escape(title)}</title>"
    if kind == "diamond":
        return f'<path d="M{x},{y - r - 1.5} L{x + r + 1.5},{y} L{x},{y + r + 1.5} L{x - r - 1.5},{y} Z" fill="{colour}" stroke="#fff" stroke-width="2">{t}</path>'
    if kind == "square":
        return f'<rect x="{x - r + 1}" y="{y - r + 1}" width="{2 * r - 2}" height="{2 * r - 2}" rx="2" fill="{colour}" stroke="#fff" stroke-width="2">{t}</rect>'
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{colour}" stroke="#fff" stroke-width="2">{t}</circle>'


def axis(x0: float, x1: float, lo: float, hi: float, top: float, bottom: float, ticks: list[float]) -> tuple[str, callable]:
    sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
    out = []
    for v in ticks:
        cls = "grid half" if abs(v - 0.5) < 1e-9 else "grid"
        out.append(f'<line class="{cls}" x1="{sx(v):.1f}" y1="{top}" x2="{sx(v):.1f}" y2="{bottom}"/>'
                   f'<text class="tick" x="{sx(v):.1f}" y="{bottom + 18}" text-anchor="middle">{v:.1f}</text>')
    return "".join(out), sx


def bar_chart(means: dict[str, float], note: dict[str, str]) -> str:
    rows = [a for a in ARMS if a in means]
    rows.sort(key=lambda a: -means[a])
    h, top, row = 26 + 34 * len(rows), 10, 34
    g, sx = axis(250, 690, 0.3, 1.0, top, top + row * len(rows), [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    out = [f'<svg viewBox="0 0 760 {h + 14}" class="chart">', g]
    for i, a in enumerate(rows):
        y = top + i * row + 6
        label, colour, _ = ARMS[a]
        goal = a == "cross_tuned_50"
        out.append(f'<text class="lab{" goal" if goal else ""}" x="240" y="{y + 15}" text-anchor="end">{html.escape(label)}</text>')
        out.append(f'<rect x="{sx(0.3)}" y="{y + 2}" width="{sx(means[a]) - sx(0.3):.1f}" height="20" rx="4" fill="{colour}">'
                   f'<title>{html.escape(label)}: {means[a]:.3f}</title></rect>')
        out.append(f'<text class="val{" goal" if goal else ""}" x="{sx(means[a]) + 8:.1f}" y="{y + 17}">{means[a]:.3f}'
                   f'{html.escape(note.get(a, ""))}</text>')
    out.append("</svg>")
    return "".join(out)


def dot_chart(df: pd.DataFrame, arms: list[str]) -> str:
    tabs = list(df.index)
    row, top = 30, 8
    bottom = top + row * len(tabs)
    g, sx = axis(200, 720, 0.1, 1.0, top, bottom, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    out = [f'<svg viewBox="0 0 760 {bottom + 30}" class="chart">', g]
    for i, t in enumerate(tabs):
        y = top + i * row + row / 2
        out.append(f'<line class="rowline" x1="200" y1="{y}" x2="720" y2="{y}"/>')
        out.append(f'<text class="lab" x="190" y="{y + 5}" text-anchor="end">{html.escape(SHORT.get(t, t))}</text>')
        vals = [df.at[t, a] for a in arms if not pd.isna(df.at[t, a])]
        if vals:
            out.append(f'<line class="span" x1="{sx(min(vals)):.1f}" y1="{y}" x2="{sx(max(vals)):.1f}" y2="{y}"/>')
        for a in reversed(arms):                                 # the goal arm drawn last, on top
            if pd.isna(df.at[t, a]):
                continue
            label, colour, kind = ARMS[a]
            out.append(mark(kind, sx(df.at[t, a]), y, colour, f"{SHORT.get(t, t)} · {label}: {df.at[t, a]:.3f}",
                            7.5 if a == "cross_tuned_50" else 6))
    out.append("</svg>")
    return "".join(out)


def legend(arms: list[str]) -> str:
    items = []
    for a in arms:
        label, colour, kind = ARMS[a]
        shape = {"diamond": "border-radius:2px;transform:rotate(45deg) scale(.85)", "square": "border-radius:3px",
                 "circle": "border-radius:50%"}[kind]
        items.append(f'<span class="lg"><i style="background:{colour};{shape}"></i>{html.escape(label)}</span>')
    return f'<div class="legend">{"".join(items)}</div>'


# ------------------------------------------------------------------ benchmark (pool rows; benchmark.py)
def bench_html() -> str:
    sys.path.insert(0, str(ROOT / "research/table-text-classifier/experiments/stage2"))
    import benchmark as BM
    df = pd.DataFrame(BM.rows("pool", 50))
    if df.empty:
        return "<p>No table has every model yet.</p>"
    s = BM.summary(df)
    n = int(s["tables"].iloc[0])
    groups = [("Ranking", ["roc_auc", "pr_auc"]), ("Probability quality (lower is better)", ["log_loss", "brier", "ece"]),
              ("Yes/no answers at 0.5", ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc"])]
    short = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "log_loss": "Log loss", "brier": "Brier", "ece": "ECE",
             "accuracy": "Accuracy", "balanced_accuracy": "Bal. acc.", "precision": "Precision", "recall": "Recall",
             "f1": "F1", "mcc": "MCC"}
    mean = s.pivot(index="model", columns="metric", values="mean")
    rank = s[s.metric == "roc_auc"].set_index("model")
    order = list(rank.sort_values("mean_rank").index)
    head1 = "".join(f'<th colspan="{len(c)}" class="grp">{g}</th>' for g, c in groups)
    head2 = "".join(f'<th class="m">{short[m]}</th>' for _, c in groups for m in c)
    body = []
    for arm in order:
        cells = []
        for _, cols in groups:
            for m in cols:
                col = mean[m]
                good = col.max() if BM.HIGHER[m] else col.min()
                bad = col.min() if BM.HIGHER[m] else col.max()
                v = mean.at[arm, m]
                t = 0.0 if good == bad else (v - bad) / (good - bad)          # 1 = the best model on this metric
                bg = f"color-mix(in srgb, #059669 {int(8 + 30 * t)}%, white)" if t >= 0.5 else f"color-mix(in srgb, #dc2626 {int(8 + 26 * (1 - t))}%, white)"
                best = ' class="hm best"' if v == good else ' class="hm"'
                cells.append(f'<td{best} style="background:{bg}">{v:.3f}</td>')
        ours = arm == "cross_tuned"
        name = BM.NAMES.get(arm, arm)
        r = rank.loc[arm]
        body.append(f'<tr class="{"ours" if ours else ""}"><td class="mn">{html.escape(name)}</td>'
                    f'<td class="num">{r.mean_rank:.2f}</td><td class="num">{int(r.best_on)}</td>{"".join(cells)}</tr>')
    table = (f'<table class="bench"><thead><tr><th rowspan="2">Model</th><th rowspan="2" class="m">Avg rank</th>'
             f'<th rowspan="2" class="m">Tables won</th>{head1}</tr><tr>{head2}</tr></thead><tbody>{"".join(body)}</tbody></table>')
    ct = rank.loc["cross_tuned"]
    lead = rank["mean"].idxmax()
    gap = float(ct["mean"] - rank.at[lead, "mean"])
    rows_ci = "".join(f'<tr class="{"ours" if a == "cross_tuned" else ""}"><td>{html.escape(BM.NAMES.get(a, a))}</td>'
                      f'<td class="num">{rank.at[a, "mean"]:.3f}</td><td class="num">{rank.at[a, "lo"]:.3f} – {rank.at[a, "hi"]:.3f}</td></tr>'
                      for a in order)
    defs = [("ROC-AUC", "the chance a random yes-row is scored above a random no-row; 0.5 is a coin flip"),
            ("PR-AUC", "how well the yes-rows are found among the top scores; counts more when yes-rows are rare"),
            ("Log loss", "the penalty for confident wrong probabilities; lower is better"),
            ("Brier", "the mean squared gap between the probability and the truth (0 or 1); lower is better"),
            ("ECE", "calibration error: when the model says 70%, is it right 70% of the time? lower is better"),
            ("Accuracy", "share of rows answered right with the cut at 0.5"),
            ("Bal. acc.", "accuracy averaged over the yes-rows and the no-rows, so rare classes count"),
            ("Precision", "of the rows it calls yes, the share that are yes"),
            ("Recall", "of the real yes-rows, the share it finds"),
            ("F1", "one number joining precision and recall"),
            ("MCC", "a balanced yes/no score from −1 to +1; 0 is no better than chance")]
    deftab = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td></tr>" for a, b in defs)
    return f"""<p class="lede">All {df["model"].nunique()} models on the same {n} new tables. Each model learns from pool rows 1–50 and is checked on rows 51–250. Green:
better on that metric; red: worse; bold: the best. Rows sorted by average rank on ROC-AUC (1 = best).</p>
<div class="figure" style="padding:10px 10px 6px">{table}</div>
<div class="grid2">
  <div class="callout {"ok" if gap > -0.02 else "warn"}"><b class="t">Ranking: {"close to the best" if gap > -0.02 else "behind the best"}</b>By
  ROC-AUC our model's average rank is {ct.mean_rank:.2f} of 8, and its AUC is {ct["mean"]:.3f}: {gap:+.3f} against the
  leader, {html.escape(BM.NAMES.get(lead, lead))} ({rank.at[lead, "mean"]:.3f}). It wins {int(ct.best_on)} of {n} tables.</div>
  <div class="callout warn"><b class="t">Yes/no answers at 0.5: its weak spot</b>At the 0.5 cut its F1 and recall
  are the lowest of the top models: its probabilities sit too low. The cut-off learned from the 50 rows (A1, below)
  fixes most of this.</div>
</div>
<h3>ROC-AUC with its 95% range (resampling the tables)</h3>
<table><thead><tr><th>Model</th><th style="text-align:right">Mean</th><th style="text-align:right">95% range</th></tr></thead><tbody>{rows_ci}</tbody></table>
<h3>What each metric means</h3>
<table class="defs"><tbody>{deftab}</tbody></table>"""


# ------------------------------------------------------------------ the complete per-table table and the A1 cut-off
FLAGGED = {"kaggle/lalit7881/loan-risk-analysis-dataset", "kaggle/larsen0966/sba-loans-case-data-set", "openml/761"}
FULL = ["cross_tuned_50", "base_tuned_50", "cross_zero", "base_zero", "tabicl", "random_forest", "logistic", "boosting"]
FULL_NAMES = {"cross_tuned_50": "Ours tuned", "base_tuned_50": "Base tuned", "cross_zero": "Ours not tuned",
              "base_zero": "Base not tuned", "tabicl": "TabICL", "random_forest": "Forest", "logistic": "Logistic",
              "boosting": "Boosting"}


def full_table_html(df: pd.DataFrame) -> str:
    info = {t: json.loads((RUN / "tests" / t.replace("/", "__") / "info.json").read_text()) for t in df.index}
    ys = {t: pd.read_parquet(RUN / "tests" / t.replace("/", "__") / "pool_y.parquet")["y"].to_numpy() for t in df.index}
    df = df.sort_values("cross_tuned_50", ascending=False)
    head = "".join(f'<th class="m">{FULL_NAMES[a]}</th>' for a in FULL)
    body = []
    for t, r in df.iterrows():
        vals = [r.get(a, float("nan")) for a in FULL]
        top = np.nanmax(vals)
        y = ys[t][FIT:min(CHECK, info[t]["pool"])]
        cells = "".join(f'<td class="hm{" best" if v == top else ""}{" ours" if a == "cross_tuned_50" else ""}"'
                        f' style="background:{"color-mix(in srgb, #059669 22%, white)" if v == top else ("color-mix(in srgb, #dc2626 14%, white)" if v < 0.5 else "white")}">{v:.3f}</td>'
                        for a, v in zip(FULL, vals))
        body.append(f'<tr><td class="mn">{html.escape(SHORT.get(t, t))}</td><td class="num">{len(y)}</td>'
                    f'<td class="num">{y.mean():.0%}</td>{cells}</tr>')
    def mean_row(label: str, sub: pd.DataFrame) -> str:
        m = [sub[a].mean() for a in FULL]
        top = max(m)
        return (f'<tr class="tot"><td class="mn">{label}</td><td class="num"></td><td class="num"></td>'
                + "".join(f'<td class="hm{" best" if v == top else ""}">{v:.3f}</td>' for v in m) + "</tr>")
    clean = df.loc[[t for t in df.index if t not in FLAGGED]]
    foot = mean_row(f"Mean, all {len(df)} tables", df) + mean_row(f"Mean, without the 3 ⚠ ({len(clean)})", clean)
    return (f'<table class="bench full"><thead><tr><th>Table</th><th class="m">Check rows</th><th class="m">Yes share</th>{head}'
            f'</tr></thead><tbody>{"".join(body)}{foot}</tbody></table>')


def a1_html() -> str:
    f = RUN / "exp" / "phaseA_pool_per_table.csv"
    if not f.exists():
        return ""
    d = pd.read_csv(f)
    names = {"cross_tuned": "GLiNER cross, tuned (ours)", "base_tuned": "GLiNER base, tuned", "cross_zero": "GLiNER cross, not tuned",
             "base_zero": "GLiNER base, not tuned", "tabicl": "TabICL", "random_forest": "Random forest",
             "logistic": "Logistic regression", "boosting": "Boosting"}
    mets = [("f1", "F1"), ("recall", "Recall"), ("precision", "Precision"), ("mcc", "MCC"), ("balanced_accuracy", "Bal. acc."), ("accuracy", "Accuracy")]
    m = d.groupby(["model", "rule"])[[k for k, _ in mets]].mean()
    order = m.xs("A1", level="rule").sort_values("f1", ascending=False).index
    rows = "".join(
        f'<tr class="{"ours" if a == "cross_tuned" else ""}"><td class="mn">{names.get(a, a)}</td>'
        + "".join(f'<td class="num">{m.at[(a, "A0"), k]:.3f} → <b>{m.at[(a, "A1"), k]:.3f}</b></td>' for k, _ in mets) + "</tr>"
        for a in order)
    n = d["table"].nunique()
    return (f'<h3>Yes/no answers with a cut-off learned from the 50 rows (experiment A1, {n} tables)</h3>'
            f'<p class="lede">Before: "yes" when the probability is at least 0.5. After (A1): "yes" for the same share of rows as'
            f' the yes share in the 50 labelled rows. The same rule for every model; ranking (ROC-AUC) is unchanged.</p>'
            f'<table class="bench"><thead><tr><th>Model</th>{"".join(f"<th class=m>{h}</th>" for _, h in mets)}</tr></thead>'
            f'<tbody>{rows}</tbody></table>'
            f'<div class="callout ok"><b class="t">A1 fixes most of the F1 gap</b>Our F1 rises from'
            f' {m.at[("cross_tuned", "A0"), "f1"]:.3f} to {m.at[("cross_tuned", "A1"), "f1"]:.3f}, recall from'
            f' {m.at[("cross_tuned", "A0"), "recall"]:.3f} to {m.at[("cross_tuned", "A1"), "recall"]:.3f}. Accuracy falls a little for'
            f' every model: on tables where most rows are "no", saying "no" more often scores higher accuracy.'
            f' What is left is ranking, which needs better training.</div>')


# ------------------------------------------------------------------ page
CSS = """
@page { size: A4; margin: 14mm 13mm 16mm; }
:root { --ink:#0f172a; --soft:#475569; --faint:#94a3b8; --line:#e2e8f0; --bg:#f8fafc; --paper:#fff;
  --goal:#4338ca; --goalbg:#eef2ff; --ok:#047857; --okbg:#ecfdf5; --warn:#b45309; --warnbg:#fffbeb;
  --bad:#b91c1c; --badbg:#fef2f2; --teal:#0f766e; }
* { box-sizing:border-box; }
html { -webkit-print-color-adjust:exact; print-color-adjust:exact; }
body { margin:0; font:16px/1.55 "Inter", -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--paper); }
.wrap { max-width:900px; margin:0 auto; padding:0 6px; }
.hero { background:radial-gradient(1200px 400px at 85% -10%, #6d28d9 0%, transparent 60%),
  linear-gradient(135deg, #0b1023 0%, #1e1b4b 55%, #312e81 100%); color:#fff; border-radius:22px; padding:34px 36px 30px;
  margin:0 0 22px; break-inside:avoid; }
.eyebrow { font-size:12.5px; letter-spacing:.12em; text-transform:uppercase; font-weight:700; color:#c7d2fe; display:flex; gap:10px; align-items:center; }
.eyebrow .pill { background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); color:#fff; border-radius:99px; padding:2px 10px; letter-spacing:.04em; }
.hero h1 { font-size:36px; line-height:1.15; margin:12px 0 10px; font-weight:750; letter-spacing:-.02em; }
.hero p { margin:0; color:#e0e7ff; font-size:16.5px; max-width:720px; }
.takeaway { margin-top:20px; display:grid; grid-template-columns:repeat(3,1fr); gap:10px; }
.takeaway div { background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.18); border-radius:14px; padding:12px 14px; font-size:14px; color:#e0e7ff; }
.takeaway b { display:block; color:#fff; font-size:15px; margin-bottom:2px; }
h2 { font-size:24px; letter-spacing:-.01em; margin:34px 0 12px; display:flex; align-items:center; gap:12px; break-after:avoid; }
h2 .n { width:34px; height:34px; border-radius:10px; background:var(--goal); color:#fff; display:grid; place-items:center; font-size:16px; flex:none; }
h3 { font-size:17px; margin:18px 0 8px; break-after:avoid; }
p { margin:0 0 10px; }
.lede { font-size:17.5px; color:var(--soft); margin-bottom:14px; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; break-inside:avoid; }
.kpi { border:1px solid var(--line); border-radius:16px; padding:16px 16px 14px; background:var(--paper); position:relative; overflow:hidden; }
.kpi::after { content:""; position:absolute; left:0; top:0; bottom:0; width:5px; background:var(--c, var(--goal)); }
.kpi .k { font-size:11.5px; text-transform:uppercase; letter-spacing:.08em; color:var(--soft); font-weight:700; }
.kpi .v { font-size:32px; font-weight:780; letter-spacing:-.02em; margin:4px 0 2px; color:var(--c, var(--ink)); }
.kpi .s { font-size:13px; color:var(--soft); line-height:1.4; }
.steps { display:grid; grid-template-columns:repeat(6,1fr); gap:0; margin:6px 0 4px; break-inside:avoid; }
.st { position:relative; text-align:center; padding:0 4px; }
.st::before { content:""; position:absolute; top:17px; left:-50%; right:50%; height:3px; background:var(--line); z-index:0; }
.st:first-child::before { display:none; }
.st.done::before, .st.run::before { background:var(--ok); }
.st .dot { position:relative; z-index:1; width:36px; height:36px; border-radius:50%; margin:0 auto 6px; display:grid; place-items:center;
  font-weight:800; font-size:15px; background:#fff; border:3px solid var(--line); color:var(--faint); }
.st.done .dot { background:var(--ok); border-color:var(--ok); color:#fff; }
.st.run .dot { border-color:var(--warn); color:var(--warn); box-shadow:0 0 0 5px var(--warnbg); }
.st .t { font-size:13.5px; font-weight:700; line-height:1.3; }
.st .w { font-size:12px; color:var(--soft); }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
.grid3 { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; }
.card { border:1px solid var(--line); border-radius:16px; padding:14px 16px; background:var(--paper); break-inside:avoid; }
.card.goal { border-color:#c7d2fe; background:var(--goalbg); }
.tc { border-left:5px solid var(--c); }
.tc .id { font-size:12px; font-weight:800; color:var(--c); letter-spacing:.06em; }
.tc .nm { font-weight:700; font-size:15.5px; margin:2px 0 4px; line-height:1.3; }
.tc .rs { font-size:13.5px; color:var(--soft); line-height:1.45; }
.chip { display:inline-flex; align-items:center; gap:6px; font-size:12.5px; font-weight:700; padding:3px 10px; border-radius:99px; white-space:nowrap; border:1.5px solid currentColor; }
.chip.ok { color:var(--ok); background:var(--okbg); } .chip.warn { color:var(--warn); background:var(--warnbg); }
.chip.bad { color:var(--bad); background:var(--badbg); } .chip.goal { color:var(--goal); background:var(--goalbg); }
.chip.wait { color:var(--soft); background:var(--bg); }
.timeline { position:relative; margin:8px 0 0 8px; padding-left:26px; border-left:3px solid var(--line); }
.ev { position:relative; margin:0 0 12px; break-inside:avoid; }
.ev::before { content:""; position:absolute; left:-35px; top:4px; width:15px; height:15px; border-radius:50%; background:var(--c, var(--goal)); border:3px solid #fff; box-shadow:0 0 0 2px var(--c, var(--goal)); }
.ev .h { font-weight:800; font-variant-numeric:tabular-nums; color:var(--c, var(--goal)); font-size:14px; }
.ev .d { font-size:15px; }
.chart { width:100%; height:auto; display:block; font-family:inherit; }
.chart .grid { stroke:#e2e8f0; stroke-width:1; }
.chart .half { stroke:#ef4444; stroke-dasharray:5 4; stroke-width:1.5; }
.chart .tick { font-size:13px; fill:#64748b; }
.chart .lab { font-size:14.5px; fill:#0f172a; }
.chart .lab.goal, .chart .val.goal { font-weight:800; fill:#4338ca; }
.chart .val { font-size:14px; fill:#334155; font-weight:600; }
.chart .rowline { stroke:#f1f5f9; stroke-width:1; }
.chart .span { stroke:#cbd5e1; stroke-width:3; stroke-linecap:round; }
.legend { display:flex; flex-wrap:wrap; gap:8px 16px; font-size:13.5px; color:var(--soft); margin:6px 0 10px; }
.lg { display:inline-flex; align-items:center; gap:7px; } .lg i { width:12px; height:12px; display:inline-block; }
.figure { border:1px solid var(--line); border-radius:16px; padding:14px 16px 10px; margin:10px 0 14px; break-inside:avoid; }
.figure .cap { font-size:13.5px; color:var(--soft); margin-top:4px; }
table { width:100%; border-collapse:separate; border-spacing:0; font-size:14px; border:1px solid var(--line); border-radius:14px; overflow:hidden; margin:8px 0 14px; break-inside:auto; }
th { background:var(--bg); text-align:left; font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--soft); padding:9px 12px; border-bottom:1px solid var(--line); }
td { padding:9px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
tr:last-child td { border-bottom:0; } tr { break-inside:avoid; }
td.num { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.callout { border-radius:16px; padding:16px 18px; margin:12px 0; break-inside:avoid; border:1px solid; font-size:15.5px; }
.callout.goal { background:var(--goalbg); border-color:#c7d2fe; } .callout.warn { background:var(--warnbg); border-color:#fcd34d; }
.callout.ok { background:var(--okbg); border-color:#6ee7b7; } .callout.ex { background:#f5f3ff; border-color:#ddd6fe; }
.callout b.t { display:block; font-size:15px; margin-bottom:4px; }
.prob { display:grid; grid-template-columns:1fr 26px 1fr 26px 1fr; align-items:stretch; gap:0; margin:0 0 8px; break-inside:avoid; }
.prob div.c { border:1px solid var(--line); border-radius:12px; padding:9px 12px; font-size:13.5px; }
.prob .p { background:var(--badbg); border-color:#fecaca !important; } .prob .w { background:var(--bg); } .prob .f { background:var(--okbg); border-color:#a7f3d0 !important; }
.prob .a { display:grid; place-items:center; color:var(--faint); font-weight:800; }
.prob small { display:block; font-size:10.5px; letter-spacing:.08em; text-transform:uppercase; font-weight:800; color:var(--soft); margin-bottom:2px; }
.lessons { counter-reset:l; display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.lessons div { counter-increment:l; border:1px solid var(--line); border-radius:14px; padding:12px 14px 12px 52px; position:relative; font-size:14.5px; break-inside:avoid; }
.lessons div::before { content:counter(l); position:absolute; left:14px; top:12px; width:26px; height:26px; border-radius:8px; background:var(--goalbg); color:var(--goal); font-weight:800; display:grid; place-items:center; }
.plan .row { display:grid; grid-template-columns:130px 1fr; gap:14px; padding:12px 0; border-bottom:1px dashed var(--line); break-inside:avoid; }
.plan .when { font-weight:800; color:var(--goal); font-size:14px; }
.plan .what { font-size:15px; } .plan .why { font-size:13.5px; color:var(--soft); }
.branch { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin-top:12px; }
.foot { margin-top:30px; padding-top:12px; border-top:1px solid var(--line); font-size:12px; color:var(--faint); display:flex; justify-content:space-between; }
.pb { break-before:page; }
table.bench { font-size:12.5px; margin:0; }
table.bench th { padding:6px 6px; font-size:10.5px; text-align:center; } table.bench th.grp { border-bottom:1px solid var(--line); background:#eef2ff; color:#3730a3; }
table.bench td { padding:6px 6px; text-align:center; font-variant-numeric:tabular-nums; }
table.bench td.mn { text-align:left; font-weight:600; white-space:nowrap; } table.bench td.best { font-weight:800; }
table.bench tr.ours td.mn { color:var(--goal); font-weight:800; } table.bench tr.ours td { border-top:2px solid var(--goal); border-bottom:2px solid var(--goal); }
tr.ours td:first-child { color:var(--goal); font-weight:800; }
table.full td { padding:4px 5px; font-size:11.5px; } table.full td.ours { font-weight:800; color:var(--goal); }
table.full tr.tot td { border-top:2px solid var(--ink); font-weight:700; background:var(--bg); }
table.defs td { font-size:13.5px; padding:6px 12px; } table.defs td:first-child { white-space:nowrap; width:120px; }
code { font:13px "JetBrains Mono", ui-monospace, monospace; background:var(--bg); padding:1px 5px; border-radius:5px; }
"""


def page() -> str:
    df = pool_table()
    done = df.dropna(subset=["cross_tuned_50", "base_tuned_50"]).index.tolist() if "base_tuned_50" in df else []
    n_done = len(done)
    means31 = {a: float(df[a].mean()) for a in ARMS if a in df and a not in ("cross_tuned_50", "base_tuned_50")}
    sub = df.loc[done]
    means_done = {a: float(sub[a].mean()) for a in ARMS if a in sub}
    gain = sub["cross_tuned_50"] - sub["base_tuned_50"] if n_done else pd.Series(dtype=float)
    gap = sub["cross_tuned_50"] - sub[["tabicl", "random_forest", "logistic"]].max(axis=1) if n_done else pd.Series(dtype=float)
    vs_tab = sub["cross_tuned_50"] - sub["tabicl"] if n_done else pd.Series(dtype=float)
    lo_g, hi_g = boot(gain.to_numpy()) if n_done > 2 else (float("nan"),) * 2
    lo_t, hi_t = boot(vs_tab.to_numpy()) if n_done > 2 else (float("nan"),) * 2
    known = df.loc[[t for t in df.index if t in MEANINGS["tables"]]]
    stamp = datetime.now().strftime("%-d %B %Y, %H:%M")
    ct, tb = means_done.get("cross_tuned_50", float("nan")), means_done.get("tabicl", float("nan"))
    rf, bt = means_done.get("random_forest", float("nan")), means_done.get("base_tuned_50", float("nan"))
    order = ["cross_tuned_50", "base_tuned_50", "cross_zero", "tabicl", "random_forest", "logistic", "boosting"]
    preview = dot_chart(sub.sort_values("cross_tuned_50", ascending=False), order) if n_done else ""
    wins_tab = int((vs_tab > 0).sum())

    trainings = [
        ("T1", "Small decision classifiers", "98 models for quick choices inside DCLab", "Better than the rule on 2 decisions; worse on 17 of 46 in one group", "warn", "useful in a few places"),
        ("T2", "Decision LLM, first try", "a short settings check", "Learning rate too high: loss rose 1.34 → 3.62", "bad", "failed → fixed in T5"),
        ("T3", "Workflow LLM, first try", "a short check", "GPU out of memory: examples up to ~8,000 words", "bad", "failed"),
        ("T4", "Solver LLM, first try", "a short check", "6,316 of 8,295 examples too long for the model", "bad", "stopped"),
        ("T5", "Decision LLM (Qwen3-4B)", "answers DCLab's technical decisions", "77% right vs 64% before; the rule 85% vs the model 71% where the rule answers", "warn", "learned, not ready"),
        ("T6", "Option scoring", "a fair comparison for T5", "63.1% right; honest confidence after one adjustment", "ok", "done"),
        ("T7", "GLiNER, one table at a time", "can a text model classify table rows?", "Telco 0.847, HyperAck 0.914: logistic regression's level", "ok", "passed its bar"),
        ("T8", "GLiNER + time features", "do dates help? (another session)", "with dates both tuned models broke (0.5 on every row)", "warn", "lesson only"),
        ("T9", "GLiNER on 622 tables", "one model that reads any new table", f"trained 7 h; goal model so far {ct:.3f} vs TabICL {tb:.3f} ({n_done} tables)", "goal", "final test tonight"),
    ]
    colour = {"ok": "#047857", "warn": "#b45309", "bad": "#b91c1c", "goal": "#4338ca"}
    tcards = "".join(
        f'<div class="card tc" style="--c:{colour[k]}"><div class="id">{i}</div><div class="nm">{html.escape(n)}</div>'
        f'<div class="rs">{html.escape(r)}</div><div style="margin-top:8px"><span class="chip {k}">{html.escape(v)}</span></div></div>'
        for i, n, _, r, k, v in trainings)

    events = [
        ("00:58", "#4338ca", "TabICL, a strong modern method for small tables, joins the baselines <em>before</em> training, so the bar is honest."),
        ("01:59", "#4338ca", "Real steps timed: the plan was wrong by about 5×. Training moved to the Apple GPU, rows sorted by length: 0.6 → 3.9 rows a second."),
        ("02:56", "#b91c1c", "First start crashes: GPU out of memory (86 GB). Number-heavy rows became very long. Fix: at most 512 tokens a row."),
        ("03:00", "#047857", "Training restarts: 98,892 rows from 622 tables."),
        ("10:04", "#047857", "Training finished; collapse check passed."),
        ("10:05", "#b91c1c", "Boosting crashes on a column with 526 values (its limit is 255). Fixed; all baselines done by 10:09."),
        ("14:48", "#b91c1c", "GLiNER testing is 100× too slow: a memory leak, 27 GB of swap. Fix: one table per process; swap back to 3 GB."),
        ("16:51", "#047857", "GLiNER tuned on 50 rows: predictions done for all 31 tables (not scored)."),
        ("19:21", "#047857", "Preview of the goal model finished on all 31 tables (pool rows)."),
        ("19:25", "#047857", "Experiment A1: a cut-off learned from the 50 rows lifts our F1 from 0.26 to 0.48."),
        ("19:40", "#b45309", "Data audit of the 622 training tables: 21% of rows teach little; one test table has a sister in training."),
        ("now", "#b45309", "GLiNER on 200 rows running, then 1,000 rows, then the one final score."),
    ]
    tl = "".join(f'<div class="ev" style="--c:{c}"><div class="h">{h}</div><div class="d">{d}</div></div>' for h, c, d in events)

    problems = [
        ("Training plan 5× too optimistic", "estimate taken from one table of short rows", "timed real steps; GPU and length-sorted rows"),
        ("GPU out of memory at step 79", "numbers split into many tokens; rows reached 2,260", "cap every row at 512 tokens"),
        ("Boosting crashed", "a column with 526 values; boosting allows 255", "keep the 254 most common values, the rest \"other\""),
        ("Loss looked bad (9.52)", "GLiNER adds its loss over rows and labels", "judge by AUC inside each table"),
        ("Testing 100× too slow", "memory leak: many models in one process", "one table per process"),
        ("Validation good (0.708), new tables not", "validation used rows of tables it trained on", "check new tables' pool rows; hold out whole tables next time"),
        ("Two test tables contain the answer", "SBA loans has MIS_Status, ChgOffDate; loan risk gives every baseline 1.000", "test stays fixed; results with and without them"),
        ("A test table's sister was in training", "cpu_small (training) and cpu_act (test) share the same machine measures; the split's check counted the target", "results with and without CPU activity; group on predictive columns next time"),
        ("21% of training rows teach little", "2 one-class tables, 51 unlearnable, 78 with a one-column shortcut", "data experiments C1, C2, C10 in stage 2b"),
    ]
    probs = "".join(f'<div class="prob"><div class="c p"><small>Problem</small>{html.escape(a)}</div><div class="a">→</div>'
                    f'<div class="c w"><small>Why</small>{html.escape(b)}</div><div class="a">→</div>'
                    f'<div class="c f"><small>Fix</small>{html.escape(c)}</div></div>' for a, b, c in problems)

    results = [
        ("Decision LLM on 1,210 dev questions", "T5", "77% vs 64% untrained; rule 85% vs model 71%", "warn", "below the rule"),
        ("Small classifiers vs the rule", "T1", "better on 2 decisions, worse on 17 of 46", "warn", "use where proven"),
        ("GLiNER per table, test rows (scored once)", "T7", "Telco 0.847, HyperAck 0.914; gate 3 of 4", "ok", "logistic's level"),
        ("Validation loss during training", "T9", "11.46 → 9.52", "wait", "its size says little"),
        ("Collapse check", "T9", "passed", "ok", "not stuck"),
        ("Ranking inside training tables", "T9", "cross 0.708 vs base 0.494", "ok", "learned its tables"),
        ("New tables, not tuned (31)", "T9", f"cross {means31.get('cross_zero', 0):.3f} vs base {means31.get('base_zero', 0):.3f}; TabICL {means31.get('tabicl', 0):.3f}", "bad", "little transfer alone"),
        ("New tables, with label meanings (24)", "T9", f"{known['cross_zero'].mean():.3f} → {known['cross_meaning'].mean():.3f}" if "cross_meaning" in known else "–", "warn", "helps a little"),
        (f"New tables, tuned on 50 rows ({n_done})", "T9 goal", f"{ct:.3f} vs TabICL {tb:.3f}, base tuned {bt:.3f}", "goal", "close to the methods"),
        ("Official test: 500 rows × 31 tables", "all", "early 5 December", "wait", "decides"),
    ]
    rtab = "".join(f'<tr><td>{html.escape(a)}</td><td>{b}</td><td>{html.escape(c)}</td><td><span class="chip {k}">{html.escape(v)}</span></td></tr>'
                   for a, b, c, k, v in results)

    lessons = ["<b>Time a few real steps</b> before promising how long a run takes.",
               "<b>Test the worst batch first.</b> Cap rows in model tokens, not only in words.",
               "<b>Run every method once on a few real tables</b> before the long run.",
               "<b>Do not trust GLiNER's loss size.</b> Measure ranking (AUC) inside each table.",
               "<b>Validate on whole unseen tables</b>, not only unseen rows of training tables.",
               "<b>One model per process</b> in a long test loop on the Apple GPU; watch the time per item.",
               "<b>Tell a text model what the label means.</b> \"Status\" or \"Class\" is not enough.",
               "<b>A model must beat the simple rule</b>, not only its untrained self."]

    meaning_rows = ""
    if "cross_meaning" in known:
        k = known.dropna(subset=["cross_meaning"])
        meaning_rows = (f'<tr><td>The column name, e.g. "Status"</td><td class="num">{k["cross_zero"].mean():.3f}</td><td class="num">{int((k["cross_zero"] < .4).sum())}</td></tr>'
                        f'<tr><td>A plain task name, e.g. "loan default"</td><td class="num">{k["cross_task"].mean():.3f}</td><td class="num">{int((k["cross_task"] < .4).sum())}</td></tr>'
                        f'<tr><td><b>Task name + what each label means</b></td><td class="num"><b>{k["cross_meaning"].mean():.3f}</b></td><td class="num"><b>{int((k["cross_meaning"] < .4).sum())}</b></td></tr>'
                        f'<tr><td>TabICL on the same {len(k)} tables</td><td class="num">{k["tabicl"].mean():.3f}</td><td class="num">0</td></tr>')

    left = 31 - n_done
    status_note = (f"{n_done} of 31 tables" + (f"; the other {left} still running" if left else "; complete"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training Round 1 — Report 5: the last two days</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body><div class="wrap">

<header class="hero">
  <div class="eyebrow">DCLab R&amp;D · Training Round 1 <span class="pill">Report 5</span> <span class="pill">3–4 December 2026</span></div>
  <h1>Two days of training:<br>what worked, what broke, what's next</h1>
  <p>Every model we trained, every test so far, the problems we fixed, and the plan. Built {stamp}; the charts read the
  live result files. Only pool and validation rows are used: no test label has been read.</p>
  <div class="takeaway">
    <div><b>Trained</b>One GLiNER on 622 public tables: 98,892 rows, 7 hours on the GPU.</div>
    <div><b>So far</b>Tuned on 50 rows it scores {ct:.3f}; TabICL {tb:.3f} ({n_done} tables).</div>
    <div><b>Decides</b>One official score on 500 test rows × 31 tables, early on 5 December.</div>
  </div>
</header>

<div class="kpis">
  <div class="kpi" style="--c:#4338ca"><div class="k">Goal model so far</div><div class="v">{ct:.3f}</div><div class="s">GLiNER cross, tuned on 50 rows · {n_done} tables</div></div>
  <div class="kpi" style="--c:#0f766e"><div class="k">Best method to beat</div><div class="v">{max(tb, rf, means_done.get('logistic', 0)):.3f}</div><div class="s">TabICL {tb:.3f} · forest {rf:.3f} · same tables</div></div>
  <div class="kpi" style="--c:#047857"><div class="k">Did the 622 tables help?</div><div class="v">+{ct - bt:.2f}</div><div class="s">cross tuned vs base tuned (95%: {lo_g:+.2f} to {hi_g:+.2f})</div></div>
  <div class="kpi" style="--c:#b45309"><div class="k">Trainings · lessons</div><div class="v">9 · 23</div><div class="s">every one kept in the training ledger</div></div>
</div>

<h2><span class="n">1</span>Where stage 2 stands</h2>
<div class="steps">
  <div class="st done"><div class="dot">✓</div><div class="t">Train on 622 tables</div><div class="w">03:00–10:04</div></div>
  <div class="st done"><div class="dot">✓</div><div class="t">Baselines predict</div><div class="w">10:09</div></div>
  <div class="st done"><div class="dot">✓</div><div class="t">GLiNER, 50 rows</div><div class="w">16:51</div></div>
  <div class="st run"><div class="dot">…</div><div class="t">GLiNER, 200 rows</div><div class="w">~21:00</div></div>
  <div class="st"><div class="dot">5</div><div class="t">GLiNER, 1,000 rows</div><div class="w">night</div></div>
  <div class="st"><div class="dot">6</div><div class="t">Score once</div><div class="w">5 Dec, early</div></div>
</div>
<div class="callout ex"><b class="t">The score used in this report: AUC</b>Take one "yes" row and one "no" row. AUC is
the chance the model gives the "yes" row the higher score. 0.5 is a coin flip, 1.0 is always right. 0.77 means it orders
such a pair correctly 77 times out of 100.</div>

<h2><span class="n">2</span>Everything we trained</h2>
<p class="lede">Nine trainings in two days. Most taught us something; none is ready for the product yet.</p>
<div class="grid3">{tcards}</div>

<h2 class="pb"><span class="n">3</span>The main result so far: the goal model</h2>
<p class="lede">The question: a company has a new table and only 50 labelled rows. Does one GLiNER trained on 622 other
tables predict better than the normal methods?</p>
<div class="figure">
  <h3>Mean AUC on new tables ({status_note})</h3>
  {legend(order)}
  {bar_chart(means_done, {'cross_tuned_50': '  ◀ goal'})}
  <div class="cap">Each method learns from pool rows 1–50 of each new table and is checked on rows 51–250. Red dashed
  line: a coin flip (0.5). Same tables for every bar.</div>
</div>
<div class="figure">
  <h3>Table by table</h3>
  {legend(order)}
  {preview}
  <div class="cap">One row per new table, sorted by the goal model. The grey line spans the lowest and highest method.
  ⚠ marks the two tables whose columns contain the answer, and CPU activity (its sister table was in training).</div>
</div>
<div class="grid2">
  <div class="callout ok"><b class="t">The 622 tables help, once the model is tuned</b>Tuned on the same 50 rows, the
  model trained on 622 tables scores {ct:.3f}; without them, {bt:.3f}. Difference +{ct - bt:.3f} (95% range
  {lo_g:+.3f} to {hi_g:+.3f}).</div>
  <div class="callout warn"><b class="t">But it is not better than the normal methods yet</b>Against TabICL:
  {ct - tb:+.3f} (95% range {lo_t:+.3f} to {hi_t:+.3f}); it beats TabICL on {wins_tab} of {n_done} tables. The gate
  needs a clear win over the best method.</div>
</div>

<h2 class="pb"><span class="n">4</span>Benchmark: every model, every metric</h2>
{bench_html()}

{a1_html()}

<h2 class="pb"><span class="n">5</span>The complete table: every new table, every model (AUC)</h2>
<p class="lede">ROC-AUC on pool rows 51–250 of each table; every model learned from rows 1–50 (the not-tuned GLiNERs
learned nothing). Sorted by our tuned model. Green: the best on that table; red: below 0.5. ⚠: the two tables whose
columns contain the answer, and CPU activity, whose sister table (cpu_small) was in training.</p>
<div class="figure" style="padding:10px">{full_table_html(df.dropna(subset=["cross_tuned_50"]))}</div>

<h2><span class="n">6</span>Why the model alone is weak on new tables</h2>
<div class="figure">
  <h3>Before tuning: all 31 new tables</h3>
  {legend(['cross_zero', 'tabicl', 'random_forest', 'logistic', 'boosting'])}
  {bar_chart(means31, {})}
  <div class="cap">Not tuned, the 622-table model ({means31.get('cross_zero', 0):.3f}) is near the untrained base
  ({means31.get('base_zero', 0):.3f}) and near a coin flip. On tables it trained on it scored 0.708: it learned those
  tables, not a general way to read any table.</div>
</div>
<p><b>Why some tables fall below 0.5:</b> the model does not know what "yes" means. A column named <code>Status</code>
with yes/no never says "yes = the loan defaulted", so it guesses the direction. We checked the code: no bug.</p>
<h3>Telling it what the labels mean (24 tables)</h3>
<table><thead><tr><th>What the model (not tuned) is told</th><th style="text-align:right">Mean AUC</th><th style="text-align:right">Tables below 0.4</th></tr></thead>
<tbody>{meaning_rows}</tbody></table>
<div class="callout ex"><b class="t">Example</b>Pumpkin seeds. Told only "SeedType", it scored 0.33 (backwards). Told
"Urgup Sivrisi = a longer, more pointed seed", it scored 0.86, almost TabICL's 0.87. On Titanic the meaning did not help
(0.43 → 0.41): there the answer is in the numbers, not the words.</div>

<h2><span class="n">7</span>All results and tests so far</h2>
<table><thead><tr><th>Test</th><th>Model</th><th>Result</th><th>Meaning</th></tr></thead><tbody>{rtab}</tbody></table>

<h2><span class="n">8</span>Day 2, hour by hour</h2>
<div class="timeline">{tl}</div>

<h2><span class="n">9</span>Problems we hit, and the fixes</h2>
{probs}
<p style="font-size:14px;color:var(--soft)">None of these changed the test after training. The test labels are still unread.</p>

<h2><span class="n">10</span>The lessons we keep</h2>
<div class="lessons">{''.join(f'<div>{x}</div>' for x in lessons)}</div>

<h2><span class="n">11</span>Conclusion so far</h2>
<div class="grid2">
  <div class="callout ok"><b class="t">What works</b>Training on many tables is not wasted: after 50 rows of tuning it
  lifts GLiNER from {bt:.3f} to {ct:.3f}. Label meanings help a text model. Our process caught 7 problems before they
  could spoil the test.</div>
  <div class="callout warn"><b class="t">What does not work yet</b>On the same tables the goal model scores {ct:.3f}; the best
  normal method {max(tb, rf, means_done.get('logistic', 0)):.3f}. It is close, not clearly above. Its weak point is reading numbers. The decision LLM still trails the simple rule.</div>
</div>
<div class="callout goal"><b class="t">Honest expectation for the official score</b>"Did the 622 tables help?" (cross
tuned above base tuned) looks likely to pass. "Is it better than the best normal method?" looks unlikely: about a
15–25% chance. The preview uses pool rows of {n_done} tables; the official score uses 500 test rows of all 31.</div>

<h2><span class="n">12</span>My plan</h2>
<div class="plan">
  <div class="row"><div class="when">Done 19:40</div><div><div class="what">Preview on all 31 tables, the A1 cut-off and the data audit; this report rebuilt.</div><div class="why">A full early picture before the official score.</div></div></div>
  <div class="row"><div class="when">Tonight</div><div><div class="what">The chain finishes: 200 rows, 1,000 rows, then the one score.</div><div class="why">The official answer. Nothing changes before it.</div></div></div>
  <div class="row"><div class="when">5 Dec, morning</div><div><div class="what">Report 6: the final result per table with 95% ranges, with and without the three ⚠ tables.</div><div class="why">An honest verdict on the gate.</div></div></div>
  <div class="row"><div class="when">5 Dec</div><div><div class="what">Ledger, dev record and README updated; checks run; commit and push.</div><div class="why">Every result and lesson kept.</div></div></div>
</div>
<div class="branch">
  <div class="card"><span class="chip bad">If it fails the gate</span><p style="margin-top:8px">Use TabICL or random forest
  for few labelled rows. Keep GLiNER for text and meaning. Stop stage 2.</p></div>
  <div class="card goal"><span class="chip goal">If it passes or comes close</span><p style="margin-top:8px">Stage 2b:
  label meanings in every training table, whole tables held out for validation, leaking columns removed, tested on fresh
  rows of the 31 tables.</p></div>
</div>
<div class="card" style="margin-top:12px"><span class="chip ok">Either way</span> <span style="margin-left:8px">Try a
mix: GLiNER's score as one extra column for TabICL or random forest. Nothing reaches the product just because it was
trained; a model serves only after it passes its test.</span></div>

<div class="foot"><span>DCLab R&amp;D · Training Round 1 · Report 5</span><span>{stamp} · pool and validation rows only; no test label read</span></div>
</div></body></html>"""


def main() -> None:
    OUT.write_text(page())
    print(f"wrote {OUT}")
    if "--pdf" in sys.argv:
        pdf = OUT.with_suffix(".pdf")
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                        f"--print-to-pdf={pdf}", OUT.as_uri()], check=True, capture_output=True)
        print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
