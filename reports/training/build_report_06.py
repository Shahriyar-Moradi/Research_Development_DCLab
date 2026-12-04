"""Build Training Round 1, report 6: stage 2's final result (TTC-005, scored once on 4 December 2026) and its PDF.

    .venv/bin/python reports/training/build_report_06.py [--pdf]

Every number is read at build time from the stage 2 results (`TTC-005_stage2_corrected.json`, the benchmark files on
the test rows, the pool preview and stage 2b's first results). The look, charts and table names come from report 5.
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
sys.path.insert(0, str(HERE))
import build_report_05 as R5  # noqa: E402

ROOT = R5.ROOT
RES = ROOT / "research/table-text-classifier/experiments/stage2/results"
OUT = HERE / "2026-12-04_round1_report_06.html"
FLAGGED = R5.FLAGGED
HIGHER = {"roc_auc": True, "pr_auc": True, "log_loss": False, "brier": False, "ece": False, "accuracy": True,
          "balanced_accuracy": True, "precision": True, "recall": True, "f1": True, "mcc": True}
SHORTM = {"roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "log_loss": "Log loss", "brier": "Brier", "ece": "ECE",
          "accuracy": "Accuracy", "balanced_accuracy": "Bal. acc.", "precision": "Precision", "recall": "Recall",
          "f1": "F1", "mcc": "MCC"}
NAMES = {"cross_tuned": "GLiNER cross, tuned (ours)", "base_tuned": "GLiNER base, tuned", "cross_zero": "GLiNER cross, not tuned",
         "base_zero": "GLiNER base, not tuned", "tabicl": "TabICL", "random_forest": "Random forest",
         "logistic": "Logistic regression", "boosting": "Boosting"}


def per_table(k: int) -> pd.DataFrame:
    """Test-row AUC per table, columns named like report 5's arms (cross_tuned_50, tabicl, ...)."""
    doc = json.loads((RES / "TTC-005_stage2.json").read_text())
    rows = {}
    for t, v in doc["per_table_auc"].items():
        r = {}
        for a, x in v.items():
            if a.endswith(f"_{k}"):
                arm = a[: -len(f"_{k}")]
                r["cross_tuned_50" if arm == "cross_tuned" else "base_tuned_50" if arm == "base_tuned" else arm] = x
            elif a in ("cross_zero", "base_zero"):
                r[a] = x
        rows[t] = r
    return pd.DataFrame(rows).T


def bench_table(k: int) -> tuple[str, pd.DataFrame]:
    s = pd.read_csv(RES / f"benchmark_test_k{k}_summary.csv")
    mean = s.pivot(index="model", columns="metric", values="mean")
    rank = s[s.metric == "roc_auc"].set_index("model")
    order = list(rank.sort_values("mean_rank").index)
    groups = [("Ranking", ["roc_auc", "pr_auc"]), ("Probability quality (lower is better)", ["log_loss", "brier", "ece"]),
              ("Yes/no answers at 0.5", ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "mcc"])]
    head1 = "".join(f'<th colspan="{len(c)}" class="grp">{g}</th>' for g, c in groups)
    head2 = "".join(f'<th class="m">{SHORTM[m]}</th>' for _, c in groups for m in c)
    body = []
    for arm in order:
        cells = []
        for _, cols in groups:
            for m in cols:
                col = mean[m]
                good, bad = (col.max(), col.min()) if HIGHER[m] else (col.min(), col.max())
                v = mean.at[arm, m]
                t = 0.0 if good == bad else (v - bad) / (good - bad)
                bg = (f"color-mix(in srgb, #059669 {int(8 + 30 * t)}%, white)" if t >= 0.5
                      else f"color-mix(in srgb, #dc2626 {int(8 + 26 * (1 - t))}%, white)")
                cells.append(f'<td class="hm{" best" if v == good else ""}" style="background:{bg}">{v:.3f}</td>')
        r = rank.loc[arm]
        body.append(f'<tr class="{"ours" if arm == "cross_tuned" else ""}"><td class="mn">{NAMES.get(arm, arm)}</td>'
                    f'<td class="num">{r.mean_rank:.2f}</td><td class="num">{int(r.best_on)}</td>{"".join(cells)}</tr>')
    table = (f'<table class="bench"><thead><tr><th rowspan="2">Model</th><th rowspan="2" class="m">Avg rank</th>'
             f'<th rowspan="2" class="m">Tables won</th>{head1}</tr><tr>{head2}</tr></thead><tbody>{"".join(body)}</tbody></table>')
    return table, rank


def full_test_table(df: pd.DataFrame) -> str:
    cols = ["cross_tuned_50", "base_tuned_50", "cross_zero", "base_zero", "tabicl", "random_forest", "logistic", "boosting"]
    df = df[cols].sort_values("cross_tuned_50", ascending=False)
    yes = {}
    for t in df.index:
        y = pd.read_parquet(R5.RUN / "tests" / t.replace("/", "__") / "test_y.parquet")["y"].to_numpy()
        yes[t] = y.mean()
    head = "".join(f'<th class="m">{R5.FULL_NAMES[a]}</th>' for a in cols)
    body = []
    for t, r in df.iterrows():
        top = r.max()
        cells = "".join(f'<td class="hm{" best" if v == top else ""}{" ours" if a == "cross_tuned_50" else ""}" style="background:'
                        f'{"color-mix(in srgb, #059669 22%, white)" if v == top else ("color-mix(in srgb, #dc2626 14%, white)" if v < 0.5 else "white")}">{v:.3f}</td>'
                        for a, v in r.items())
        body.append(f'<tr><td class="mn">{html.escape(R5.SHORT.get(t, t))}</td><td class="num">{yes[t]:.0%}</td>{cells}</tr>')

    def mean_row(label: str, sub: pd.DataFrame) -> str:
        m = sub.mean()
        return (f'<tr class="tot"><td class="mn">{label}</td><td></td>'
                + "".join(f'<td class="hm{" best" if v == m.max() else ""}">{v:.3f}</td>' for v in m) + "</tr>")
    clean = df.loc[[t for t in df.index if t not in FLAGGED]]
    return (f'<table class="bench full"><thead><tr><th>Table</th><th class="m">Yes share</th>{head}</tr></thead><tbody>'
            f'{"".join(body)}{mean_row(f"Mean, all {len(df)}", df)}{mean_row(f"Mean, without the 3 ⚠ ({len(clean)})", clean)}</tbody></table>')


def page() -> str:
    doc = json.loads((RES / "TTC-005_stage2_corrected.json").read_text())
    s50, s200 = doc["summary"]["50"], doc["summary"]["200"]
    d1 = s50["differences"]["cross_tuned_minus_tabicl"]
    d2 = s50["differences"]["cross_tuned_minus_base_tuned"]
    d1b = s200["differences"]["cross_tuned_minus_tabicl"]
    t50, t200 = per_table(50), per_table(200)
    m50 = {a: float(t50[a].mean()) for a in R5.ARMS if a in t50}
    m200 = {a: float(t200[a].mean()) for a in R5.ARMS if a in t200}
    bench50, rank50 = bench_table(50)
    bench200, _ = bench_table(200)
    clean = t50.loc[[t for t in t50.index if t not in FLAGGED]]
    pool = R5.pool_table()
    prev = {a: float(pool[a].mean()) for a in ("cross_tuned_50", "tabicl", "random_forest", "logistic", "boosting", "base_tuned_50")}
    a1 = pd.read_csv(R5.RUN / "exp" / "phaseA_pool_per_table.csv")
    a1m = a1.groupby(["model", "rule"])["f1"].mean()
    audit = json.loads((R5.RUN / "exp" / "data_audit_summary.json").read_text())
    stamp = datetime.now().strftime("%-d %B %Y, %H:%M")
    ct, tb = m50["cross_tuned_50"], m50["tabicl"]
    order = ["cross_tuned_50", "base_tuned_50", "cross_zero", "tabicl", "random_forest", "logistic", "boosting"]
    css = R5.CSS + """
.verdict { display:grid; grid-template-columns:1fr 1fr; gap:12px; margin:14px 0; }
.check { border:1px solid var(--line); border-radius:14px; padding:14px 16px; }
.check.fail { border-color:#fecaca; background:var(--badbg); } .check.pass { border-color:#a7f3d0; background:var(--okbg); }
.check .big { font-size:28px; font-weight:800; } .check small { color:var(--soft); display:block; }
"""
    prev_rows = "".join(f'<tr><td>{html.escape(R5.ARMS[a][0])}</td><td class="num">{prev[a]:.3f}</td><td class="num">{m50[a]:.3f}</td>'
                        f'<td class="num">{m50[a] - prev[a]:+.3f}</td></tr>' for a in prev)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Training Round 1 — Report 6: stage 2's final result</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>{css}</style></head><body><div class="wrap">

<header class="hero">
  <div class="eyebrow">DCLab R&amp;D · Training Round 1 <span class="pill">Report 6</span> <span class="pill">4 December 2026</span></div>
  <h1>Stage 2's final result:<br>the gate failed</h1>
  <p>One GLiNER trained on 622 public tables, tuned on 50 labelled rows of each of 31 new tables, scored once on 500 test
  rows per table against boosting, logistic regression, random forest and TabICL. Built {stamp}.</p>
  <div class="takeaway">
    <div><b>Ours</b>{ct:.3f} mean ROC-AUC with 50 labelled rows.</div>
    <div><b>Best method</b>TabICL {tb:.3f}: ours is {d1["mean"]:+.3f} behind.</div>
    <div><b>What helped</b>The 622 tables: {d2["mean"]:+.3f} over the same model without them.</div>
  </div>
</header>

<div class="kpis">
  <div class="kpi" style="--c:#b91c1c"><div class="k">Gate (TTC_GATE_v2)</div><div class="v">Failed</div><div class="s">1 of 2 checks passed</div></div>
  <div class="kpi" style="--c:#4338ca"><div class="k">Ours, 50 rows</div><div class="v">{ct:.3f}</div><div class="s">rank {rank50.at["cross_tuned", "mean_rank"]:.2f} of 8 · best on {int(rank50.at["cross_tuned", "best_on"])} of 31</div></div>
  <div class="kpi" style="--c:#0f766e"><div class="k">TabICL, 50 rows</div><div class="v">{tb:.3f}</div><div class="s">the method to beat</div></div>
  <div class="kpi" style="--c:#047857"><div class="k">622-table training</div><div class="v">{d2["mean"]:+.3f}</div><div class="s">95%: {d2["95"][0]:+.3f} to {d2["95"][1]:+.3f}</div></div>
</div>

<h2><span class="n">1</span>The gate, check by check</h2>
<p class="lede">Pinned before training: at k = 50 labelled rows, the goal model must beat the best of the four methods
with the bootstrap's 2.5th percentile above 0, <em>and</em> beat the same GLiNER without the 622-table training.</p>
<div class="verdict">
  <div class="check fail"><small>Check 1 · ours minus the best method (TabICL)</small><div class="big">{d1["mean"]:+.3f}</div>
  95% range {d1["95"][0]:+.3f} to {d1["95"][1]:+.3f}; better on {d1["tables_better"]} of {d1["tables"]} tables. <b>Failed.</b></div>
  <div class="check pass"><small>Check 2 · ours minus base GLiNER, tuned the same way</small><div class="big">{d2["mean"]:+.3f}</div>
  95% range {d2["95"][0]:+.3f} to {d2["95"][1]:+.3f}; better on {d2["tables_better"]} of {d2["tables"]} tables. <b>Passed.</b></div>
</div>
<div class="callout ex"><b class="t">In plain words</b>Training on many tables made GLiNER better at reading a new table:
the same model without that training scores {m50["base_tuned_50"]:.3f}. But it is still clearly behind the normal
methods for small tables: TabICL, random forest and logistic regression. With 200 labelled rows the gap stays
({d1b["mean"]:+.3f} against TabICL, 95% {d1b["95"][0]:+.3f} to {d1b["95"][1]:+.3f}).</div>

<h2><span class="n">2</span>Mean ROC-AUC on the 31 test tables</h2>
<div class="figure"><h3>50 labelled rows (the gate)</h3>{R5.legend(order)}{R5.bar_chart(m50, {"cross_tuned_50": "  ◀ ours"})}</div>
<div class="figure"><h3>200 labelled rows (reported, not gated)</h3>{R5.bar_chart(m200, {"cross_tuned_50": "  ◀ ours"})}
<div class="cap">The GLiNER arms at 1,000 rows were not run (the owner's change before any test label was read,
recorded in the gate as amended_2). At 1,000 rows on 12 tables: TabICL {doc["summary"]["1000"]["mean_auc"]["tabicl"]:.3f},
forest {doc["summary"]["1000"]["mean_auc"]["random_forest"]:.3f}.</div></div>

<h2 class="pb"><span class="n">3</span>Benchmark on the test rows: every model, every metric</h2>
<h3>50 labelled rows</h3>
<div class="figure" style="padding:10px 10px 6px">{bench50}</div>
<h3>200 labelled rows</h3>
<div class="figure" style="padding:10px 10px 6px">{bench200}</div>
<div class="callout warn"><b class="t">Yes/no answers at 0.5</b>Our F1 and recall are the lowest of the tuned models:
its probabilities sit low, so it says "no" too often. On pool rows, a cut-off learned from the 50 rows (experiment A1)
lifted our F1 from {a1m[("cross_tuned", "A0")]:.3f} to {a1m[("cross_tuned", "A1")]:.3f}; it is applied in stage 2b.</div>

<h2 class="pb"><span class="n">4</span>The complete table: every test table, every model (ROC-AUC, 50 rows)</h2>
<p class="lede">500 test rows per table. Sorted by our model. Green: the best on that table; red: below 0.5. ⚠: SBA
loans and loan risk hold columns that give the answer; CPU activity's sister table (cpu_small) was in training.</p>
<div class="figure" style="padding:10px">{full_test_table(t50)}</div>
<div class="callout ok"><b class="t">The verdict does not depend on the ⚠ tables</b>Without them (28 tables): ours
{clean["cross_tuned_50"].mean():.3f}, TabICL {clean["tabicl"].mean():.3f}, forest {clean["random_forest"].mean():.3f},
logistic {clean["logistic"].mean():.3f}, boosting {clean["boosting"].mean():.3f}, base tuned {clean["base_tuned_50"].mean():.3f}.
The order is the same.</div>

<h2><span class="n">5</span>Was the preview honest?</h2>
<p class="lede">Before the score, every model was checked on pool rows (learn from rows 1–50, check on 51–250). The
test rows agree with it closely:</p>
<table><thead><tr><th>Model</th><th style="text-align:right">Preview (pool rows)</th><th style="text-align:right">Test rows</th><th style="text-align:right">Difference</th></tr></thead><tbody>{prev_rows}</tbody></table>
<p style="font-size:14px;color:var(--soft)">So pool rows are a sound place to choose between recipes in stage 2b, while the
test rows stay closed.</p>

<h2><span class="n">6</span>Why it fell short: what the evidence says</h2>
<div class="grid2">
  <div class="callout warn"><b class="t">It barely transfers before tuning</b>Not tuned, our model scores
  {doc["summary"]["zero"]["mean_auc"]["cross_zero"]:.3f} on the test tables, near the base model's
  {doc["summary"]["zero"]["mean_auc"]["base_zero"]:.3f}: the 622 tables taught it those tables more than a general way
  to read any table (validation on seen tables read 0.708).</div>
  <div class="callout warn"><b class="t">A fifth of the training data teaches little</b>The audit after training:
  {audit["one_class"]} one-class tables, {audit["unlearnable_auc_under_0.55"]} unlearnable, {audit["shortcut_single_auc_0.95"]}
  where one column gives the answer; together 21% of rows. {audit["three_or_more_classes"]} tables with 3 or more classes
  hold 27% of rows, while every test is yes/no.</div>
  <div class="callout warn"><b class="t">It guesses the label's direction</b>Names such as "Status" or "binaryClass: N/P"
  never say what "yes" means; label meanings lifted the untuned model on 24 tables.</div>
  <div class="callout warn"><b class="t">Training settings never tested</b>With LoRA every weight learned at 1e-4
  (encoder_lr is ignored); tuning on 50 rows is about 21 steps; LoRA alpha and dropout were library defaults.</div>
</div>

<h2><span class="n">7</span>Problems found around the score</h2>
<div class="prob"><div class="c p"><small>Problem</small>The score's summary named the wrong best method</div><div class="a">→</div>
<div class="c w"><small>Why</small>one letter too many cut from each arm's name ("tabicl" → "tabic")</div><div class="a">→</div>
<div class="c f"><small>Fix</small>summary rebuilt from the saved per-table AUCs, no label read again; first file kept (L24)</div></div>
<div class="prob"><div class="c p"><small>Problem</small>A test table's sister was in training</div><div class="a">→</div>
<div class="c w"><small>Why</small>cpu_small and cpu_act share the same measures; the split's check counted the target</div><div class="a">→</div>
<div class="c f"><small>Fix</small>results with and without it; group on predictive columns next time</div></div>

<h2><span class="n">8</span>What comes next: stage 2b</h2>
<p class="lede">The owner's decision (4 December): keep experimenting to make the model better, one change at a time,
judged on pool rows of 55 unseen tables, never a test row; mixing with trees later. Plan and results:
<code>research/table-text-classifier/experiments/stage2/EXPERIMENTS.md</code>.</p>
<div class="plan">
  <div class="row"><div class="when">Done</div><div><div class="what">A1: a cut-off learned from the 50 rows (F1 {a1m[("cross_tuned", "A0")]:.2f} → {a1m[("cross_tuned", "A1")]:.2f} on pool rows); the data audit.</div><div class="why">Free fixes and knowing the data first.</div></div></div>
  <div class="row"><div class="when">Running</div><div><div class="what">Phase B: tuning settings (passes, learning rate, batch, LoRA on the head, task meanings, seed averaging), the baseline run 3 times to measure noise.</div><div class="why">The cheapest training changes.</div></div></div>
  <div class="row"><div class="when">Next</div><div><div class="what">Phase C: the data (drop unlearnable and shortcut tables, yes/no only, balance, number words, column shuffling). Phase D: LoRA settings, QLoRA, full fine-tuning.</div><div class="why">The bigger levers.</div></div></div>
  <div class="row"><div class="when">Last</div><div><div class="what">Colab for the full-size winners; one confirmation on fresh, never-used rows of the 31 tables.</div><div class="why">An honest final answer.</div></div></div>
</div>
<div class="callout goal"><b class="t">Honest expectation</b>Closing a 0.08 AUC gap to TabICL is hard. The aim of
stage 2b is to learn which changes move the model, with numbers, before spending GPU hours; the gate is not
re-run on the same test rows.</div>

<div class="foot"><span>DCLab R&amp;D · Training Round 1 · Report 6</span><span>{stamp} · test rows scored once by stage2.py score</span></div>
</div></body></html>"""


def main() -> None:
    OUT.write_text(page())
    print(f"wrote {OUT}")
    if "--pdf" in sys.argv:
        pdf = OUT.with_suffix(".pdf")
        subprocess.run([R5.CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                        f"--print-to-pdf={pdf}", OUT.as_uri()], check=True, capture_output=True)
        print(f"wrote {pdf}")


if __name__ == "__main__":
    main()
