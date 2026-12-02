"""Render the same six inspectable case files on Home and in an offline gallery."""

from __future__ import annotations

import json
from html import escape


def card(case, *, home):
    def text(field):
        return escape(case[field])

    metrics = "".join(
        f"<div><dt>{escape(k)}</dt><dd>{escape(v)}</dd></div>"
        for k, v in case["metrics"].items()
    )
    roles = {
        "business": "Business",
        "data_investigator": "Data investigator",
        "data_science": "Data science",
        "reviewer": "Reviewer",
        "machine_learning": "Machine learning",
        "business_analyst": "Business analyst",
    }
    steps = "".join(
        f"<li><strong>{roles[s['owner']]} · {escape(s['task'])}</strong><p>{escape(s['result'])}</p></li>"
        for s in case["assignments"]
    )
    recorded = ""
    if case.get("recorded"):
        turns = "".join(
            f"<li><strong>{escape(e['role'])} · {escape(e['task'])}</strong><p>{escape(e['result'])}</p><p>{escape(e['handoff'])}</p>"
            + (
                f"<p><strong>Verification</strong> · {escape(e['verification'])}</p>"
                if e.get("verification")
                else ""
            )
            + "</li>"
            for e in case["recorded"]
        )
        recorded = f'<details class="wc-more"><summary>Recorded team conversation</summary><ol>{turns}</ol></details>'
    brief = "\n".join(
        [
            case["question"],
            "",
            "DCLab worked example on invented data.",
            case["audit"],
            case["checks"],
            case["decision"],
            case["limit"],
            "Evidence: " + case["source"],
        ]
    )
    track = {
        "fraud": "prediction",
        "churn": "prediction",
        "segmentation": "analysis",
    }.get(case["key"], "business")
    use = (
        f'<button type="button" class="btn dev-only" data-help-mode="{track}" data-example="{escape(brief)}">Continue this example with Lead</button>'
        if home
        else ""
    )
    return f"""<details class="wc-case" name="worked-case">
<summary><span><strong>{text("title")}</strong><span>{text("question")}</span></span></summary>
<div class="wc-body"><p class="wc-type">{text("mode")}</p>
<h3>Lead’s plan</h3><p>{text("plan")}</p>
<dl class="wc-metrics">{metrics}</dl><h3>Specialist handoffs</h3><ol>{steps}</ol>
<div class="wc-decision"><h3>Lead’s decision</h3><p>{text("decision")}</p><p>{text("limit")}</p></div>
{recorded}<details class="wc-more"><summary>Inspect inputs and results</summary><p>{text("source")}</p>
<pre>{escape(json.dumps(case["evidence"], indent=2, ensure_ascii=False))}</pre></details>{use}</div></details>"""


def gallery(cases, *, home):
    cards = "".join(card(c, home=home) for c in cases)
    return f'<div class="wc-gallery"><p>Six worked decisions on invented data. Open a case to follow the lead’s plan, the team’s checks and the final recommendation.</p>{cards}</div>'


def standalone(cases):
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Worked decisions · DCLab Home</title><link rel="stylesheet" href="worked-cases.css"></head>'
        '<body class="wc-page"><main><header><p>DCLab / Home</p><h1>Worked decisions</h1></header>'
        + gallery(cases, home=False)
        + "</main></body></html>"
    )
