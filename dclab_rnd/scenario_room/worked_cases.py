"""Build the public worked examples from invented data and published DCLab results.

Run from the repository root with python -m dclab_rnd.scenario_room.worked_cases.
No model service, workspace, customer table or sealed benchmark is opened.
"""

from __future__ import annotations

import json
from math import sqrt
from pathlib import Path

from dclab_core import team_work as tw
from dclab_core.replicas import campaign_uplift, customer_behaviours, retention_actions
from dclab_core.segment import segment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dclab_rnd/agentic/web/src/data/worked_cases.json"
SEED = 7
# A fixed example clock makes task and report revisions replayable.
STAMP = "2026-12-02T00:00:00Z"


def fraud():
    source = "evidence/campaigns/fraud_decision_v3/results/FDC-038_seed38.json"
    r = json.loads((ROOT / source).read_text())
    policy = json.loads(
        (ROOT / source).parents[1].joinpath("manifest.json").read_text()
    )["decision"]
    assert r["holdout_uses"] == 1 and r["within_capacity"]
    n, actions, hits = r["holdout_rows"], r["holdout_actions"], r["holdout_cases_found"]
    return {
        "key": "fraud",
        "title": "Fraud detection",
        "question": "Which delivery orders should investigators review within their capacity?",
        "plan": "Agree on the review budget, rank eligible orders by expected gain, then check the locked quota on rides from held-out bikers.",
        "audit": f"At the daily audit, link the known-fraud sample to rides. Unlabelled rides can include undetected cases. Capacity is {policy['capacity_share']:.1%}; each review costs {policy['cost_per_action']:,.0f} fare units.",
        "analysis": f"The positive–unlabelled model ranks by expected gain. The selected quota was {r['chosen_share']:.2%}; the alternative is to review no orders.",
        "checks": f"On {n:,} held-out orders the quota flagged {actions} and found {hits} known cases. The run recorded one holdout use and stayed within capacity.",
        "decision": f"Send the {actions} highest-ranked eligible orders to manual review in this replay.",
        "limit": "The labels are partial. Missed fraud and the actual value recovered need independent follow-up.",
        "metrics": {
            "Orders evaluated": f"{n:,}",
            "Sent to review": str(actions),
            "Known cases found": str(hits),
        },
        "source": source,
        "evidence": {
            k: r[k]
            for k in (
                "model",
                "decision_status",
                "chosen_share",
                "holdout_rows",
                "holdout_actions",
                "holdout_cases_found",
                "within_capacity",
                "holdout_uses",
            )
        }
        | {"split": "Whole bikers held out", "review_policy": policy},
        "mode": "Published experiment · guided handoffs",
    }


def churn():
    source = "docs/ui-demos/retention-simulation/scenario-replays.js"
    records = json.loads(
        (ROOT / source).read_text().split("=", 1)[1].strip().rstrip(";")
    )
    run = next(r for r in records if r["scenario"] == "renewal")
    events = run["events"]
    observed = {e["action"]: e.get("evidence", {}) for e in events}
    simple, richer, brief = (observed[k] for k in ("simple", "enriched", "brief"))
    queue = brief["proposed_call_list"]
    assert (
        len(set(queue))
        == len(queue)
        <= min(brief["max_funded_calls"], brief["operating_limit"])
    )
    return {
        "key": "churn",
        "title": "Churn prediction",
        "question": "Which accounts are most likely to miss renewal, seven days before expiry?",
        "plan": "Define non-renewal, compare risk scores, then apply the eligibility and outreach limits.",
        "audit": "The renewal outcome is available after expiry. Cancellation reasons cannot enter the scoring inputs.",
        "analysis": f"On {richer['validation_contracts']} validation contracts, probability error (Brier score, lower is better) was {richer['baseline_brier']} for a constant rate, {simple['model_brier']} for usage alone and {richer['model_brier']} after adding support history.",
        "checks": f"{richer['eligible_accounts']} accounts qualified. Sales had {brief['operating_limit']} slots and the funding covered {brief['max_funded_calls']} calls.",
        "decision": f"Queue {len(queue)} eligible accounts for outreach. Start with {', '.join(queue[:3])}.",
        "limit": "This ranks risk. A separate randomized contact trial is needed to estimate how many renewals a call saves.",
        "metrics": {
            "Training contracts": str(richer["training_contracts"]),
            "Validation contracts": str(richer["validation_contracts"]),
            "Funded calls": str(len(queue)),
        },
        "source": source,
        "evidence": {
            "model": run["model"],
            "call_queue": queue,
            "validation": richer["model_brier"],
        },
        "recorded": [
            {
                "role": e["team"],
                "task": e.get("task", "Record the simulated owner's choice"),
                "result": e.get("result", ""),
                "handoff": e.get("handoff", ""),
                "verification": (
                    f"Checked against the run: both model errors ({simple['model_brier']} and {richer['model_brier']}) are below the baseline ({richer['baseline_brier']}). The last comparison in this recorded handoff is reversed."
                    if e["action"] == "enriched"
                    and "well above" in e.get("handoff", "")
                    and max(simple["model_brier"], richer["model_brier"])
                    < richer["baseline_brier"]
                    else ""
                ),
            }
            for e in events
        ],
        "mode": "Recorded Scenario Room team run · invented accounts",
    }


def segmentation():
    frame = customer_behaviours.generate(SEED, n=750).customers
    cols = ["orders_per_month", "avg_basket", "discount_share", "days_since_last_order"]
    r = segment(
        frame, columns=cols, ks=[2, 3, 4], methods=["kmeans"], resamples=12, seed=SEED
    )
    chosen = r["chosen"]
    sizes = {
        str(k): r.get("labels", []).count(k) for k in sorted(set(r.get("labels", [])))
    }
    centers = {str(k): v for k, v in r.get("unscaled_centroids", {}).items()}
    profiles = [
        f"Group {k}: {sizes[str(k)]} customers, {v['orders_per_month']:.1f} monthly orders and an average basket of {v['avg_basket']:.0f}."
        for k, v in centers.items()
        if "orders_per_month" in v and "avg_basket" in v
    ]
    return {
        "key": "segmentation",
        "title": "Customer segmentation",
        "question": "Can merchandising design distinct customer playbooks from buying behaviour?",
        "plan": "Profile shopping behaviour, compare two through four groups, and check whether the grouping survives resampling.",
        "audit": "One row per customer. Use monthly orders, basket value, discount share and days since last order. Exclude customer IDs and future renewal.",
        "analysis": " ".join(profiles)
        or "Compare the candidate partitions on resampled customers.",
        "checks": r["why"] + ".",
        "decision": f"Give merchandising {chosen['k']} behaviour profiles for a controlled messaging pilot."
        if chosen
        else "Use one shared playbook until stable groups appear.",
        "limit": "Resampling measures grouping stability. Incremental sales from tailored messages require a campaign test.",
        "metrics": {
            "Customers": str(len(frame)),
            "Candidate group counts": "2, 3, 4",
            "Selected groups": str(chosen["k"] if chosen else 0),
        },
        "source": "dclab_core/segment.py · customer_behaviours replica, seed 7",
        "evidence": {"chosen": chosen, "sizes": sizes, "profiles": centers},
        "mode": "DCLab segmentation engine · guided handoffs",
    }


def experiments(retention):
    """Pre-specified population policies. Compare per-assigned-customer net value with control."""
    if retention:
        frame = retention_actions.generate(SEED).customers
        arm, outcome, control = "contact", "stayed", "none"
        value = frame["monthly_fee"] * 12
        costs = retention_actions.COSTS
    else:
        frame = campaign_uplift.generate(SEED, randomised=True).customers
        arm, outcome, control = "got_offer", "bought", 0
        value = 25  # contribution per purchase, before a discount
        costs = {1: 3}  # the discount applies only to treated purchasers
    gross = frame[outcome] * value
    base = gross[frame[arm] == control]
    estimates = {}
    arm_values = {}
    for a, cost in costs.items():
        group = frame[arm] == a
        net = gross[group] - (cost if retention else cost * frame.loc[group, outcome])
        arm_values[a] = net
        diff = float(net.mean() - base.mean())
        se = sqrt(net.var() / len(net) + base.var() / len(base))
        z = 2.395 if retention else 1.96  # three simultaneous comparisons or one
        estimates[str(a)] = {
            "n": len(net),
            "outcomes": int(frame.loc[group, outcome].sum()),
            "mean_net_eur": round(net.mean(), 4),
            "delta": round(diff, 3),
            "low": round(diff - z * se, 3),
            "high": round(diff + z * se, 3),
        }
    eligible = [a for a, r in estimates.items() if r["low"] > 0]
    best = max(eligible, key=lambda a: estimates[a]["delta"]) if eligible else None
    comparison = " ".join(
        f"{a if retention else 'Discount'}: €{r['delta']:+.3f} versus control per assigned customer (interval €{r['low']:.2f} to €{r['high']:.2f})."
        for a, r in estimates.items()
    )
    if retention and {"call", "email"} <= set(eligible):
        calls, emails = arm_values["call"], arm_values["email"]
        delta = calls.mean() - emails.mean()
        half = z * sqrt(calls.var() / len(calls) + emails.var() / len(emails))
        estimates["call_minus_email"] = {
            "delta": round(delta, 3),
            "low": round(delta - half, 3),
            "high": round(delta + half, 3),
        }
        comparison += f" The extra value of calling over email was €{delta:.2f} (interval €{delta - half:.2f} to €{delta + half:.2f})."
        best = "call" if delta - half > 0 else "email"
    if retention:
        decision = (
            f"Pilot {best} for eligible accounts, retaining a control group."
            if best
            else "Keep no contact as the default and extend the contact experiment."
        )
    else:
        decision = (
            "Pilot the discount with a control group."
            if best
            else "Keep standard pricing for broad outreach and test a narrower audience separately."
        )
    return {
        "key": "retention" if retention else "marketing",
        "title": "Retention strategy" if retention else "Marketing incrementality",
        "question": "Should we call, email or leave subscribers alone?"
        if retention
        else "Does a discount earn enough incremental margin to fund a broad campaign?",
        "plan": "Compare randomized assignment policies on contribution per customer and carry uncertainty into the rollout decision.",
        "audit": f"Include every assigned customer, even without a response. The control group contains {len(base):,} customers.",
        "analysis": (
            "Value a retained account at twelve monthly fees. Deduct €15 for each call or €0.50 for each email."
            if retention
            else "Assume €25 margin per purchase and a €3 discount on each treated purchase. Keep non-buyers at zero."
        ),
        "checks": comparison,
        "decision": decision,
        "limit": "Simulated unit economics. Measure realized margin in a new pilot. Population averages do not establish the best action for each individual.",
        "metrics": {
            "Randomized customers": f"{len(frame):,}",
            "Control customers": f"{len(base):,}",
            "Policies compared": str(len(costs) + 1),
        },
        "source": f"dclab_core/replicas/{'retention_actions' if retention else 'campaign_uplift'}.py · seed 7",
        "evidence": {
            "control_n": len(base),
            "control_outcomes": int(frame.loc[frame[arm] == control, outcome].sum()),
            "control_mean_net_eur": round(base.mean(), 4),
            "comparisons": estimates,
            "family_confidence": 0.95,
        },
        "mode": "Calculated randomized experiment · guided handoffs",
    }


def sizing():
    # Mutually exclusive account tiers from an invented addressable-account census.
    tiers = [
        ("Small", 8000, 0.25, 600),
        ("Mid-market", 1500, 0.40, 2400),
        ("Enterprise", 250, 0.20, 12000),
    ]
    tam = sum(n * price for _, n, _, price in tiers)
    serviceable = sum(n * fit * price for _, n, fit, price in tiers)
    penetration = [0.02, 0.05, 0.08]
    scenario = [round(serviceable * p) for p in penetration]
    return {
        "key": "sizing",
        "title": "Market sizing",
        "question": "How much annual revenue could our first market support?",
        "plan": "Count distinct accounts by tier, filter for product fit, then stress-test attainable penetration.",
        "audit": "The invented account census has mutually exclusive tiers. Each tier uses annual contract value in euros.",
        "analysis": "Multiply accounts by annual value for the total market, then multiply each tier by its own fit rate before adding tiers.",
        "checks": f"At 2%, 5% and 8% penetration of the serviceable market the annual scenarios are €{scenario[0]:,}, €{scenario[1]:,} and €{scenario[2]:,}.",
        "decision": f"Use €{scenario[1]:,} as the base planning scenario. Validate fit and conversion with a pilot before committing sales capacity.",
        "limit": "These are sensitivity scenarios based on invented inputs. They are neither observed revenue nor probability intervals.",
        "metrics": {
            "Total annual market": f"€{tam:,}",
            "Serviceable annually": f"€{serviceable:,.0f}",
            "Base penetration": "5%",
        },
        "source": "Bottom-up scenario assumptions in dclab_rnd/scenario_room/worked_cases.py",
        "evidence": {
            "tiers": [
                {"tier": t, "accounts": n, "fit": f, "annual_eur": p}
                for t, n, f, p in tiers
            ],
            "penetration": penetration,
            "annual_scenarios_eur": scenario,
        },
        "mode": "Calculated business scenario · guided handoffs",
    }


def attach_plan(case):
    """Issue the walkthrough assignments with the same owner and budget checks as team work."""
    root = tw.TeamTask(
        id=case["key"],
        workspace_id="demo",
        project_id="home",
        problem_id=case["key"],
        brief_revision=1,
        requester=tw.Requester(team="home", thread_id="home"),
        owner_team="lead",
        question=case["question"],
        expected_output="Decision with evidence",
        done_criteria=["Check the evidence"],
        created_at=STAMP,
        status="accepted",
    )
    actor = tw.Actor(kind="agent", id="lead", team="lead")
    tasks = []
    reports = []
    analyst = {
        "fraud": "machine_learning",
        "churn": "machine_learning",
        "sizing": "business_analyst",
    }.get(case["key"], "data_science")
    for role, field, assignment in [
        ("business", "plan", "Define the decision and the comparison"),
        ("data_investigator", "audit", "Check the population, inputs and timing"),
        (analyst, "analysis", "Compare the feasible approaches"),
        ("reviewer", "checks", "Check the result against the decision rule"),
    ]:
        child = tw.delegate(
            root,
            id=f"{root.id}.{field}",
            owner_team=role,
            question=assignment,
            expected_output=field,
            done_criteria=[assignment],
            by=actor,
            thread_id="home",
            created_at=STAMP,
            siblings=tasks,
        )
        task = child.model_copy(update={"status": "complete"})
        step = tw.TeamAction(
            task_id=task.id,
            action_id=task.id + ".inspect",
            actor=tw.Actor(kind="agent", id=role, team=role),
            action="inspect",
            source="tool:worked_case_replay",
            input_revision=reports[-1].id if reports else root.id,
            status="simulated",
            ended_at=STAMP,
            output_ref=field,
            retry_key=task.id,
        )
        report = tw.build_report(
            task,
            [step],
            [],
            answer=case[field],
            next_task=tw.NextStep(closed=True),
            created_at=STAMP,
        )
        tasks.append(task)
        reports.append(report)
    lead = tw.build_report(
        root.model_copy(update={"status": "complete"}),
        [],
        reports,
        children=tasks,
        answer=case["decision"],
        limits=[case["limit"]],
        next_task=tw.NextStep(closed=True),
        created_at=STAMP,
    )
    case["assignments"] = [
        {
            "owner": r.owner,
            "task": r.assignment.question,
            "result": r.answer,
            "id": r.id,
            "parent": r.parent_task_id,
        }
        for r in reports
    ]
    case["team_report"] = {
        "id": lead.id,
        "status": lead.status,
        "simulated": lead.simulated,
        "child_reports": lead.child_reports,
    }
    return case


def build():
    return [
        attach_plan(c)
        for c in (
            fraud(),
            churn(),
            segmentation(),
            experiments(True),
            sizing(),
            experiments(False),
        )
    ]


if __name__ == "__main__":
    OUT.write_text(
        json.dumps(build(), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
