"""Write aggregate development results, with no example text or per-row predictions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[4]
DATA = ROOT / "data/downloads/gliner_attachment_pilot_v1"
RUNS = ROOT / "agent_runs/live_tests"
VARIANTS = ("without_time", "with_time")
STAGES = ("base", "tuned")


def read(path):
    return json.loads(path.read_text())


def paired_auc(y, a, b, blocks):
    """Paired 95% percentile interval for AUC(b) - AUC(a)."""
    groups = defaultdict(list)
    for index, block in enumerate(blocks):
        groups[block].append(index)
    items = [np.asarray(indices) for indices in groups.values()]
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(2000):
        pick = rng.integers(len(items), size=len(items))
        rows = np.concatenate([items[i] for i in pick])
        if np.unique(y[rows]).size != 2:
            continue
        draws.append(roc_auc_score(y[rows], b[rows]) - roc_auc_score(y[rows], a[rows]))
    assert len(draws) >= 1900
    return {
        "auc_difference": roc_auc_score(y, b) - roc_auc_score(y, a),
        "interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "draws": len(draws),
        "groups": len(items),
    }


def summarize(task, home, baseline):
    y = None
    scores = {}
    rows = {}
    for variant in VARIANTS:
        rows[variant] = {"xgboost": baseline["baseline"][variant]}
        for stage in STAGES:
            root = home / task / variant / stage
            pred = read(root / "predictions.json")
            arm = read(root / "metrics.json")
            labels = np.asarray(pred["truth"])
            score = np.asarray(pred["score"])
            assert len(score) == len(labels) == baseline["dev_rows"]
            assert np.sum(labels) == baseline["dev_positives"]
            assert set(labels) == {0, 1} and np.isfinite(score).all()
            assert np.all((0 <= score) & (score <= 1))
            if y is None:
                y = labels
            assert np.array_equal(labels, y)
            assert np.isclose(roc_auc_score(y, score), arm["auc"])
            assert np.isclose(average_precision_score(y, score), arm["ap"])
            scores[variant, stage] = score
            rows[variant][stage] = {
                **arm,
                "score_min": float(score.min()),
                "score_max": float(score.max()),
                "distinct_scores": int(np.unique(score).size),
                "scores_within_1e_6_of_half": int(np.count_nonzero(np.abs(score - 0.5) < 1e-6)),
                "predicted_positives": sum(label == pred["positive"] for label in pred["label"]),
            }
    blocks = range(len(y)) if task == "telco" else read(DATA / "hyperack_dev_groups.json")
    assert len(blocks) == len(y)
    comparisons = {
        f"time_effect_{stage}": paired_auc(y, scores["without_time", stage], scores["with_time", stage], blocks)
        for stage in STAGES
    }
    comparisons.update({
        f"tuning_effect_{variant}": paired_auc(y, scores[variant, "base"], scores[variant, "tuned"], blocks)
        for variant in VARIANTS
    })
    for variant in VARIANTS:
        xgb = np.asarray(read(DATA / f"{task}_xgboost_{variant}.json"))
        assert xgb.shape == y.shape and np.isfinite(xgb).all()
        assert np.isclose(roc_auc_score(y, xgb), rows[variant]["xgboost"]["auc"])
        comparisons[f"tuned_vs_xgboost_{variant}"] = paired_auc(y, xgb, scores[variant, "tuned"], blocks)
    return {"dataset": task, "split": "development_only", "baseline": baseline,
            "bootstrap_unit": "row" if task == "telco" else "source order creation date",
            "arms": rows, "comparisons": comparisons}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frame = read(DATA / "metrics.json")
    for task in sorted(frame):
        result = summarize(task, RUNS / args.run, frame[task])
        target = args.out / task / "metrics.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(target)


if __name__ == "__main__":
    main()
