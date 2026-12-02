"""Option scoring: a decision answered as a probability over its options, not as written text (the owner, 2026-12-02).

The decision LLM (recipe ``decision_llm``) is trained to write ``{"answer": "<option>"}``. Here the same tuned model is
asked how likely each option is instead: every option's whole answer is scored (the sum of the log-probabilities of
its tokens after the part all options share), and a softmax over the options gives a probability for each.

Why: a probability lets routing abstain (``ledger/routing``: below a threshold the rule answers), and calibration makes
"90 % sure" mean right about 90 % of the time. The idea is Unsloth's decision model (a new head over the options); this
is the version that runs on this Mac with MLX and needs no new training: the head is the model's own answer.

Steps, all on the dev rows of ``data/decision_llm/valid.jsonl`` (the sealed rows are never exported, never read here):

1. ``load_rows``: at most ``per_point`` rows per decision point, drawn with a seed;
2. ``score_rows``: each option's log-probability from a ``scorer`` (``mlx_scorer`` for a real model);
3. ``cross_fit``: one temperature, fitted on one half of the rows and applied to the other (and back), so no row is
   calibrated on itself. One number is fitted, so rows of one table in both halves hardly matter;
4. ``summary``: accuracy per point and macro, the calibration error (ECE) before and after, and the abstain curve
   (at each threshold: the share answered and their accuracy).

``python -m dclab_rnd.training score-options --run RUN_DIR`` (or ``--base REPO`` for the model before training).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np

THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
TEMPERATURES = tuple(float(t) for t in np.exp(np.linspace(math.log(0.05), math.log(20.0), 241)))
BINS = 10

Scorer = Callable[[list[dict[str, str]], list[str]], list[float]]


def answer_text(option: str) -> str:
    """The assistant's answer exactly as the training rows write it."""
    return json.dumps({"answer": option})


def load_rows(path: Path, per_point: Optional[int] = 200, seed: int = 0) -> list[dict[str, Any]]:
    """Dev rows: the prompt (system and user), the options, the right option and the point."""
    by_point: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with Path(path).open() as fh:
        for line in fh:
            row = json.loads(line)
            msgs = row["messages"]
            user = json.loads(msgs[1]["content"])
            gold = json.loads(msgs[2]["content"])["answer"]
            options = list(user["options"])
            if gold not in options or len(options) < 2:
                continue
            by_point[user["point"]].append({"point": user["point"], "options": options, "gold": gold,
                                            "messages": msgs[:2], "key": hashlib.sha256(msgs[1]["content"].encode()).hexdigest()[:16]})
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for point in sorted(by_point):
        rows = by_point[point]
        if per_point is not None and len(rows) > per_point:
            rows = rng.sample(rows, per_point)
        out.extend(rows)
    return out


def score_rows(rows: Iterable[dict[str, Any]], scorer: Scorer, on_row: Optional[Callable[[dict[str, Any]], None]] = None) -> list[dict[str, Any]]:
    """Each row with ``logprobs``, one per option, in the options' order."""
    out = []
    for row in rows:
        lp = [float(x) for x in scorer(row["messages"], row["options"])]
        if len(lp) != len(row["options"]) or not all(math.isfinite(x) for x in lp):
            raise ValueError(f"the scorer gave {lp} for {len(row['options'])} options ({row['point']})")
        scored = {**row, "logprobs": lp}
        out.append(scored)
        if on_row:
            on_row(scored)
    return out


def softmax(logprobs: list[float], temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logprobs, dtype=float) / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def nll(rows: list[dict[str, Any]], temperature: float) -> float:
    return float(-np.mean([math.log(max(softmax(r["logprobs"], temperature)[r["options"].index(r["gold"])], 1e-12)) for r in rows]))


def fit_temperature(rows: list[dict[str, Any]]) -> float:
    """The temperature with the lowest negative log-likelihood on these rows (a grid: no optimiser to trust)."""
    if not rows:
        return 1.0
    return min(TEMPERATURES, key=lambda t: nll(rows, t))


def half(row: dict[str, Any]) -> int:
    return int(row["key"], 16) % 2


def cross_fit(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    """Every row with ``p_raw`` and ``p_cal``; the calibrated one uses the temperature fitted on the other half."""
    halves = {h: [r for r in rows if half(r) == h] for h in (0, 1)}
    temps = {h: fit_temperature(halves[1 - h]) for h in (0, 1)}
    out = []
    for r in rows:
        out.append({**r, "p_raw": softmax(r["logprobs"]).tolist(), "p_cal": softmax(r["logprobs"], temps[half(r)]).tolist()})
    return out, {"half_0": temps[0], "half_1": temps[1], "all": fit_temperature(rows)}


def ece(confidence: list[float], correct: list[bool], bins: int = BINS) -> Optional[float]:
    """Expected calibration error: in equal-width bins of confidence, |accuracy - confidence|, weighted by the bin's size."""
    if not confidence:
        return None
    conf = np.asarray(confidence, dtype=float)
    hit = np.asarray(correct, dtype=float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() / len(conf) * abs(hit[m].mean() - conf[m].mean())
    return round(float(total), 4)


def _block(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    picks = [int(np.argmax(r[key])) for r in rows]
    conf = [float(max(r[key])) for r in rows]
    hit = [r["options"][i] == r["gold"] for r, i in zip(rows, picks)]
    curve = []
    for t in THRESHOLDS:
        kept = [h for h, c in zip(hit, conf) if c >= t]
        curve.append({"threshold": t, "answered": round(len(kept) / len(hit), 4) if hit else None,
                      "accuracy": round(sum(kept) / len(kept), 4) if kept else None})
    return {"accuracy": round(sum(hit) / len(hit), 4) if hit else None, "ece": ece(conf, hit),
            "mean_confidence": round(float(np.mean(conf)), 4) if conf else None, "abstain_curve": curve}


def summary(rows: list[dict[str, Any]], temperatures: dict[str, float]) -> dict[str, Any]:
    by_point: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_point[r["point"]].append(r)
    points = {}
    for p in sorted(by_point):
        rs = by_point[p]
        points[p] = {"rows": len(rs), "options": len(rs[0]["options"]),
                     "majority": round(max(sum(r["gold"] == o for r in rs) for o in rs[0]["options"]) / len(rs), 4),
                     "raw": _block(rs, "p_raw"), "calibrated": _block(rs, "p_cal")}
    accs = [v["calibrated"]["accuracy"] for v in points.values() if v["rows"] >= 20]
    return {"rows": len(rows), "points": points, "temperatures": temperatures,
            "all": {"raw": _block(rows, "p_raw"), "calibrated": _block(rows, "p_cal")},
            "macro_accuracy_points_with_20_rows": round(float(np.mean(accs)), 4) if accs else None,
            "note": "dev rows only; the temperature of a row is fitted on the other half; the sealed gate is a separate, single run"}


def mlx_scorer(model: str, adapter_path: Optional[str] = None) -> Scorer:
    """A real model through MLX: every option's answer is a whole chat (same template as training); the shared prompt is read once."""
    import mlx.core as mx
    from mlx_lm import load

    net, tok = load(model, adapter_path=adapter_path)

    def ids(encoded: Any) -> list[int]:  # a list, or (newer transformers) a mapping holding input_ids
        if hasattr(encoded, "keys"):
            encoded = encoded["input_ids"]
        return [int(t) for t in encoded]

    from mlx_lm.models.cache import make_prompt_cache

    def sequences(messages: list[dict[str, str]], options: list[str]) -> tuple[list[list[int]], int]:
        seqs = [ids(tok.apply_chat_template(messages + [{"role": "assistant", "content": answer_text(o)}], tokenize=True))
                for o in options]
        shared = 0
        while all(len(s) > shared + 1 for s in seqs) and len({s[shared] for s in seqs}) == 1:
            shared += 1
        return seqs, shared

    def cached(messages: list[dict[str, str]], options: list[str]) -> list[float]:
        """The shared prompt read once; each option's own tokens read from a copy of its state (about 8 times faster)."""
        seqs, shared = sequences(messages, options)
        cache = make_prompt_cache(net)
        last = net(mx.array([seqs[0][:shared]]), cache=cache)[0, -1].astype(mx.float32)
        last = last - mx.logsumexp(last)
        # an attention layer's cache is cut back to the prompt; a recurrent layer's state is copied into new arrays, because
        # MLX writes ``a[...] = v`` into the array object itself, so a kept reference would change with it
        saved = [None if c.is_trimmable() else [None if a is None else a * 1 for a in c.state] for c in cache]
        mx.eval(last, *[a for st in saved if st for a in st if a is not None])
        out = []
        for s in seqs:
            for c, st in zip(cache, saved):
                if st is None:
                    c.trim(c.offset - shared)
                else:
                    c.state = [None if a is None else a * 1 for a in st]
            tail = s[shared:]
            total = last[tail[0]]
            if len(tail) > 1:
                lg = net(mx.array([tail[:-1]]), cache=cache)[0].astype(mx.float32)
                lg = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
                total = total + mx.take_along_axis(lg, mx.array(tail[1:])[:, None], axis=-1).sum()
            out.append(float(total))
        return out

    checked = {"rows": 0}

    def score(messages: list[dict[str, str]], options: list[str]) -> list[float]:
        """The cached way, checked against the whole-sequence way on the first rows; any difference and the whole way serves."""
        if 0 <= checked["rows"] < 3:
            slow, fast = full(messages, options), cached(messages, options)
            if max(abs(a - b) for a, b in zip(slow, fast)) > 0.25:  # bfloat16: two ways of one sum differ by up to ~0.2
                checked["rows"] = -1
                print(f"option scoring: the cached scores {fast} differ from the whole ones {slow}: the whole way serves", flush=True)
            else:
                checked["rows"] += 1
            return slow
        return full(messages, options) if checked["rows"] < 0 else cached(messages, options)

    def full(messages: list[dict[str, str]], options: list[str]) -> list[float]:
        """The reference: every option's whole sequence on its own (no padding: a padded batch drifted by up to 0.56)."""
        seqs, shared = sequences(messages, options)
        out = []
        for s in seqs:
            logits = net(mx.array([s[:-1]]))[0, shared - 1:, :].astype(mx.float32)  # only the positions that predict the option
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            out.append(float(mx.take_along_axis(logp, mx.array(s[shared:])[:, None], axis=-1).sum()))
        return out

    return score


def run_model(run_dir: Optional[Path], base: Optional[str], bundle: Path) -> tuple[str, Optional[str], dict[str, Any]]:
    """The model to load: a training run's base and adapter, or a base alone (the model before training)."""
    lock_path = bundle / "bases.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}
    if run_dir is not None:
        record = json.loads((run_dir / "run.json").read_text())
        if record.get("failed"):
            raise SystemExit(f"{run_dir}: the run failed ({record['failed']}): its adapter is not used")
        repo = record["base"]
        return lock.get(repo, {}).get("path", repo), str(run_dir / "adapter"), {"run": str(run_dir), "base": repo,
                                                                                "base_revision": record.get("base_revision")}
    repo = base or ""
    return lock.get(repo, {}).get("path", repo), None, {"run": None, "base": repo, "base_revision": lock.get(repo, {}).get("revision")}


def write(out: Path, scored: list[dict[str, Any]], doc: dict[str, Any]) -> list[Path]:
    """Every row's scores kept whole (prompt key, options, log-probabilities, both probabilities), then the summary."""
    out.mkdir(parents=True, exist_ok=True)
    rows_path, sum_path = out / "option_scores.jsonl", out / "SUMMARY.json"
    with rows_path.open("w") as fh:
        for r in scored:
            fh.write(json.dumps({k: r[k] for k in ("key", "point", "options", "gold", "logprobs", "p_raw", "p_cal")}) + "\n")
    sum_path.write_text(json.dumps(doc, indent=1) + "\n")
    return [rows_path, sum_path]
