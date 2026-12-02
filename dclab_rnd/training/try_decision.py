"""Try a trained decision model yourself (the owner, 2026-12-02: "i want to have test by myself and see evaluation and review each models").

``python -m dclab_rnd.training try-decision --run RUN_DIR`` asks, one decision at a time:

1. which decision (a numbered list of the points in the dev rows);
2. starts from a real dev example of that point (its question, its facts, its options, its right answer);
3. lets you change any fact (``column=customer_id``, ``uniqueness=all``; ``column`` also rewrites ``name_tokens``);
4. shows the model's probability for every option (calibrated with the temperature ``score-options`` fitted, when the run
   has one), the option it picks, and, for an unchanged example, whether it is right.

Nothing is written into the store; every question and answer of the session is kept in
``RUN_DIR/try_sessions/<time>.jsonl`` for your review. ``--base REPO`` tries a base model alone (before training).
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

from . import option_scoring as OS


def name_tokens(name: str) -> list[str]:
    """``customerID``, ``customer_id`` and ``Customer-Id`` all give ``["customer", "id"]``."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return [t.lower() for t in re.split(r"[^A-Za-z0-9]+", spaced) if t]


def examples(path: Path) -> dict[str, list[dict[str, Any]]]:
    """The dev rows by point, as (user message, right answer)."""
    by: dict[str, list[dict[str, Any]]] = {}
    with Path(path).open() as fh:
        for line in fh:
            row = json.loads(line)
            user = json.loads(row["messages"][1]["content"])
            by.setdefault(user["point"], []).append({"system": row["messages"][0]["content"], "user": user,
                                                     "gold": json.loads(row["messages"][2]["content"])["answer"]})
    return by


def parse_value(text: str) -> Any:
    """``all`` stays a string; ``3``, ``true``, ``null``, ``["a","b"]`` are read as JSON."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def apply_edits(user: dict[str, Any], edits: list[str]) -> dict[str, Any]:
    """``key=value`` changes to the example's facts (``state``); ``column`` also rewrites ``name_tokens``."""
    out = json.loads(json.dumps(user))
    state = out.setdefault("state", {})
    for edit in edits:
        if "=" not in edit:
            raise ValueError(f"{edit!r}: write key=value")
        key, value = edit.split("=", 1)
        key = key.strip()
        state[key] = parse_value(value.strip())
        if key == "column" and isinstance(state[key], str):
            state["name_tokens"] = name_tokens(state[key])
    return out


def answer(scorer: OS.Scorer, system: str, user: dict[str, Any], temperature: float = 1.0) -> dict[str, Any]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(user)}]
    logprobs = scorer(messages, list(user["options"]))
    probs = OS.softmax(logprobs, temperature).tolist()
    ranked = sorted(zip(user["options"], probs), key=lambda x: -x[1])
    return {"pick": ranked[0][0], "probabilities": {o: round(p, 4) for o, p in ranked}, "logprobs": logprobs, "temperature": temperature}


def temperature_of(run_dir: Optional[Path]) -> float:
    """The temperature ``score-options`` fitted on this run's dev rows (its latest scoring), else 1 (raw)."""
    if run_dir is None:
        return 1.0
    sums = sorted((run_dir / "option_scoring").glob("*/SUMMARY.json")) if (run_dir / "option_scoring").is_dir() else []
    if not sums:
        return 1.0
    return float(json.loads(sums[-1].read_text())["temperatures"]["all"])


def show(user: dict[str, Any], result: dict[str, Any], gold: Optional[str], say: Callable[[str], None] = print) -> None:
    say(f"\nQuestion: {user.get('question')}  ({user.get('point')})")
    say("Facts:    " + ", ".join(f"{k}={json.dumps(v)}" for k, v in user.get("state", {}).items()))
    for option, p in result["probabilities"].items():
        bar = "#" * int(round(p * 30))
        mark = "  <- model" if option == result["pick"] else ""
        mark += "  (right answer)" if gold is not None and option == gold else ""
        say(f"  {option:<22} {p:6.1%} {bar}{mark}")
    if gold is not None:
        say("Right." if result["pick"] == gold else f"Wrong: the right answer is {gold}.")
    else:
        say("(changed example: no right answer is known)")


def session(scorer: OS.Scorer, dev: Path, log: Path, temperature: float, read: Callable[[str], str] = input,
            say: Callable[[str], None] = print, seed: int = 0) -> int:
    """The interactive loop; returns how many questions were asked."""
    by = examples(dev)
    points = sorted(by)
    rng = random.Random(seed)
    log.parent.mkdir(parents=True, exist_ok=True)
    asked = 0
    say(f"Calibration temperature: {temperature:.2f} ({'fitted by score-options' if temperature != 1.0 else 'raw: run score-options first to calibrate'})")
    while True:
        say("\nDecisions:")
        for i, p in enumerate(points, 1):
            say(f"  {i:>2}. {p}  ({len(by[p])} dev examples)")
        choice = read("Pick a number (q to stop): ").strip()
        if choice.lower() in ("q", "quit", "exit", ""):
            return asked
        if not choice.isdigit() or not 1 <= int(choice) <= len(points):
            say("Give a number from the list.")
            continue
        point = points[int(choice) - 1]
        example = rng.choice(by[point])
        user, gold = example["user"], example["gold"]
        while True:
            result = answer(scorer, example["system"], user, temperature)
            show(user, result, gold, say)
            with log.open("a") as fh:
                fh.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "user": user, "gold": gold, **result}) + "\n")
            asked += 1
            edits = read("Change facts (key=value, space-separated), n for another example, b for the list: ").strip()
            if edits.lower() == "b":
                break
            if edits.lower() == "n":
                example = rng.choice(by[point])
                user, gold = example["user"], example["gold"]
                continue
            if not edits:
                continue
            try:
                user, gold = apply_edits(user, edits.split()), None
            except ValueError as exc:
                say(str(exc))
