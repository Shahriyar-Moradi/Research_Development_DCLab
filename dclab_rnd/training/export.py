"""Round 1's training files, from the store's sets, after the training check (Training Round 1, T4/T6, 2026-12-01).

Every export first asks ``check.passed()`` (a whole check, under a day old, nothing blocked) and then, set by set (the
latest version of each set whose verdict is ``train`` or ``pool``), keeps a train or dev row only when

- the :class:`check.Cleaner` does not drop it (identical to, or sharing a group or words with, a dev, sealed or exam row);
- its rights allow training (``inventory.rights_of``: ``use == "train"``); with ``providers=False`` a commercial model's
  rows are left out too, for round 1's ablation (every model is reported with and without them); with
  ``open_weights=False`` an open-weights model's rows (Qwen through OpenRouter) are left out, a second ablation: the owner
  closed their licence check on 2026-12-02, and these rows come from a weaker teacher, so round 1 measures what they add;
- its set's manifest says ``consent: train``.

**Language models** (m4, m5): ``train.jsonl`` and ``valid.jsonl`` (the names ``mlx_lm.lora`` reads) in the chat shape of
``store.export_chat`` (tools, messages, ``reasoning_content`` on assistant turns whose thinking was recorded), and beside
them ``meta.train.jsonl`` / ``meta.valid.jsonl``: per line, its set, id, source class and weight, so a trainer can weight
or leave out a source without rebuilding. **Classifiers** (m1, m2, m3, m6, m7_routing): ``rows/<point>/{train,dev}.jsonl``
in ``decision_models.train``'s shape: the label when one is confirmed (person, measured, benchmark, blind) or given by a
teacher, else the rule's answer (source ``rule``: the student then imitates the rule, and its card says so). An episode
(m6) gives one row per step: its state, its options and the action taken.

``MANIFEST.json`` names every set read, what was kept, dropped (and why) and the SHA-256 of every file written. A sealed
row is never read here except by the Cleaner, which only keeps its hashes.

    python -m dclab_rnd.training export --type m4_workflow_llm --out DIR [--no-providers] [--no-open-weights]
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from ..store.export_chat import lines_of
from ..store.layout import Layout
from . import check
from .inventory import rights_of

CONFIRMED = ("person", "measured", "benchmark", "blind", "teacher", "real", "written", "silver")
CLASSIFIER_TYPES = ("m1_students", "m2_workflow_decisions", "m3_ml_decisions", "m6_stepwise_decisions", "m7_routing")


class NotReady(RuntimeError):
    """The training check has not passed (or is stale): nothing is exported."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verdicts(records: Path) -> dict[str, str]:
    doc = json.loads((records / "TRAINING_CHECK.json").read_text(encoding="utf-8"))
    return {f"{s['model_type']}/{s['set']}": s["verdict"] for s in doc["sets"]}


def _sets(layout: Layout, model_type: str, verdicts: dict[str, str]) -> list[tuple[str, str, Path]]:
    return [(f, v, p) for f, v, p in check.latest_sets(layout, model_type) if verdicts.get(f"{model_type}/{f}") in ("train", "pool")]


def sampled(row: dict[str, Any], weight: float, salt: str = "round1") -> bool:
    """Whether a row of weight < 1 is kept: a draw seeded by its id, so the same rows are kept on every rebuild. This is
    how the owner's silver weight (0.5) is applied: ``mlx_lm.lora`` and GLiNER2 read no per-example weight."""
    if weight >= 1.0:
        return True
    h = int(hashlib.sha256(f"{salt}:{row.get('id')}".encode()).hexdigest()[:12], 16) / float(16 ** 12)
    return h < weight


def kept_rows(layout: Layout, model_type: str, folder: str, path: Path, guard: Any, providers: bool, counts: Counter,
              cleaner: Optional[check.Cleaner] = None, open_weights: bool = True) -> Iterable[tuple[str, dict[str, Any], Any]]:
    """(split, row, rights) for every train and dev row an export may use; every drop counted in ``counts``. ``cleaner``:
    the model type's (``Cleaner.for_type``: every set's sealed and dev rows and the exams), else this set's alone."""
    manifest = json.loads((path / "MANIFEST.json").read_text(encoding="utf-8")) if (path / "MANIFEST.json").is_file() else {}
    if manifest.get("consent", "train") != "train":
        counts[f"{folder}: the set's consent is {manifest.get('consent')}"] += 1
        return
    cleaner = cleaner or check.Cleaner(path, guard)
    for split in ("train", "dev"):
        for row in check._rows(path / f"{split}.jsonl"):
            why = cleaner.blocked(row, path) or cleaner.drop(row, split)
            if why:
                counts[f"{split}: {why}"] += 1
                continue
            rights = rights_of(row)
            if rights.use != "train":
                counts[f"{split}: rights ({rights.source_class}/{rights.use})"] += 1
                continue
            if not providers and rights.source_class == "commercial_model":
                counts[f"{split}: a commercial model's row (the ablation without providers)"] += 1
                continue
            if not open_weights and rights.source_class == "open_weights_model":
                counts[f"{split}: an open-weights model's row (the ablation without open-weights models)"] += 1
                continue
            if split == "train" and not sampled(row, rights.weight):
                counts[f"{split}: left out by its weight ({rights.source_class}, {rights.weight})"] += 1
                continue
            yield split, row, rights


def _ready(records: Path, layout: Layout, model_type: str) -> None:
    check.not_busy()
    ok, why = check.passed(records, store=Path(layout.root), model_type=model_type)
    if not ok:
        raise NotReady(why)


def _finish(out: Path, doc: dict[str, Any]) -> dict[str, Any]:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.json")
    doc["files"] = {p.relative_to(out).as_posix(): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files}
    doc["at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (out / "MANIFEST.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return doc


# Each example must fit the recipe's context (3 characters a token, a safe side for code and JSON) and a long trajectory
# gives a few of its turns, not hundreds (2026-12-01: 20 m5 trajectories split at every turn gave 2,833 examples up to
# 845 KB each, far past a 16K-token window; the whole m5 export would have been about 10 GB).
LIMITS = {"m4_workflow_llm": {"chars": 8192 * 3, "turns": None}, "m5_solver_llm": {"chars": 16384 * 3, "turns": 8}}


def _size(x: Any) -> int:
    return len(json.dumps(x, ensure_ascii=False, default=str))


def per_turn(line: dict[str, Any], chars: Optional[int] = None, turns: Optional[int] = None, counts: Optional[Counter] = None) -> list[dict[str, Any]]:
    """One example per assistant turn: the problem (the system message and the first user message) and as many of the
    turns just before it as fit ``chars``, ending at that turn. ``mlx_lm.lora --mask-prompt`` computes the loss on an
    example's last message only, so this is how every assistant turn is learned, each with its nearest context. With
    ``turns``, at most that many turns of one row, spread evenly and always the last. A turn that does not fit with its
    problem is left out and counted; the store keeps every row whole (this is the training file only)."""
    counts = counts if counts is not None else Counter()
    messages = line.get("messages") or []
    cuts = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"]
    if not cuts:
        counts["rows with no assistant turn to learn"] += 1
        return []
    if turns is not None and len(cuts) > turns:
        step = (len(cuts) - 1) / (turns - 1) if turns > 1 else 0
        picked = sorted({cuts[round(k * step)] for k in range(turns)} | {cuts[-1]})
        counts["turns left out of long rows (at most %d a row)" % turns] += len(cuts) - len(picked)
        cuts = picked
    first_user = next((i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"), None)
    anchors = [i for i in (0 if messages and messages[0].get("role") == "system" else None, first_user) if i is not None]
    out = []
    for cut in cuts:
        keep = [i for i in anchors if i < cut]
        if chars is None:
            body = list(range(cut + 1))
        else:
            budget = chars - _size(line.get("tools") or []) - sum(_size(messages[i]) for i in keep) - _size(messages[cut])
            if budget < 0:
                counts["turns too long for the context even alone"] += 1
                continue
            body = [cut]
            for i in range(cut - 1, -1, -1):
                if i in keep:
                    continue
                cost = _size(messages[i])
                if cost > budget:
                    counts["examples whose earliest turns were left out to fit the context"] += 1
                    break
                budget -= cost
                body.insert(0, i)
            body = sorted(set(keep) | set(body))
        if len(body) < 2 or body[-1] != cut:  # mask_prompt needs a prompt before the turn it learns
            counts["assistant turns with nothing before them"] += 1
            continue
        out.append({**line, "messages": [messages[i] for i in body]})
    return out


def export_llm(model_type: str, out: Path, layout: Optional[Layout] = None, *, providers: bool = True,
               records: Path = check.RECORDS, turns: bool = True, limit: Optional[int] = None, open_weights: bool = True) -> dict[str, Any]:
    from ..store import exams

    layout = layout or Layout()
    _ready(records, layout, model_type)
    guard, verdicts = exams.guard(layout), _verdicts(records)
    cleaner = check.Cleaner.for_type(layout, model_type, guard, check.exam_index(layout))
    out.mkdir(parents=True, exist_ok=True)
    names = {"train": "train", "dev": "valid"}
    handles = {s: (out / f"{n}.jsonl").open("w", encoding="utf-8") for s, n in names.items()}
    metas = {s: (out / f"meta.{n}.jsonl").open("w", encoding="utf-8") for s, n in names.items()}
    dropped: Counter = Counter()
    kept: dict[str, Counter] = defaultdict(Counter)
    by_source: Counter = Counter()
    examples: Counter = Counter()
    windows: Counter = Counter()
    longest = 0
    try:
        for folder, version, path in _sets(layout, model_type, verdicts):
            for split, row, rights in kept_rows(layout, model_type, folder, path, guard, providers, dropped, cleaner, open_weights):
                if limit is not None and kept[folder][split] >= limit:
                    continue
                line, why = next(lines_of([row], folder.startswith("reasoning/final_turn")))
                if line is None:
                    dropped[f"{split}: {why}"] += 1
                    continue
                limits = LIMITS.get(model_type, {})
                for n, example in enumerate(per_turn(line, limits.get("chars"), limits.get("turns"), windows) if turns else [line]):
                    text = json.dumps(example, ensure_ascii=False, default=str)
                    longest = max(longest, len(text))
                    handles[split].write(text + "\n")
                    metas[split].write(json.dumps({"set": f"{folder}/{version}", "id": row.get("id"), "turn": n, "source_class": rights.source_class,
                                                   "source": rights.source, "weight": rights.weight}) + "\n")
                    examples[split] += 1
                kept[folder][split] += 1
                by_source[f"{split}/{rights.source_class}"] += 1
    finally:
        for h in [*handles.values(), *metas.values()]:
            h.close()
    return _finish(out, {"model_type": model_type, "kind": "llm", "providers": providers, "open_weights": open_weights, "per_turn": turns, "limit": limit,
                         "examples": dict(examples), "windows": dict(windows), "limits": LIMITS.get(model_type), "sets": {k: dict(v) for k, v in sorted(kept.items())},
                         "by_source": dict(by_source), "dropped": dict(dropped), "longest_line_chars": longest,
                         "shape": "tools + messages, reasoning_content on assistant turns with recorded thinking (store.export_chat)",
                         "weight_applied": "a train row of weight w < 1 is kept with probability w, seeded by its id (sampled())",
                         "sealed": "never exported"})


ID_PART = re.compile(r"^(?:[a-z]{0,4}[0-9a-f]{8,}|\d+)$")
NAMED_ID = re.compile(r"^([a-z]+(?:_[a-z]+)*)[-_](?=[0-9a-f-]*\d)[0-9a-f][0-9a-f-]{5,}$")  # coordinator-469d0494115b, task_175c1283...
DATED_ID = re.compile(r"^\d{8}-\d{6}(?:-[0-9a-f]+)?$")  # 20261026-011838-cabdda


def step_label(action: Any) -> Any:
    """An episode step's action as a class: an identifier inside it is dropped, a named one keeps its name (2026-12-02/03).

    ``walk`` steps were recorded as ``draft_event:<draft>:<n>``, ``decision:<record id>``,
    ``agent_run:coordinator-<run id>``: as labels nearly every row was its own class (125,660 classes in 134,173 rows),
    and the classifier's one-vs-rest coefficients grew to 91 GB. The kind of step is the decision; its id is not:
    ``agent_run:coordinator-469d0494115b`` is ``agent_run:coordinator``. ``move:run_stage`` and ``run_stage:WF-04>WF-05``
    keep every part."""
    if not isinstance(action, str):
        return action
    parts = []
    for part in action.split(":"):
        if ID_PART.match(part) or DATED_ID.match(part):
            continue
        named = NAMED_ID.match(part)
        parts.append(named.group(1) if named else part)
    return ":".join(parts) or action


def classifier_rows(row: dict[str, Any], folder: str) -> list[dict[str, Any]]:
    """A stored row in ``decision_models.train``'s shape (several for an episode: one per step)."""
    prov = row.get("provenance") or {}
    group = row.get("split_group") or (f"project:{prov['project']}" if prov.get("project") else
                                       f"draft:{prov['draft']}" if prov.get("draft") else f"row:{row.get('id')}")
    if isinstance(row.get("steps"), list):  # an episode: the next step, decided one at a time
        out = []
        for step in row["steps"]:
            if not isinstance(step, dict) or step.get("action") is None or not isinstance(step.get("state"), dict):
                continue
            action = step_label(step["action"] if isinstance(step["action"], (str, int, bool)) else json.dumps(step["action"], sort_keys=True)[:120])
            out.append({"record": f"{row.get('id')}#{step.get('n')}", "point": f"{folder}.next_step", "state": step["state"],
                        "options": list(step.get("options") or []), "group": group, "split": row.get("split"),
                        "label": {"value": action, "source": "recorded"}})
        return out
    from dclab_core.answerers import _option  # a yes/no point's "yes"/"no" are True/False, as the classifier reads its options

    rule = next((a.get("value") for a in row.get("answers") or [] if isinstance(a, dict) and a.get("by") == "rule"), None)
    if row.get("label") is not None and str(row.get("label_source") or "") in CONFIRMED:
        label = {"value": _option(row["label"]), "source": row["label_source"]}
    elif rule is not None:
        label = {"value": _option(rule), "source": "rule"}
    else:
        return []
    return [{"record": row.get("id"), "point": row.get("point") or folder, "state": row.get("state") or {}, "options": list(row.get("options") or []),
             "group": group, "split": row.get("split"), "value_used": rule, "label": label}]


def export_classifiers(model_type: str, out: Path, layout: Optional[Layout] = None, *, providers: bool = True,
                       records: Path = check.RECORDS, open_weights: bool = True) -> dict[str, Any]:
    from ..store import exams

    layout = layout or Layout()
    _ready(records, layout, model_type)
    guard, verdicts = exams.guard(layout), _verdicts(records)
    cleaner = check.Cleaner.for_type(layout, model_type, guard, check.exam_index(layout))
    dropped: Counter = Counter()
    points: dict[str, Counter] = defaultdict(Counter)
    sources: dict[str, Counter] = defaultdict(Counter)
    files: dict[tuple[str, str], Any] = {}
    try:
        for folder, version, path in _sets(layout, model_type, verdicts):
            for split, row, rights in kept_rows(layout, model_type, folder, path, guard, providers, dropped, cleaner, open_weights):
                for r in classifier_rows(row, folder):
                    point = str(r["point"])
                    key = (point, split)
                    if key not in files:
                        (out / "rows" / point).mkdir(parents=True, exist_ok=True)
                        files[key] = (out / "rows" / point / f"{split}.jsonl").open("w", encoding="utf-8")
                    files[key].write(json.dumps({**r, "source_class": rights.source_class, "weight": rights.weight}, default=str) + "\n")
                    points[point][split] += 1
                    sources[point][r["label"]["source"]] += 1
    finally:
        for h in files.values():
            h.close()
    return _finish(out, {"model_type": model_type, "kind": "classifier", "providers": providers, "open_weights": open_weights,
                         "points": {p: {"rows": dict(c), "label_sources": dict(sources[p])} for p, c in sorted(points.items())},
                         "dropped": dict(dropped), "sealed": "never exported",
                         "weight_applied": "a train row of weight w < 1 is kept with probability w, seeded by its id (sampled())"})


def export(model_type: str, out: Path, layout: Optional[Layout] = None, *, providers: bool = True, records: Path = check.RECORDS,
           limit: Optional[int] = None, open_weights: bool = True) -> dict[str, Any]:
    if model_type in check.LLM_TYPES:
        return export_llm(model_type, out, layout, providers=providers, records=records, limit=limit, open_weights=open_weights)
    if model_type in CLASSIFIER_TYPES:
        return export_classifiers(model_type, out, layout, providers=providers, records=records, open_weights=open_weights)
    raise ValueError(f"{model_type}: round 1 exports no training file for it (m7_judges: its rows have no answer to learn but a score "
                     "repeated word for word in its sealed rows; m8_retrieval: too few rows)")


__all__ = ["export", "export_llm", "per_turn", "export_classifiers", "sampled", "classifier_rows", "kept_rows", "NotReady", "CLASSIFIER_TYPES", "sha256"]
