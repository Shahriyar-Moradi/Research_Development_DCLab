"""The one check before any training (Training Round 1, 2026-12-01): ``make training-check``.

It reads the latest version of every set of every model type once (sealed rows only by key and hash) and, per set:

- **rights**: every train and dev row's source class and allowed use (``inventory.rights_of``), with the weight a trainer
  gives it; rows a provider wrote are counted by name, never mixed in silently;
- **contamination** (:class:`Cleaner`): a train or dev row that is the same raw row as a sealed or frozen-exam row
  (its key) → **blocked**; a row identical to one, sharing its group (a table, a project, a draft) or its words (lower
  case, spaces collapsed; never a decision row's banded state, which repeats across tables by design), and a train row
  doing so with a dev row, is **dropped** by the export and counted here;
- **quality**: labels and where they come from, the largest label's share, how many rows carry recorded reasoning;
- **verdict**: ``train``, ``pool`` (too few rows alone: train it with its family), ``skip`` (nothing trainable) or
  ``blocked`` (contaminated: no export may read it until fixed).

It writes ``training_records/TRAINING_CHECK.json`` and ``.md`` and ``training_records/RIGHTS_INVENTORY.json`` (both kept
on this machine, never committed: they name sets, not rows), and returns 1 when any set is blocked. It never writes a set.

    python -m dclab_rnd.training check [--type m4_workflow_llm] [--limit N]
    python -m dclab_rnd.training inventory [--type ...]
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from dclab_core.store import MODEL_TYPES

from ..store import exams
from ..store.layout import Layout, jsonl_lines
from .inventory import rights_of, rights_of_origin

REPO = Path(__file__).resolve().parents[2]
RECORDS = REPO / "training_records"
LAKE_MANIFEST = REPO / "research" / "llm-fine-tuning" / "experiments" / "lake" / "MANIFEST.json"
LLM_TYPES = ("m4_workflow_llm", "m5_solver_llm")
MIN_TRAIN = {"llm": 30, "classifier": 50}  # below: pooled with its family, never trained alone
NOT_TRAINED = {"m8_retrieval": "135 train rows: a model would only memorise them (the plan of 2026-12-01); keep collecting"}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def latest_sets(layout: Layout, model_type: str) -> list[tuple[str, str, Path]]:
    """(folder, version, folder path) of the latest version of every set of a type: a version folder holds a MANIFEST.json."""
    base = layout.sets(model_type)
    latest: dict[str, tuple[int, str, Path]] = {}
    for manifest in sorted(base.rglob("MANIFEST.json")) if base.is_dir() else []:
        version = manifest.parent.name
        if not re.fullmatch(r"v\d+", version):
            continue
        folder = manifest.parent.parent.relative_to(base).as_posix()
        n = int(version[1:])
        if folder not in latest or n > latest[folder][0]:
            latest[folder] = (n, version, manifest.parent)
    return [(f, v, p) for f, (_, v, p) in sorted(latest.items())]


def text_key(row: dict[str, Any]) -> Optional[str]:
    """A hash of the row's words, lower case and spaces collapsed (None for a decision row: its state repeats by design)."""
    messages = row.get("messages")
    if isinstance(messages, list) and messages:
        text = " ".join(str(m.get("content") or "") for m in messages if isinstance(m, dict) and m.get("role") in ("user", "assistant"))
    elif isinstance(row.get("text"), str):
        text = row["text"]
    elif isinstance(row.get("steps"), list):
        text = json.dumps(row["steps"], sort_keys=True, ensure_ascii=False, default=str)[:20000]
    else:
        return None
    norm = re.sub(r"\s+", " ", text.lower()).strip()
    return _sha(norm) if len(norm) >= 20 else None


def has_reasoning(row: dict[str, Any]) -> bool:
    if row.get("reasoning"):
        return True
    for m in row.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("reasoning_content") or m.get("thinking")):
            return True
    return any(isinstance(s, dict) and (s.get("reasoning") or s.get("thinking")) for s in row.get("steps") or [])


def label_of(row: dict[str, Any]) -> Optional[str]:
    if row.get("label") is not None:
        return json.dumps(row["label"], sort_keys=True, default=str)[:200]
    for a in row.get("answers") or []:
        if isinstance(a, dict) and a.get("by") == "rule" and a.get("value") is not None:
            return json.dumps(a["value"], sort_keys=True, default=str)[:200]
    if row.get("outcome") is not None and "steps" in row:
        return str(row["outcome"])[:200]
    if str(row.get("schema_version") or "").startswith("dclab_core.judged_example"):  # a judge learns the preference, else the score
        if row.get("preferred") is not None:
            return f"preferred:{row['preferred']}"
        if row.get("score") is not None:
            return f"score:{float(row['score']):.2f}"
    return None


def group_key(row: dict[str, Any]) -> str:
    """The row's group for the split check: its table, project or draft (``exams.group_of``). A row whose group would be its
    raw entry alone (a day's log of unrelated model requests or decisions) is its own group: one log file holds thousands
    of independent records, and dropping all of them for one sealed neighbour would throw away good rows for nothing."""
    group = exams.group_of(row)
    return exams.row_key(row) if group.startswith("entry:") else group


def _rows(path: Path, limit: Optional[int] = None) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    n = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except ValueError as exc:
                raise StoreBusy(f"{path}: a line that is not whole JSON ({exc}); a store run may be writing it: run again when it ends") from exc
            n += 1
            if limit is not None and n >= limit:
                return


def exam_index(layout: Layout) -> dict[str, Any]:
    """Every frozen exam's rows: their keys and contents (the exam's own items), their groups and their words (read once
    from the sealed files they name). A training row matching any of them is held out, whatever set it sits in."""
    out: dict[str, Any] = {"keys": {}, "contents": {}, "groups": set(), "texts": set()}
    wanted: dict[str, set[str]] = defaultdict(set)
    for e in exams.all_exams(layout):
        for i in e.items():
            out["keys"][i.id] = out["contents"][i.content] = f"{e.model_type} {e.version}"
            out["groups"].add(i.group)
            wanted[i.set].add(i.id)
    for where, ids in wanted.items():
        mt, rest = where.split("/", 1)
        for row in _rows(layout.sets(mt, *rest.split("/"), "sealed.jsonl")):
            if exams.row_key(row) in ids:
                t = text_key(row)
                if t:
                    out["texts"].add(t)
    return out


class Cleaner:
    """What a training export drops so that dev, sealed and the frozen exams stay clean, and what blocks a set: built once
    per model type over **every** latest set of the type (the export merges them into one train file and one valid
    file, so a row of set A must not carry the words of set B's sealed row), and every frozen exam's rows.

    **Blocks**: a train or dev row that *is* a sealed row of the type or a frozen exam's row (the same raw row: its key).
    The store's one split rule should make that impossible, so it means a bug: nothing of the set is exported until fixed.

    **Drops** (counted, never silent): a row identical to a sealed or exam row (its content), sharing its group (a table,
    a project, a draft), or with the same words (lower case, spaces collapsed); and from train, the same against every
    dev row of the type. The model then never trains on what scores it, and valid.jsonl never holds what it trained on.
    """

    def __init__(self, paths: Any, guard: Any = None, exam: Optional[dict[str, Any]] = None):
        paths = [paths] if isinstance(paths, Path) else list(paths)
        exam = exam or {"keys": dict(getattr(guard, "keys", {}) or {}), "contents": dict(getattr(guard, "contents", {}) or {}),
                        "groups": set(), "texts": set()}
        self.exam_keys, self.exam_contents = exam["keys"], exam["contents"]
        self.exam_groups, self.exam_texts = exam["groups"], exam["texts"]
        self.keys: dict[str, str] = {}  # a sealed row's key -> the set folder that sealed it
        self.held: dict[str, dict[str, set[str]]] = {s: {"contents": set(), "groups": set(), "texts": set()} for s in ("sealed", "dev")}
        for path in paths:
            for name in ("sealed.jsonl", "sealed.pending.jsonl"):
                for row in _rows(path / name):
                    self.keys.setdefault(exams.row_key(row), str(path))
                    self._hold("sealed", row)
            for row in _rows(path / "dev.jsonl"):
                self._hold("dev", row)

    def _hold(self, split: str, row: dict[str, Any]) -> None:
        held = self.held[split]
        held["contents"].add(exams.content_hash(row))
        held["groups"].add(group_key(row))
        t = text_key(row)
        if t:
            held["texts"].add(t)

    def blocked(self, row: dict[str, Any], here: Optional[Path] = None) -> Optional[str]:
        """The same raw row in train or dev and in a frozen exam, or in this set's own sealed split: the set's split is
        broken, so it is blocked. (In another set's sealed split: ``drop`` takes it out and names it.)"""
        key = exams.row_key(row)
        if key in self.exam_keys:
            return f"the same raw row as a frozen exam's ({self.exam_keys[key]})"
        if key in self.keys and (here is None or self.keys[key] == str(here)):
            return "the same raw row as a sealed row"
        return None

    def drop(self, row: dict[str, Any], split: str) -> Optional[str]:
        content, group, t = exams.content_hash(row), group_key(row), text_key(row)
        if exams.row_key(row) in self.keys:  # another set of the type sealed the same raw row: a store split conflict, said in the report
            return "the same raw row as another set's sealed row (a store split conflict)"
        if content in self.exam_contents:
            return "identical to a frozen exam's row"
        if t and t in self.exam_texts:
            return "the same words as a frozen exam's row"
        if group in self.exam_groups and not group.startswith(("entry:", "row:")) and "#" not in group:
            return "its group is in a frozen exam"
        against = ("sealed", "dev") if split == "train" else ("sealed",)
        for other in against:
            held = self.held[other]
            if content in held["contents"]:
                return f"identical to a {other} row"
            if group in held["groups"]:
                return f"its group is in {other}"
            if t and t in held["texts"]:
                return f"the same words as a {other} row"
        return None

    @classmethod
    def for_type(cls, layout: Layout, model_type: str, guard: Any = None, exam: Optional[dict[str, Any]] = None) -> "Cleaner":
        return cls([p for _, _, p in latest_sets(layout, model_type)], guard, exam)


def check_set(model_type: str, folder: str, version: str, path: Path, guard: Any, limit: Optional[int] = None,
              cleaner: Optional[Cleaner] = None) -> dict[str, Any]:
    kind = "llm" if model_type in LLM_TYPES else "classifier"
    cleaner = cleaner or Cleaner(path, guard)
    doc: dict[str, Any] = {"model_type": model_type, "set": folder, "version": version, "kind": kind,
                           "rows": Counter(), "rights": Counter(), "sources": {}, "trainable": Counter(), "weight": Counter(),
                           "dropped": Counter(), "labelled": Counter(), "label_sources": Counter(), "labels": Counter(),
                           "reasoning": Counter(), "blocked_rows": 0, "examples_of_problems": []}
    for split in ("train", "dev"):
        for row in _rows(path / f"{split}.jsonl", limit):
            doc["rows"][split] += 1
            why = cleaner.blocked(row, path)
            if why:
                doc["blocked_rows"] += 1
                if len(doc["examples_of_problems"]) < 5:
                    doc["examples_of_problems"].append({"split": split, "id": row.get("id"), "problem": why})
                continue
            dropped = cleaner.drop(row, split)
            if dropped:
                doc["dropped"][f"{split}: {dropped}"] += 1
                continue
            rights = rights_of(row)
            doc["rights"][f"{rights.source_class}/{rights.use}"] += 1
            doc["sources"].setdefault(rights.source, json.loads(rights.model_dump_json()))
            if rights.use != "train":
                continue
            doc["trainable"][split] += 1
            doc["weight"][split] += float(row.get("weight", 1.0) or 0.0)
            lab = label_of(row)
            if lab is not None:
                doc["labelled"][split] += 1
                if split == "train":
                    doc["labels"][lab] += 1
            doc["label_sources"][str(row.get("label_source") or "none")] += 1
            doc["reasoning"]["recorded" if has_reasoning(row) else "none"] += 1
    total = sum(doc["labels"].values())
    doc["largest_label_share"] = round(max(doc["labels"].values()) / total, 3) if total else None
    doc["distinct_labels"] = len(doc["labels"])
    doc["labels"] = dict(doc["labels"].most_common(5))
    doc["verdict"], doc["why"] = verdict(doc)
    for k in ("rows", "rights", "trainable", "labelled", "label_sources", "reasoning", "dropped"):
        doc[k] = dict(doc[k])
    doc["weight"] = {k: round(v, 2) for k, v in doc["weight"].items()}
    return doc


def verdict(doc: dict[str, Any]) -> tuple[str, str]:
    if doc["blocked_rows"]:
        return "blocked", f"{doc['blocked_rows']} train or dev rows are the same raw row as a sealed or frozen-exam row"
    if doc["model_type"] in NOT_TRAINED:
        return "skip", NOT_TRAINED[doc["model_type"]]
    train = doc["trainable"].get("train", 0)
    if not train:
        return "skip", "no train row may be used (rights or consent)"
    if doc["kind"] == "classifier" and not doc["labelled"].get("train"):
        return "skip", "no train row has a label or a rule's answer"
    if doc["kind"] == "classifier" and doc.get("distinct_labels", 0) < 2:
        return "skip", "one label only: nothing to learn"
    floor = MIN_TRAIN[doc["kind"]]
    if train < floor:
        return "pool", f"{train} trainable train rows, under {floor}: trained with its family, not alone"
    return "train", f"{train} trainable train rows"


class StoreBusy(RuntimeError):
    """A store run is rewriting the sets: a read now could see half a file (2026-12-01: a torn line mid-export)."""


def store_running() -> Optional[str]:
    """The command line of a running ``python -m dclab_rnd.store run`` (or ``make capture``/``store``), else None."""
    import subprocess

    try:
        out = subprocess.run(["ps", "-ax", "-o", "pid=,command="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        if re.search(r"-m dclab_rnd\.store(\.sets\.\w+)? (run|build|shape|curate|reason|backfill|accept|--export)\b", line) and "grep" not in line:
            return line.strip()
    return None


def not_busy() -> None:
    busy = store_running()
    if busy:
        raise StoreBusy(f"a store run is rewriting the sets ({busy[:120]}): wait for it to end, then run this again")


def run(layout: Optional[Layout] = None, model_types: Optional[Iterable[str]] = None, limit: Optional[int] = None) -> dict[str, Any]:
    not_busy()
    layout = layout or Layout()
    guard = exams.guard(layout)
    exam = exam_index(layout)
    types = list(model_types or MODEL_TYPES)
    sets: list[dict[str, Any]] = []
    for mt in types:
        cleaner = Cleaner.for_type(layout, mt, guard, exam)  # one per type: the export merges its sets
        for folder, version, path in latest_sets(layout, mt):
            sets.append(check_set(mt, folder, version, path, guard, limit, cleaner))
    by_type: dict[str, Any] = {}
    for s in sets:
        t = by_type.setdefault(s["model_type"], {"sets": 0, "verdicts": Counter(), "train_rows": 0, "trainable_train": 0,
                                                  "rights": Counter(), "reasoning": Counter()})
        t["sets"] += 1
        t["verdicts"][s["verdict"]] += 1
        t["train_rows"] += s["rows"].get("train", 0)
        t["trainable_train"] += s["trainable"].get("train", 0)
        t["rights"].update(s["rights"])
        t["reasoning"].update(s["reasoning"])
    for t in by_type.values():
        for k in ("verdicts", "rights", "reasoning"):
            t[k] = dict(t[k])
    blocked = [f"{s['model_type']}/{s['set']}" for s in sets if s["verdict"] == "blocked"]
    return {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "store": str(Path(layout.root).resolve()), "types": types,
            "exams": len(guard.keys) if guard else 0, "limit": limit, "passed": not blocked, "blocked": blocked,
            "by_type": by_type, "sets": sets, "lake": lake_inventory()}


def lake_inventory(path: Path = LAKE_MANIFEST) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"read": False}
    out: dict[str, Counter] = defaultdict(Counter)
    for s in doc.get("sets") or []:
        for origin, n in (s.get("by_origin") or {}).items():
            r = rights_of_origin(origin)
            out[s["name"].split("/", 1)[0]][f"{r.source_class}/{r.use}"] += int(n)
    return {"read": True, "by_family": {k: dict(v) for k, v in sorted(out.items())}}


def inventory(report: dict[str, Any]) -> dict[str, Any]:
    """The rights part of a check: per type and set, rows by source class and use, and every source's rights."""
    sources: dict[str, Any] = {}
    for s in report["sets"]:
        sources.update(s["sources"])
    return {"checked_at": report["checked_at"], "sources": dict(sorted(sources.items())),
            "by_type": {mt: t["rights"] for mt, t in report["by_type"].items()},
            "by_set": {f"{s['model_type']}/{s['set']}": s["rights"] for s in report["sets"]}, "lake": report["lake"]}


def markdown(report: dict[str, Any]) -> str:
    lines = [f"# Training check, {report['checked_at']}", "",
             f"**{'Passed' if report['passed'] else 'BLOCKED'}.** {len(report['sets'])} sets read; frozen-exam rows guarded: "
             f"{report['exams']}." + (f" Only the first {report['limit']} rows of each split were read." if report["limit"] else ""), ""]
    if report["blocked"]:
        lines += ["Blocked sets (no export may read them until fixed):", ""] + [f"- `{b}`" for b in report["blocked"]] + [""]
    lines += ["| Type | Sets | Verdicts | Train rows | Trainable | Rights (class/use) | Reasoning |", "|---|---|---|---|---|---|---|"]
    for mt, t in report["by_type"].items():
        lines.append(f"| {mt} | {t['sets']} | {t['verdicts']} | {t['train_rows']} | {t['trainable_train']} | {t['rights']} | {t['reasoning']} |")
    open_checks = sorted({(src, d.get("open_check")) for s in report["sets"] for src, d in s["sources"].items() if d.get("open_check")})
    if open_checks:
        lines += ["", "## Checks still owed", ""] + [f"- `{src}`: {why}" for src, why in open_checks]
    lines += ["", "## Every set", "", "Rows are as stored; *trainable* is after the export's drops (rows identical to, or sharing a group "
              "or words with, a dev, sealed or exam row) and the rights.", "",
              "| Set | Verdict | Why | Train | Dev | Trainable train | Dropped | Largest label |", "|---|---|---|---|---|---|---|---|"]
    for s in report["sets"]:
        lines.append(f"| {s['model_type']}/{s['set']} {s['version']} | {s['verdict']} | {s['why']} | {s['rows'].get('train', 0)} | "
                     f"{s['rows'].get('dev', 0)} | {s['trainable'].get('train', 0)} | {sum(s['dropped'].values())} | {s['largest_label_share']} |")
    return "\n".join(lines) + "\n"


def write(report: dict[str, Any], out: Path = RECORDS) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "TRAINING_CHECK.json", out / "TRAINING_CHECK.md", out / "RIGHTS_INVENTORY.json"]
    paths[0].write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    paths[1].write_text(markdown(report), encoding="utf-8")
    paths[2].write_text(json.dumps(inventory(report), indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return paths


def passed(out: Path = RECORDS, max_age_hours: float = 24.0, store: Optional[Path] = None, model_type: Optional[str] = None) -> tuple[bool, str]:
    """Whether the last check passed, read from its file (an export asks this first; a missing or stale check fails, and
    so does a check of another store, or one that did not read the model type the export is for)."""
    path = out / "TRAINING_CHECK.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "no training check was run (make training-check)"
    if doc.get("limit"):
        return False, "the last check read only part of every set (--limit): run it whole"
    age = datetime.now(timezone.utc) - datetime.fromisoformat(doc["checked_at"])
    if age.total_seconds() > max_age_hours * 3600:
        return False, f"the last check is {age.total_seconds() / 3600:.0f} h old: run make training-check again"
    if store is not None and doc.get("store") != str(Path(store).resolve()):
        return False, f"the last check read another store ({doc.get('store')}): run make training-check on this one"
    if model_type is not None and model_type not in (doc.get("types") or []):
        return False, f"the last check did not read {model_type}: run it for every type"
    if not doc.get("passed"):
        return False, f"the last check blocked {len(doc.get('blocked') or [])} sets"
    return True, "passed"


__all__ = ["run", "write", "passed", "check_set", "Cleaner", "group_key", "StoreBusy", "store_running", "not_busy", "latest_sets", "text_key", "has_reasoning", "label_of", "verdict", "inventory",
           "markdown", "lake_inventory", "MIN_TRAIN", "LLM_TYPES", "NOT_TRAINED"]
