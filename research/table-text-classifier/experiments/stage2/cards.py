"""Stage 2b, experiment X: a context card per table, drafted by a local model and checked by code (`EXPERIMENTS.md`).

    .venv/bin/python .../stage2/cards.py plan [--role R]                       # the tables and what each card is drafted from
    .venv/bin/python .../stage2/cards.py draft --model qwen4:35b-a3b-nvfp4 [--role R] [--limit N] [--table T] --yes
    .venv/bin/python .../stage2/cards.py show TABLE                             # the card, and one row as each arm renders it
    .venv/bin/python .../stage2/cards.py export                                 # cards and exchanges into cards_v1/ (committed)

A card says, in plain words, what the outcome question is, what each label means and what each column means (with its
unit). A fixed renderer then turns a row into the text GLiNER reads, three ways (the arms of experiment X):

- X0 coded: columns c1..cN, task "outcome", labels A, B, ... (sorted label words): no meaning at all;
- X1 names: today's text (`name: value (band)`, task = the outcome column's name, labels = the label words);
- X2 card:  `<row>. <meaning (unit)>: value (band); ...`, task = the card's question, labels = the card's label meanings.

What the model is shown (`facts`): the dataset's name, source, licence and own description; the outcome column's name and
label words; each column's name and kind with up to five common values or its range. For an unseen table only rows 1-50
(the learning rows) are read, never a check or test row; no label is ever shown beside a value, so a card cannot carry
which values go with which label. Every request goes through the gateway's ``table_card`` purpose, which keeps the whole
exchange and the model's thinking under ``agent_runs/live_tests/<run>/``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))                                     # dclab_rnd: the gateway and the prompt files
VERSION = "card_v1"
PURPOSE = "table_card"
OLLAMA = "http://localhost:11434/v1"
FACT_ROWS = 50                 # an unseen table's card sees its learning rows only
MAX_VALUES, VALUE_CHARS, DESCRIPTION_CHARS = 5, 30, 1500
LIMITS = {"question": 16, "row": 10, "label": 8, "meaning": 14, "unit": 4}   # words; the prompt asks for less, code allows a little slack
TRIES = 2
# a card describes and never predicts: words that tie a value to an outcome
PREDICTS = re.compile(r"\b(more|less) likely\b|\blikel(y|ihood) (to|of)\b|\b(higher|lower|high|low) risk\b|\bindicat(es|ing)\b|"
                      r"\bpredict\w*\b|\bassociated with\b|\bcorrelat\w*\b|\bsignals?\b", re.I)


def _stage2() -> Any:
    sys.path.insert(0, str(HERE))
    import stage2 as T  # noqa: E402 - heavy (pandas tables, tokenizer helpers); only the table readers need it
    return T


# ------------------------------------------------------------------ what the model sees
def kind(s: pd.Series) -> str:
    return "number" if s.notna().any() and pd.to_numeric(s, errors="coerce").notna().mean() >= 0.95 else "text"


def short(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.3g}"


def facts(table: str, meta: dict[str, Any], target: str, labels: list[str], X: pd.DataFrame) -> dict[str, Any]:
    """The card's whole input: public metadata and a column view of `X` (rows the card may read), never a label per row."""
    cols = []
    for c in X.columns:
        s = X[c]
        k = kind(s)
        col: dict[str, Any] = {"name": str(c), "kind": k, "missing": round(float(s.isna().mean()), 2)}
        if k == "number":
            v = pd.to_numeric(s, errors="coerce").dropna()
            col["range"] = [short(float(v.min())), short(float(v.median())), short(float(v.max()))]
            col["distinct"] = int(v.nunique())
        else:
            vc = s.dropna().astype(str).value_counts()
            col["values"] = [x[:VALUE_CHARS] for x in vc.index[:MAX_VALUES]]
            col["distinct"] = int(len(vc))
        cols.append(col)
    desc = " ".join(str(meta.get("description") or "").split())[:DESCRIPTION_CHARS]
    out = {"table": table, "name": meta.get("name") or table, "source": meta.get("source") or table.split("/")[0],
           "licence": str(meta.get("licence") or ""), "subtitle": str(meta.get("subtitle") or "")[:200],
           "description": desc, "outcome_column": target, "label_words": list(labels), "columns": cols}
    out["sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:16]
    return out


def user_message(f: dict[str, Any]) -> str:
    shown = {k: v for k, v in f.items() if k not in ("table", "sha256") and v not in ("", None)}
    shown["columns"] = [{k: v for k, v in c.items() if k != "distinct" or c["kind"] == "text"} for c in f["columns"]]
    return json.dumps(shown, ensure_ascii=False)


# ------------------------------------------------------------------ the checks (code owns what a card may say)
def words(s: Any) -> int:
    return len(str(s or "").split())


def check(card: Any, f: dict[str, Any]) -> list[str]:
    """Every issue that keeps a card out; [] for a card that may be used."""
    if not isinstance(card, dict):
        return ["the answer is not one JSON object"]
    issues = []
    for key in ("question", "row"):
        if not str(card.get(key) or "").strip():
            issues.append(f"'{key}' is empty")
        elif words(card[key]) > LIMITS[key]:
            issues.append(f"'{key}' has {words(card[key])} words (at most {LIMITS[key]})")
    labels = card.get("labels") if isinstance(card.get("labels"), dict) else {}
    want = set(f["label_words"])
    if set(labels) != want:
        issues.append(f"'labels' must name exactly {sorted(want)}; it named {sorted(labels)}")
    meanings = [str(v or "").strip().lower() for v in labels.values()]
    if any(not m for m in meanings) or len(set(meanings)) != len(meanings):
        issues.append("every label needs its own meaning, none empty and no two the same")
    if any(words(m) > LIMITS["label"] for m in meanings):
        issues.append(f"a label meaning has more than {LIMITS['label']} words")
    fields = card.get("fields") if isinstance(card.get("fields"), dict) else {}
    unknown = card.get("unknown") if isinstance(card.get("unknown"), list) else []
    names = [c["name"] for c in f["columns"]]
    extra = sorted((set(fields) | set(map(str, unknown))) - set(names))
    if extra:
        issues.append(f"names that are not columns: {extra[:6]}")
    both = sorted(set(fields) & set(map(str, unknown)))
    if both:
        issues.append(f"columns both in 'fields' and 'unknown': {both[:6]}")
    missing = [n for n in names if n not in fields and n not in unknown]
    if missing:
        issues.append(f"columns in neither 'fields' nor 'unknown': {missing[:6]}")
    for n, v in fields.items():
        if not isinstance(v, dict) or not str(v.get("meaning") or "").strip():
            issues.append(f"field '{n}' has no meaning")
        elif words(v["meaning"]) > LIMITS["meaning"] or words(v.get("unit")) > LIMITS["unit"]:
            issues.append(f"field '{n}' is too long")
    said = " ".join([str(card.get("question") or ""), str(card.get("row") or "")] +
                    [str(v.get("meaning") or "") for v in fields.values() if isinstance(v, dict)])
    hit = PREDICTS.search(said)
    if hit:
        issues.append(f"the card predicts ('{hit.group(0)}'): it must describe, never tie a value to an outcome")
    if str(card.get("sure") or "").lower() not in ("high", "medium", "low"):
        issues.append("'sure' must be high, medium or low")
    return issues


def parse(raw: str) -> Optional[dict[str, Any]]:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0:
        return None
    try:
        doc = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    return normalize(doc) if isinstance(doc, dict) else None


def normalize(card: dict[str, Any]) -> dict[str, Any]:
    """A field written as a bare string is its meaning with no unit (Qwen wrote 1 card in 20 that way, and kept to it
    when asked again); nothing else is changed."""
    fields = card.get("fields")
    if isinstance(fields, dict):
        card["fields"] = {k: ({"meaning": v, "unit": ""} if isinstance(v, str) else v) for k, v in fields.items()}
    return card


# ------------------------------------------------------------------ the renderer (fixed; no model)
def display(card: dict[str, Any] | None, column: str) -> str:
    v = ((card or {}).get("fields") or {}).get(column)
    if not isinstance(v, dict) or not str(v.get("meaning") or "").strip():
        return column                                            # unknown or no card: the column's own name
    unit = str(v.get("unit") or "").strip()
    return f"{v['meaning'].strip()} ({unit})" if unit else v["meaning"].strip()


def arm_view(arm: str, columns: list[str], task: str, labels: list[str], card: dict[str, Any] | None = None
             ) -> tuple[dict[str, str], str, dict[str, str]]:
    """(column -> shown name, task text, label word -> shown label) for one arm; the label map is one to one."""
    if arm == "X0":
        names = {c: f"c{i + 1}" for i, c in enumerate(columns)}
        return names, "outcome", {w: chr(65 + i) for i, w in enumerate(sorted(labels))}
    if arm == "X1":
        return {c: c for c in columns}, task, {w: w for w in labels}
    if arm == "X2":
        if card is None:
            raise ValueError("arm X2 needs a checked card")
        shown = {w: str(card["labels"][w]).strip() for w in labels}
        return {c: display(card, c) for c in columns}, str(card["question"]).strip(), shown
    raise ValueError(f"unknown arm {arm}")


def render(row: pd.Series, bands: dict[str, Any], arm: str, task: str, labels: list[str], card: dict[str, Any] | None = None,
           to_text: Optional[Callable[[pd.Series, dict[str, Any]], str]] = None) -> tuple[str, str, dict[str, str]]:
    """One row as GLiNER reads it under `arm`: (text, task, label map). The values and band words are stage 1's own."""
    if to_text is None:
        to_text = _stage2().S.to_text
    names, task_text, label_map = arm_view(arm, [str(c) for c in row.index], task, labels, card)
    renamed = pd.Series(row.to_numpy(), index=[names[str(c)] for c in row.index], dtype=object)
    text = to_text(renamed, {names[str(c)]: e for c, e in bands.items() if str(c) in names})
    if arm == "X2":
        text = f"{str(card['row']).strip()}. {text}"                # type: ignore[index]
    return text, task_text, label_map


# ------------------------------------------------------------------ the tables
def meta_of(entry: dict[str, Any]) -> dict[str, Any]:
    T = _stage2()
    f = T.folder(entry) / "meta.json"
    m = json.loads(f.read_text()) if f.exists() else {}
    return {**m, "source": entry.get("source"), "name": m.get("name") or entry.get("name"), "licence": m.get("licence") or entry.get("licence")}


def tables(role: str) -> list[str]:
    T = _stage2()
    if role == "train":
        return sorted(json.loads((T.RUN / "kept.json").read_text()))
    sys.path.insert(0, str(HERE))
    import exp as E  # noqa: E402
    return [t for t, _, _ in E.tables(role)]


def facts_for(table: str, role: str) -> dict[str, Any]:
    """The card's input for one table: a training table's read rows, or an unseen table's rows 1-50 only."""
    T = _stage2()
    by_id = {T.table_id(e): e for e in T.candidates()}
    e = by_id[table]
    if role == "train":
        X, y = T.load_table(e)
        return facts(table, meta_of(e), T.task_name(e), sorted(set(T.label_words(y).values())), X)
    sys.path.insert(0, str(HERE))
    import exp as E  # noqa: E402
    d, info = next((d, i) for t, d, i in E.tables(role) if t == table)
    X = pd.read_parquet(d / "features.parquet").iloc[:FACT_ROWS]   # pool rows come first: rows 1-50, never a check or test row
    labels = info["labels"] if isinstance(info["labels"], list) else json.loads(str(info["labels"]).replace("'", '"'))
    return facts(table, meta_of(e), info["task"], sorted(labels), X)


# ------------------------------------------------------------------ the model
def local_gateway(model: str, home: Path) -> Any:
    """A gateway whose ``table_card`` purpose is served by `model` on this machine's Ollama; refused otherwise."""
    os.environ.update({"DCLAB_LLM_PROVIDER": "", "OPENAI_API_KEY": "ollama", "OPENAI_BASE_URL": OLLAMA,
                       "DCLAB_LLM_BASE_URL": OLLAMA, "OPENAI_MODEL": model,
                       # the one-model switch (settings.model_switch, 2026-12-05) wins over every tier: name this model in it,
                       # and read control.json from the run's own folder (none there), never the default workspace's
                       "DCLAB_AGENT_HOME": str(home), "DCLAB_MODEL": f"ollama:{model}", "OLLAMA_BASE_URL": OLLAMA})
    for name in ("DCLAB_DATABASE_URL", "DCLAB_NO_LIVE_MODELS", "DCLAB_INTERN_MODEL"):
        os.environ.pop(name, None)                               # the run's records stay in its folder; a local model is free
    sys.path.insert(0, str(ROOT))
    from dclab_rnd.models import settings
    os.environ.update({f"DCLAB_TIER_{t.upper()}_{n}": "" for t in settings.ROUTABLE for n in ("BASE_URL", "MODEL", "API_KEY", "LOCAL")})
    tier_name = settings.purpose(PURPOSE).tier                   # named outright: an owner's provider default (OpenRouter) never wins
    os.environ.update({f"DCLAB_TIER_{tier_name.upper()}_BASE_URL": OLLAMA, f"DCLAB_TIER_{tier_name.upper()}_MODEL": model})
    from dclab_rnd.models.gateway import Gateway
    from dclab_rnd.models.usage import open_usage
    home.mkdir(parents=True, exist_ok=True)
    gateway = Gateway(open_usage(home))
    tier = gateway.route(PURPOSE)[0]
    info = settings.tier(tier)
    if not settings.is_local(info.get("base_url") or "") or info.get("model") != model:
        raise SystemExit(f"{PURPOSE} would be served by the {tier} tier, not this machine: refused")
    return gateway


def draft_one(client: Any, system: str, f: dict[str, Any]) -> dict[str, Any]:
    """Ask, check, and ask once more with the issues; the result says every try."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_message(f)}]
    tries, card, issues = [], None, ["not asked"]
    for n in range(TRIES):
        reply = client.complete(messages, None, max_tokens=8000)
        raw = str(reply.get("content") or "")
        card = parse(raw)
        issues = check(card, f)
        tries.append({"try": n + 1, "model_request": getattr(client, "last_request", None), "issues": issues,
                      "thought": bool(reply.get("thinking") or reply.get("reasoning")), "usage": reply.get("usage"),
                      "finish": reply.get("finish_reason") or reply.get("stop_reason")})
        if not issues:
            break
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": "The card was refused by the checks: " + "; ".join(issues) +
                      ". Answer again with the whole corrected JSON object."}]
    return {"card": card, "issues": issues, "ok": not issues, "tries": tries}


def out_dir() -> Path:
    return _stage2().RUN / "exp" / "cards"


def draft(model: str, role: str, limit: int, only: Optional[str]) -> None:
    from dclab_rnd import prompts
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    home = ROOT / "agent_runs" / "live_tests" / f"{run}-table-cards"
    gateway = local_gateway(model, home)
    client = gateway.client(PURPOSE, draft_id=f"table-cards:{run}")
    if client is None:
        raise SystemExit(f"no model serves {PURPOSE}")
    system = prompts.text(PURPOSE)
    out = out_dir()
    out.mkdir(parents=True, exist_ok=True)
    roles = ["selection", "dev", "train"] if role == "all" else [role]
    todo = [(t, r) for r in roles for t in tables(r) if not only or t == only]
    todo = [(t, r) for t, r in todo if not (out / f"{t.replace('/', '__')}.json").exists()][: limit or None]
    (home / "run.json").write_text(json.dumps({"run": run, "model": model, "purpose": PURPOSE, "version": VERSION,
                                               "prompt_sha256": hashlib.sha256(system.encode()).hexdigest()[:16],
                                               "roles": roles, "tables": len(todo)}, indent=1))
    print(f"{len(todo)} cards to draft with {model}; records in {home.relative_to(ROOT)}", flush=True)
    counts = {"ok": 0, "refused": 0, "errors": 0}
    for i, (t, r) in enumerate(todo):
        try:
            f = facts_for(t, r)
            res = draft_one(client, system, f)
        except Exception as ex:  # noqa: BLE001 - one table's failure is a line, never the run's end
            counts["errors"] += 1
            with (home / "errors.jsonl").open("a") as fh:
                fh.write(json.dumps({"table": t, "error": f"{type(ex).__name__}: {str(ex)[:300]}"}) + "\n")
            print(f"{i + 1}/{len(todo)} {t} ERROR {type(ex).__name__}: {str(ex)[:120]}", flush=True)
            continue
        counts["ok" if res["ok"] else "refused"] += 1
        doc = {"version": VERSION, "table": t, "role": r, "model": model, "run": run,
               "made": datetime.now(timezone.utc).isoformat(timespec="seconds"), "facts": f, **res}
        (out / f"{t.replace('/', '__')}.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False))
        with (home / "inputs.jsonl").open("a") as fh:
            fh.write(json.dumps({"table": t, "role": r, "facts": f}, ensure_ascii=False) + "\n")
        print(f"{i + 1}/{len(todo)} {t} {'ok' if res['ok'] else 'REFUSED ' + '; '.join(res['issues'])[:160]} "
              f"tries={len(res['tries'])} thought={all(x['thought'] for x in res['tries'])}", flush=True)
    (home / "result.json").write_text(json.dumps({"run": run, **counts}, indent=1))
    print(counts)


def plan(role: str) -> None:
    roles = ["selection", "dev", "train"] if role == "all" else [role]
    T = _stage2()
    by_id = {T.table_id(e): e for e in T.candidates()}
    for r in roles:
        ts = tables(r)
        desc = sum(bool(str(meta_of(by_id[t]).get("description") or "").strip()) for t in ts)
        print(f"{r}: {len(ts)} tables, {desc} with their own description")


def show(table: str) -> None:
    f = out_dir() / f"{table.replace('/', '__')}.json"
    doc = json.loads(f.read_text())
    print(json.dumps({k: doc[k] for k in ("card", "issues", "ok")}, indent=1, ensure_ascii=False))
    T = _stage2()
    if doc["role"] == "train":
        X, _ = T.load_table({T.table_id(e): e for e in T.candidates()}[table])
    else:
        sys.path.insert(0, str(HERE))
        import exp as E  # noqa: E402
        d = next(d for t, d, _ in E.tables(doc["role"]) if t == table)
        X = pd.read_parquet(d / "features.parquet").iloc[:FACT_ROWS]
    bands = T.S.fit_bands(X)
    fa = doc["facts"]
    for arm in ("X0", "X1") + (("X2",) if doc["ok"] else ()):
        text, task, lab = render(X.iloc[0], bands, arm, fa["outcome_column"], fa["label_words"], doc["card"], T.S.to_text)
        print(f"\n[{arm}] task: {task} | labels: {lab}\n{T.cap_text(text)}")


KEPT = HERE / "cards_v1"   # the committed copy: in git, so on GitHub too, not only on this Mac


def export() -> None:
    """Every card (with its facts, checks and tries) and every `table_card` exchange (whole, with the model's thinking)
    into `cards_v1/`, which is committed. Rerun after any new card; the files are rebuilt from the run folders."""
    import gzip
    KEPT.mkdir(exist_ok=True)
    cards = [json.loads(f.read_text()) for f in sorted(out_dir().glob("*.json"))]
    with (KEPT / "cards.jsonl").open("w") as fh:
        for c in cards:
            fh.write(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n")
    lines = []
    for run in sorted((ROOT / "agent_runs" / "live_tests").glob("*-table-cards")):
        for f in sorted(run.glob("model_exchanges/**/*.jsonl")):
            lines += [json.dumps({"run": run.name, **json.loads(x)}, ensure_ascii=False, sort_keys=True) for x in f.read_text().splitlines() if x.strip()]
    with gzip.open(KEPT / "exchanges.jsonl.gz", "wt", encoding="utf-8") as fh:  # mtime fixed: the same lines give the same file
        fh.write("\n".join(lines) + "\n")
    ok = sum(c["ok"] for c in cards)
    (KEPT / "README.md").write_text(
        f"# Context cards, {VERSION}\n\nWritten by `cards.py draft` (local `{cards[0]['model'] if cards else '?'}`, the gateway's "
        f"`{PURPOSE}` purpose); exported by `cards.py export`.\n\n"
        f"- `cards.jsonl`: {len(cards)} cards, {ok} passed the code checks. Each line holds the card, the facts the model was "
        "shown, the issues and every try.\n"
        f"- `exchanges.jsonl.gz`: {len(lines)} model exchanges, whole: the messages sent, the reply and the model's thinking "
        "(its own reasoning text, as Ollama returned it).\n\n"
        "The tables are public and open-licence (OpenML, Kaggle, Hugging Face). An unseen table's facts come from its rows "
        "1-50 only.\n")
    print(f"{len(cards)} cards ({ok} passed) and {len(lines)} exchanges written to {KEPT.relative_to(ROOT)}")


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--role", default="all", choices=["all", "train", "selection", "dev"])
    a = sub.add_parser("draft")
    a.add_argument("--model", required=True)
    a.add_argument("--role", default="all", choices=["all", "train", "selection", "dev"])
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--table")
    a.add_argument("--yes", action="store_true")
    a = sub.add_parser("show")
    a.add_argument("table")
    sub.add_parser("export")
    args = p.parse_args(argv)
    if args.cmd == "plan":
        plan(args.role)
    elif args.cmd == "draft":
        if not args.yes:
            plan(args.role)
            print("nothing was asked: add --yes")
            return 0
        draft(args.model, args.role, args.limit, args.table)
    elif args.cmd == "export":
        export()
    else:
        show(args.table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
