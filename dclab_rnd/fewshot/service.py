"""Few-shot prediction runs (the few-shot section, 2026-12-07): an uploaded table, a column, k labelled rows, the model.

A run is a folder ``<workspace>/fewshot/<run_id>/``:

* ``table.parquet``: the table as read (every format ``draft.structure.to_table`` reads; at most ``MAX_ROWS`` rows,
  a random sample above that), and ``meta.json``: the file's name and each column's summary for the page;
* ``run.json``: the run's record, a :class:`dclab_core.fewshot.FewshotRun`, plus ``framing.json`` and ``rows.json``
  (the question and the rows chosen) once it is started;
* ``runner/``: what the GLiNER Python reads and writes (``runner.py``), and ``predictions.parquet`` at the end.

The model runs in another Python (``DCLAB_FEWSHOT_PYTHON``; default the training environment's, when it exists), as a
subprocess of a job: Stop kills it. Without that Python the section says it is not available here. The table stays in
the workspace folder: it is not sent anywhere and is not training data. Events carry counts and names, never a cell.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from dclab_core import fewshot as F
from dclab_core import table_text

from ..settings import ROOT

RUNNER = Path(__file__).with_name("runner.py")
DEFAULT_PYTHON = ROOT / "training_records" / "training_bundle" / "round1" / ".venv-train" / "bin" / "python"
RELEASE = ROOT / "training_records" / "hf_release" / "dclab-gliner-tables-v1"
HUB_MODEL = "ShahriarAILab/dclab-gliner-tables-v1"
LOCK = Path(tempfile.gettempdir()) / "dclab-fewshot.lock"          # one model in training on this machine, whatever the workspace
TIMEOUT = float(os.environ.get("DCLAB_FEWSHOT_TIMEOUT") or 3600)   # seconds a run may take before it is ended
MEASURED = "On 55 public tables, learning from 50 rows, the model averages ROC-AUC 0.740; a random forest 0.757."


class NotAvailable(RuntimeError):
    """No Python with gliner2 on this server."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def python() -> Optional[str]:
    """The Python that runs the model, or None when this server has none."""
    chosen = os.environ.get("DCLAB_FEWSHOT_PYTHON") or (str(DEFAULT_PYTHON) if DEFAULT_PYTHON.exists() else "")
    return chosen if chosen and Path(chosen).exists() else None


def model() -> str:
    """The model: DCLAB_FEWSHOT_MODEL (a folder or a Hugging Face id); else the published model's local copy, else its id."""
    chosen = os.environ.get("DCLAB_FEWSHOT_MODEL")
    if chosen:
        return chosen
    return str(RELEASE) if (RELEASE / "model.safetensors").exists() else HUB_MODEL


def model_name(path_or_id: str) -> str:
    return HUB_MODEL if Path(path_or_id).resolve() == RELEASE.resolve() else path_or_id if not Path(path_or_id).is_dir() else Path(path_or_id).name


def status() -> dict[str, Any]:
    py = python()
    return {"available": py is not None, "model": model_name(model()),
            "why": None if py else "This server has no Python with the GLiNER libraries (set DCLAB_FEWSHOT_PYTHON).",
            "k_choices": list(F.K_CHOICES), "max_rows": F.MAX_ROWS, "max_columns": F.MAX_COLUMNS, "measured": MEASURED}


# ---------------------------------------------------------------------------------------------- the run's folder

def root(home: Path) -> Path:
    return Path(home) / "fewshot"


def folder(home: Path, run_id: str) -> Path:
    if not run_id or not run_id.replace("-", "").isalnum():
        raise KeyError(run_id)
    d = root(home) / run_id
    if not (d / "run.json").exists():
        raise KeyError(run_id)
    return d


def _write(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, default=str))
    tmp.replace(path)


def _read(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def record(d: Path) -> F.FewshotRun:
    return F.FewshotRun.read(_read(d / "run.json"))


def _save(d: Path, **changes: Any) -> F.FewshotRun:
    run = record(d).model_copy(update=changes)
    run = F.FewshotRun.model_validate(run.model_dump())        # the contract's checks, after the change
    _write(d / "run.json", run.model_dump(mode="json"))
    return run


def _summary(col: pd.Series) -> dict[str, Any]:
    known = col.dropna()
    numeric = pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
    out: dict[str, Any] = {"name": str(col.name), "type": "number" if numeric else "text", "missing": int(col.isna().sum()),
                           "distinct": int(known.astype(str).nunique())}
    if out["distinct"] <= 20:
        out["values"] = {str(k): int(v) for k, v in known.astype(str).str.strip().value_counts().head(20).items()}
    elif numeric and len(known):
        out["range"] = [float(known.min()), float(known.max())]
    return out


def suggest(columns: list[dict[str, Any]]) -> Optional[str]:
    """The column most likely to be the one to predict: the last with two values, else the last with up to 20 values."""
    for wanted in (lambda c: c["distinct"] == 2, lambda c: 2 < c["distinct"] <= 20):
        hits = [c["name"] for c in columns if wanted(c)]
        if hits:
            return hits[-1]
    return columns[-1]["name"] if columns else None


def create(home: Path, filename: str, body: bytes) -> dict[str, Any]:
    """Store an upload, read it into a table, and return the run with each column's summary (the preview)."""
    from ..draft.structure import StructureError, to_table
    from ..studio.data import safe_name

    name = safe_name(filename)
    if not name:
        raise ValueError("Give the file a name")
    run_id = "fs" + secrets.token_hex(5)
    d = root(home) / run_id
    (d / "upload").mkdir(parents=True)
    try:
        src = d / "upload" / name
        src.write_bytes(body)
        try:
            frame, info = to_table(src, max_rows=500_000)
        except StructureError as e:
            raise ValueError(str(e)) from None
        if frame.empty or frame.shape[1] < 2:
            raise ValueError("The table needs at least two columns: one to predict and one to learn from.")
        rows = len(frame)
        sampled = rows > F.MAX_ROWS
        if sampled:
            frame = frame.sample(F.MAX_ROWS, random_state=0).reset_index(drop=True)
        frame.columns = [str(c) for c in frame.columns]
        frame.to_parquet(d / "table.parquet", index=False)
        shutil.rmtree(d / "upload")                                   # the table as read is kept; the raw upload is not
        columns = [_summary(frame[c]) for c in frame.columns]
        meta = {"filename": name, "format": info.get("format"), "rows_in_file": rows, "sampled": sampled, "notes": info.get("notes") or [],
                "columns": columns, "suggested": suggest(columns), "created": now()}
        _write(d / "meta.json", meta)
        run = F.FewshotRun(run_id=run_id, status="ready", rows=len(frame), columns=frame.shape[1], columns_read=0, model=model_name(model()))
        _write(d / "run.json", run.model_dump(mode="json"))
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return view(home, run_id)


def view(home: Path, run_id: str, rows: int = 50) -> dict[str, Any]:
    """The run for the page: its record, the file's summary, the question, and the first predictions."""
    d = folder(home, run_id)
    out = {**record(d).model_dump(mode="json"), "meta": _read(d / "meta.json", {}), "framing": _read(d / "framing.json"),
           "job": (_read(d / "job.json") or {}).get("id")}
    pred = d / "predictions.parquet"
    if pred.exists():
        p = pd.read_parquet(pred)
        if (p["role"] == "predict").any():                           # rows without an answer are what was asked for: only those
            p = p[p["role"] == "predict"]
        out["predictions"] = json.loads(p.sort_values("p", ascending=False, kind="stable").head(rows).to_json(orient="records"))
    return out


def note_job(home: Path, run_id: str, job_id: str) -> None:
    """The job that runs it, so the page can show its progress and stop it."""
    _write(folder(home, run_id) / "job.json", {"id": job_id})


def runs(home: Path) -> list[dict[str, Any]]:
    out = []
    for d in sorted(root(home).glob("fs*"), key=lambda p: p.stat().st_mtime, reverse=True) if root(home).exists() else []:
        if not (d / "run.json").exists():                             # an upload still being read, or one a dead server left
            continue
        try:
            out.append({**record(d).model_dump(mode="json"), "filename": (_read(d / "meta.json", {}) or {}).get("filename"),
                        "task": (_read(d / "framing.json") or {}).get("task")})
        except (OSError, ValueError, TypeError):
            continue
    return out


def delete(home: Path, run_id: str) -> None:
    shutil.rmtree(folder(home, run_id))


def frame_and_choose(home: Path, run_id: str, target: str, yes_value: Optional[str], k: int, seed: int) -> dict[str, Any]:
    """Check the question and choose the rows before a job is queued: a refusal is said at once, with its options."""
    d = folder(home, run_id)
    if record(d).status == "running":
        raise ValueError("This run is already running.")
    table = pd.read_parquet(d / "table.parquet")
    if target not in table.columns:
        raise ValueError(f"'{target}' is not a column of this table.")
    framing = F.frame_question(table[target], yes_value or None)
    answer = F.answers(table[target], framing)
    rows = F.choose_rows(answer, int(k), int(seed))
    _write(d / "framing.json", framing.model_dump(mode="json"))
    _write(d / "rows.json", rows.model_dump(mode="json"))
    for stale in ("predictions.parquet",):
        (d / stale).unlink(missing_ok=True)
    shutil.rmtree(d / "runner", ignore_errors=True)
    _save(d, status="running", kind=framing.kind, k=int(k), seed=int(seed), labelled_rows=int(answer.notna().sum()),
          check_rows=len(rows.check), unknown_rows=len(rows.unknown), columns_read=min(table.shape[1] - 1, F.MAX_COLUMNS),
          scores={}, seconds={}, error=None, model=model_name(model()))
    return {"framing": framing.model_dump(mode="json"), "fit": len(rows.fit), "check": len(rows.check), "unknown": len(rows.unknown)}


# ---------------------------------------------------------------------------------------------- the job

def prepare(d: Path) -> tuple[F.Framing, F.Rows, pd.DataFrame, pd.Series]:
    """Write the runner's input: the k rows as training lines, every row to answer as text."""
    table = pd.read_parquet(d / "table.parquet")
    framing = F.Framing.model_validate(_read(d / "framing.json"))
    rows = F.Rows.model_validate(_read(d / "rows.json"))
    answer = F.answers(table[framing.column], framing)
    X = table.drop(columns=[framing.column]).iloc[:, :F.MAX_COLUMNS]
    bands = table_text.fit_bands(X)                                   # quintiles from every row's values; no answer is read
    r = d / "runner"
    r.mkdir(exist_ok=True)
    fit = rows.fit
    (r / "train.jsonl").write_text(table_text.tune_lines([table_text.to_text(X.iloc[i], bands) for i in fit],
                                                         [str(answer.iloc[i]) for i in fit], framing.task, framing.labels))
    with (r / "predict.jsonl").open("w") as fh:
        for i in [*rows.check, *rows.unknown]:
            fh.write(json.dumps({"row": int(i), "text": table_text.to_text(X.iloc[i], bands)}) + "\n")
    _write(r / "input.json", {"model": model(), "settings": table_text.TUNING_SETTINGS, "task": framing.task,
                              "labels": framing.labels, "positive": framing.positive})
    return framing, rows, X, answer


def codes(X: pd.DataFrame) -> pd.DataFrame:
    """The table as numbers for the forest: dates and time spans as their number, true/false as 1/0, words one column a value."""
    out = {}
    for n, name in enumerate(X.columns):
        col = X.iloc[:, n]
        if pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_timedelta64_dtype(col):
            out[f"c{n}"] = col.astype("int64").astype(float).where(col.notna())
        elif pd.api.types.is_bool_dtype(col):
            out[f"c{n}"] = col.astype("float")
        elif pd.api.types.is_numeric_dtype(col):
            out[f"c{n}"] = pd.to_numeric(col, errors="coerce").astype(float)
        else:
            out[f"c{n}"] = col.map(lambda v: None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else str(v)).astype("object")
    return pd.get_dummies(pd.DataFrame(out, index=X.index), dummy_na=True).fillna(-1).astype(float)


def forest(X: pd.DataFrame, y01: np.ndarray, fit: list[int], rows: list[int], seed: int) -> np.ndarray:
    """A random forest on the same k rows: the yardstick shown beside the model. Only the rows it uses are coded: a
    column of names would otherwise make one column a row of the whole table."""
    from sklearn.ensemble import RandomForestClassifier

    coded = codes(X.iloc[[*fit, *rows]])
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=2).fit(coded.iloc[:len(fit)], y01[fit])
    return rf.predict_proba(coded.iloc[len(fit):])[:, 1]


def reason(log: str) -> str:
    """The line of the model's error output that names the error (not a progress bar or a warning), cut short."""
    lines = [x.strip() for x in log.strip().splitlines() if x.strip()]
    named = [x for x in lines if re.match(r"^[\w.]*(Error|Exception|Exit|Interrupt)\b", x)]
    return (named[-1] if named else lines[-1] if lines else "no message")[:300]


class _Turn:
    """One model in training on this machine: a file lock every workspace and worker process shares. Waiting for it is
    a phase a person sees, and Stop works while waiting."""

    def __init__(self, checkpoint: Any, progress: Any):
        self.checkpoint, self.progress, self.fh = checkpoint, progress, None

    def __enter__(self) -> "_Turn":
        try:
            import fcntl
        except ImportError:  # pragma: no cover - not on this platform: the job key is the only limit
            return self
        self.fh = LOCK.open("w")
        try:
            while True:
                try:
                    fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return self
                except BlockingIOError:
                    self.progress(phase="waiting for another run to finish")
                    self.checkpoint()
                    time.sleep(1.0)
        except BaseException:
            self.fh.close()
            raise

    def __exit__(self, *exc: Any) -> None:
        if self.fh is not None:
            self.fh.close()                                           # closing gives the lock back


def score(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    if len(set(y)) < 2:
        return {}
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4)}


def execute(home: Path, run_id: str, checkpoint: Any = lambda: None, progress: Any = lambda **_: None, py: Optional[str] = None) -> F.FewshotRun:
    """The job's body: run the model in its own Python, then score and save. ``checkpoint`` raises to stop (the process is killed)."""
    d = folder(home, run_id)
    py = py or python()
    if py is None:
        raise NotAvailable(status()["why"])
    with _Turn(checkpoint, progress):
        return _execute(d, py, checkpoint, progress)


def _execute(d: Path, py: str, checkpoint: Any, progress: Any) -> F.FewshotRun:
    t0 = time.monotonic()
    progress(phase="writing rows")
    (d / "predictions.parquet").unlink(missing_ok=True)
    shutil.rmtree(d / "runner", ignore_errors=True)               # a retry starts clean
    framing, rows, X, answer = prepare(d)
    log = (d / "runner" / "runner.log").open("w")
    proc = subprocess.Popen([py, "-I", str(RUNNER), str(d)], stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
    os.set_blocking(proc.stdout.fileno(), False)
    def said() -> None:
        for line in iter(proc.stdout.readline, ""):
            if line.startswith("PHASE "):
                progress(phase=line[6:].strip())

    try:
        while proc.poll() is None:
            checkpoint()
            said()
            if time.monotonic() - t0 > TIMEOUT:
                raise RuntimeError(f"The run took more than {int(TIMEOUT / 60)} minutes and was ended.")
            time.sleep(0.2 if time.monotonic() - t0 < 5 else 1.0)
        said()                                                        # what it printed just before it ended
    except BaseException:
        proc.kill()
        proc.wait()
        raise
    finally:
        proc.stdout.close()
        log.close()
    if proc.returncode != 0:
        raise RuntimeError(f"The model stopped with an error: {reason((d / 'runner' / 'runner.log').read_text(errors='replace'))}")
    progress(phase="scoring")
    got = pd.read_json(d / "runner" / "predictions.jsonl", lines=True)
    p = dict(zip(got["row"].astype(int), got["p"].astype(float)))
    order = [*rows.check, *rows.unknown]
    if set(p) != set(order):
        raise RuntimeError("The model did not answer every row.")
    y01 = (answer == framing.positive).to_numpy().astype(int)
    scores: dict[str, float] = {}
    out = pd.DataFrame({"row": order, "role": ["check"] * len(rows.check) + ["predict"] * len(rows.unknown),
                        "p": [p[i] for i in order]})
    out["answer"] = [answer.iloc[i] for i in order]
    if rows.check:
        y = y01[rows.check]
        scores.update({f"model_{k}": v for k, v in score(y, np.array([p[i] for i in rows.check])).items()})
        try:
            rf = forest(X, y01, rows.fit, rows.check, record(d).seed)
        except Exception:  # noqa: BLE001 - the yardstick must never cost a person the model's answers
            rf = None
        if rf is not None:
            scores.update({f"forest_{k}": v for k, v in score(y, rf).items()})
            out["forest_p"] = list(np.round(rf, 6)) + [None] * len(rows.unknown)
    out.to_parquet(d / "predictions.parquet", index=False)
    done = _read(d / "runner" / "done.json", {})
    seconds = {**{k: float(v) for k, v in (done.get("seconds") or {}).items()}, "total": round(time.monotonic() - t0, 1)}
    return _save(d, status="done", scores=scores, seconds=seconds, device=str(done.get("device") or ""))


def retry(home: Path, run_id: str) -> None:
    """Before its job is queued again (Retry on the Compute page): the run reads "running" again, so the page follows it."""
    d = folder(home, run_id)
    if not (d / "framing.json").exists():
        raise ValueError("This run was never started.")
    _save(d, status="running", scores={}, seconds={}, error=None)


def settle(home: Path, run_id: str, reason: str, message: Optional[str] = None) -> None:
    """A run that did not finish: stopped, or failed with its reason."""
    try:
        d = folder(home, run_id)
    except KeyError:
        return
    if record(d).status == "running":
        _save(d, status="stopped" if reason == "stopped" else "failed", error=(message or reason)[:600])


def predictions_csv(home: Path, run_id: str) -> bytes:
    """Every answered row (check rows and rows to predict) with the table's own columns and the model's probability."""
    d = folder(home, run_id)
    pred = d / "predictions.parquet"
    if not pred.exists():
        raise KeyError(run_id)
    framing = F.Framing.model_validate(_read(d / "framing.json"))
    table = pd.read_parquet(d / "table.parquet")
    p = pd.read_parquet(pred)
    out = table.iloc[p["row"].to_numpy()].reset_index(drop=True)
    out.insert(0, "row", p["row"].to_numpy() + 1)
    out[f"P({framing.positive}): {framing.task}"] = p["p"].round(4).to_numpy()
    out["kind of row"] = np.where(p["role"] == "check", "had an answer (used to score)", "no answer (predicted)")
    if "forest_p" in p:
        out["random forest P"] = p["forest_p"].to_numpy()
    return out.to_csv(index=False).encode()


def main(argv: list[str]) -> None:  # pragma: no cover - a person's check from the command line
    print(json.dumps(status(), indent=1))


if __name__ == "__main__":  # pragma: no cover
    main(sys.argv[1:])
