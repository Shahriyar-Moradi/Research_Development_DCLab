"""TTC-002: collect public classification tables for stage 2 (training one GLiNER across many tables).

    .venv/bin/python research/table-text-classifier/experiments/collect/collect.py openml [--limit N]
    .venv/bin/python research/table-text-classifier/experiments/collect/collect.py hf [--limit N]
    .venv/bin/python research/table-text-classifier/experiments/collect/collect.py kaggle
    .venv/bin/python research/table-text-classifier/experiments/collect/collect.py catalog

The owner asked on 2026-12-03 to collect classification tables from Hugging Face, Kaggle and other public places.
Only data files are fetched (parquet or csv), never a loading script or other code. Each table is kept whole under
``data/downloads/tables/<source>/<id>/`` (not committed) with ``meta.json``: its source, link, licence, target, size and
SHA-256. A table whose licence does not allow reuse is skipped and counted. Resumable: a table already kept is not
fetched again. The catalog (names, counts, licences, never a value) is written to ``results/TTC-002_catalog.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "data" / "downloads" / "tables"
RESULTS = Path(__file__).resolve().parent / "results"
AGENT = "DCLab-R&D table collector"
OPEN = ("public", "cc0", "cc-by", "cc by", "cc-by-sa", "pddl", "odc-by", "odbl", "mit", "apache", "gpl", "bsd", "cc-by-nc",
        "cc-by-nc-sa", "cc-by-4.0", "cc-by-sa-4.0", "openrail", "afl", "unlicense", "lgpl", "cdla")
MAX_FILE = 300 * 2**20
MIN_FREE = 20 * 2**30          # stop when the disk has less than 20 GB free
MAX_TOTAL = 40 * 2**30         # at most 40 GB kept in all
TARGET_WORDS = ("target", "label", "class", "y", "churn", "outcome", "default", "fraud", "survived", "diagnosis", "income",
                "response", "result", "status")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url: str, timeout: int = 120, headers: dict[str, str] | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, **(headers or {})})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == 2 or (isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404)):
                raise
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def licence_ok(text: Any) -> bool:
    t = " ".join(text) if isinstance(text, list) else str(text or "")
    t = t.lower().replace("_", "-")
    return bool(t) and any(w in t for w in OPEN) and "other" != t.strip()


def room() -> bool:
    free = shutil.disk_usage(ROOT).free
    used = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) if OUT.exists() else 0
    return free > MIN_FREE and used < MAX_TOTAL


def keep(source: str, key: str, files: dict[str, bytes], meta: dict[str, Any]) -> None:
    folder = OUT / source / re.sub(r"[^A-Za-z0-9._-]+", "__", key)
    folder.mkdir(parents=True, exist_ok=True)
    meta["files"] = {}
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
        meta["files"][name] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    meta.update(source=source, key=key, kept_at=now())
    (folder / "meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")


def done(source: str, key: str) -> bool:
    return (OUT / source / re.sub(r"[^A-Za-z0-9._-]+", "__", key) / "meta.json").exists()


def log_skip(source: str, key: str, why: str) -> None:
    folder = OUT / source
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "_skipped.jsonl", "a") as f:
        f.write(json.dumps({"key": key, "why": why, "at": now()}) + "\n")


def skipped(source: str) -> set[str]:
    f = OUT / source / "_skipped.jsonl"
    return {json.loads(l)["key"] for l in f.read_text().splitlines() if l.strip()} if f.exists() else set()


# ---------------- OpenML ----------------
OML = "https://openml.org/api/v1/json"


def quality(d: dict[str, Any], name: str) -> float | None:
    for q in d.get("quality") or []:
        if q.get("name") == name:
            try:
                return float(q["value"])
            except (TypeError, ValueError):
                return None
    return None


def openml(limit: int) -> None:
    listed = ROOT / "data" / "downloads" / "openml" / "list.json"
    rows = json.loads(listed.read_text()) if listed.exists() else []
    if not rows:
        offset = 0
        while True:
            try:
                page = json.loads(get(f"{OML}/data/list/limit/1000/offset/{offset}/status/active"))["data"]["dataset"]
            except urllib.error.HTTPError:
                break
            rows += page
            offset += 1000
    picked, names = [], set()
    for d in sorted(rows, key=lambda d: (d.get("name", "").lower(), -int(d.get("version", 1)))):
        n, f, c = quality(d, "NumberOfInstances"), quality(d, "NumberOfFeatures"), quality(d, "NumberOfClasses")
        name = d.get("name", "").lower()
        if not (n and f and c) or c < 2 or not (300 <= n <= 1_000_000) or f > 500 or n * f > 30_000_000:
            continue
        if name in names:      # one version per name: OpenML keeps many copies of one table
            continue
        names.add(name)
        picked.append(d)
    print(f"openml: {len(picked)} classification tables listed", flush=True)
    skip, kept = skipped("openml"), 0
    for d in picked[:limit]:
        key = f"{d['did']}"
        if done("openml", key) or key in skip:
            continue
        if not room():
            print("openml: stopped, disk or total cap reached", flush=True)
            return
        try:
            desc = json.loads(get(f"{OML}/data/{d['did']}"))["data_set_description"]
            if not licence_ok(desc.get("licence")):
                log_skip("openml", key, f"licence: {desc.get('licence')}")
                continue
            if not desc.get("default_target_attribute") or not desc.get("parquet_url"):
                log_skip("openml", key, "no default target or no parquet file")
                continue
            blob = get(desc["parquet_url"], timeout=300)
            if len(blob) > MAX_FILE:
                log_skip("openml", key, "file too large")
                continue
            keep("openml", key, {"data.parquet": blob}, {
                "name": desc.get("name"), "version": desc.get("version"), "url": f"https://www.openml.org/d/{d['did']}",
                "licence": desc.get("licence"), "target": desc.get("default_target_attribute"),
                "row_id": desc.get("row_id_attribute"), "ignore": desc.get("ignore_attribute"),
                "rows": quality(d, "NumberOfInstances"), "columns": quality(d, "NumberOfFeatures"),
                "classes": quality(d, "NumberOfClasses"), "minority": quality(d, "MinorityClassSize"),
                "missing": quality(d, "NumberOfMissingValues"), "citation": (desc.get("citation") or "")[:500]})
            kept += 1
            if kept % 25 == 0:
                print(f"openml: kept {kept}", flush=True)
        except Exception as e:  # noqa: BLE001  one table's failure never stops the run
            log_skip("openml", key, f"error: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(0.3)
    print(f"openml: kept {kept} new tables", flush=True)


# ---------------- Hugging Face ----------------
HFAPI = "https://huggingface.co/api/datasets"


def hf(limit: int) -> None:
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    listed: list[dict[str, Any]] = []
    for cat in ("tabular-classification",):
        url = f"{HFAPI}?filter=task_categories:{cat}&limit=1000&full=true"
        listed += json.loads(get(url, headers=headers))
    # the curated benchmark of tabular classification (Grinsztajn et al., 2022)
    extra = ["inria-soda/tabular-benchmark"]
    ids = list(dict.fromkeys(extra + [d["id"] for d in listed]))
    print(f"hf: {len(ids)} datasets listed", flush=True)
    skip, kept = skipped("hf"), 0
    for ds in ids[:limit]:
        if done("hf", ds) or ds in skip:
            continue
        if not room():
            print("hf: stopped, disk or total cap reached", flush=True)
            return
        try:
            info = json.loads(get(f"{HFAPI}/{ds}?blobs=true", headers=headers))
            card = info.get("cardData") or {}
            lic = card.get("license") or [t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")]
            if info.get("gated") or info.get("private"):
                log_skip("hf", ds, "gated or private")
                continue
            if not licence_ok(lic):
                log_skip("hf", ds, f"licence: {lic}")
                continue
            files = [s for s in info.get("siblings", []) if s["rfilename"].lower().endswith((".parquet", ".csv"))]
            if not files:
                log_skip("hf", ds, "no parquet or csv file (a loading script is never run)")
                continue
            total = sum(int(s.get("size") or 0) for s in files)
            if total > MAX_FILE or total == 0:
                log_skip("hf", ds, f"size {total}")
                continue
            blobs = {}
            for s in files[:60]:
                name = s["rfilename"].replace("/", "__")
                blobs[name] = get(f"https://huggingface.co/datasets/{ds}/resolve/main/{s['rfilename']}", timeout=300, headers=headers)
            keep("hf", ds, blobs, {"name": ds, "url": f"https://huggingface.co/datasets/{ds}", "licence": lic,
                                   "target": None, "description": (card.get("pretty_name") or "")[:200],
                                   "tags": info.get("tags", [])[:40]})
            kept += 1
            if kept % 10 == 0:
                print(f"hf: kept {kept}", flush=True)
        except Exception as e:  # noqa: BLE001
            log_skip("hf", ds, f"error: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(0.5)
    print(f"hf: kept {kept} new datasets", flush=True)


# ---------------- Kaggle ----------------
KAGGLE_TERMS = ("churn", "fraud", "default", "credit risk", "loan", "attrition", "classification", "binary classification",
                "diabetes", "heart disease", "stroke", "cancer", "spam", "customer", "marketing", "conversion", "click",
                "delivery", "late", "cancellation", "booking", "insurance", "claims", "employee", "survival", "income",
                "subscription", "telecom", "bank", "retention", "purchase", "satisfaction", "complaint", "readmission",
                "student dropout", "failure", "maintenance", "anomaly", "phishing", "intrusion", "approval", "lead scoring")


def kaggle_token() -> str | None:
    f = Path.home() / ".kaggle" / "access_token"
    return os.environ.get("KAGGLE_API_TOKEN") or (f.read_text().strip() if f.exists() else None)


def kcli(args: list[str], timeout: int = 600) -> str:
    """The official Kaggle CLI in its own throwaway environment (uvx); the token goes in the environment, never a log."""
    import subprocess
    env = {**os.environ, "KAGGLE_API_TOKEN": kaggle_token() or ""}
    r = subprocess.run(["uvx", "--with", "six", "--from", "kaggle>=1.8.0", "kaggle", *args], env=env, capture_output=True,
                       text=True, timeout=timeout, cwd="/tmp")
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout)[-300:])
    return r.stdout


def kaggle(limit: int) -> None:
    import csv
    import io
    import tempfile
    if not kaggle_token():
        print("kaggle: no token (~/.kaggle/access_token or KAGGLE_API_TOKEN): nothing fetched", flush=True)
        return
    refs: dict[str, dict[str, str]] = {}
    for term in KAGGLE_TERMS:
        for lic in ("cc", "odb", "gpl"):
            for page in (1, 2):
                try:
                    out = kcli(["datasets", "list", "-s", term, "--license", lic, "--file-type", "csv", "--max-size", str(MAX_FILE),
                                "--csv", "-p", str(page)])
                except Exception as e:  # noqa: BLE001
                    print(f"kaggle: list {term}/{lic}/{page} failed: {str(e)[:120]}", flush=True)
                    break
                rows = list(csv.DictReader(io.StringIO(out)))
                for r in rows:
                    refs.setdefault(r["ref"], {**r, "term": term})
                if len(rows) < 20:
                    break
    print(f"kaggle: {len(refs)} datasets listed", flush=True)
    skip, kept = skipped("kaggle"), 0
    for ref, row in list(refs.items())[:limit]:
        if done("kaggle", ref) or ref in skip:
            continue
        if not room():
            print("kaggle: stopped, disk or total cap reached", flush=True)
            return
        try:
            with tempfile.TemporaryDirectory() as tmp:
                kcli(["datasets", "metadata", "-d", ref, "-p", tmp], timeout=120)
                info = json.loads((Path(tmp) / "dataset-metadata.json").read_text()).get("info", {})
                lic = [x.get("name") for x in info.get("licenses") or []]
                if not licence_ok(lic):
                    log_skip("kaggle", ref, f"licence: {lic}")
                    continue
                kcli(["datasets", "download", "-d", ref, "-p", tmp, "--unzip", "-q"], timeout=900)
                blobs = {}
                for f in sorted(Path(tmp).rglob("*")):
                    if f.is_file() and f.suffix.lower() in (".csv", ".parquet") and f.stat().st_size <= MAX_FILE:
                        blobs[str(f.relative_to(tmp)).replace("/", "__")] = f.read_bytes()
                if not blobs:
                    log_skip("kaggle", ref, "no csv or parquet file")
                    continue
                keep("kaggle", ref, dict(list(blobs.items())[:60]), {
                    "name": info.get("title") or row.get("title"), "url": f"https://www.kaggle.com/datasets/{ref}", "licence": lic,
                    "target": None, "description": (info.get("description") or "")[:1500], "subtitle": info.get("subtitle"),
                    "keywords": info.get("keywords"), "search_term": row.get("term"), "usability": row.get("usabilityRating")})
                kept += 1
                if kept % 25 == 0:
                    print(f"kaggle: kept {kept}", flush=True)
        except Exception as e:  # noqa: BLE001
            log_skip("kaggle", ref, f"error: {type(e).__name__}: {str(e)[:120]}")
        time.sleep(0.5)
    print(f"kaggle: kept {kept} new datasets", flush=True)


# ---------------- catalog ----------------
def catalog() -> None:
    import pandas as pd
    rows = []
    for meta_file in sorted(OUT.glob("*/*/meta.json")):
        m = json.loads(meta_file.read_text())
        entry = {k: m.get(k) for k in ("source", "key", "name", "url", "licence", "target", "rows", "columns", "classes")}
        entry["bytes"] = sum(f["bytes"] for f in m.get("files", {}).values())
        if m["source"] == "hf" and entry["target"] is None:
            try:
                first = next(meta_file.parent.glob("*.parquet"), None) or next(meta_file.parent.glob("*.csv"))
                cols = list((pd.read_parquet(first) if first.suffix == ".parquet" else pd.read_csv(first, nrows=5)).columns)
                entry["columns_found"] = len(cols)
                entry["target_guess"] = next((c for c in reversed(cols) if str(c).lower() in TARGET_WORDS), None)
            except Exception as e:  # noqa: BLE001
                entry["read_error"] = f"{type(e).__name__}"
        rows.append(entry)
    skips = {s: sum(1 for _ in open(OUT / s / "_skipped.jsonl")) if (OUT / s / "_skipped.jsonl").exists() else 0
             for s in ("openml", "hf", "kaggle")}
    out = {"id": "TTC-002", "written": now(), "kept": len(rows), "by_source": {s: sum(r["source"] == s for r in rows) for s in ("openml", "hf", "kaggle")},
           "skipped": skips, "bytes": sum(r["bytes"] for r in rows), "tables": rows}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "TTC-002_catalog.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "tables"}))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "catalog"
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 100_000
    {"openml": lambda: openml(lim), "hf": lambda: hf(lim), "kaggle": lambda: kaggle(lim), "catalog": catalog}[cmd]()
