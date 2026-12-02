"""Bring the data back for training (Training Round 1, T2): the ADATA drive's tars, the testers' records and new data.

``plan`` reads only. For every tar on the drive (the training snapshots of ``make archive`` and the offloaded record
folders) it lists the members **without unpacking**, maps each file to the workspace the store would name it under
(``store.keepers.workspaces``: the path below ``agent_runs`` as a slug), and compares it with the store's raw index (every
file a keeper ever kept, by workspace and source). A tar is then ``in the store``, ``partly`` or ``new``. Files outside any
workspace (a snapshot's lake inputs, decision sets, test runs, the database dump) are counted and named, never staged: their
own commands rebuild or read them on this machine.

``run`` does, in order, stopping at the first failure:

1. stage, on this Mac (``training_records/dclab_training_stage/agent_runs/``, or ``--stage DIR``; never on the drive: the
   owner, 2026-12-02, "we do not need write anything on adata drive anymore", and its exFAT writes small files slowly), the workspaces
   that hold new files, oldest tar first (a newer copy of a file replaces an older one); each file is hashed while written
   and checked against the snapshot's ``MANIFEST.json`` when the tar has one, else against the tar's size; a mismatch
   stops the run. The drive is only read;
2. ``python -m dclab_rnd.store run --agent-runs <stage>/agent_runs``: the store keeps what it did not have (it never keeps
   a file twice) and rebuilds the sets;
3. the other sources: ``make collect`` (the testers' records, when ``tester-records/`` exists), a store run over this
   Mac's ``agent_runs`` (new real data under its consent), ``make lake``, ``make datasets``, the frozen exams' ``verify``
   and ``make training-check``.

The store and the sets grow on this Mac, so every step first checks that at least ``MIN_FREE_GB`` stay free. The report
(``training_records/INTAKE_<time>.json``) names tars, workspaces and counts, never a row.

    python -m dclab_rnd.training intake plan [--drive "/Volumes/ADATA PRO"]
    python -m dclab_rnd.training intake run --yes
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Optional

from ..store.keepers.workspaces import AGENT_RUNS, MARKS, SCRIPTED
from ..store.layout import Layout, slug

REPO = Path(__file__).resolve().parents[2]
DRIVE = Path("/Volumes/ADATA PRO")
STAGE_NAME = "dclab_training_stage"
TAR_FOLDERS = ("dclab_training_records", "dclab_offload")
MIN_FREE_GB = 2.0
# a snapshot keeps agent_runs' folders as <kind>/<folder>/... (dclab_rnd.archive SOURCES): where each was below agent_runs
SNAPSHOT_PREFIXES = {"live_tests/live_tests/": "live_tests/", "real_problems/real_problems/": "real_problems/",
                     "collector/collector/": "collector/", "real_screens/real_screens/": "real_screens/",
                     "real_screens/craft_screens/": "craft_screens/"}
NOT_A_WORKSPACE = {  # a snapshot's parts that no agent_runs keeper reads: rebuilt or read by their own commands
    "workspace": "the development workspace's database dump and folder: this Mac's PostgreSQL and agent_runs hold them live",
    "lake_bronze": "the lake's raw inputs: make lake rebuilds them",
    "decision_sets": "the generated decision sets: make decisions-gen rebuilds them from their seeds",
    "openml_profiles": "public tables' profiles: python -m dclab_rnd.lake openml",
    "test_runs": "the test suite's kept runs: not training rows",
    "store_labels": "labels kept beside the store: the store backup holds them",
}


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / 1e9


# ------------------------------------------------------------------------------------------------ where a member belongs
def agent_runs_path(member: str) -> Optional[str]:
    """The member's path below ``agent_runs`` (``""`` for the root's own files), or None when it is not a workspace file.

    An offloaded folder's tar holds ``agent_runs/...`` (made with ``tar -C <repository>``); a snapshot's holds
    ``<snapshot>/<kind>/<folder>/...`` (``archive.SOURCES``)."""
    parts = PurePosixPath(member).parts
    if "agent_runs" in parts:
        i = len(parts) - 1 - list(reversed(parts)).index("agent_runs")
        return "/".join(parts[i + 1:])
    if len(parts) > 1:
        rest = "/".join(parts[1:])  # without the snapshot's own folder
        for prefix, below in SNAPSHOT_PREFIXES.items():
            if rest.startswith(prefix):
                return below + rest[len(prefix):]
    return None


def snapshot_part(member: str) -> Optional[str]:
    parts = PurePosixPath(member).parts
    return parts[1] if len(parts) > 2 else None


def workspace_roots(paths: Iterable[str]) -> set[str]:
    """Every folder (below agent_runs) that holds one of a workspace's marks (``workspaces.MARKS``)."""
    roots: set[str] = set()
    for p in paths:
        parts = PurePosixPath(p).parts
        for i, part in enumerate(parts):
            if part in MARKS:
                roots.add("/".join(parts[:i]))
                break
    return roots


def owner_of(path: str, roots: set[str]) -> Optional[str]:
    """The nearest workspace root above a file (a workspace nested in another owns its own files)."""
    parts = PurePosixPath(path).parts
    for i in range(len(parts) - 1, -1, -1):
        candidate = "/".join(parts[:i])
        if candidate in roots:
            return candidate
    return None


def store_name(root: str) -> str:
    """The store's name of a workspace below agent_runs (``store.keepers.workspaces.discover``)."""
    return "dev" if root in ("", ".") else slug(root.replace("/", "__"), 100)


# ------------------------------------------------------------------------------------------------ the store's side
@dataclass
class StoreIndex:
    # workspace -> source -> {"sha": every whole-file SHA-256 kept, "bytes": every whole size kept}
    sources: dict[str, dict[str, dict[str, set]]] = field(default_factory=lambda: defaultdict(dict))
    heads: set[str] = field(default_factory=set)  # the first part of every kept source: what a keeper reads

    def readable(self, source: str) -> bool:
        return PurePosixPath(source).parts[0] in self.heads if source else False

    def has(self, workspace: str, source: str, sha: Optional[str] = None, size: Optional[int] = None) -> bool:
        """The store kept this file **as it is in the tar**: by its SHA-256 when the tar's manifest gives one, else by its
        size. A path the store kept with other content (a log that grew after it was kept) is not had: it is staged."""
        kept = self.sources.get(workspace, {}).get(source)
        if kept is None:
            return False
        if sha is not None:
            return sha in kept["sha"]
        if size is not None:
            return size in kept["bytes"]
        return True


def store_index(layout: Optional[Layout] = None) -> StoreIndex:
    layout = layout or Layout()
    index = StoreIndex()
    raw = layout.tier("raw")
    for path in sorted(raw.glob("*/index.jsonl")) if raw.is_dir() else []:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                source, ws = str(e.get("source") or ""), str(e.get("workspace") or "")
                if source and ws:
                    kept = index.sources[ws].setdefault(source, {"sha": set(), "bytes": set()})
                    for h in (e.get("whole_sha256"), e.get("sha256") if not e.get("offset") else None):
                        if h:
                            kept["sha"].add(h)
                    if e.get("bytes") is not None:
                        kept["bytes"].add(int(e.get("offset") or 0) + int(e["bytes"]))
                    index.heads.add(PurePosixPath(source).parts[0])
    return index


# ------------------------------------------------------------------------------------------------ the drive's side
def tars(drive: Path) -> list[Path]:
    """Every tar on the drive the restore index names, oldest first by name (a snapshot's name is its time)."""
    found: list[Path] = []
    for folder in TAR_FOLDERS:
        base = drive / folder
        # an exFAT drive written by macOS holds a 4 KB "._<name>" AppleDouble file beside every file: never a tar
        found += sorted(p for p in base.glob("*.tar") if p.is_file() and not p.name.startswith("._")) if base.is_dir() else []
    return found


@dataclass
class Member:
    name: str
    size: int


def list_tar(path: Path) -> list[Member]:
    with tarfile.open(path, "r:") as t:  # uncompressed: the headers are read and the contents skipped by seeking
        return [Member(m.name, m.size) for m in t if m.isfile() or m.islnk()]


def tar_hashes(path: Path) -> dict[str, str]:
    """A snapshot tar's own manifests (member name -> SHA-256); an offloaded folder's tar has none (sizes are compared)."""
    with tarfile.open(path, "r:") as t:
        return _manifest_hashes(t)


def plan_tar(path: Path, index: StoreIndex, members: Optional[list[Member]] = None, hashes: Optional[dict[str, str]] = None) -> dict[str, Any]:
    members = list_tar(path) if members is None else members
    hashes = tar_hashes(path) if hashes is None else hashes
    mapped = {m.name: agent_runs_path(m.name) for m in members}
    roots = workspace_roots(p for p in mapped.values() if p is not None)
    workspaces: dict[str, Counter] = defaultdict(Counter)
    outside: Counter = Counter()
    for m in members:
        rel = mapped[m.name]
        if rel is None:
            outside[snapshot_part(m.name) or "other"] += 1
            continue
        root = owner_of(rel, roots)
        if root is None:
            outside["agent_runs, outside any workspace"] += 1
            continue
        source = rel[len(root) + 1:] if root else rel
        ws = workspaces[root]
        if not index.readable(source):
            ws["not_read_by_the_store"] += 1
        elif index.has(store_name(root), source, hashes.get(m.name), None if m.name in hashes else m.size):
            ws["in_store"] += 1
        else:
            ws["new"] += 1
            ws["new_bytes"] += m.size
    marks = sorted(p for p in (mapped[m.name] for m in members) if p and PurePosixPath(p).name == SCRIPTED)
    new = {r: c for r, c in workspaces.items() if c["new"]}
    state = "new" if new and len(new) == len(workspaces) else "partly" if new else "in the store"
    return {"tar": path.name, "bytes": path.stat().st_size if path.exists() else None, "files": len(members), "state": state,
            "workspaces": {store_name(r): dict(c) for r, c in sorted(workspaces.items())},
            "to_stage": sorted(new), "new_bytes": sum(c["new_bytes"] for c in new.values()),
            "outside": {k: {"files": v, "why": NOT_A_WORKSPACE.get(k, "not below agent_runs")} for k, v in sorted(outside.items())},
            "scripted_marks": marks}


def plan(drive: Path = DRIVE, layout: Optional[Layout] = None, lister: Callable[[Path], list[Member]] = list_tar,
         hasher: Callable[[Path], dict[str, str]] = tar_hashes) -> dict[str, Any]:
    if not drive.is_dir():
        return {"at": now(), "drive": str(drive), "mounted": False, "tars": [],
                "note": "the drive is not mounted: plug it in (it mounts as 'ADATA PRO') and run again"}
    index = store_index(layout)
    out = [plan_tar(p, index, lister(p), hasher(p)) for p in tars(drive)]
    return {"at": now(), "drive": str(drive), "mounted": True, "store_workspaces": len(index.sources), "tars": out,
            "to_stage": [t["tar"] for t in out if t["to_stage"]], "new_bytes": sum(t["new_bytes"] for t in out),
            "not_read": "the sparse disk image of the seven oldest snapshots (DCLab/dclab_snapshots.sparsebundle) is not read: "
                        "their content is in the later snapshots and the 2026-11-03 store backup"}


# ------------------------------------------------------------------------------------------------ staging
def _manifest_hashes(t: tarfile.TarFile) -> dict[str, str]:
    """A snapshot tar's own MANIFEST.json: member name -> its sha256 (an offloaded folder's tar has none)."""
    hashes: dict[str, str] = {}
    for m in t:
        if m.isfile() and PurePosixPath(m.name).name == "MANIFEST.json" and len(PurePosixPath(m.name).parts) == 2:
            snap = PurePosixPath(m.name).parts[0]
            doc = json.loads(t.extractfile(m).read().decode("utf-8"))
            for f in doc.get("files") or []:
                hashes[f"{snap}/{f['path']}"] = f["sha256"]
    return hashes


class StageError(RuntimeError):
    pass


def stage_tar(path: Path, roots: Iterable[str], stage: Path) -> dict[str, Any]:
    """Copy every file of the given workspaces out of one tar into ``stage/agent_runs/<its path>``, each hashed and checked."""
    wanted = set(roots)
    base = (stage / "agent_runs").resolve()
    counts: Counter = Counter()
    with tarfile.open(path, "r:") as t:
        hashes = _manifest_hashes(t)
        members = [m for m in t.getmembers() if m.isfile() or m.islnk()]
        mapped = {m.name: agent_runs_path(m.name) for m in members}
        all_roots = workspace_roots(p for p in mapped.values() if p is not None)
        for m in members:
            rel = mapped[m.name]
            if rel is None or owner_of(rel, all_roots) not in wanted:
                continue
            dest = (base / rel).resolve()
            if base not in dest.parents:
                raise StageError(f"{m.name} would leave the stage folder")
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = t.extractfile(m)
            if source is None:
                raise StageError(f"{m.name}: no content in the tar")
            h, size = hashlib.sha256(), 0
            tmp = dest.with_name(dest.name + ".part")
            with tmp.open("wb") as out:
                for chunk in iter(lambda: source.read(1 << 20), b""):
                    h.update(chunk)
                    size += len(chunk)
                    out.write(chunk)
            expected = hashes.get(m.name)
            if expected is not None and h.hexdigest() != expected:
                tmp.unlink()
                raise StageError(f"{m.name}: its SHA-256 differs from the snapshot's manifest")
            if expected is None and size != m.size:
                tmp.unlink()
                raise StageError(f"{m.name}: {size} bytes read, the tar says {m.size}")
            os.replace(tmp, dest)
            counts["checked_by_manifest" if expected else "checked_by_size"] += 1
            counts["bytes"] += size
    return {"tar": path.name, **counts}


def _command(args: list[str], log: Path) -> int:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(args)}\n")
        fh.flush()
        return subprocess.run(args, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, check=False).returncode


def mirror_scripted(plan_doc: dict[str, Any], mac_runs: Path = AGENT_RUNS) -> int:
    """Every ``scripted.json`` mark of the drive's workspaces copied (empty, as a mark) to the same place below this Mac's
    ``agent_runs``. The sets read a workspace's people as scripted when such a mark sits at or above it there
    (``workspaces.scripted_names``); a workspace offloaded to the drive or staged from it would otherwise lose its mark,
    and its scripted "person" answers would count as a human's labels (the review of 2026-12-01)."""
    made = 0
    for t in plan_doc.get("tars", []):
        for rel in t.get("scripted_marks") or []:
            dest = (mac_runs / rel).resolve()
            if mac_runs.resolve() not in dest.parents or dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps({"mirrored_from": t["tar"], "by": "training intake", "at": now()}) + "\n", encoding="utf-8")
            made += 1
    return made


def run(drive: Path = DRIVE, layout: Optional[Layout] = None, *, yes: bool = False, mac: Path = REPO,
        runner: Callable[[list[str], Path], int] = _command, min_free_gb: float = MIN_FREE_GB, mac_runs: Path = AGENT_RUNS,
        stage_dir: Optional[Path] = None) -> dict[str, Any]:
    report: dict[str, Any] = {"plan": plan(drive, layout), "steps": [], "started": now()}
    if not yes:
        report["note"] = "the plan only: add --yes to stage and run the store"
        return report
    out = REPO / "training_records"
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"INTAKE_{report['started']}.log"

    def step(name: str, ok: bool, **more: Any) -> bool:
        report["steps"].append({"step": name, "ok": ok, "free_gb_mac": round(free_gb(mac), 2), **more})
        return ok

    def room(name: str) -> bool:
        if free_gb(mac) < min_free_gb:
            return step(name, False, why=f"under {min_free_gb} GB free on this Mac: stopped before it")
        return True

    p = report["plan"]
    if p.get("mounted"):
        made = mirror_scripted(p, mac_runs)
        step("scripted marks mirrored into agent_runs", True, added=made)
    if p.get("mounted") and p["to_stage"]:
        stage = Path(stage_dir) if stage_dir else mac / "training_records" / STAGE_NAME
        stage.mkdir(parents=True, exist_ok=True)
        for t in p["tars"]:
            if not t["to_stage"]:
                continue
            need = t["new_bytes"] / 1e9 * 1.2 + 1 + min_free_gb
            if free_gb(stage) < need:
                step(f"stage {t['tar']}", False, why=f"under {need:.1f} GB free for the stage ({stage}): stopped before it")
                return report
            try:
                done = stage_tar(drive / next(f for f in TAR_FOLDERS if (drive / f / t["tar"]).exists()) / t["tar"], t["to_stage"], stage)
            except (StageError, OSError, tarfile.TarError) as exc:
                step(f"stage {t['tar']}", False, why=str(exc))
                return report
            step(f"stage {t['tar']}", True, **done)
        if not room("store run over the stage") or not step(
                "store run over the stage", runner([sys.executable, "-m", "dclab_rnd.store", "run", "--agent-runs", str(stage / "agent_runs")], log) == 0):
            return report
    commands: list[tuple[str, list[str]]] = []
    if (REPO / "tester-records").is_dir():
        commands.append(("testers' records (make collect)", ["make", "collect"]))
    commands += [("store run over this Mac's agent_runs", [sys.executable, "-m", "dclab_rnd.store", "run"]),
                 ("the lake (make lake)", ["make", "lake"]),
                 ("the datasets (make datasets)", ["make", "datasets"]),
                 ("the frozen exams verified", [sys.executable, "-m", "dclab_rnd.store.exams", "verify"]),
                 ("the training check", [sys.executable, "-m", "dclab_rnd.training", "check"])]
    for name, args in commands:
        if not room(name) or not step(name, runner(args, log) == 0):
            return report
    report["ended"] = now()
    return report


def write(report: dict[str, Any]) -> Path:
    out = REPO / "training_records"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"INTAKE_{report.get('started') or report['plan']['at']}.json"
    path.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
    return path


__all__ = ["plan", "run", "write", "plan_tar", "stage_tar", "tar_hashes", "mirror_scripted", "store_index", "agent_runs_path", "workspace_roots", "owner_of",
           "store_name", "StoreIndex", "Member", "StageError", "DRIVE", "STAGE_NAME"]
