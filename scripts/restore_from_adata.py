"""Bring every DCLab record on the ADATA drive back onto this Mac. The drive is only read: it stays the backup.

Every tar is read once: its SHA-256 is computed while reading (and compared with the .verify.json beside it), every file
is hashed while written, and every snapshot is checked against its own MANIFEST.json. A file already on the Mac is never
overwritten (the Mac copy is newer); when its content differs, that is counted and named. macOS's ._ AppleDouble files
are skipped. Docker's disk and the unused Ollama models are left on the drive (not data, and Docker's would overwrite
its current disk).

    python -I scripts/restore_from_adata.py REPO DRIVE REPORT   (2026-12-02: report training_records/RESTORE_FROM_ADATA_<date>.json)
"""
import hashlib
import json
import os
import plistlib
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO, DRIVE, REPORT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SNAPS = REPO / "training_records" / "snapshots"
SIDE = REPO / "training_records" / "restored_from_adata"
MIN_FREE = 60e9
report = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "drive": str(DRIVE), "jobs": []}


def save():
    report["saved"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def room():
    free = shutil.disk_usage(REPO).free
    if free < MIN_FREE:
        report["stopped"] = f"only {free / 1e9:.0f} GB free on the Mac"
        save()
        say("STOP:", report["stopped"])
        sys.exit(2)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Reader:
    def __init__(self, f):
        self.f, self.h, self.n = f, hashlib.sha256(), 0

    def read(self, n=-1):
        b = self.f.read(n)
        self.h.update(b)
        self.n += len(b)
        return b


def extract(tar: Path, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    out = {"tar": str(tar), "dest": str(dest), "written": 0, "bytes": 0, "same_on_mac": 0, "differs_kept_mac": [],
           "appledouble_skipped": 0, "not_regular": [], "unsafe": [], "errors": []}
    hashes = {}
    with open(tar, "rb") as raw:
        r = Reader(raw)
        with tarfile.open(fileobj=r, mode="r|") as tf:
            for m in tf:
                parts = Path(m.name).parts
                if m.name.startswith("/") or ".." in parts:
                    out["unsafe"].append(m.name)
                    continue
                if parts and parts[-1].startswith("._"):
                    out["appledouble_skipped"] += 1
                    continue
                target = dest / m.name
                if not str(target.resolve()).startswith(str(root)):
                    out["unsafe"].append(m.name)
                    continue
                try:
                    if m.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    if m.islnk() and m.linkname in hashes:  # a hard link to a file this tar already gave
                        if target.exists():
                            same = sha_file(target) == hashes[m.linkname]
                            out["same_on_mac" if same else "differs_kept_mac"] = out["same_on_mac"] + 1 if same else out["differs_kept_mac"] + [m.name]
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(dest / m.linkname, target)
                            out["written"] += 1
                            out["linked"] = out.get("linked", 0) + 1
                        hashes[m.name] = hashes[m.linkname]
                        continue
                    if not m.isfile():
                        out["not_regular"].append(m.name)
                        continue
                    src = tf.extractfile(m)
                    h = hashlib.sha256()
                    if target.exists():
                        for b in iter(lambda: src.read(1 << 20), b""):
                            h.update(b)
                        if h.hexdigest() == sha_file(target):
                            out["same_on_mac"] += 1
                        else:
                            out["differs_kept_mac"].append(m.name)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_name(target.name + ".restoring")
                        with open(tmp, "wb") as w:
                            for b in iter(lambda: src.read(1 << 20), b""):
                                h.update(b)
                                w.write(b)
                        os.replace(tmp, target)
                        os.utime(target, (m.mtime, m.mtime))
                        out["written"] += 1
                        out["bytes"] += m.size
                    hashes[m.name] = h.hexdigest()
                except OSError as exc:
                    out["errors"].append(f"{m.name}: {exc}")
        for _ in iter(lambda: r.read(1 << 20), b""):
            pass
    out["tar_sha256"] = r.h.hexdigest()
    out["tar_bytes"] = r.n
    ver = tar.with_suffix(".verify.json")
    if ver.exists():
        want = json.loads(ver.read_text(encoding="utf-8")).get("tar_sha256")
        out["tar_sha256_matches_verify"] = (want == out["tar_sha256"]) if want else None
    out["manifests"] = check_manifests(dest, {n.split("/")[0] for n in hashes}, hashes)
    for k in ("differs_kept_mac", "not_regular", "unsafe", "errors"):
        out[k + "_count"] = len(out[k])
        out[k] = out[k][:30]
    return out


def check_manifests(dest: Path, tops, hashes) -> dict:
    res = {}
    for top in sorted(tops):
        man = dest / top / "MANIFEST.json"
        if not man.exists():
            continue
        files = json.loads(man.read_text(encoding="utf-8")).get("files", [])
        missing = differ = 0
        for f in files:
            key = f"{top}/{f['path']}"
            got = hashes.get(key)
            if got is None:
                p = dest / key
                got = sha_file(p) if p.exists() else None
            if got is None:
                missing += 1
            elif got != f["sha256"]:
                differ += 1
        res[top] = {"manifest_files": len(files), "missing": missing, "differ": differ, "ok": missing == differ == 0}
    return res


def job(name, fn):
    room()
    say("start", name)
    t = time.time()
    try:
        out = fn()
        out["ok"] = not out.get("errors_count") and not out.get("unsafe_count") and out.get("tar_sha256_matches_verify", True) is not False \
            and all(v["ok"] for v in out.get("manifests", {}).values())
    except Exception as exc:  # noqa: BLE001 — recorded, the next job still runs
        out = {"ok": False, "error": repr(exc)}
    out["name"], out["seconds"] = name, round(time.time() - t)
    report["jobs"].append(out)
    save()
    say("done", name, "ok" if out["ok"] else "PROBLEM", f"{out.get('written', '')} files", f"{out['seconds']} s")


def rsync_dir(src: Path, dest: Path, excludes=()) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = ["rsync", "-a", "--ignore-existing", "--exclude=._*", *[f"--exclude={e}" for e in excludes], f"{src}/", f"{dest}/"]
    rc = subprocess.run(cmd, capture_output=True, text=True)
    out = {"src": str(src), "dest": str(dest), "rsync_rc": rc.returncode, "errors": rc.stderr.splitlines()[:30]}
    n = missing = size_differs = 0
    for p in src.rglob("*"):
        rel = p.relative_to(src)
        if any(part.startswith("._") for part in rel.parts) or any(str(rel).startswith(e) for e in excludes) or not p.is_file():
            continue
        n += 1
        q = dest / rel
        if not q.exists():
            missing += 1
        elif q.stat().st_size != p.stat().st_size:
            size_differs += 1
    out.update(files=n, missing=missing, size_differs=size_differs, errors_count=len(out["errors"]) + missing + size_differs + (rc.returncode != 0))
    return out


def sparsebundle() -> dict:
    img = DRIVE / "DCLab" / "dclab_snapshots.sparsebundle"
    info = plistlib.loads(subprocess.run(["hdiutil", "attach", "-readonly", "-nobrowse", "-plist", str(img)], capture_output=True, check=True).stdout)
    mount = next(e["mount-point"] for e in info["system-entities"] if e.get("mount-point"))
    try:
        out = rsync_dir(Path(mount) / "snapshots", SNAPS)
        out["manifests"] = check_manifests(SNAPS, [p.name for p in (Path(mount) / "snapshots").iterdir() if p.is_dir()], {})
    finally:
        subprocess.run(["hdiutil", "detach", mount], capture_output=True)
    return out


def unzip(z: Path, dest: Path) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(["ditto", "-x", "-k", str(z), str(dest)], capture_output=True, text=True)
    return {"zip": str(z), "dest": str(dest), "rc": rc.returncode, "errors": rc.stderr.splitlines()[:30],
            "errors_count": int(rc.returncode != 0), "files": sum(1 for p in dest.rglob("*") if p.is_file())}


tr = DRIVE / "dclab_training_records"
off = DRIVE / "dclab_offload"
for t in sorted(tr.glob("training_snapshot*.tar")):
    if not t.name.startswith("._"):
        job(f"snapshot {t.name}", lambda t=t: extract(t, SNAPS))
job("seven oldest snapshots (disk image)", sparsebundle)
for n in ("agent_runs_old_records_20261102", "agent_runs_experiments_20261103", "finished_campaigns_20261103",
          "live_tests_20261021-20261119", "dev_trajectories_raw_20261104"):
    job(f"records {n} (to their places)", lambda n=n: extract(off / f"{n}.tar", REPO))
for n in ("store_backup_20261103", "agent_runs_research_backup_20261103", "old_db_backup_20261016"):
    job(f"backup {n} (beside, not over today's)", lambda n=n: extract(off / f"{n}.tar", SIDE / n))
job("DCLab folder (older copy of training_records)", lambda: rsync_dir(DRIVE / "DCLab", SIDE / "DCLab_copy", ("dclab_snapshots.sparsebundle",)))
for z in sorted((DRIVE / "dclab_data_22OCT").glob("*.zip")):
    if not z.name.startswith("._"):
        job(f"zip {z.name}", lambda z=z: unzip(z, SIDE / "dclab_data_22OCT" / z.stem))
report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
report["all_ok"] = all(j["ok"] for j in report["jobs"])
save()
say("ALL DONE", "all ok" if report["all_ok"] else "SOME PROBLEMS", len(report["jobs"]), "jobs")
