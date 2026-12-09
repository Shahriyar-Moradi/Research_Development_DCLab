"""D (2026-12-09; the rule is in EXPERIMENTS.md "D", fixed before any run): score the two LoRA runs brought home from
Vast. One GPU job at a time on the Mac.

    d_score.py verify RUN       # every file against the machine's SHA256SUMS; links exp/colab/RUN/out_full for the loader
    d_score.py pick RUN         # S1's probe on the 23 dev tables for every saved adapter; writes recipes/RUN_pick.json
    d_score.py report           # tuned scores and frozen vectors against the rule's references
    d_score.py avg RUN NAME CK,CK,...   # (rule "1B", 2026-12-09) the copies merged into the base, whole weights averaged

The copy is chosen by S1's probe on dev (logistic regression on `mean` and on `both`, the two families' mean ROC-AUC),
never by dev loss; a copy within 0.003 of the best loses to the final copy. A chosen copy that is not the final one is
merged into the base here (exp/vast/d/mac_merged/RUN/), with its own SHA256SUMS.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402
import stage2 as T  # noqa: E402

OUT = E.EXP / "vast" / "d" / "out"
MERGED = E.EXP / "vast" / "d" / "mac_merged"
TUNE = {"num_epochs": 10, "task_lr": 0.0003}                        # BC3's tuning, as G1 and lr3
TIE = 0.003



def base_for(run: str) -> str:
    """The base a D/E run's adapters sit on: the 1B for E1/E2 (rules 'E1', 'E2'), else the 0.49 B GLiNER2.5-Decide."""
    if run in ("E1", "E1b", "E2"):
        from huggingface_hub import snapshot_download
        return snapshot_download("fastino/GLiNER2.5-Decide-1B", revision="da610f69e987dcba7f3df3085c1e47c3c8888d58")
    return T.S.gliner_base()

def _sha(f: Path) -> str:
    h = hashlib.sha256()
    with f.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def verify(run: str) -> None:
    root = OUT / run
    bad = [ln for ln in (root / "SHA256SUMS").read_text().splitlines()
           if ln.strip() and _sha(root / ln.split(None, 1)[1].strip()) != ln.split()[0]]
    if bad or not (root / "DONE").exists():
        raise SystemExit(f"{run}: {len(bad)} files differ from the machine's SHA-256 (or no DONE)")
    (root / "failed_batches_found.txt").write_text("".join(str(p) + "\n" for p in root.rglob("failed_batches.jsonl") if p.stat().st_size))
    link = E.EXP / "colab" / run / "out_full"
    if not link.exists():
        link.symlink_to(root)
    print(f"{run}: every file matches; adapters {sorted(p.name for p in adapters(run))}")


def adapters(run: str) -> list[Path]:
    """checkpoint-N in step order, then final ('best' is one of the checkpoints, chosen by dev loss: not a candidate)."""
    cks = sorted((p for p in (OUT / run).glob("checkpoint-*") if (p / "adapter_model.safetensors").exists()),
                 key=lambda p: int(p.name.split("-")[-1]))
    return cks + [OUT / run / "final"]


def dev_auc(enc: str) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score
    import s1_probe as S1
    S1.embed(enc, role="dev")
    got: dict[str, list[float]] = {"mean": [], "both": []}
    for t, _d, _i in E.tables("dev"):
        z = np.load(S1.OUT / enc / f"{t.replace('/', '__')}.npz")
        y = z["y"].astype(int)
        for feat in got:
            X = S1._features(z, feat)
            if len(set(y[E.FIT:])) == 2:
                got[feat].append(roc_auc_score(y[E.FIT:], S1._predict("logreg", X[:E.FIT], y[:E.FIT], X[E.FIT:])))
    out = {f: float(np.mean(v)) for f, v in got.items()}
    out["score"] = (out["mean"] + out["both"]) / 2
    return out


def pick(run: str) -> str:
    res = {}
    for a in adapters(run):
        res[a.name] = dev_auc(f"{run}@{a.name}")
        print(run, a.name, {k: round(v, 4) for k, v in res[a.name].items()}, flush=True)
    top = max(res, key=lambda k: res[k]["score"])
    chosen = "final" if res["final"]["score"] >= res[top]["score"] - TIE else top
    if chosen == "final":
        start, where = f"colab:{run}/whole_final", "merged on the machine"
    else:
        dst = MERGED / run / f"whole_{chosen}"
        if not (dst / "model.safetensors").exists():
            m = T.load(base_for(run), OUT / run / chosen)
            m.save_pretrained(str(dst))
            for f in Path(base_for(run)).iterdir():
                if f.is_file() and not (dst / f.name).exists():
                    __import__("shutil").copy2(f, dst / f.name)
        (MERGED / run / "SHA256SUMS").write_text(f"{_sha(dst / 'model.safetensors')}  ./whole_{chosen}/model.safetensors\n")
        (MERGED / run / "failed_batches_found.txt").write_text((OUT / run / "failed_batches_found.txt").read_text())
        link = E.EXP / "colab" / f"{run}m" / "out_full"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(MERGED / run)
        start, where = f"colab:{run}m/whole_{chosen}", "merged on the Mac from the adapter"
    rid = f"{run}_pick"
    (E.RECIPES / f"{rid}.json").write_text(json.dumps({
        "id": rid, "start": start, "tune": TUNE,
        "what": f"D (rule in EXPERIMENTS.md, 2026-12-09 02:40): {run}'s copy chosen by S1's probe on the 23 dev tables ({chosen}, {where}), tuned with BC3's settings",
        "note": json.dumps({k: {f: round(v, 4) for f, v in r.items()} for k, r in res.items()})}, indent=1))
    (E.EXP / "vast" / "d" / f"{run}_pick.json").write_text(json.dumps({"run": run, "chosen": chosen, "start": start, "dev": res, "made": T.now()}, indent=1))
    print(f"{run}: chosen {chosen} -> recipes/{rid}.json", flush=True)
    return chosen


AVG = {"avg_all": "1411,2822,4233,5644,7055,8466,9877,11288", "avg_win": "2822,4233,5644"}   # fixed before any run


def avg(run: str, name: str, cks: str) -> Path:
    """Checkpoint averaging (the GLiDE paper): each copy merged into the base on the CPU, then every weight the equal-
    weight mean of the merged copies (exact for whole models; averaging LoRA's A and B apart would not be).
    Written to exp/vast/d/mac_merged/RUN/NAME with its SHA256SUMS line; loaded by s1_probe as encoder 'RUN~NAME'."""
    import shutil
    import torch
    dst = MERGED / run / name
    if (dst / "model.safetensors").exists():
        return dst
    steps = [int(c) for c in cks.split(",")]
    total, m = None, None
    for n in steps:
        m = T.load(base_for(run), OUT / run / f"checkpoint-{n}")
        sd = {k: v.detach().double() for k, v in m.state_dict().items() if v.is_floating_point()}
        total = sd if total is None else {k: total[k] + sd[k] for k in total}
        print(f"{run} {name}: merged checkpoint-{n}", flush=True)
    with torch.no_grad():
        for k, v in m.state_dict().items():
            if k in total:
                v.copy_((total[k] / len(steps)).to(v.dtype))
    m.save_pretrained(str(dst))
    for f in Path(base_for(run)).iterdir():
        if f.is_file() and not (dst / f.name).exists():
            shutil.copy2(f, dst / f.name)
    (dst / "averaged.json").write_text(json.dumps({"run": run, "copies": steps, "weights": "equal", "made": T.now()}))
    with (MERGED / run / "SHA256SUMS").open("a") as fh:
        fh.write(f"{_sha(dst / 'model.safetensors')}  ./{name}/model.safetensors\n")
    print(f"{run} {name}: written {dst}", flush=True)
    return dst


def report() -> None:
    import track1
    for run, ref in (("D1", "BC3"), ("D2", "big1_best")):
        rid = f"{run}_pick"
        if track1.full(rid, "selection"):
            track1.compare("selection", ref, rid)
            track1.compare("selection", "BC3", rid)
    import s1_probe as S1
    for run in ("D1", "D2"):
        f = E.EXP / "vast" / "d" / f"{run}_pick.json"
        if not f.exists():
            continue
        enc = f"{run}@{json.loads(f.read_text())['chosen']}"
        r = S1.rid(enc, "mean", "logreg")
        if (E.EXP / "runs" / r / "selection").exists():
            for ref in ("S1_base_mean_logreg", "S1_g2_mean_logreg"):
                track1.compare("selection", ref, r)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["verify"]:
        verify(a[1])
    elif a[:1] == ["pick"]:
        pick(a[1])
    elif a[:1] == ["avg"]:
        avg(a[1], a[2], a[3] if len(a) > 3 else AVG[a[2]])
    elif a[:1] == ["report"]:
        report()
    else:
        print(__doc__)
