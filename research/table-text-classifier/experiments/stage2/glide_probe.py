"""G (2026-12-09; the rule is in EXPERIMENTS.md "G: GLiDE, every size", fixed before any score): GLiDE answers our
yes/no tables, zero-shot (G1) or with the 50 labelled rows in its state (G2).

    glide_probe.py time SIZE [--device mps|cpu]          # G0: 2 dev tables, rows a second and peak memory
    glide_probe.py run G1|G2 SIZE [--role dev] [--device]  # every table of the role; saved runs G1_glide{SIZE}
    glide_probe.py reader SIZE [--role dev] [--device]     # R4/G3: GLiDE as a frozen reader, S1's probe on its vectors
SIZE is 0.4B, 0.8B, 2B, 9B or 27B (pinned revisions below). Rows 51..250 are answered; rows 1..50 only teach (G2).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp as E  # noqa: E402

REV = {"0.4B": "16fb9d63cc34d1b4b5a1fb7cbf2d9d4a3dd5ad71", "0.8B": "34f575d63c5c8fdc608e59cd8bcc649064904835",
       "2B": "742ba093a930f229c0e01622aa1c421dc9e2b70b", "9B": "eff5e5ff7d69e005f5cc0b1e2bc4ae07561f811e",
       "27B": "061c7d4312670f98261c007f5fd24851a64124dc"}
BATCH = 16


def model(size: str, device: str):
    import torch
    from huggingface_hub import snapshot_download
    path = snapshot_download(f"fastino/GLiDE-{size}", revision=REV[size])
    sys.path.insert(0, path)
    from glide import Glide
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return Glide.from_pretrained(path, device=device, dtype=dtype, vision=False)


def _val(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v if isinstance(v, (int, float, str, bool)) else str(v)


def records(d: Path, info: dict) -> tuple[list[dict], np.ndarray]:
    F = pd.read_parquet(d / "features.parquet").iloc[:min(E.CHECK, info["pool"])]
    y = pd.read_parquet(d / "pool_y.parquet")["y"].to_numpy()[:len(F)].astype(int)
    rows = [{c: _val(v) for c, v in r.items() if _val(v) is not None} for r in F.to_dict("records")]
    return rows, y


def requests(kind: str, rows: list[dict], y: np.ndarray, info: dict) -> list[dict]:
    task, pos = info["task"], info["positive"]
    neg = [l for l in info["labels"] if l != pos][0]
    q = f'Is "{task}" equal to "{pos}" for this record?'
    if kind == "G1":
        return [{"state": r, "questions": {"y": {"type": "noul", "instructions": q}}} for r in rows[E.FIT:]]
    shots = [{**r, task: pos if y[i] == 1 else neg} for i, r in enumerate(rows[:E.FIT])]
    return [{"state": {"labelled examples": shots, "record": r},
             "questions": {"y": {"type": "noul", "instructions": "Using the labelled examples, " + q[0].lower() + q[1:]}}}
            for r in rows[E.FIT:]]


def answer(m, reqs: list[dict]) -> tuple[np.ndarray, int, int]:
    """P(yes) per request; a request GLiDE refuses (too long) is 0.5 and counted."""
    out, refused, tokens = [], 0, 0
    for i in range(0, len(reqs), BATCH):
        for r in m.decide_batch(reqs[i:i + BATCH]):
            if isinstance(r, dict):
                out.append(float(r["answers"]["y"]["noul"]))
                tokens += r["usage"]["input_tokens"]
            else:
                out.append(0.5)
                refused += 1
    return np.array(out), refused, tokens


def run(kind: str, size: str, role: str, device: str, limit: int = 0) -> None:
    m = model(size, device)
    rid = f"{kind}_glide{size}"
    for n, (t, d, info) in enumerate(E.tables(role)):
        if limit and n >= limit:
            break
        f = E.EXP / "runs" / rid / role / f"{t.replace('/', '__')}.json"
        if f.exists():
            continue
        rows, y = records(d, info)
        t0 = time.time()
        p, refused, tokens = answer(m, requests(kind, rows, y, info))
        E._put(rid, t, p, role, refused=refused, input_tokens=tokens, seconds=round(time.time() - t0, 1),
               revision=REV[size], device=device, note=f"GLiDE {size} {kind}; rule G (2026-12-09)")
        print(f"{rid} {t}: {len(p)} rows, {refused} refused, {tokens} tokens, {time.time() - t0:.0f} s", flush=True)


def reader(size: str, role: str, device: str) -> dict:
    """R4 (rule in EXPERIMENTS.md "R4", 2026-12-09): the G1 prompt of each row through GLiDE's encoder; `mean` = the
    masked mean of the last layer, `cls` = the vector its readout reads (h[:, -2]). Saved as S1 vectors
    (s1/glide{SIZE}/), then S1's probe (logistic regression on rows 1..50, ROC-AUC on 51..250), as d_score.dev_auc."""
    import torch
    from sklearn.metrics import roc_auc_score
    import s1_probe as S1
    m = model(size, device)
    if not hasattr(m.network, "model"):
        raise SystemExit(f"GLiDE-{size} is not an encoder checkpoint; its reader is G3's (hidden state at the answer)")
    from glide.model import left_pad
    enc = f"glide{size}"
    for t, d, info in E.tables(role):
        f = S1.OUT / enc / f"{t.replace('/', '__')}.npz"
        if f.exists():
            continue
        rows, y = records(d, info)
        y_s1, _texts = E.check_rows(d, info)
        if not np.array_equal(y, np.asarray(y_s1).astype(int)[:len(y)]):
            raise RuntimeError(f"{t}: GLiDE's rows are not S1's rows")
        reqs = requests("G1", rows, y, info)                       # rows 51..250; rows 1..50 get the same prompt below
        reqs = [{"state": r, "questions": reqs[0]["questions"]} for r in rows]
        means, anss = [], []
        with torch.inference_mode():
            for i in range(0, len(reqs), BATCH):
                texts = [m._prepare(r)[0][0][3] for r in reqs[i:i + BATCH]]
                ids = m.tokenizer(texts, add_special_tokens=False)["input_ids"]
                x, pad = left_pad(ids, m.pad_id, m.device)
                pos = (pad.long().cumsum(-1) - 1).clamp_(min=0)
                h = m.network.model(input_ids=x, attention_mask=pad, position_ids=pos).last_hidden_state.float()
                mk = pad.unsqueeze(-1).float()
                means.append(((h * mk).sum(1) / mk.sum(1)).cpu().numpy())
                anss.append(h[:, -2].cpu().numpy())
        f.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(f, mean=np.concatenate(means).astype(np.float32), cls=np.concatenate(anss).astype(np.float32), y=y)
        print(f"reader {enc} {t}: {len(y)} rows", flush=True)
    got: dict[str, list[float]] = {"mean": [], "both": []}
    for t, _d, _i in E.tables(role):
        z = np.load(S1.OUT / enc / f"{t.replace('/', '__')}.npz")
        yy = z["y"].astype(int)
        for feat in got:
            X = S1._features(z, feat)
            if len(set(yy[E.FIT:])) == 2:
                got[feat].append(roc_auc_score(yy[E.FIT:], S1._predict("logreg", X[:E.FIT], yy[:E.FIT], X[E.FIT:])))
    out = {k: float(np.mean(v)) for k, v in got.items()}
    out["score"] = (out["mean"] + out["both"]) / 2
    print(f"DEV {enc}: " + json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
    (E.EXP / "glide").mkdir(parents=True, exist_ok=True)
    (E.EXP / "glide" / f"reader_{size}_{role}.json").write_text(json.dumps({**out, "revision": REV[size], "device": device}))
    return out


def timing(size: str, device: str) -> None:
    import resource
    t0 = time.time()
    m = model(size, device)
    load = time.time() - t0
    res = {"size": size, "device": device, "load_s": round(load, 1)}
    for kind in ("G1", "G2"):
        n = secs = refused = tokens = 0
        for t, d, info in E.tables("dev")[:2]:
            rows, y = records(d, info)
            reqs = requests(kind, rows, y, info)[:32]
            t1 = time.time()
            _p, r, tk = answer(m, reqs)
            secs += time.time() - t1
            n += len(reqs); refused += r; tokens += tk
        res[kind] = {"rows": n, "rows_per_s": round(n / secs, 2), "refused": refused, "tokens_per_row": round(tokens / max(n - refused, 1))}
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 1)
    if device == "mps":
        import torch
        res["mps_driver_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 1)
    out = E.EXP / "glide" / "timing.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps({**res, "made": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    dev = opt("--device", "mps")
    if a[:1] == ["time"]:
        timing(a[1], dev)
    elif a[:1] == ["reader"]:
        reader(a[1], opt("--role", "dev"), dev)
    elif a[:1] == ["run"]:
        run(a[1], a[2], opt("--role", "dev"), dev, int(opt("--limit", "0")))
    else:
        print(__doc__)
