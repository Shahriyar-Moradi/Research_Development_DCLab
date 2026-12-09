"""S2 (2026-12-09; the rule is in EXPERIMENTS.md "S2", fixed before any run): the frozen base GLiNER's `mean` vector
(the mean of the encoder's last layer over every token, as S1) for every row of a bundle's rows.parquet. Self-contained,
so it runs the same on Colab and on the Mac (the cross-machine check of the rule):

    python s2_embed.py BUNDLE OUT [--batch 32] [--tables T1,T2] [--device cuda|mps|cpu]
    python s2_embed.py BUNDLE OUT --selfcheck      # one table at batch 1 and at --batch: every row's cosine >= 0.999
    --repo R --revision SHA                        # another reader (2026-12-09: fastino/GLiNER2.5-Decide-1B)

rows.parquet: table, order, text (already capped), task, labels (JSON list). One OUT/<table>.npz per table (mean
float32 [rows, 1024], order); a finished table is skipped on rerun. The base model is the pinned revision.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO, REVISION = "fastino/GLiNER2.5-Decide", "9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90"


def model(device: str, repo: str = REPO, revision: str = REVISION):
    import torch
    from gliner2 import GLiNER2
    from huggingface_hub import snapshot_download
    m = GLiNER2.from_pretrained(snapshot_download(repo, revision=revision))
    m.eval()
    return m.to(device) if device != "cpu" else m, torch


def embed_table(m, torch, g: pd.DataFrame, batch: int) -> np.ndarray:
    got: list[np.ndarray] = []

    def after_encoder(_mod, _args, kwargs, out):
        h = out.last_hidden_state
        mask = kwargs["attention_mask"].unsqueeze(-1).to(h.dtype)
        got.extend(((h * mask).sum(1) / mask.sum(1)).detach().float().cpu().numpy())

    hook = m.encoder.register_forward_hook(after_encoder, with_kwargs=True)
    try:
        task, labels = g["task"].iloc[0], json.loads(g["labels"].iloc[0])
        with torch.no_grad():
            m.batch_classify_text(g["text"].tolist(), {task: labels}, batch_size=batch, include_confidence=True)
    finally:
        hook.remove()
    if len(got) != len(g):
        raise RuntimeError(f"{len(got)} encoder rows for {len(g)} rows")
    return np.stack(got).astype(np.float32)


def name(t: str) -> str:
    return t.replace("/", "__")


def main(a: list[str]) -> None:
    bundle, out = Path(a[0]), Path(a[1])
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    batch = int(opt("--batch", "32"))
    import torch as _t
    device = opt("--device", "cuda" if _t.cuda.is_available() else "mps" if _t.backends.mps.is_available() else "cpu")
    rows = pd.read_parquet(bundle / "rows.parquet")
    man = json.loads((bundle / "manifest.json").read_text())
    if hashlib.sha256((bundle / "rows.parquet").read_bytes()).hexdigest() != man["sha256"]["rows.parquet"]:
        raise SystemExit("rows.parquet is not the manifest's")
    m, torch = model(device, opt("--repo", REPO), opt("--revision", REVISION))
    out.mkdir(parents=True, exist_ok=True)
    groups = {t: g.sort_values("order") for t, g in rows.groupby("table", sort=True)}
    if "--selfcheck" in a:
        t = opt("--tables", sorted(groups)[0]).split(",")[0]
        one, many = embed_table(m, torch, groups[t], 1), embed_table(m, torch, groups[t], batch)
        cos = (one * many).sum(1) / np.linalg.norm(one, axis=1) / np.linalg.norm(many, axis=1)
        np.savez_compressed(out / f"selfcheck_{name(t)}.npz", batch1=one, batchN=many, order=groups[t]["order"].to_numpy())
        print(json.dumps({"table": t, "device": device, "batch": batch, "rows": len(one), "cos_min": float(cos.min()), "ok": bool(cos.min() >= 0.999)}))
        return
    want = opt("--tables", "")
    todo = [t for t in groups if (not want or t in want.split(",")) and not (out / f"{name(t)}.npz").exists()]
    t0, n = time.time(), 0
    for i, t in enumerate(todo):
        g = groups[t]
        v = embed_table(m, torch, g, batch)
        np.savez_compressed(out / f"{name(t)}.npz", mean=v, order=g["order"].to_numpy())
        n += len(g)
        if i % 20 == 0 or i == len(todo) - 1:
            print(f"{i + 1}/{len(todo)} tables, {n} rows, {n / (time.time() - t0):.1f} rows/s", flush=True)
    files = sorted(out.glob("*.npz"))
    (out / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files if not f.name.startswith("selfcheck")))
    (out / "DONE").write_text(json.dumps({"tables": len([f for f in files if not f.name.startswith("selfcheck")]), "device": device,
                                          "gpu": torch.cuda.get_device_name(0) if device == "cuda" else device, "batch": batch,
                                          "repo": opt("--repo", REPO), "revision": opt("--revision", REVISION), "torch": torch.__version__, "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
