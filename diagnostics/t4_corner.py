"""T4 PINN: why the loop misses the corner of the box (J/J* = 0.970 ± 0.005).

Hypotheses, each tested by one change to the main PINN ("box + BC", 2·10⁴ iterations,
best of two initialisations per seed, as in the pipeline):
* sampling: few collocation points where the loop joins and leaves the face
  -> "near faces" (30 % of the points within 0.15 of a face) and "RAR" (half the batch resampled
  among 4× candidates with probability ∝ |residual|);
* normalisation of the residual by 1 + |∂_tV| + |H| -> "no normalisation";
* regularity: V has a kink where the constraint becomes active, which a smooth tanh
  network rounds off -> seen on the residual and the speed error along the reference
  loop, split into its interior, face and corner phases.

Run: `uv run python diagnostics/t4_corner.py` (≈ 15 min on 13 cores), then
`uv run python diagnostics/t4_corner.py --report`. Outputs: results/diagnostics/t4_corner/.
"""
from __future__ import annotations

import math
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from optimal_exec.config import t4_params
from optimal_exec.experiments._common import pinn_cfg
from optimal_exec.experiments.t4 import (N_EVAL_PINN, PINN_CFGS, PINN_ITERS_T4, _loop_metrics)
from optimal_exec.model import ExecModel, simulate
from optimal_exec.pinn import hjb_residual, train_pinn
from optimal_exec.utils import parallel_map, seed_everything, setup_torch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("T4C_OUT") or ROOT / "results" / "diagnostics" / "t4_corner")
SEEDS, STARTS = range(5), 2
VARIANTS = {
    "main": {},
    "near faces": dict(frac_near_face=0.3, near_corner_width=0.15),
    "RAR": dict(rar_frac=0.5),
    "no normalisation": dict(normalise=False),
}


def load_ref() -> dict:
    """Reference loop of the pipeline (A = ∞, N = 2000), from the T4 cache."""
    for f in (ROOT / "results" / "raw" / "full" / "t4").glob("*.pkl"):
        with open(f, "rb") as fh:
            r = pickle.load(fh)
        if (r.get("kind") == "ref" and not r.get("sym") and r.get("A") == math.inf
                and r.get("N") == N_EVAL_PINN
                and not any(k in r for k in ("q0", "b", "eps", "eta"))):
            return r
    raise LookupError("run `make_all t4` first")


def _regions(net) -> dict:
    """Mean |residual| (normalised and raw) by region of the box, t ∈ {0.1, 0.5, 0.9}."""
    g = np.linspace(-1.0, 1.0, 41)
    Q1, Q2 = np.meshgrid(g, g, indexing="ij")
    q = torch.tensor(np.stack([Q1.ravel(), Q2.ravel()], 1))
    a1, a2 = np.abs(Q1).ravel(), np.abs(Q2).ravel()
    sup, rad = np.maximum(a1, a2), np.hypot(Q1, Q2).ravel()
    masks = {"origin": rad < 0.2, "interior": (rad >= 0.2) & (sup < 0.85),
             "near faces": (sup >= 0.85) & (sup < 1.0),
             "faces": (sup == 1.0) & (np.minimum(a1, a2) < 0.85),
             "corners": np.minimum(a1, a2) >= 0.85}
    out = {f"{k} {n}": [] for k in masks for n in ("norm", "raw")}
    for t in (0.1, 0.5, 0.9):
        tt = torch.full((q.shape[0], 1), t, dtype=torch.float64)
        for n, flag in (("norm", True), ("raw", False)):
            res = hjb_residual(net, tt.clone(), q.clone(), None, normalise=flag).detach().abs().numpy()
            for k, mk in masks.items():
                out[f"{k} {n}"].append(res[mk].mean())
    return {k: float(np.mean(v)) for k, v in out.items()}


def _along_ref(net, pol, ref: dict) -> dict:
    """Residual and speed error of the PINN at the states of the reference loop,
    by phase of the loop (interior, on a face, near a corner)."""
    t = torch.tensor(ref["t"][:-1, None])
    q = torch.tensor(ref["q"][:-1])
    res = hjb_residual(net, t.clone(), q.clone(), None).detach().abs().numpy()
    with torch.no_grad():
        v = pol(t, q, None).numpy()
    err = np.linalg.norm(v - ref["v"], axis=1) / np.linalg.norm(ref["v"], axis=1).max()
    a = np.abs(ref["q"][:-1])
    # the optimal loop runs along one face (27 % of the time) and turns back inside at
    # its ends: "junction" = within 0.1 of the face without being on it (where the
    # constraint becomes active or inactive, and V has its kink)
    sup = a.max(1)
    phase = np.where(sup >= 0.995, "face", np.where(sup >= 0.9, "junction", "interior"))
    out = {}
    for ph in ("interior", "junction", "face"):
        mk = phase == ph
        out[f"res {ph}"] = float(res[mk].mean()) if mk.any() else float("nan")
        out[f"speed err {ph}"] = float(err[mk].mean()) if mk.any() else float("nan")
        out[f"share {ph}"] = float(mk.mean())
    return out


def job(j: dict) -> dict:
    path = OUT / f"{j['var'].replace(' ', '_')}_s{j['seed']}_i{j['start']}.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    setup_torch()
    torch.set_num_threads(1)
    tic = time.time()
    ref = load_ref()
    p = t4_params(symmetric=False, A=math.inf)
    cfg = pinn_cfg(frac_pilot=0.0, n_iter=j.get("iters", PINN_ITERS_T4),
                   **{**PINN_CFGS["box + BC"], **VARIANTS[j["var"]]})
    r = train_pinn(p, cfg, seed_everything(j["seed"] + 1000 * j["start"]))
    m, pol = ExecModel(p), r.policy()
    with torch.no_grad():
        tr = simulate(pol, m, N_EVAL_PINN, 1)
    q = tr.q[:, 0, :].numpy()
    run = {"q": q, "t": tr.t.numpy(), "J": tr.J.item()}
    out = {**j, **run, "ratio": run["J"] / ref["J"], **_loop_metrics(run, ref),
           "V00": r.value(0.0, [0.0, 0.0]), "final_loss": float(np.mean(r.losses[-200:])),
           "train_seconds": r.seconds, **_regions(r.net), **_along_ref(r.net, pol, ref),
           "seconds": time.time() - tic}
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(f"done {j} in {out['seconds']:.0f}s  J/J*={out['ratio']:.4f}", flush=True)
    return out


def report() -> None:
    ref = load_ref()
    rs = []
    for f in OUT.glob("*.pkl"):
        with open(f, "rb") as fh:
            rs.append(pickle.load(fh))
    keys = ["ratio", "hausdorff", "err_speed", "origin norm", "interior norm", "near faces norm",
            "faces norm", "corners norm", "interior raw", "near faces raw", "faces raw",
            "speed err interior", "speed err junction", "speed err face",
            "res interior", "res junction", "res face", "train_seconds"]
    print(f"J* = {ref['J']:.4f}; share of the reference loop: "
          + ", ".join(f"{ph} {rs[0][f'share {ph}']:.2f}" for ph in ("interior", "junction", "face")))
    lines = ["| variant | n | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
    for var in VARIANTS:
        best = {}
        for r in rs:
            if r["var"] == var and (r["seed"] not in best
                                    or r["final_loss"] < best[r["seed"]]["final_loss"]):
                best[r["seed"]] = r
        sel = list(best.values())
        if not sel:
            continue
        cells = [f"{np.mean([r[k] for r in sel]):.3g} ± {np.std([r[k] for r in sel], ddof=1) if len(sel) > 1 else 0:.2g}"
                 for k in keys]
        lines.append(f"| {var} | {len(sel)} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    print(text)
    (OUT / "summary.md").write_text(text + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if "--report" in sys.argv:
        report()
        sys.exit()
    if "--smoke" in sys.argv:
        js = [{"var": v, "seed": 0, "start": 0, "iters": 200} for v in VARIANTS]
        OUT = Path(os.environ["T4C_OUT"])
        for r in parallel_map(job, js):
            print({k: r[k] for k in ("var", "ratio", "near faces norm", "speed err junction")})
        print("SMOKE OK")
        sys.exit()
    js = [{"var": v, "seed": s, "start": k} for v in VARIANTS for s in SEEDS for k in range(STARTS)]
    # slowest first (RAR evaluates 3× more residuals)
    js.sort(key=lambda j: j["var"] != "RAR")
    print(f"{len(js)} jobs", flush=True)
    parallel_map(job, js)
    print("ALL DONE", flush=True)
