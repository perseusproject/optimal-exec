"""T4 PINN: penalty outside the box vs HJB on the box with the state-constraint condition.

Variants (Γ = (1 2; 0 1), A = ∞, 20 000 iterations as in the pipeline):
* "penalty 1.5": pipeline, penalty κ = 100 outside the box, q ~ U[−1.5, 1.5]²;
* "penalty 1.1": same on [−1.1, 1.1]² (accurate but sometimes spurious, E11);
* "box, no BC": q in the box, 20 % of the points on its faces, but the
  unconstrained Hamiltonian everywhere (control: truncation without condition);
* "box + BC": same points, the sup restricted to inward speeds on the faces;
* "box + BC, 5 % / 50 % faces": sensitivity to the share of face points.
Symmetric Γ: "penalty 1.5" and "box + BC" (J* = 0, V(0, 0) = 0).

Each net is scored at t = 0 from q = 0 and from 48 other starts (|q| = 0.3,
|q| = 0.9, faces and corners) against `best_round_trip` (A = ∞, N = 2000,
8 starts). J*(−q₀) = J*(q₀), so 8 references per set of 16 starts suffice.

Run: `uv run python diagnostics/t4_state_constraint.py` (≈ 10 min on 13 cores);
`--smoke` runs 3 short jobs into the scratch folder given as second argument.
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
from optimal_exec.deterministic import best_round_trip
from optimal_exec.experiments._common import pinn_cfg
from optimal_exec.model import ExecModel, simulate
from optimal_exec.pinn import hjb_residual, train_pinn
from optimal_exec.utils import parallel_map, seed_everything, setup_torch

# workers are spawned: the output folder is passed through the environment
OUT = Path(os.environ.get("T4SC_OUT") or
           Path(__file__).resolve().parents[1] / "results" / "diagnostics" / "t4_state_constraint")
ITERS = 20_000
N_EVAL = 2000
KAPPA = 100.0

CONFIGS = {
    "penalty 1.5": dict(box_penalty=KAPPA, q_range=(-1.5, 1.5)),
    "penalty 1.1": dict(box_penalty=KAPPA, q_range=(-1.1, 1.1)),
    "box, no BC": dict(state_constraint=True, face_condition=False),
    "box + BC": dict(state_constraint=True),
    "box + BC, 5% faces": dict(state_constraint=True, frac_boundary=0.05),
    "box + BC, 50% faces": dict(state_constraint=True, frac_boundary=0.5),
}


def _ring(r: float) -> np.ndarray:
    a = np.arange(16) * np.pi / 8
    return r * np.stack([np.cos(a), np.sin(a)], 1)


_F8 = np.array([[1, -0.5], [1, 0], [1, 0.5], [1, 1], [-0.5, 1], [0, 1], [0.5, 1], [-1, 1]], float)
SETS = {"r=0.3": _ring(0.3), "r=0.9": _ring(0.9), "faces": np.vstack([_F8, -_F8])}
# point i + 8 is −(point i) in every set
for _P in SETS.values():
    assert np.allclose(_P[8:], -_P[:8])


def _residual_stats(net, t: float) -> dict:
    """|normalised residual| of the constrained HJB on a 41² grid of the closed box."""
    g = np.linspace(-1.0, 1.0, 41)
    Q1, Q2 = np.meshgrid(g, g, indexing="ij")
    q = torch.tensor(np.stack([Q1.ravel(), Q2.ravel()], 1))
    tt = torch.full((q.shape[0], 1), t, dtype=torch.float64)
    old = net.face_condition
    net.face_condition = True  # same equation for every variant (penalty = 0 in the box)
    try:
        res = hjb_residual(net, tt.clone(), q.clone(), None, normalise=True).detach().abs().numpy().reshape(41, 41)
    finally:
        net.face_condition = old
    # outward feedback on the faces: p = ∂_qV + Γᵀq pointing out of the box
    qq = q.clone().requires_grad_(True)
    V_q = torch.autograd.grad(net(tt, qq).sum(), qq)[0]
    p = (V_q + q @ net.model.Gamma).detach().numpy()
    qn = q.numpy()
    on_face = np.abs(qn) == 1.0
    out = (p * np.sign(qn) > 0) & on_face
    sup = np.maximum(np.abs(Q1), np.abs(Q2))
    rad = np.hypot(Q1, Q2)
    face_pts = on_face.any(1)
    return {"origin": float(res[rad < 0.2].mean()),
            "interior": float(res[(rad >= 0.2) & (sup < 0.9)].mean()),
            "near faces": float(res[(sup >= 0.9) & (sup < 1.0)].mean()),
            "faces": float(res[sup == 1.0].mean()),
            "outward share": float(out.any(1)[face_pts].mean()),
            "outward speed": float((np.where(out, np.abs(p), 0.0).max(1) / 0.2)[face_pts].mean()),
            "map": res}


def job_pinn(j: dict) -> dict:
    p = t4_params(symmetric=j["sym"], A=math.inf)
    cfg = pinn_cfg(n_iter=j.get("iters", ITERS), frac_pilot=0.0, **CONFIGS[j["cfg"]])
    r = train_pinn(p, cfg, seed_everything(j["seed"]))
    m = ExecModel(p)
    pol = r.policy()
    pts = np.vstack(list(SETS.values()))
    with torch.no_grad():
        tr = simulate(pol, m, N_EVAL, 1)
        trp = simulate(pol, m, N_EVAL, len(pts), q_init=torch.tensor(pts), keep_paths=False)
        V = r.net(torch.zeros(len(pts), 1, dtype=torch.float64), torch.tensor(pts)).numpy()
    v00 = pol(torch.zeros(1, 1), torch.zeros(1, 2), None).numpy()[0]
    return {"J0": tr.J.item(), "V00": r.value(0.0, [0.0, 0.0]), "v00": v00,
            "path": tr.q[::10, 0].numpy(),
            "abs_qT": max(float(tr.q[-1].abs().max()), float(trp.q[-1].abs().max())),
            "J_pts": trp.J.numpy(), "V_pts": V,
            "final_loss": float(np.mean(r.losses[-200:])), "train_seconds": r.seconds,
            "res": {t: _residual_stats(r.net, t) for t in (0.1, 0.5, 0.9)}}


def job_ref(j: dict) -> dict:
    p = t4_params(symmetric=j["sym"], A=math.inf).with_(q0=tuple(j["q0"]))
    r = best_round_trip(p, N_EVAL, n_starts=8)
    return {"J": r["J"], "success": bool(r["success"])}


KINDS = {"pinn": job_pinn, "ref": job_ref}


def _name(j: dict) -> str:
    return "_".join(f"{k}={v}" for k, v in j.items()).replace(" ", "").replace("%", "pc")


def run_job(j: dict) -> dict:
    path = OUT / f"{_name(j)}.pkl"
    if path.exists():  # resume an interrupted run
        with open(path, "rb") as f:
            return pickle.load(f)
    setup_torch()
    torch.set_num_threads(1)
    tic = time.time()
    try:
        out = KINDS[j["kind"]](j)
    except Exception:
        import traceback
        out = {"error": traceback.format_exc()}
    out.update(job=j, seconds=time.time() - tic)
    with open(OUT / f"{_name(j)}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"done {_name(j)} in {out['seconds']:.0f}s", flush=True)
    return out


def jobs() -> list[dict]:
    J = [{"kind": "ref", "sym": False, "q0": [0.0, 0.0]}]
    for name, P in SETS.items():
        for i in range(8):
            J.append({"kind": "ref", "sym": False, "q0": [round(float(x), 12) for x in P[i]],
                      "set": name, "i": i})
    for s in range(10):
        for c in ("penalty 1.5", "penalty 1.1", "box, no BC", "box + BC"):
            J.append({"kind": "pinn", "sym": False, "cfg": c, "seed": s})
    for s in range(5):
        for c in ("box + BC, 5% faces", "box + BC, 50% faces"):
            J.append({"kind": "pinn", "sym": False, "cfg": c, "seed": s})
        for c in ("penalty 1.5", "box + BC"):
            J.append({"kind": "pinn", "sym": True, "cfg": c, "seed": s})
    return J


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--smoke":
        os.environ["T4SC_OUT"] = sys.argv[2]
        OUT = Path(sys.argv[2])
        OUT.mkdir(parents=True, exist_ok=True)
        js = [{"kind": "pinn", "sym": False, "cfg": c, "seed": 0, "iters": 300}
              for c in ("penalty 1.5", "box, no BC", "box + BC")]
        js.append({"kind": "ref", "sym": False, "q0": [1.0, 0.5], "set": "faces", "i": 2})
        for r in parallel_map(run_job, js):
            assert "error" not in r, r["error"]
        print("SMOKE OK")
        sys.exit()
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs()
    print(f"{len(js)} jobs", flush=True)
    parallel_map(run_job, js)
    print("ALL DONE", flush=True)
