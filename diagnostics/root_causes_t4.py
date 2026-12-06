"""Round 2 (T4): policy from q0 = 0 (Adam eps, lr, pilot, A) and PINN (domain, budget, residual map).

Run: `uv run python diagnostics/root_causes_t4.py` (≈ 8 min on 13 cores).
"""
from __future__ import annotations

import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

import optimal_exec.policy as pol_mod
from optimal_exec.config import t4_params
from optimal_exec.deterministic import best_round_trip
from optimal_exec.experiments._common import pinn_cfg, policy_cfg
from optimal_exec.model import ExecModel, simulate
from optimal_exec.nets import MLP
from optimal_exec.pinn import hjb_residual, train_pinn
from optimal_exec.policy import evaluate, train_policy
from optimal_exec.utils import parallel_map, seed_everything

OUT = Path(__file__).resolve().parents[1] / "results" / "diagnostics" / "root_causes_t4"
ANG = np.linspace(0, 2 * np.pi, 16, endpoint=False)
DIRS = np.stack([np.cos(ANG), np.sin(ANG)], 1)
RADIUS = 0.3


def job_pol(j):
    """Policy from q0 = 0 with Adam eps / lr / pilot / A variants."""
    p = t4_params(A=j.get("A", 1e3))
    eps = j.get("eps", 1e-8)
    orig_adam = torch.optim.Adam
    torch.optim.Adam = lambda params, lr: orig_adam(params, lr=lr, eps=eps)
    amp = []
    orig_sim = pol_mod.simulate

    def sim(*a, **k):
        k["keep_paths"] = True
        tr = orig_sim(*a, **k)
        amp.append(float(tr.q.detach().abs().max()))
        return tr

    pol_mod.simulate = sim
    try:
        if j.get("open_loop"):
            m = ExecModel(p)
            seed_everything(j["seed"])  # before building the network: one init per seed
            net = MLP(1, 2).double()
            opt = torch.optim.Adam(net.parameters(), lr=j["lr"])
            sched = torch.optim.lr_scheduler.ExponentialLR(opt, (1e-5 / j["lr"]) ** (1 / 3000))
            curve = []
            for _ in range(3000):
                tr = sim(lambda t, q, y: net(t / m.T), m, 200, 1)
                J = tr.J.mean()
                opt.zero_grad(); (-J).backward(); opt.step(); sched.step()
                curve.append(J.item())
            return {"J": curve[-1], "curve": np.array(curve), "amp": np.array(amp)}
        r = train_policy(p, policy_cfg(200, pilot=j.get("pilot", True), lr=j["lr"]), seed_everything(j["seed"]))
    finally:
        torch.optim.Adam = orig_adam
        pol_mod.simulate = orig_sim
    tr = evaluate(r.policy(), p, 200)
    return {"J": tr.J.item(), "curve": np.asarray(r.objectives), "amp": np.array(amp)}


def _residual_map(r, t):
    g = np.linspace(-1.5, 1.5, 61)
    Q1, Q2 = np.meshgrid(g, g, indexing="ij")
    q = torch.tensor(np.stack([Q1.ravel(), Q2.ravel()], 1))
    tt = torch.full((q.shape[0], 1), t, dtype=torch.float64)
    res = hjb_residual(r.net, tt, q, None, normalise=True).detach().abs().numpy().reshape(61, 61)
    rad = np.sqrt(Q1**2 + Q2**2)
    inside = (np.abs(Q1) <= 1) & (np.abs(Q2) <= 1)
    return {"origin(|q|<0.2)": float(res[rad < 0.2].mean()),
            "inside": float(res[inside & (rad >= 0.2)].mean()),
            "box edge (0.9<|q|inf<1.1)": float(res[(np.maximum(abs(Q1), abs(Q2)) > 0.9)
                                                  & (np.maximum(abs(Q1), abs(Q2)) < 1.1)].mean()),
            "outside": float(res[~inside].mean()), "map": res}


def job_pinn(j):
    sym = j["sym"]
    p = t4_params(symmetric=sym, A=math.inf)
    r = train_pinn(p, pinn_cfg(n_iter=j.get("iters", 20_000), box_penalty=100.0,
                               q_range=j.get("q_range", (-1.5, 1.5)), frac_pilot=0.0),
                   seed_everything(j["seed"]))
    m = ExecModel(p)
    pol = r.policy()
    with torch.no_grad():
        J0 = simulate(pol, m, 2000, 1, keep_paths=False).J.item()
        Jr = simulate(pol, m, 2000, 16, q_init=torch.tensor(RADIUS * DIRS), keep_paths=False).J.numpy()
    Vr = np.array([r.value(0.0, RADIUS * d) for d in DIRS])
    out = {"J": J0, "V00": r.value(0.0, [0.0, 0.0]), "J_r": Jr.tolist(), "V_r": Vr.tolist(),
           "final_loss": float(np.mean(r.losses[-200:])),
           "res": {t: _residual_map(r, t) for t in (0.1, 0.5, 0.9)}}
    return out


def job_ref(j):
    base = t4_params(A=1e3)
    return {"J_r": [best_round_trip(base.with_(q0=tuple((RADIUS * d).tolist())), 200)["J"] for d in DIRS],
            "J0": best_round_trip(base, 200)["J"]}


KINDS = {"pol": job_pol, "pinn": job_pinn, "ref": job_ref}


def run_job(j):
    torch.set_num_threads(1)
    tic = time.time()
    try:
        out = KINDS[j["kind"]](j)
    except Exception as exc:
        import traceback
        out = {"error": traceback.format_exc()}
    out.update(job=j, seconds=time.time() - tic)
    name = "_".join(f"{k}={v}" for k, v in j.items()).replace(" ", "")
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"done {name} in {out['seconds']:.0f}s", flush=True)
    return out


def jobs():
    J = [{"kind": "ref"}]
    for s in range(3):
        J.append({"kind": "pinn", "sym": False, "seed": s, "iters": 40_000})
        J.append({"kind": "pinn", "sym": False, "seed": s})
        J.append({"kind": "pinn", "sym": False, "seed": s, "q_range": (-1.1, 1.1)})
    for s in range(2):
        J.append({"kind": "pinn", "sym": True, "seed": s, "iters": 40_000})
        J.append({"kind": "pinn", "sym": True, "seed": s})
        J.append({"kind": "pinn", "sym": True, "seed": s, "q_range": (-1.1, 1.1)})
        J.append({"kind": "pol", "lr": 5e-3, "eps": 1e-16, "seed": s})
        J.append({"kind": "pol", "lr": 5e-3, "eps": 1e-16, "pilot": False, "seed": s})
        J.append({"kind": "pol", "lr": 1e-3, "pilot": False, "seed": s})
        J.append({"kind": "pol", "lr": 1e-3, "open_loop": True, "seed": s})
        J.append({"kind": "pol", "lr": 5e-3, "open_loop": True, "A": 10.0, "seed": s})
        J.append({"kind": "pol", "lr": 5e-3, "eps": 1e-16, "open_loop": True, "seed": s})
    return J


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs()
    print(f"{len(js)} jobs", flush=True)
    parallel_map(run_job, js)
    print("ALL DONE", flush=True)
