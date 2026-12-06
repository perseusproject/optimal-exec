"""Root-cause tests for the failures of FAILURES.md (E1–E12), round 1.

Run: `uv run python diagnostics/root_causes.py [kinds...]` (≈ 25 min on 13 cores).
Analysis: `uv run python diagnostics/analyse.py`.

Each job kind targets one failure and separates competing suspects:
  t1plain  : plain PINN ansatz. boundary layer (A sweep) vs under-sampling near T
             (log-uniform tau sampling) vs normalisation.
  t1nopil  : policy without pilot. boundary layer (A sweep) vs optimiser (lr sweep).
  t2       : PINN q2 error. sampling box vs pilot noise vs iterations (ρ = 0.9, 0),
             and 1/η2 amplification (η2 sweep at ρ = 0).
  t3       : PINN V0 error and PINN/policy gap. Euler evaluation error (N sweep with
             exact J_det(N) + paired difference) vs value error; PINN evaluated in the
             policy's setting (A = 1e3, N = 100).
  t4pinn   : PINN variability. Non-differentiable V at q = 0 (two symmetric loops):
             V_θ(0,0) vs realised J, feedback at the origin, starts off the origin.
  t4pol    : policy stuck at q ≡ 0. symmetric stationary point vs pilot vs A vs
             feedback structure (open-loop net).
  t4kink   : reference V*(0, εd) − V*(0, 0): linear in ε (kink) or quadratic (smooth)?
"""

from __future__ import annotations

import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

import optimal_exec.pinn as pinn_mod
from optimal_exec import closed_form as cf
from optimal_exec.config import StochasticLiquidity, t1_params, t2_params, t3_params, t4_params
from optimal_exec.deterministic import best_deterministic_schedule, best_round_trip, schedule_policy
from optimal_exec.experiments._common import pinn_cfg, policy_cfg
from optimal_exec.model import ExecModel, integrate_deterministic, simulate
from optimal_exec.nets import MLP
from optimal_exec.pinn import train_pinn
from optimal_exec.policy import evaluate, train_policy
from optimal_exec.utils import mc_ci95, parallel_map, seed_everything

OUT = Path(__file__).resolve().parents[1] / "results" / "diagnostics" / "root_causes"
EVAL_SEED = 12345
import os
SCALE = float(os.environ.get("SMOKE", "1"))


def it(n: int) -> int:
    return max(4, int(n * SCALE))


# --------------------------------------------------------------------------- #
def _logtau_sampler(frac: float = 0.5):
    """Collocation with a share `frac` of times log-uniform in τ = T − t ∈ [1e-4 T, T]."""
    orig = pinn_mod.sample_collocation

    def sample(net, cfg, n, generator=None):
        t, q, y = orig(net, cfg, n, generator)
        T = net.model.T
        kw = dict(dtype=t.dtype, generator=generator)
        tau = T * 10.0 ** (-4.0 * torch.rand(n, 1, **kw))
        use = torch.rand(n, 1, **kw) < frac
        return torch.where(use, T - tau, t), q, y

    return sample


def job_t1plain(j):
    orig = pinn_mod.sample_collocation
    if j.get("logtau"):
        pinn_mod.sample_collocation = _logtau_sampler()
    p = t1_params(0.8, j["A"])
    try:
        r = train_pinn(p, pinn_cfg(ansatz=j["ansatz"], normalise=j.get("normalise", True),
                                   n_iter=it(10_000)), seed_everything(j["seed"]))
    finally:
        pinn_mod.sample_collocation = orig
    tr = integrate_deterministic(r.policy(), ExecModel(p), 2000)
    t, q = tr.t.numpy(), tr.q[:, 0, 0].numpy()
    J_ref = cf.ac_objective(p)
    # value error near T versus away from T
    taus = np.array([1e-4, 1e-3, 1e-2, 0.1, 0.5, 1.0])
    V_err = [r.value(1.0 - s, [1.0]) / cf.ac_value(1.0 - s, 1.0, p) - 1.0 for s in taus]
    return {"err_q": float(np.abs(q - cf.ac_inventory(t, p)).max()),
            "rel_V0": r.value(0.0, [1.0]) / J_ref - 1.0, "rel_J": tr.J.item() / J_ref - 1.0,
            "V_err_tau": dict(zip(taus.tolist(), V_err)), "final_loss": float(np.mean(r.losses[-100:]))}


def job_t1nopil(j):
    p = t1_params(0.8, j["A"])
    r = train_policy(p, policy_cfg(200, pilot=j["pilot"], lr=j["lr"], n_iter=it(3000)), seed_everything(j["seed"]))
    tr = evaluate(r.policy(), p, 200)
    disc = cf.lq_discrete(p, 200)
    v, vd = tr.v[:, 0, 0].numpy(), disc["v"][:, 0]
    q, qd = tr.q[:, 0, 0].numpy(), disc["q"][:, 0]
    return {"gap": tr.J.item() / disc["J"] - 1.0, "err_q": float(np.abs(q - qd).max()),
            "v_last": float(v[-1]), "vd_last": float(vd[-1]),
            "err_v_last": float(abs(v[-1] - vd[-1])), "err_v_rest": float(np.abs(v[:-1] - vd[:-1]).max()),
            "q_T": float(q[-1]), "curve": np.asarray(r.objectives)}


def job_t2(j):
    p = t2_params(j["rho"], math.inf)
    if "eta2" in j:
        p = p.with_(eta=(0.1, j["eta2"]))
    r = train_pinn(p, pinn_cfg(q_range=j["q_range"], n_iter=it(j["iters"]), pilot_noise=j["noise"]),
                   seed_everything(j["seed"]))
    tr = integrate_deterministic(r.policy(), ExecModel(p), 2000)
    t, q = tr.t.numpy(), tr.q[:, 0, :].numpy()
    qx, _ = cf.lq_inventory(t, p)
    e2 = np.abs(q[:, 1] - qx[:, 1])
    return {"err_q1": float(np.abs(q[:, 0] - qx[:, 0]).max()), "err_q2": float(e2.max()),
            "t_err_q2": float(t[e2.argmax()]), "q2_min": float(qx[:, 1].min()),
            "rel_J": tr.J.item() / cf.lq_objective(p) - 1.0,
            "rel_V0": r.value(0.0, p.q0) / cf.lq_objective(p) - 1.0}


def _paired(policy, schedule, p, n_steps, n_paths):
    m = ExecModel(p)
    with torch.no_grad():
        ja = simulate(policy, m, n_steps, n_paths, torch.Generator().manual_seed(EVAL_SEED), keep_paths=False)
        jd = simulate(schedule_policy(schedule), m, n_steps, n_paths,
                      torch.Generator().manual_seed(EVAL_SEED), keep_paths=False)
    dd = mc_ci95(ja.J - jd.J)
    return {"J_det": schedule["J"], "diff": dd.mean, "diff_hw": dd.half_width,
            "J_adapt": schedule["J"] + dd.mean, "gain_pct": 100 * dd.mean / abs(schedule["J"]),
            "J_adapt_mc": float(ja.J.mean()), "J_det_mc": float(jd.J.mean())}


def job_t3(j):
    nu, seed = j["nu"], j["seed"]
    liq = StochasticLiquidity(nu=nu)
    p = t3_params(A=math.inf, liquidity=liq)
    r = train_pinn(p, pinn_cfg(n_iter=it(20_000), sqrt_tau=True), seed_everything(seed))
    torch.save(r.net.state_dict(), OUT / f"t3_pinn_nu{nu}_s{seed}.pt")
    pol = r.policy()
    out = {"V0": r.value(0.0, [1.0], 0.0), "by_N": {}}
    for N in (100, 300, 1000, 3000):
        tic = time.time()
        out["by_N"][N] = _paired(pol, best_deterministic_schedule(p, N), p, N, it(1 << 15))
        out["by_N"][N]["sec"] = time.time() - tic
    # the policy network's setting: A = 1e3, N = 100, 2^17 paths
    p2 = t3_params(A=1e3, liquidity=liq)
    out["policy_setting"] = _paired(pol, best_deterministic_schedule(p2, 100), p2, 100, it(1 << 17))
    return out


def _t4_pinn(sym, seed):
    p = t4_params(symmetric=sym, A=math.inf)
    r = train_pinn(p, pinn_cfg(n_iter=it(20_000), box_penalty=100.0, q_range=(-1.5, 1.5), frac_pilot=0.0),
                   seed_everything(seed))
    return p, r


def job_t4pinn(j):
    p, r = _t4_pinn(j["sym"], j["seed"])
    m = ExecModel(p)
    pol = r.policy()
    with torch.no_grad():
        tr = simulate(pol, m, 2000, 1, keep_paths=True)
    q = tr.q[:, 0, :].numpy()
    t = tr.t.numpy()
    out = {"J": tr.J.item(), "V00": r.value(0.0, [0.0, 0.0])}
    v00 = pol(torch.zeros(1, 1, dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64), None)
    out["v00"] = v00.numpy().ravel().tolist()
    nq = np.linalg.norm(q, axis=1)
    out["t_leave"] = float(t[np.argmax(nq > 0.05)]) if (nq > 0.05).any() else float("nan")
    # evenness and kink of V_θ(0, ·) at the origin
    ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    D = np.stack([np.cos(ang), np.sin(ang)], 1)
    for eps in (0.01, 0.05):
        Vp = np.array([r.value(0.0, eps * d) for d in D])
        out[f"dV_{eps}"] = (Vp - out["V00"]).tolist()
    # start off the origin in 16 directions (radius 0.02)
    q_init = torch.tensor(0.02 * D, dtype=torch.float64)
    with torch.no_grad():
        tr2 = simulate(pol, m, 2000, 16, q_init=q_init, keep_paths=False)
    out["J_offset"] = tr2.J.numpy().tolist()
    out["q"] = q[::10]
    return out


def job_t4kink(j):
    """Reference: V*(0, εd) for d = ±e and ε small. Kink ⇔ linear growth in ε."""
    base = t4_params(A=1e3)
    ref = best_round_trip(base, 200)
    v0 = ref["v"][0]
    e = v0 / np.linalg.norm(v0)
    perp = np.array([-e[1], e[0]])
    out = {"J0": ref["J"], "v0": v0.tolist(), "rows": []}
    for name, d in (("along v*(0)", e), ("against v*(0)", -e), ("perpendicular", perp)):
        for eps in (0.01, 0.02, 0.04, 0.08):
            r = best_round_trip(base.with_(q0=tuple((eps * d).tolist())), 200)
            out["rows"].append({"dir": name, "eps": eps, "J": r["J"], "dJ": r["J"] - ref["J"],
                                "pred_2eta_v_d": 2 * 0.1 * abs(float(v0 @ d)) * eps})
    return out


def job_t4pol(j):
    v = j["variant"]
    A = 10.0 if v == "A=10" else 1e3
    p = t4_params(A=A)
    if v.startswith("q0="):
        p = p.with_(q0=(float(v[3:]), 0.0))
    g = seed_everything(j["seed"])
    if v == "open-loop":  # v_θ(t) only, no feedback, no pilot
        m = ExecModel(p)
        net = MLP(1, 2).double()  # built after seeding: one init per seed
        opt = torch.optim.Adam(net.parameters(), lr=5e-3)
        sched = torch.optim.lr_scheduler.ExponentialLR(opt, (1e-5 / 5e-3) ** (1 / 3000))
        curve, amp = [], []
        pol = lambda t, q, y: net(t / m.T)
        for _ in range(it(3000)):
            tr = simulate(pol, m, 200, 1, keep_paths=True)
            J = tr.J.mean()
            opt.zero_grad(); (-J).backward(); opt.step(); sched.step()
            curve.append(J.item()); amp.append(float(tr.q.abs().max()))
        return {"J": curve[-1], "curve": np.array(curve), "amp": np.array(amp)}
    cfg = policy_cfg(200, pilot=(v != "no pilot"), lr=1e-3 if v == "lr=1e-3" else 5e-3, n_iter=it(3000))
    # log the amplitude along training with a hook on simulate
    amp = []
    import optimal_exec.policy as pol_mod
    orig = pol_mod.simulate

    def sim(*a, **k):
        k["keep_paths"] = True
        tr = orig(*a, **k)
        amp.append(float(tr.q.detach().abs().max()))
        return tr

    pol_mod.simulate = sim
    r = train_policy(p, cfg, g)
    pol_mod.simulate = orig
    tr = evaluate(r.policy(), p, 200)
    return {"J": tr.J.item(), "curve": np.asarray(r.objectives), "amp": np.array(amp),
            "max_q": float(tr.q.abs().max())}


KINDS = {k[4:]: v for k, v in globals().items() if k.startswith("job_")}


def run_job(j):
    torch.set_num_threads(1)
    tic = time.time()
    try:
        out = KINDS[j["kind"]](j)
    except Exception as exc:  # keep the other jobs
        out = {"error": repr(exc)}
    out.update(job=j, seconds=time.time() - tic)
    name = "_".join(f"{k}={v}" for k, v in j.items()).replace("/", "").replace(" ", "")
    with open(OUT / f"{name}.pkl", "wb") as f:
        pickle.dump(out, f)
    print(f"done {name} in {out['seconds']:.0f}s", flush=True)
    return out


def jobs():
    J = []
    for s in range(5):
        J.append({"kind": "t3", "nu": 1.0, "seed": s})
    for s in range(3):
        J.append({"kind": "t3", "nu": 0.0, "seed": s})
    for s in range(2):
        for v in ("default", "A=10", "no pilot", "lr=1e-3", "open-loop", "q0=0.01", "q0=0.1"):
            J.append({"kind": "t4pol", "variant": v, "seed": s})
    J.append({"kind": "t4kink"})
    for s in range(5):
        J.append({"kind": "t4pinn", "sym": False, "seed": s})
    for s in range(3):
        J.append({"kind": "t4pinn", "sym": True, "seed": s})
    for s in range(2):
        for A in (10.0, 100.0, 1000.0):
            for lr in (5e-3, 1e-3):
                J.append({"kind": "t1nopil", "A": A, "lr": lr, "pilot": False, "seed": s})
    base = dict(q_range=(-0.25, 1.25), iters=10_000, noise=0.1)
    configs = {"T1 budget": base,
               "+range": {**base, "q_range": (-0.75, 1.25)},
               "+noise": {**base, "noise": 0.3},
               "+iters": {**base, "iters": 20_000},
               "final": dict(q_range=(-0.75, 1.25), iters=20_000, noise=0.3)}
    for s in range(2):
        for rho in (0.9, 0.0):
            for name, c in configs.items():
                J.append({"kind": "t2", "cfg": name, "rho": rho, "seed": s, **c})
        for eta2 in (0.1, 0.03):  # 0.01 is the "T1 budget" row at ρ = 0
            J.append({"kind": "t2", "cfg": f"eta2={eta2}", "rho": 0.0, "eta2": eta2, "seed": s, **base})
    for s in range(2):
        for A in (1.0, 10.0, 100.0):
            J.append({"kind": "t1plain", "ansatz": "plain", "A": A, "seed": s})
        J.append({"kind": "t1plain", "ansatz": "plain", "A": 100.0, "logtau": True, "seed": s})
        J.append({"kind": "t1plain", "ansatz": "plain", "A": 100.0, "normalise": False, "seed": s})
    return J


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    js = jobs()
    if len(sys.argv) > 1:
        js = [j for j in js if j["kind"] in sys.argv[1:]]
    print(f"{len(js)} jobs", flush=True)
    parallel_map(run_job, js)
    print("ALL DONE", flush=True)
