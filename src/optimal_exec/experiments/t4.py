"""T4 — cross impact and price manipulation, d = 2.

q₀ = 0, γ = 0.01, η = (0.1, 0.1), Σ = I, |qᵢ| ≤ 1, Γ = (1 2; 0 1), and its
symmetric part (1 1; 1 1) for (b).

Reference: `deterministic.best_round_trip`, the best deterministic path in the
box (L-BFGS-B with exact bounds, 8 starts). The problem is deterministic
(q₀ = 0, J has no noise), so this is the optimum up to local optima.

Solvers (5 seeds each):
* policy network, A = 10³, N = 200, position projected on the box. Trained
  from initial positions spread over the box (64 paths) for 2/3 of the
  iterations, then fine-tuned from q₀ = 0. Trained from q₀ = 0 only, it stays
  at the stationary point q ≡ 0 (ablation, reported as a failure).
* PINN, A = ∞, state constraint replaced by the penalty −κ Σ(|qᵢ| − 1)₊² in the
  HJB (κ = 100); its feedback is simulated with the projection (N = 2000).

D4 material: J*(b) = b² J*(1) for the bound b (homogeneity, φ = 1, q₀ = 0),
and the training curve of the policy without the constraint (J → ∞).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from .. import closed_form as cf
from ..config import SEEDS, T4_CIRCLE_J, t4_params
from ..deterministic import best_round_trip
from ..model import ExecModel, simulate
from ..pinn import train_pinn
from ..policy import evaluate, train_policy
from ..utils import budget, parallel_map, save_figure, save_table, seed_everything
from ._common import mean_std, pinn_cfg, pm, policy_cfg, select

A_POLICY_T4 = 1e3
N_POLICY = 200
N_EVAL_PINN = 2000
KAPPA = 100.0
PINN_ITERS_T4 = 20_000
BOUNDS = (0.25, 0.5, 1.0, 2.0, 4.0)
POLICY_KW = dict(q0_spread=1.0, n_paths=64, spread_fraction=2 / 3)
FREE_ITERS = 1500  # unconstrained policy: diverges, no need for more


def _gamma_name(sym: bool) -> str:
    return "symmetric (1 1; 1 1)" if sym else "(1 2; 0 1)"


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _run(job: dict) -> dict:
    kind, sym, seed = job["kind"], job.get("sym", False), job["seed"]
    g = seed_everything(seed)
    if kind == "policy" or kind == "policy_no_spread":
        p = t4_params(symmetric=sym, A=A_POLICY_T4)
        kw = POLICY_KW if kind == "policy" else {}
        r = train_policy(p, policy_cfg(N_POLICY, **kw), g)
        tr = evaluate(r.policy(), p, N_POLICY)
        curve = np.asarray(r.objectives[::10])
    elif kind == "pinn":
        p = t4_params(symmetric=sym, A=math.inf)
        r = train_pinn(p, pinn_cfg(n_iter=budget(PINN_ITERS_T4), box_penalty=KAPPA,
                                   q_range=(-1.5, 1.5), frac_pilot=0.0), g)
        with torch.no_grad():
            tr = simulate(r.policy(), ExecModel(p), N_EVAL_PINN, 1)
        curve = np.asarray(r.losses[::10])
    elif kind == "free":  # no position constraint: the objective is unbounded
        p = t4_params(symmetric=False, A=A_POLICY_T4, q_bound=None)
        r = train_policy(p, policy_cfg(N_POLICY, **{**POLICY_KW, "n_iter": budget(FREE_ITERS),
                                                    "q_scale": 1.0}), g)
        return {**job, "seconds": r.seconds, "curve": np.asarray(r.objectives)}
    else:
        raise ValueError(kind)
    q = tr.q[:, 0, :].numpy()
    return {**job, "seconds": r.seconds, "J": tr.J.item(), "q": q, "t": tr.t.numpy(),
            "max_abs_q": float(np.abs(q).max()), "abs_qT": float(np.abs(q[-1]).max()),
            "curve": curve}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def run() -> None:
    jobs = []
    for s in SEEDS:
        for sym in (False, True):
            jobs.append({"kind": "policy", "sym": sym, "seed": s})
            jobs.append({"kind": "pinn", "sym": sym, "seed": s})
        jobs.append({"kind": "policy_no_spread", "sym": False, "seed": s})
        jobs.append({"kind": "free", "seed": s})
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs)

    refs = {}
    for sym in (False, True):
        refs[("policy", sym)] = best_round_trip(t4_params(symmetric=sym, A=A_POLICY_T4), N_POLICY)
        refs[("pinn", sym)] = best_round_trip(t4_params(symmetric=sym, A=math.inf), N_EVAL_PINN,
                                              n_starts=4)
    _main_table(results, refs)
    _loop_figure(results, refs)
    _d4(results)


def _main_table(results: list[dict], refs: dict) -> None:
    rows = []
    for sym in (False, True):
        for kind, label in (("policy", "policy (A=1e3, N=200)"), ("pinn", "PINN (A=inf, N=2000)"),
                            ("policy_no_spread", "policy, trained from q0 = 0 only")):
            rs = select(results, kind=kind, sym=sym)
            if not rs:
                continue
            ref = refs[("pinn" if kind == "pinn" else "policy", sym)]["J"]
            m, s = mean_std(rs, "J")
            rows.append({
                "Gamma": _gamma_name(sym), "solver": label,
                "J": pm(rs, "J"), "J reference": ref,
                "J / J ref": f"{m / ref:.4f}" if abs(ref) > 1e-9 else "-",
                "J / J circle (0.58)": f"{m / T4_CIRCLE_J:.3f}",
                "max |q|": pm(rs, "max_abs_q"), "|q_T|": pm(rs, "abs_qT"),
                "time [s]": pm(rs, "seconds"),
            })
    save_table(rows, "t4_main")

    # decomposition of the reference optimum
    p = t4_params(A=A_POLICY_T4)
    ref = refs[("policy", False)]
    q, v, h = ref["q"], ref["v"], p.T / N_POLICY
    qm = 0.5 * (q[1:] + q[:-1])
    gain = h * np.einsum("ni,ij,nj->", qm, p.Gamma_mat, v)
    gain_sym = h * np.einsum("ni,ij,nj->", qm, 0.5 * (p.Gamma_mat + p.Gamma_mat.T), v)
    temp = h * (p.eta_vec * v**2).sum()
    risk = h * 0.5 * p.gamma * (q[:-1] ** 2).sum()
    save_table([{"J": ref["J"], "impact gain": gain, "of which symmetric part": gain_sym,
                 "temporary impact cost": temp, "risk penalty": risk,
                 "terminal penalty": p.A * float(q[-1] @ q[-1])}], "t4_decomposition")


def _loop_figure(results: list[dict], refs: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    ax = axes[0]
    ref = refs[("policy", False)]
    ax.plot(ref["q"][:, 0], ref["q"][:, 1], "k-", lw=2.5, label=f"reference, J = {ref['J']:.3f}")
    for kind, style, lab in (("policy", "C1--", "policy"), ("pinn", "C0:", "PINN")):
        rs = select(results, kind=kind, sym=False)
        for i, r in enumerate(rs):
            ax.plot(r["q"][:, 0], r["q"][:, 1], style, lw=1.5,
                    label=f"{lab} (5 seeds), J = {np.mean([x['J'] for x in rs]):.3f}" if i == 0
                    else None)
    tt = np.linspace(0, 1, 400)
    qc, _ = cf.circle_path(tt, +1)
    ax.plot(qc[:, 0], qc[:, 1], color="grey", lw=1, label=f"circle of the subject, J = {T4_CIRCLE_J}")
    # direction arrows on the reference
    for k in (25, 75, 125, 175):
        ax.annotate("", xy=ref["q"][k + 3], xytext=ref["q"][k],
                    arrowprops=dict(arrowstyle="->", color="k", lw=1.5))
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, ls=":", color="r"))
    ax.set(xlabel="q₁", ylabel="q₂", title="T4 — optimal round trip, Γ = (1 2; 0 1)",
           xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    t = ref["t"]
    ax.plot(t, ref["q"][:, 0], "C2-", lw=2, label="q₁ (reference)")
    ax.plot(t, ref["q"][:, 1], "C3-", lw=2, label="q₂ (reference)")
    ax.set(xlabel="t", ylabel="position", title="Positions over time")
    ax.legend(fontsize=8)
    save_figure(fig, "t4_loop")


def _d4(results: list[dict]) -> None:
    rows = []
    Js = []
    for b in BOUNDS:
        J = best_round_trip(t4_params(A=A_POLICY_T4, q_bound=b), N_POLICY)["J"]
        Js.append(J)
        rows.append({"bound b": b, "J*(b)": J, "J*(b) / b^2": J / b**2})
    save_table(rows, "t4_bound")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    bb = np.array(BOUNDS)
    axes[0].loglog(bb, Js, "ko", label="reference optimum J*(b)")
    axes[0].loglog(bb, Js[2] * bb**2, "k:", label="J*(1) · b²")
    axes[0].set(xlabel="position bound b", ylabel="J*(b)", title="Profit vs position bound")
    axes[0].legend(fontsize=8)
    rs = select(results, kind="free")
    C = np.stack([r["curve"] for r in rs])
    it = np.arange(C.shape[1])
    axes[1].semilogy(it, np.clip(np.median(C, 0), 1e-3, None), "C1-", label="median of 5 seeds")
    axes[1].fill_between(it, np.clip(C.min(0), 1e-3, None), np.clip(C.max(0), 1e-3, None),
                         color="C1", alpha=0.2)
    axes[1].axhline(Js[2], color="k", ls=":", lw=1, label="J* with |qᵢ| ≤ 1")
    axes[1].set(xlabel="iteration", ylabel="training J (64 paths)",
                title="Policy training without the position constraint")
    axes[1].legend(fontsize=8)
    save_figure(fig, "t4_unbounded")
    save_table([{"seed": r["seed"], "J after training": float(r["curve"][-1]),
                 "J at iteration 500": float(r["curve"][min(500, len(r["curve"]) - 1)])}
                for r in rs], "t4_unconstrained")
