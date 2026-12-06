"""T2 — cross hedging, d = 2.

q₀ = (1, 0), γ = 0.8, η = (0.1, 0.01), σ = (1, 1), ρ ∈ {0, 0.5, 0.9}.

(a) Closed form (A = ∞, `closed_form.lq_inventory`): q̈ = ½γ η⁻¹Σ q decouples
    along the eigenvectors of η^{-1/2}Ση^{-1/2}; compared with the PINN
    (A = ∞) and the policy network (A = 10³, N = 200), 5 seeds each.
(b) Gain from access to asset 2: J*_{d=2} − J*_{asset 1 only}, exact and as
    estimated by each solver. The baseline is the exact optimum with asset 1
    only *of the problem the solver solves*: continuous Almgren–Chriss (A = ∞)
    for the PINN, the Euler problem (N, A = 10³, `lq_discrete`) for the policy.
    Comparing the policy to the continuous baseline would add the T1
    discretisation error (≈ −0.5 % of J) to the gain.

Material for D2 (closed form, no training):
* hedge ratio q₂/q₁ against the static minimum-variance hedge −ρσ₁/σ₂;
* map of the gain (in % of the cost of liquidating asset 1 alone) over
  (ρ, η₂) and over (ρ, γ): when is the cross hedge not worth it?
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from .. import closed_form as cf
from ..config import SEEDS, T2_RHOS, t1_params, t2_params
from ..model import ExecModel, integrate_deterministic
from ..pinn import train_pinn
from ..policy import evaluate, train_policy
from ..utils import budget, fmt_pm, parallel_map, save_figure, save_table, seed_everything
from ._common import A_POLICY, N_EVAL, N_MAIN, mean_std, pinn_cfg, pm, policy_cfg, select

T_PLOT = np.linspace(0.0, 1.0, 201)
# Asset 2 goes short down to ≈ −0.45 when ρ = 0.9: widen the collocation box.
Q_RANGE = (-0.75, 1.25)
# Two causes of the q₂ error with the T1 settings (FAILURES.md, E6):
# * coverage: at ρ = 0.9 the hedge sends q₂* down to −0.44, outside the default
#   box (−0.25, 1.25) and the pilot band (σ = 0.1 around 0); widening the box or
#   the pilot noise divides the error by 7.5;
# * the hedge speed is v₂ = ∂_{q₂}V / (2η₂): gradient errors are amplified by
#   1/η₂ (measured: error ∝ η₂^−0.8), hence also 2·10⁴ iterations.
# Together: sup|q₂ − q₂*| from 8·10⁻² to 2–6·10⁻³. The policy budget is unchanged.
PINN_ITERS_T2 = 20_000
PILOT_NOISE_T2 = 0.3


def _baseline_asset1() -> float:
    """Exact objective when only asset 1 can be traded (Almgren–Chriss, T1)."""
    return cf.ac_objective(t1_params(0.8, math.inf))


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _run(job: dict) -> dict:
    rho, seed = job["rho"], job["seed"]
    g = seed_everything(seed)
    if job["solver"] == "PINN":
        p = t2_params(rho, math.inf)
        r = train_pinn(p, pinn_cfg(q_range=Q_RANGE, n_iter=budget(PINN_ITERS_T2),
                                  pilot_noise=PILOT_NOISE_T2), g)
        tr = integrate_deterministic(r.policy(), ExecModel(p), N_EVAL)
        extra = {"rel_err_V0": r.value(0.0, p.q0) / cf.lq_objective(p) - 1.0,
                 "curve": np.asarray(r.losses[::10])}
    else:
        p = t2_params(rho, A_POLICY)
        r = train_policy(p, policy_cfg(N_MAIN), g)
        tr = evaluate(r.policy(), p, N_MAIN)
        disc = cf.lq_discrete(p, N_MAIN)
        extra = {"rel_gap_opt": tr.J.item() / disc["J"] - 1.0,
                 "err_q_sup_discrete": float(np.max(np.abs(tr.q[:, 0, :].numpy() - disc["q"]))),
                 "curve": np.asarray(r.objectives[::10])}
    t = tr.t.numpy()
    q = tr.q[:, 0, :].numpy()  # (n+1, 2)
    q_ex, _ = cf.lq_inventory(t, p)
    J = tr.J.item()
    J_ref = cf.lq_objective(p)
    return {
        **job, **extra, "seconds": r.seconds, "J": J,
        "rel_err_J": J / J_ref - 1.0,
        "err_q1_sup": float(np.max(np.abs(q[:, 0] - q_ex[:, 0]))),
        "err_q2_sup": float(np.max(np.abs(q[:, 1] - q_ex[:, 1]))),
        "max_abs_q2": float(np.max(np.abs(q[:, 1]))),
        "abs_qT": float(np.max(np.abs(q[-1]))),
        # Same problem class as the solver: the PINN solves the continuous
        # problem with A = ∞, the policy the Euler problem with N steps, A < ∞.
        "gain": J - (_baseline_asset1() if job["solver"] == "PINN"
                     else cf.lq_discrete(t1_params(0.8, A_POLICY), N_MAIN)["J"]),
        "q_plot": np.stack([np.interp(T_PLOT, t, q[:, i]) for i in range(2)], axis=1),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def run() -> None:
    jobs = [{"solver": s, "rho": rho, "seed": seed}
            for s in ("policy", "PINN") for rho in T2_RHOS for seed in SEEDS]
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs)
    _inventory_figure_and_table(results)
    _gain_table(results)
    _hedge_ratio_figure()
    _gain_maps()
    _training_curves(results)


def _inventory_figure_and_table(results: list[dict]) -> None:
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, rho in enumerate(T2_RHOS):
        q_ex, _ = cf.lq_inventory(T_PLOT, t2_params(rho, math.inf))
        for i in range(2):
            axes[i, j].plot(T_PLOT, q_ex[:, i], "k-", lw=2, label="exact (A = ∞)")
        for solver, style in (("PINN", "C0--"), ("policy", "C1:")):
            rs = select(results, solver=solver, rho=rho)
            Q = np.stack([r["q_plot"] for r in rs])  # (seeds, t, 2)
            for i in range(2):
                axes[i, j].plot(T_PLOT, Q[:, :, i].mean(0), style, lw=2, label=solver)
            rows.append({
                "rho": rho, "solver": solver, "A": "inf" if solver == "PINN" else A_POLICY,
                "N": f"RK4 {N_EVAL}" if solver == "PINN" else N_MAIN,
                "sup|q1-q1*|": pm(rs, "err_q1_sup"),
                "sup|q2-q2*|": pm(rs, "err_q2_sup"),
                "rel err J (vs J*_A)": pm(rs, "rel_err_J"),
                "rel err V(0,q0)": pm(rs, "rel_err_V0") if solver == "PINN" else "-",
                "opt gap (discrete)": pm(rs, "rel_gap_opt") if solver == "policy" else "-",
                "|q_T|": pm(rs, "abs_qT"),
                "time [s]": pm(rs, "seconds"),
            })
        axes[0, j].set(title=f"ρ = {rho:g}")
        axes[1, j].set(xlabel="t")
    axes[0, 0].set(ylabel="q₁(t)  (asset to liquidate)")
    axes[1, 0].set(ylabel="q₂(t)  (hedge asset)")
    axes[0, 0].legend()
    fig.suptitle("T2 — cross hedging: PINN (A = ∞) and policy (A = 10³, N = 200) vs closed form, "
                 "5 seeds")
    save_figure(fig, "t2_inventory")
    save_table(rows, "t2_main")


def _gain_table(results: list[dict]) -> None:
    base = _baseline_asset1()
    rows = []
    for rho in T2_RHOS:
        exact = cf.lq_objective(t2_params(rho, math.inf)) - base
        row = {"rho": rho, "J* asset 1 only": base,
               "J* with asset 2": base + exact,
               "gain exact": exact,
               "gain exact [% of cost]": 100 * exact / abs(base)}
        for solver in ("PINN", "policy"):
            rs = select(results, solver=solver, rho=rho)
            m, s = mean_std(rs, "gain")
            row[f"gain {solver}"] = fmt_pm(m, s, 3)
        rs = select(results, solver="PINN", rho=rho)
        row["max|q2| PINN"] = pm(rs, "max_abs_q2")
        rows.append(row)
    save_table(rows, "t2_gain")


def _hedge_ratio_figure() -> None:
    """q₂/q₁ against the static minimum-variance hedge −ρσ₁/σ₂ (exact solution)."""
    t = np.linspace(0.0, 0.98, 300)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for rho in (0.3, 0.5, 0.7, 0.9, 0.99):
        p = t2_params(rho, math.inf)
        q, _ = cf.lq_inventory(t, p)
        (line,) = axes[0].plot(t, q[:, 1] / q[:, 0], label=f"ρ = {rho:g}")
        axes[0].axhline(-rho, color=line.get_color(), ls=":", lw=1)
    axes[0].set(xlabel="t", ylabel="q₂/q₁", title="Hedge ratio (dotted: −ρ, min-variance)")
    axes[0].legend(fontsize=8)
    for eta2 in (0.001, 0.01, 0.1, 1.0):
        p = t2_params(0.9, math.inf).with_(eta=(0.1, eta2))
        q, _ = cf.lq_inventory(t, p)
        axes[1].plot(t, q[:, 1] / q[:, 0], label=f"η₂ = {eta2:g}")
    axes[1].axhline(-0.9, color="k", ls=":", lw=1)
    axes[1].set(xlabel="t", ylabel="q₂/q₁", title="ρ = 0.9: effect of the cost of the hedge η₂")
    axes[1].legend(fontsize=8)
    save_figure(fig, "t2_hedge_ratio")


def _gain_pct(rho: float, eta2: float, gamma: float) -> float:
    p = t2_params(rho, math.inf).with_(eta=(0.1, eta2), gamma=gamma)
    base = cf.ac_objective(t1_params(gamma, math.inf))
    return 100.0 * (cf.lq_objective(p) - base) / abs(base)


def _gain_maps() -> None:
    rhos = np.linspace(0.0, 0.99, 67)
    eta2s = np.logspace(-3, 1, 61)
    gammas = np.logspace(-2, 1.5, 61)
    G1 = np.array([[_gain_pct(r, e, 0.8) for r in rhos] for e in eta2s])
    G2 = np.array([[_gain_pct(r, 0.01, g) for r in rhos] for g in gammas])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    norm = LogNorm(vmin=0.1, vmax=100)
    for ax, G, ys, ylab, y0 in ((axes[0], G1, eta2s, "η₂ (cost of the hedge asset)", 0.01),
                                (axes[1], G2, gammas, "γ (risk aversion)", 0.8)):
        im = ax.pcolormesh(rhos, ys, np.clip(G, 0.1, 100), norm=norm, shading="auto")
        cs = ax.contour(rhos, ys, G, levels=[1, 5, 20], colors="w", linewidths=1)
        ax.clabel(cs, fmt="%g %%", fontsize=8)
        ax.set(yscale="log", xlabel="ρ", ylabel=ylab)
        ax.axhline(y0, color="r", ls="--", lw=1)
        for rho in T2_RHOS:
            ax.plot(rho, y0, "ro", ms=4)
    axes[0].set_title("Gain from asset 2 (% of cost), γ = 0.8")
    axes[1].set_title("Gain from asset 2 (% of cost), η₂ = 0.01")
    fig.colorbar(im, ax=axes, label="gain [% of |J*| with asset 1 only]")
    save_figure(fig, "t2_gain_map")
    rows = [{"rho": r, "eta2": e, "gamma": g, "gain_pct": _gain_pct(r, e, g)}
            for r in (0.5, 0.9) for e in (0.001, 0.01, 0.1, 1.0) for g in (0.05, 0.8, 5.0)]
    save_table(rows, "t2_gain_grid")


def _training_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for rho in T2_RHOS:
        rs = select(results, solver="PINN", rho=rho)
        C = np.stack([r["curve"] for r in rs])
        it = np.arange(C.shape[1]) * 10
        axes[0].semilogy(it, np.median(C, 0), label=f"ρ = {rho:g}")
        axes[0].fill_between(it, C.min(0), C.max(0), alpha=0.2)
        rs = select(results, solver="policy", rho=rho)
        J_N = cf.lq_discrete(t2_params(rho, A_POLICY), N_MAIN)["J"]
        C = np.stack([np.abs(r["curve"] / J_N - 1.0) for r in rs]) + 1e-16
        it = np.arange(C.shape[1]) * 10
        axes[1].semilogy(it, np.median(C, 0), label=f"ρ = {rho:g}")
        axes[1].fill_between(it, C.min(0), C.max(0), alpha=0.2)
    axes[0].set(xlabel="iteration", ylabel="normalised HJB residual (MSE)", title="PINN training")
    axes[1].set(xlabel="iteration", ylabel="|J_train / J_N* − 1|", title="Policy training")
    axes[0].legend()
    save_figure(fig, "t2_training")
