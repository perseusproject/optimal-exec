"""T3 — stochastic liquidity, no closed form, d = 1.

φ = 0.5, γ = 0.8, η_t = η̄ e^{Y_t}, dY = −βY dt + ν dB, η̄ = 0.1, β = 2, ν = 1,
Y₀ = 0 (η₀ = η̄; the subject does not fix Y₀).

Adaptive strategies (5 seeds each):
* PINN on the HJB in (t, q, y), A = ∞, pilot ansatz g = −η̄e^y|q|^{3/2}/(T−t)^{1/2},
  CPU / float64. Run for ν ∈ NU_GRID (value of adaptivity as a function of ν).
* Policy network v_θ(t, q, y), A = 10³, N = 100 Euler steps, 4096 paths per
  iteration, trained on the Apple GPU (float32), evaluated on CPU in float64.
  Run for ν = 1 (main) and ν = 0 (sanity check).

Benchmark: the best deterministic schedule (`deterministic.py`), exact up to
the time grid because E[η_t] is known in closed form (no Monte-Carlo noise).

Value of adaptivity = (J_adaptive − J_det) / |J_det|, estimated with common
random numbers: both strategies run on the same Y paths and the 95 % CI is
that of the paired difference. Each solver is compared with the deterministic
schedule *of its own problem* (same grid, same A), so discretisation biases cancel.

Validation without a closed form:
* ν = 0: liquidity is constant, adaptivity is worthless, and both solvers must
  match the deterministic optimum;
* ν = 1: PINN value V(0, q₀, 0) vs the Monte-Carlo value of its own feedback,
  and agreement of the two solvers on the value of adaptivity.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import SEEDS, StochasticLiquidity, t3_params
from ..deterministic import best_deterministic_schedule, schedule_policy
from ..model import ExecModel, simulate
from ..pinn import train_pinn
from ..policy import train_policy
from ..utils import (AsyncMap, best_device, budget, fmt_pm, mc_ci95, save_figure, save_table,
                     seed_everything)
from ._common import mean_std, pinn_cfg, pm, policy_cfg, select

NU_MAIN = 1.0
NU_GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)  # PINN sweep
NU_POLICY = (1.0, 0.0)
A_POLICY_T3 = 1e3
N_POLICY = 100
PATHS_TRAIN = 4096
PINN_ITERS_T3 = 20_000
N_EVAL_PINN = 1000  # Euler steps to evaluate the PINN feedback (A = ∞)
PATHS_EVAL_PINN = 1 << 16
PATHS_EVAL_POLICY = 1 << 17
EVAL_SEED = 12345  # common random numbers for every evaluation
N_DET_FINE = 4000  # deterministic optimum, near-continuous reference
Y_GRID = np.linspace(-1.5, 1.5, 61)
T_SPEED = (0.1, 0.5, 0.9)


def params(nu: float, A: float):
    return t3_params(A=A, liquidity=StochasticLiquidity(nu=nu))


def _paired(policy, schedule: dict, p, n_steps: int, n_paths: int) -> dict:
    """Common-random-numbers comparison of a feedback with an open-loop schedule."""
    m = ExecModel(p)
    with torch.no_grad():
        ja = simulate(policy, m, n_steps, n_paths, torch.Generator().manual_seed(EVAL_SEED),
                      keep_paths=False)
        jd = simulate(schedule_policy(schedule), m, n_steps, n_paths,
                      torch.Generator().manual_seed(EVAL_SEED), keep_paths=False)
    ea, ed, dd = mc_ci95(ja.J), mc_ci95(jd.J), mc_ci95(ja.J - jd.J)
    impact_det = float(schedule["eta_eff"][:-1] @ np.abs(schedule["v"]) ** (1 + p.phi)
                       * (p.T / n_steps))
    return {
        "J_adapt": ea.mean, "J_adapt_hw": ea.half_width,
        "J_det_mc": ed.mean, "J_det_exact": schedule["J"],
        "diff": dd.mean, "diff_hw": dd.half_width,
        "gain_pct": 100 * dd.mean / abs(schedule["J"]),
        "gain_pct_hw": 100 * dd.half_width / abs(schedule["J"]),
        "gain_pct_impact": 100 * dd.mean / impact_det,
        "abs_qT_max": float(ja.q[-1].abs().max()),
    }


def _speed_curves(policy, schedule: dict, p) -> np.ndarray:
    """v(t, q_det(t), y) / v_det(t) on Y_GRID for t in T_SPEED, shape (len T, len Y)."""
    t_grid, q_det, v_det = schedule["t"], schedule["q"], schedule["v"]
    n = len(v_det)
    out = []
    with torch.no_grad():
        for t in T_SPEED:
            i = min(int(round(t / p.T * n)), n - 1)
            tt = torch.full((len(Y_GRID), 1), t_grid[i])
            qq = torch.full((len(Y_GRID), 1), q_det[i])
            yy = torch.tensor(Y_GRID).reshape(-1, 1)
            v = policy(tt, qq, yy)[:, 0].numpy()
            out.append(v / v_det[i])
    return np.array(out)


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _run_pinn(job: dict) -> dict:
    p = params(job["nu"], math.inf)
    r = train_pinn(p, pinn_cfg(n_iter=budget(PINN_ITERS_T3), sqrt_tau=True),
                   seed_everything(job["seed"]))
    det = best_deterministic_schedule(p, N_EVAL_PINN)
    det_fine = best_deterministic_schedule(p, N_DET_FINE)
    pol = r.policy()
    out = {**job, "solver": "PINN", "seconds": r.seconds,
           "final_loss": float(np.mean(r.losses[-100:])),
           "V0": r.value(0.0, [p.q0[0]], 0.0), "J_det_fine": det_fine["J"],
           **_paired(pol, det, p, N_EVAL_PINN, budget(PATHS_EVAL_PINN))}
    out["rel_V0_vs_mc"] = out["V0"] / out["J_adapt"] - 1.0
    if job["nu"] == NU_MAIN:
        out["speed"] = _speed_curves(pol, det, p)
        out["curve"] = np.asarray(r.losses[::10])
    return out


def _run_policy(job: dict, device: str) -> dict:
    p = params(job["nu"], A_POLICY_T3)
    seed_everything(job["seed"])
    g = torch.Generator(device=device).manual_seed(job["seed"])
    dtype = torch.float32 if device == "mps" else torch.float64
    cfg = policy_cfg(N_POLICY, n_paths=PATHS_TRAIN)
    r = train_policy(p, cfg, g, device=device, dtype=dtype)
    det = best_deterministic_schedule(p, N_POLICY)
    pol = r.policy()
    out = {**job, "solver": "policy", "seconds": r.seconds, "device": device,
           **_paired(pol, det, p, N_POLICY, budget(PATHS_EVAL_POLICY)),
           "curve": np.asarray(r.objectives[::10])}
    if job["nu"] == NU_MAIN:
        out["speed"] = _speed_curves(pol, det, p)
        out["paths"] = _sample_paths(pol, det, p) if job["seed"] == SEEDS[0] else None
    return out


def _sample_paths(policy, schedule: dict, p, n: int = 3) -> dict:
    m = ExecModel(p)
    with torch.no_grad():
        ta = simulate(policy, m, N_POLICY, n, torch.Generator().manual_seed(7))
        td = simulate(schedule_policy(schedule), m, N_POLICY, n, torch.Generator().manual_seed(7))
    return {"t": ta.t.numpy(), "y": ta.y[:, :, 0].numpy(), "q_adapt": ta.q[:, :, 0].numpy(),
            "q_det": td.q[:, :, 0].numpy()}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def run() -> None:
    device = best_device()
    pinn_jobs = [{"nu": nu, "seed": s} for nu in NU_GRID for s in SEEDS]
    # PINN on the CPU cores in the background, policy on the GPU meanwhile.
    with AsyncMap(_run_pinn, pinn_jobs) as pinn_async:
        torch.set_num_threads(1)
        policy_res = []
        for nu in NU_POLICY:
            for s in SEEDS:
                print(f"  policy nu={nu} seed={s} on {device}", flush=True)
                policy_res.append(_run_policy({"nu": nu, "seed": s}, device))
        pinn_res = pinn_async.get()
    results = pinn_res + policy_res

    _main_table(results, device)
    _validation_table(results)
    _speed_figure(results)
    _paths_figure(results)
    _nu_figure(results)
    _training_curves(results)


def _main_table(results: list[dict], device: str) -> None:
    rows = []
    for solver in ("PINN", "policy"):
        rs = select(results, solver=solver, nu=NU_MAIN)
        r0 = rs[0]
        rows.append({
            "solver": solver,
            "A": "inf" if solver == "PINN" else A_POLICY_T3,
            "N": N_EVAL_PINN if solver == "PINN" else N_POLICY,
            "J adaptive": pm(rs, "J_adapt"),
            "J det (exact)": f"{r0['J_det_exact']:.6f}",
            "value of adaptivity [% of |J_det|]": pm(rs, "gain_pct"),
            "95% CI half-width (paired, per seed)": pm(rs, "gain_pct_hw"),
            "[% of det impact cost]": pm(rs, "gain_pct_impact"),
            "time [s]": pm(rs, "seconds"),
            "hardware": "cpu float64" if solver == "PINN" else f"{device} "
                        f"{'float32' if device == 'mps' else 'float64'} (eval cpu float64)",
        })
    save_table(rows, "t3_main")


def _validation_table(results: list[dict]) -> None:
    rows = []
    for nu in (0.0, NU_MAIN):
        rp = select(results, solver="PINN", nu=nu)
        rq = select(results, solver="policy", nu=nu)
        rows.append({
            "nu": nu,
            "PINN: V0": pm(rp, "V0"),
            "PINN: J by MC (own feedback)": pm(rp, "J_adapt"),
            "PINN: V0/J_MC - 1": pm(rp, "rel_V0_vs_mc"),
            "det optimum (N=4000, A=inf)": f"{rp[0]['J_det_fine']:.6f}",
            "PINN gain vs det [%]": pm(rp, "gain_pct"),
            "policy gain vs det [%]": pm(rq, "gain_pct") if rq else "-",
            "PINN |q_T| max": pm(rp, "abs_qT_max"),
        })
    save_table(rows, "t3_validation")


def _speed_figure(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(T_SPEED), figsize=(12, 3.6), sharey=True)
    for solver, style in (("PINN", "C0-"), ("policy", "C1--")):
        S = np.stack([r["speed"] for r in select(results, solver=solver, nu=NU_MAIN)])
        for j, t in enumerate(T_SPEED):
            axes[j].plot(Y_GRID, S[:, j].mean(0), style, lw=2, label=solver)
            axes[j].fill_between(Y_GRID, S[:, j].min(0), S[:, j].max(0), color=style[:2],
                                 alpha=0.2)
    for j, t in enumerate(T_SPEED):
        axes[j].axhline(1.0, color="k", lw=1, ls=":", label="deterministic schedule")
        axes[j].axvline(0.0, color="grey", lw=0.5)
        axes[j].set(title=f"t = {t:g}, q = q_det(t)", xlabel="Y (η = η̄ e^Y)")
    axes[0].set(ylabel="v_adaptive / v_det")
    axes[0].legend(fontsize=8)
    fig.suptitle("T3 — the adaptive strategy trades faster when liquidity is cheap (Y < 0)")
    save_figure(fig, "t3_speed_vs_liquidity")
    rows = []
    for solver in ("PINN", "policy"):
        S = np.stack([r["speed"] for r in select(results, solver=solver, nu=NU_MAIN)])
        for j, t in enumerate(T_SPEED):
            for y in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
                k = int(np.argmin(np.abs(Y_GRID - y)))
                rows.append({"solver": solver, "t": t, "Y": y,
                             "v_adapt/v_det": fmt_pm(S[:, j, k].mean(), S[:, j, k].std(ddof=1), 3)})
    save_table(rows, "t3_speed_vs_liquidity")


def _paths_figure(results: list[dict]) -> None:
    r = next(r for r in select(results, solver="policy", nu=NU_MAIN) if r.get("paths"))
    P = r["paths"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for k in range(P["y"].shape[1]):
        (line,) = axes[0].plot(P["t"], P["y"][:, k], lw=1)
        c = line.get_color()
        axes[1].plot(P["t"], P["q_adapt"][:, k], color=c, lw=1.5)
    axes[1].plot(P["t"], P["q_det"][:, 0], "k:", lw=2, label="deterministic schedule")
    axes[0].set(xlabel="t", ylabel="Y_t", title="Liquidity factor (3 paths)")
    axes[1].set(xlabel="t", ylabel="q_t", title="Inventory: adaptive (colour) vs deterministic")
    axes[1].legend(fontsize=8)
    save_figure(fig, "t3_sample_paths")


def _nu_figure(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    m, s = zip(*[mean_std(select(results, solver="PINN", nu=nu), "gain_pct") for nu in NU_GRID])
    ax.errorbar(NU_GRID, m, yerr=s, fmt="C0o-", capsize=3, label="PINN (A = ∞, N = 1000)")
    for nu in NU_POLICY:
        rq = select(results, solver="policy", nu=nu)
        mm, ss = mean_std(rq, "gain_pct")
        ax.errorbar([nu], [mm], yerr=[ss], fmt="C1s", capsize=3,
                    label="policy (A = 10³, N = 100)" if nu == NU_POLICY[0] else None)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set(xlabel="ν (volatility of the liquidity factor)",
           ylabel="value of adaptivity [% of |J_det|]",
           title="T3 — value of adaptivity vs liquidity volatility")
    ax.legend(fontsize=8)
    save_figure(fig, "t3_value_vs_nu")
    rows = []
    for nu in NU_GRID:
        rp = select(results, solver="PINN", nu=nu)
        rows.append({"nu": nu, "J_det (N=1000, A=inf)": rp[0]["J_det_exact"],
                     "PINN J adaptive": pm(rp, "J_adapt"),
                     "value of adaptivity [%]": pm(rp, "gain_pct"),
                     "[% of det impact cost]": pm(rp, "gain_pct_impact"),
                     "PINN time [s]": pm(rp, "seconds")})
    save_table(rows, "t3_value_vs_nu")


def _training_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    rs = select(results, solver="PINN", nu=NU_MAIN)
    C = np.stack([r["curve"] for r in rs])
    it = np.arange(C.shape[1]) * 10
    axes[0].semilogy(it, np.median(C, 0))
    axes[0].fill_between(it, C.min(0), C.max(0), alpha=0.2)
    axes[0].set(xlabel="iteration", ylabel="normalised HJB residual (MSE)",
                title=f"PINN training (ν = {NU_MAIN:g})")
    for nu in NU_POLICY:
        rs = select(results, solver="policy", nu=nu)
        C = np.stack([r["curve"] for r in rs])
        it = np.arange(C.shape[1]) * 10
        axes[1].plot(it, np.median(C, 0), label=f"ν = {nu:g}")
        axes[1].fill_between(it, C.min(0), C.max(0), alpha=0.2)
        det = best_deterministic_schedule(params(nu, A_POLICY_T3), N_POLICY)["J"]
        axes[1].axhline(det, ls=":", lw=1, color=axes[1].lines[-1].get_color())
    lo = min(best_deterministic_schedule(params(nu, A_POLICY_T3), N_POLICY)["J"]
             for nu in NU_POLICY)
    axes[1].set(xlabel="iteration", ylabel=f"training J ({PATHS_TRAIN} paths)",
                title="Policy training (dotted: best deterministic)",
                ylim=(lo - 0.02, lo + 0.03))
    axes[1].legend()
    save_figure(fig, "t3_training")
