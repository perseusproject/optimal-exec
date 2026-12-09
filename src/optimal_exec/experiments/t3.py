"""T3 — stochastic liquidity, no closed form, d = 1.

φ = 0.5, γ = 0.8, η_t = η̄ e^{Y_t}, dY = −βY dt + ν dB, η̄ = 0.1, β = 2, ν = 1,
Y₀ = 0 (η₀ = η̄; the subject does not fix Y₀, see the Y₀ study below).

Adaptive strategies (5 seeds each):
* PINN on the HJB in (t, q, y), A = ∞, pilot ansatz g = −η̄e^y|q|^{3/2}/(T−t)^{1/2},
  CPU / float64. It solves the HJB for every y, so one training gives the
  strategy for every initial state Y₀. Run for ν ∈ NU_GRID (β = 2) and
  β ∈ BETA_GRID, at ν = 1 and at a fixed stationary std ν/√(2β) = 0.5.
* Policy network v_θ(t, q, y), A = 10³, N = 100 Euler steps, 4096 paths per
  iteration, trained on the Apple GPU (float32), evaluated on CPU in float64.
  Three variants: ν = 1 with Y₀ = 0 (main), ν = 0 (sanity check), and ν = 1
  with Y₀ ~ U[−1.5, 1.5] during training (generalisation in Y₀).

Benchmark: the best deterministic schedule (`deterministic.py`) for the same
Y₀, exact up to the time grid because E[η_t] is known in closed form.

Value of adaptivity = (J_adaptive − J_det) / |J_det|, estimated with common
random numbers: both strategies run on the same Y paths and the 95 % CI is
that of the paired difference. Each solver is compared with the deterministic
schedule *of the problem it is evaluated on* (same grid, same A, same Y₀).
The PINN feedback is also evaluated on the policy's problem (A = 10³, N = 100):
both solvers are then compared on the same footing.

Validation without a closed form:
* ν = 0: liquidity is constant, adaptivity is worthless, and both solvers must
  match the deterministic optimum;
* ν = 1: PINN value V_θ(0, q₀, Y₀) vs the Monte-Carlo value of its own feedback,
  and agreement of the two solvers, for every Y₀.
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
from ..utils import (INK, SERIES, STYLE, AsyncMap, CachedJob, best_device, budget,
                     cache_dir, figsize, mc_ci95, save_figure, save_table, seed_everything)
from ._common import mean_std, pinn_cfg, pm, policy_cfg, save_tex_rows, tex_unc

NU_MAIN, BETA_MAIN = 1.0, 2.0
NU_GRID = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)  # β = 2
BETA_GRID = (0.5, 1.0, 4.0, 8.0)
SD_FIXED = 0.5  # stationary std of Y in the second β family (ν = SD √(2β))
Y0S = (-1.0, -0.5, 0.0, 0.5, 1.0)
N_GRID_PINN = (100, 300, 1000, 3000)
Y0_SPREAD = 1.5  # U[−1.5, 1.5] = ±3 stationary std
A_POLICY_T3 = 1e3
N_POLICY = 100
PATHS_TRAIN = 4096
PINN_ITERS_T3 = 20_000
N_EVAL_PINN = 1000  # Euler steps to evaluate the PINN feedback (A = ∞)
PATHS_EVAL_PINN = 1 << 16
PATHS_EVAL_POLICY = 1 << 17
EVAL_SEED = 12345  # common random numbers for every evaluation
N_DET_FINE = 4000  # deterministic optimum, near-continuous reference
Y_GRID = np.linspace(-2.0, 2.0, 81)
T_SPEED = (0.1, 0.5, 0.9)
POLICIES = (("fixed", NU_MAIN), ("fixed", 0.0), ("random", NU_MAIN))
POLICY_LABELS = {"fixed": r"politique ($Y_0=0$)", "random": r"politique ($Y_0$ aléatoire)"}


def params(nu: float, A: float, beta: float = BETA_MAIN, y0: float = 0.0):
    return t3_params(A=A, liquidity=StochasticLiquidity(nu=nu, beta=beta, y0=y0))


def sd_y(t, nu: float = NU_MAIN, beta: float = BETA_MAIN):
    """Std of Y_t when Y₀ is deterministic."""
    return nu * np.sqrt((1.0 - np.exp(-2.0 * beta * np.asarray(t))) / (2.0 * beta))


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
        "J_det_mc": ed.mean, "J_det_mc_hw": ed.half_width, "J_det_exact": schedule["J"],
        "diff": dd.mean, "diff_hw": dd.half_width,
        "gain_pct": 100 * dd.mean / abs(schedule["J"]),
        "gain_pct_hw": 100 * dd.half_width / abs(schedule["J"]),
        "gain_pct_impact": 100 * dd.mean / impact_det,
        "abs_qT_max": float(ja.q[-1].abs().max()),
    }


def _evaluate(policy, nu: float, beta: float, y0: float, n_steps: int, A: float,
              n_paths: int) -> dict:
    p = params(nu, A, beta, y0)
    return _paired(policy, best_deterministic_schedule(p, n_steps), p, n_steps, n_paths)


def _speed_curves(policy, nu: float = NU_MAIN) -> np.ndarray:
    """v(t, q_det(t), y) / v_det(t) on Y_GRID for t in T_SPEED, shape (len T, len Y).
    q_det, v_det: deterministic schedule of the main problem (Y₀ = 0, N = 1000)."""
    det = best_deterministic_schedule(params(nu, math.inf), N_EVAL_PINN)
    t_grid, q_det, v_det = det["t"], det["q"], det["v"]
    n = len(v_det)
    out = []
    with torch.no_grad():
        for t in T_SPEED:
            i = min(int(round(t * n)), n - 1)
            tt = torch.full((len(Y_GRID), 1), t_grid[i], dtype=torch.float64)
            qq = torch.full((len(Y_GRID), 1), q_det[i], dtype=torch.float64)
            yy = torch.tensor(Y_GRID).reshape(-1, 1)
            out.append(policy(tt, qq, yy)[:, 0].numpy() / v_det[i])
    return np.array(out)


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _is_main(job: dict) -> bool:
    return job["nu"] == NU_MAIN and job["beta"] == BETA_MAIN


def _run_pinn(job: dict) -> dict:
    nu, beta = job["nu"], job["beta"]
    p = params(nu, math.inf, beta)
    r = train_pinn(p, pinn_cfg(n_iter=budget(PINN_ITERS_T3), sqrt_tau=True),
                   seed_everything(job["seed"]))
    pol = r.policy()
    n_paths = budget(PATHS_EVAL_PINN)
    evals = {(0.0, N_EVAL_PINN, math.inf): _evaluate(pol, nu, beta, 0.0, N_EVAL_PINN,
                                                     math.inf, n_paths)}
    out = {**job, "solver": "PINN", "seconds": r.seconds,
           "final_loss": float(np.mean(r.losses[-100:])),
           "V0": {0.0: r.value(0.0, [p.q0[0]], 0.0)}}
    if _is_main(job) or nu == 0.0:
        out["J_det_fine"] = best_deterministic_schedule(p, N_DET_FINE)["J"]
    if _is_main(job):
        for y0 in Y0S:
            out["V0"][y0] = r.value(0.0, [p.q0[0]], y0)
            for n, A in ((N_EVAL_PINN, math.inf), (N_POLICY, A_POLICY_T3)):
                if (y0, n, A) not in evals:
                    evals[(y0, n, A)] = _evaluate(pol, nu, beta, y0, n, A, n_paths)
        for n in N_GRID_PINN:
            if (0.0, n, math.inf) not in evals:
                evals[(0.0, n, math.inf)] = _evaluate(pol, nu, beta, 0.0, n, math.inf, n_paths)
        out["speed"] = _speed_curves(pol)
        out["curve"] = np.asarray(r.losses[::10])
    if nu == 0.0:  # sanity check on the policy's problem as well
        evals[(0.0, N_POLICY, A_POLICY_T3)] = _evaluate(pol, nu, beta, 0.0, N_POLICY,
                                                        A_POLICY_T3, n_paths)
    out["evals"] = evals
    out.update(evals[(0.0, N_EVAL_PINN, math.inf)])
    out["rel_V0_vs_mc"] = out["V0"][0.0] / out["J_adapt"] - 1.0
    return out


def _run_policy(job: dict) -> dict:
    """Runs in the main process (GPU); cached by `CachedJob` like the pool jobs."""
    device = job["device"]
    nu = job["nu"]
    p = params(nu, A_POLICY_T3)
    seed_everything(job["seed"])
    g = torch.Generator(device=device).manual_seed(job["seed"])
    dtype = torch.float32 if device == "mps" else torch.float64
    spread = Y0_SPREAD if job["variant"] == "random" else 0.0
    cfg = policy_cfg(N_POLICY, n_paths=PATHS_TRAIN, y0_spread=spread)
    r = train_policy(p, cfg, g, device=device, dtype=dtype)
    pol = r.policy()
    n_paths = budget(PATHS_EVAL_POLICY)
    y0s = Y0S if nu > 0 else (0.0,)
    evals = {(y0, N_POLICY, A_POLICY_T3): _evaluate(pol, nu, BETA_MAIN, y0, N_POLICY,
                                                    A_POLICY_T3, n_paths) for y0 in y0s}
    out = {**job, "solver": "policy", "seconds": r.seconds, "evals": evals,
           **evals[(0.0, N_POLICY, A_POLICY_T3)], "curve": np.asarray(r.objectives[::10])}
    if nu > 0:
        out["speed"] = _speed_curves(pol)
        if job["seed"] == SEEDS[0] and job["variant"] == "fixed":
            out["paths"] = _sample_paths(pol, p)
    return out


def _sample_paths(policy, p, n: int = 3) -> dict:
    m = ExecModel(p)
    det = best_deterministic_schedule(p, N_POLICY)
    with torch.no_grad():
        ta = simulate(policy, m, N_POLICY, n, torch.Generator().manual_seed(7))
        td = simulate(schedule_policy(det), m, N_POLICY, n, torch.Generator().manual_seed(7))
    return {"t": ta.t.numpy(), "y": ta.y[:, :, 0].numpy(), "q_adapt": ta.q[:, :, 0].numpy(),
            "q_det": td.q[:, :, 0].numpy()}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _pinn_configs() -> list[tuple[float, float]]:
    cfgs = [(nu, BETA_MAIN) for nu in NU_GRID]
    for beta in BETA_GRID:
        cfgs += [(NU_MAIN, beta), (round(SD_FIXED * math.sqrt(2 * beta), 6), beta)]
    return list(dict.fromkeys(cfgs))


def run() -> None:
    device = best_device()
    pinn_jobs = [{"nu": nu, "beta": beta, "seed": s} for nu, beta in _pinn_configs()
                 for s in SEEDS]
    pinn_jobs.sort(key=lambda j: not _is_main(j))  # main jobs carry extra evaluations
    policy_fn = CachedJob(_run_policy, cache_dir("t3"))
    # PINN on the CPU cores in the background, policy on the GPU meanwhile.
    with AsyncMap(_run_pinn, pinn_jobs, cache="t3") as pinn_async:
        torch.set_num_threads(1)
        policy_res = []
        for variant, nu in POLICIES:
            for s in SEEDS:
                print(f"  policy {variant} nu={nu} seed={s} on {device}", flush=True)
                policy_res.append(policy_fn({"variant": variant, "nu": nu, "seed": s,
                                             "device": device}))
        pinn_res = pinn_async.get()

    _main_table(pinn_res, policy_res, device)
    _compare_y0(pinn_res, policy_res)
    _speed_figure(pinn_res, policy_res)
    _liquidity_outputs(pinn_res, policy_res)
    _paths_figure(policy_res)
    _training_curves(pinn_res, policy_res)


def _pinn(results, nu=NU_MAIN, beta=BETA_MAIN):
    return [r for r in results if r["nu"] == nu and r["beta"] == beta]


def _pol(results, variant="fixed", nu=NU_MAIN):
    return [r for r in results if r["variant"] == variant and r["nu"] == nu]


def _ev(rs: list[dict], key: tuple, field: str = "gain_pct") -> list[dict]:
    return [{"x": r["evals"][key][field]} for r in rs]


def _main_table(pinn_res, policy_res, device: str) -> None:
    """ν = 1, Y₀ = 0. Value of adaptivity for each solver, in its own frame and,
    for the PINN, on the policy's problem; sanity check ν = 0; PINN grid N."""
    rows, tex = [], []
    own, frame = (0.0, N_EVAL_PINN, math.inf), (0.0, N_POLICY, A_POLICY_T3)
    entries = [
        ("PINN", r"PINN, $A=\infty$, $N=1000$", _pinn(pinn_res), own),
        ("PINN on the policy's problem", r"PINN, $A=10^3$, $N=100$", _pinn(pinn_res), frame),
        ("policy, Y0 = 0", r"politique, $A=10^3$, $N=100$", _pol(policy_res), frame),
        ("policy, random Y0", r"politique, $Y_0$ aléatoire", _pol(policy_res, "random"), frame),
    ]
    for name, tex_name, rs, key in entries:
        J = _ev(rs, key, "J_adapt")
        g = _ev(rs, key)
        hw = max(r["evals"][key]["gain_pct_hw"] for r in rs)
        J_hw = max(r["evals"][key]["J_adapt_hw"] for r in rs)
        rows.append({"solver": name, "A": key[2], "N": key[1],
                     "J adaptive (mean ± std over seeds)": pm(J, "x"),
                     "max 95% CI half-width of J (per seed)": f"{J_hw:.2g}",
                     "J det (exact)": f"{rs[0]['evals'][key]['J_det_exact']:.6f}",
                     "value of adaptivity [% of |J_det|]": pm(g, "x"),
                     "max 95% CI half-width (paired, per seed)": f"{hw:.2g}",
                     "[% of det impact cost]": pm(_ev(rs, key, "gain_pct_impact"), "x"),
                     "train time [s]": pm(rs, "seconds"),
                     "hardware": "cpu float64" if name.startswith("PINN") else
                     f"{device} {'float32' if device == 'mps' else 'float64'} (eval cpu float64)"})
        tex.append([tex_name, tex_unc(*mean_std(J, "x")), f"$\\pm{J_hw:.1g}$",
                    f"${rs[0]['evals'][key]['J_det_exact']:.5f}$",
                    tex_unc(*mean_std(g, "x")), f"$\\pm{hw:.1g}$",
                    tex_unc(*mean_std(_ev(rs, key, "gain_pct_impact"), "x"))])
    save_table(rows, "t3_main")
    save_tex_rows(tex, "t3_main")
    # sanity check ν = 0 and V_θ vs Monte-Carlo
    rows, tex = [], []
    for nu in (0.0, NU_MAIN):
        rp, rq = _pinn(pinn_res, nu), _pol(policy_res, "fixed", nu)
        vmc = [{"x": r["V0"][0.0] / r["J_adapt"] - 1} for r in rp]
        rows.append({"nu": nu, "PINN: V0": pm([{"x": r["V0"][0.0]} for r in rp], "x"),
                     "PINN: J by MC (own feedback)": pm(rp, "J_adapt"),
                     "PINN: V0/J_MC - 1": pm(vmc, "x"),
                     "det optimum (N=4000, A=inf)": f"{rp[0]['J_det_fine']:.6f}",
                     "PINN value vs det [%] (N=1000)": pm(rp, "gain_pct"),
                     "PINN value vs det [%] (policy's problem)": pm(_ev(rp, frame), "x"),
                     "policy value vs det [%]": pm(rq, "gain_pct"),
                     "max CI half-width [%]": f"{max(r['gain_pct_hw'] for r in rp + rq):.2g}",
                     "PINN |q_T| max": pm(rp, "abs_qT_max")})
        tex.append([f"{nu:g}", tex_unc(*mean_std(rp, "gain_pct")),
                    tex_unc(*mean_std(_ev(rp, frame), "x")), tex_unc(*mean_std(rq, "gain_pct")),
                    tex_unc(*mean_std(vmc, "x"))])
    save_table(rows, "t3_validation")
    save_tex_rows(tex, "t3_validation")
    # PINN: value of adaptivity against the time grid of the evaluation
    rows = []
    rp = _pinn(pinn_res)
    for n in N_GRID_PINN:
        key = (0.0, n, math.inf)
        rows.append({"N": n, "J det (exact, same grid)": rp[0]["evals"][key]["J_det_exact"],
                     "PINN value of adaptivity [%]": pm(_ev(rp, key), "x"),
                     "max CI half-width": f"{max(r['evals'][key]['gain_pct_hw'] for r in rp):.2g}",
                     "|q_T| max": f"{max(r['evals'][key]['abs_qT_max'] for r in rp):.2g}"})
    save_table(rows, "t3_grid")


def _mc_cell(xs: list[dict], hw: float) -> str:
    """Mean over seeds of a Monte-Carlo estimate. All seeds are evaluated on the
    same paths, so a spread between seeds below the CI half-width says nothing
    about the accuracy of the estimate: the mean alone is then shown, rounded at
    the CI (the CI is in its own column)."""
    m, s = mean_std(xs, "x")
    if hw <= 0 or s >= hw / 2:
        return tex_unc(m, s)
    # at the CI, and at most three significant digits (0.1297 ± 0.0009 → 0.130)
    decimals = -math.floor(math.log10(hw))
    if m != 0:
        decimals = min(decimals, 2 - math.floor(math.log10(abs(m))))
    return f"${m:.{max(0, decimals)}f}$"


def _ci(half_width: float) -> str:
    """95 % CI half-width as a LaTeX cell, one significant digit (0 for a deterministic
    quantity, e.g. at ν = 0, where the computed half-width is round-off)."""
    if half_width < 1e-12:
        return "$0$"
    return "$\\pm" + tex_unc(half_width, digits=1).strip("$") + "$"


Y0_REPORT = (-1.0, 0.0, 1.0)  # rows of the report's table


def _compare_y0(pinn_res, policy_res) -> None:
    """Synthetic comparison for each initial liquidity state Y₀ (ν = 1), plus the
    ν = 0 sanity check: deterministic optimum, Monte-Carlo value of the PINN
    feedback and its agreement with V_θ, and the value of adaptivity of each
    strategy, on its own problem (PINN) and on the policy's (A = 10³, N = 100)."""
    rows, tex = [], []

    def cells_for(nu: float, y0: float) -> None:
        rp = _pinn(pinn_res, nu)
        pols = {"fixed": _pol(policy_res, "fixed", nu), "random": _pol(policy_res, "random", nu)}
        own, frame = (y0, N_EVAL_PINN, math.inf), (y0, N_POLICY, A_POLICY_T3)
        Jmc = _ev(rp, own, "J_adapt")
        J_hw = max(r["evals"][own]["J_adapt_hw"] for r in rp)
        rel = [{"x": r["V0"][y0] / r["evals"][own]["J_adapt"] - 1} for r in rp]
        vals = {"PINN": _ev(rp, own), "PINN frame": _ev(rp, frame)}
        hws = [r["evals"][k]["gain_pct_hw"] for r in rp for k in (own, frame)]
        for k, rs in pols.items():
            rs = [r for r in rs if frame in r["evals"]]
            vals[k] = _ev(rs, frame) if rs else []
            hws += [r["evals"][frame]["gain_pct_hw"] for r in rs]
        J_det = rp[0]["evals"][own]["J_det_exact"]
        label = (f"{y0:+g}" if y0 else "0") if nu == NU_MAIN else f"0 ($\\nu={nu:g}$)"
        rows.append({"nu": nu, "Y0": y0, "J det (A=inf, N=1000)": J_det,
                     "J MC of the PINN feedback": pm(Jmc, "x"),
                     "max CI half-width of J": f"{J_hw:.2g}",
                     "V_theta / J_MC - 1": pm(rel, "x"),
                     "value [%] PINN (own problem)": pm(vals["PINN"], "x"),
                     "value [%] PINN (policy's problem)": pm(vals["PINN frame"], "x"),
                     "value [%] policy Y0 = 0": pm(vals["fixed"], "x") if vals["fixed"] else "-",
                     "value [%] policy random Y0": pm(vals["random"], "x") if vals["random"]
                     else "-",
                     "max CI half-width of the values [%]": f"{max(hws):.2g}"})
        hw = max(hws)
        if nu == NU_MAIN and y0 not in Y0_REPORT:  # intermediate Y₀ only interpolate: csv only
            return
        # J_MC = J_det (1 + value/100): not repeated; V_θ/J_MC - 1 in %
        tex.append([label, tex_unc(J_det, digits=3),
                    tex_unc(*mean_std([{"x": 100 * r["x"]} for r in rel], "x"), exp=0),
                    _mc_cell(vals["PINN"], hw),
                    _mc_cell(vals["PINN frame"], hw),
                    _mc_cell(vals["fixed"], hw) if vals["fixed"] else "--",
                    _mc_cell(vals["random"], hw) if vals["random"] else "--",
                    _ci(hw)])

    for y0 in Y0S:
        cells_for(NU_MAIN, y0)
    tex.append([r"\midrule"])
    cells_for(0.0, 0.0)
    save_table(rows, "t3_compare")
    save_tex_rows(tex, "t3_compare")


def _speed_figure(pinn_res, policy_res) -> None:
    """Speed relative to the deterministic schedule vs y, and the policies' error
    against the PINN as a function of z = y / sd(Y_t) (training law: Y₀ = 0)."""
    fig, axes = plt.subplots(1, len(T_SPEED), figsize=figsize(1.0, 0.27), sharey=True)
    S = {"PINN": np.stack([r["speed"] for r in _pinn(pinn_res)]),
         "fixed": np.stack([r["speed"] for r in _pol(policy_res)]),
         "random": np.stack([r["speed"] for r in _pol(policy_res, "random")])}
    styles = {"PINN": STYLE["PINN"], "fixed": STYLE["policy"],
              "random": dict(color=SERIES[2], ls="-.", lw=1.4)}
    labels = {"PINN": "PINN", **POLICY_LABELS}
    for j, t in enumerate(T_SPEED):
        ax = axes[j]
        sd = float(sd_y(t))
        ax.axvspan(-2 * sd, 2 * sd, color="#efefef", lw=0)
        for k in ("PINN", "fixed", "random"):
            ax.plot(Y_GRID, S[k][:, j].mean(0), **styles[k], label=labels[k])
            ax.fill_between(Y_GRID, S[k][:, j].min(0), S[k][:, j].max(0),
                            color=styles[k]["color"], alpha=0.18, lw=0)
        ax.axhline(1.0, color=INK, lw=0.8, ls=":")
        ax.set(title=f"$t={t:g}$, $q=q_{{\\rm det}}(t)$", xlabel="$y$", ylim=(0, None))
    axes[0].set(ylabel=r"$v_{\rm adapt}/v_{\rm det}$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               fontsize=7.5)
    save_figure(fig, "t3_speed_vs_liquidity")
    # generalisation: distance to the PINN (mean over seeds) by |z| = |y|/sd(Y_t)
    rows, tex = [], []
    ref = S["PINN"].mean(0)  # (len T, len Y)
    bins = ((0, 1), (1, 2), (2, 3), (3, np.inf))
    for k in ("fixed", "random"):
        # report: one row per policy, worst gap over the plotted times. The gap is
        # |v - v_PINN| / v_det (S holds v / v_det): a relative error |v/v_PINN - 1|
        # blows up where the PINN barely trades (large y) and hides the real failure
        z_all = np.stack([np.abs(Y_GRID) / float(sd_y(t)) for t in T_SPEED])  # (len T, len Y)
        err_all = np.abs(S[k] - ref[None])  # (seeds, len T, len Y)
        cells = [{"fixed": "$Y_0=0$", "random": "$Y_0$ aléatoire"}[k]]  # header: « entraînée en »
        for lo, hi in bins:
            sel = (z_all >= lo) & (z_all < hi)
            e = [{"x": float(err_all[s_][sel].max())} for s_ in range(err_all.shape[0])]
            cells.append(tex_unc(*mean_std(e, "x")) if sel.any() else "--")
        tex.append(cells)
        for j, t in enumerate(T_SPEED):
            z = np.abs(Y_GRID) / float(sd_y(t))
            err = np.abs(S[k][:, j] - ref[j])  # (seeds, len Y), in units of v_det
            row = {"policy": k, "t": t, "sd(Y_t)": float(sd_y(t))}
            for lo, hi in bins:
                sel = (z >= lo) & (z < hi)
                name = f"max |v - v_PINN| / v_det, {lo}<=|z|<{hi}"
                if sel.any():
                    e = [{"x": float(err[s][sel].max())} for s in range(err.shape[0])]
                    row[name] = pm(e, "x")
                else:
                    row[name] = "-"
            rows.append(row)
    save_table(rows, "t3_generalisation")
    save_tex_rows(tex, "t3_generalisation")
    rows = []
    for k in ("fixed", "random"):
        for y in (-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5):
            i = int(np.argmin(np.abs(Y_GRID - y)))
            for j, t in enumerate(T_SPEED):
                rows.append({"policy": k, "t": t, "y": y,
                             "v/v_det": pm([{"x": x} for x in S[k][:, j, i]], "x"),
                             "PINN v/v_det": pm([{"x": x} for x in S["PINN"][:, j, i]], "x")})
    save_table(rows, "t3_speed_vs_liquidity")


def _liquidity_outputs(pinn_res, policy_res) -> None:
    """When is adaptivity worth it: value against ν (β = 2) and against β."""
    fig, axes = plt.subplots(1, 2, figsize=figsize(0.62, 0.3), sharey=True)
    m, s = zip(*[mean_std(_pinn(pinn_res, nu), "gain_pct") for nu in NU_GRID])
    axes[0].errorbar(NU_GRID, m, yerr=s, color=SERIES[0], marker="o", ms=3, capsize=2, lw=1.2,
                     label="PINN")
    nus = np.linspace(0, 2, 50)
    c2 = m[NU_GRID.index(1.0)]
    axes[0].plot(nus, c2 * nus**2, color=INK, ls=":", lw=0.8, label=f"${c2:.2f}\\,\\nu^2$")
    for variant, nu in POLICIES:
        if variant == "fixed":
            mm, ss = mean_std(_pol(policy_res, "fixed", nu), "gain_pct")
            axes[0].errorbar([nu], [mm], yerr=[ss], color=SERIES[1], marker="^", ms=4,
                             capsize=2, lw=0, elinewidth=1,
                             label="politique" if nu == NU_MAIN else None)
    axes[0].axhline(0.0, color=INK, lw=0.5)
    axes[0].set(xlabel=r"$\nu$ ($\beta=2$)", ylabel="valeur de l'adaptativité (%)")
    axes[0].legend(fontsize=6.5, loc="upper left")
    rows = []
    for col, fam, lab in ((SERIES[0], "nu", r"$\nu=1$"), (SERIES[2], "sd", r"$\nu/\sqrt{2\beta}=0.5$")):
        betas = sorted(set(BETA_GRID) | {BETA_MAIN})
        nus_f = [NU_MAIN if fam == "nu" else round(SD_FIXED * math.sqrt(2 * b), 6) for b in betas]
        ms = [mean_std(_pinn(pinn_res, nu, b), "gain_pct") for nu, b in zip(nus_f, betas)]
        axes[1].errorbar(betas, [x for x, _ in ms], yerr=[x for _, x in ms], color=col,
                         marker="o" if fam == "nu" else "s", ms=3, capsize=2, lw=1.2, label=lab)
    axes[1].set(xscale="log", xlabel=r"$\beta$ (retour à la moyenne)",
                xticks=[0.5, 1, 2, 4, 8], xticklabels=["0.5", "1", "2", "4", "8"])
    axes[1].minorticks_off()
    axes[1].legend(fontsize=6.5, loc="upper right")
    save_figure(fig, "t3_value_vs_liquidity")
    for nu, beta in _pinn_configs():
        rp = _pinn(pinn_res, nu, beta)
        rows.append({"nu": nu, "beta": beta, "stationary sd": nu / math.sqrt(2 * beta),
                     "half-life ln2/beta": math.log(2) / beta,
                     "J_det (N=1000, A=inf)": rp[0]["J_det_exact"],
                     "PINN J adaptive": pm(rp, "J_adapt"),
                     "value of adaptivity [%]": pm(rp, "gain_pct"),
                     "max CI half-width": f"{max(r['gain_pct_hw'] for r in rp):.2g}",
                     "[% of det impact cost]": pm(rp, "gain_pct_impact"),
                     "PINN V0/J_MC - 1": pm([{"x": r["rel_V0_vs_mc"]} for r in rp], "x"),
                     "PINN time [s]": pm(rp, "seconds")})
    save_table(rows, "t3_value_vs_liquidity")
    # LaTeX: three families side by side, (ν | value) at β = 2, (β | value) at ν = 1,
    # (β | ν | value) at a fixed stationary std; last row: largest 95 % CI half-width
    betas = sorted(set(BETA_GRID) | {BETA_MAIN})
    # ν = 0 is the control of the table t3_compare: not repeated here
    fams = [[(nu, BETA_MAIN) for nu in NU_GRID if nu > 0], [(NU_MAIN, b) for b in betas],
            [(round(SD_FIXED * math.sqrt(2 * b), 6), b) for b in betas]]

    def val(nu, beta):
        rp = _pinn(pinn_res, nu, beta)
        return _mc_cell([{"x": r["gain_pct"]} for r in rp], max(r["gain_pct_hw"] for r in rp))

    tex = []
    for i in range(max(map(len, fams))):
        cells = []
        for f, (fam, first) in enumerate(zip(fams, ("nu", "beta", "beta"))):
            if i >= len(fam):
                cells += [""] * (3 if f == 2 else 2)
                continue
            nu, beta = fam[i]
            cells.append(f"{nu:.3g}" if first == "nu" else f"{beta:g}")
            if f == 2:
                cells.append(f"{nu:.3g}")
            cells.append(val(nu, beta))
        tex.append(cells)
    hw = [max(r["gain_pct_hw"] for c in fam for r in _pinn(pinn_res, *c)) for fam in fams]
    tex += [[r"\midrule"],
            [f"\\multicolumn{{2}}{{c}}{{IC $\\leq\\pm{hw[0]:.1g}$}} & "
             f"\\multicolumn{{2}}{{c}}{{IC $\\leq\\pm{hw[1]:.1g}$}} & "
             f"\\multicolumn{{3}}{{c}}{{IC $\\leq\\pm{hw[2]:.1g}$}} \\\\"]]
    save_tex_rows(tex, "t3_value_vs_liquidity")


def _paths_figure(policy_res) -> None:
    r = next(r for r in _pol(policy_res) if r.get("paths"))
    P = r["paths"]
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.3))
    for k, c in zip(range(P["y"].shape[1]), SERIES):
        axes[0].plot(P["t"], P["y"][:, k], color=c, lw=1)
        axes[1].plot(P["t"], P["q_adapt"][:, k], color=c, lw=1.4)
    axes[1].plot(P["t"], P["q_det"][:, 0], color=INK, ls=":", lw=1.6, label="calendrier")
    axes[0].set(xlabel="$t$", ylabel="$Y_t$", title="Facteur de liquidité (3 trajectoires)")
    axes[1].set(xlabel="$t$", ylabel="$q_t$", title="Inventaire : adaptatif vs déterministe")
    axes[1].legend(fontsize=7)
    save_figure(fig, "t3_sample_paths")


def _training_curves(pinn_res, policy_res) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.3))
    C = np.stack([r["curve"] for r in _pinn(pinn_res)])
    it = np.arange(C.shape[1]) * 10
    axes[0].semilogy(it, np.median(C, 0), color=SERIES[0])
    axes[0].fill_between(it, C.min(0), C.max(0), color=SERIES[0], alpha=0.2, lw=0)
    axes[0].set(xlabel="itération", ylabel="résidu HJB normalisé (MSE)",
                title=f"PINN ($\\nu={NU_MAIN:g}$)")
    for (variant, nu), col in zip(POLICIES, (SERIES[1], INK, SERIES[2])):
        rs = _pol(policy_res, variant, nu)
        det = best_deterministic_schedule(params(nu, A_POLICY_T3), N_POLICY)["J"]
        C = np.stack([r["curve"] for r in rs]) - det
        it = np.arange(C.shape[1]) * 10
        axes[1].plot(it, np.median(C, 0), color=col, lw=1,
                     label=f"{variant}, $\\nu={nu:g}$")
    axes[1].axhline(0.0, color=INK, ls=":", lw=0.8)
    axes[1].set(xlabel="itération", ylabel=r"$J_{\rm train}-J_{\rm det}$",
                title="Politique (4096 trajectoires par itération)", ylim=(-0.02, 0.01))
    axes[1].legend(fontsize=7)
    save_figure(fig, "t3_training")
