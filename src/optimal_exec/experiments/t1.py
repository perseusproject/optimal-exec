"""T1 — validation against Almgren–Chriss, d = 1.

Studies (5 seeds each unless stated):

* main: kT ∈ {0.5, 2, 5}. PINN at A = ∞ (pilot ansatz) against the subject's
  formula; policy network at A = A_POLICY with N = N_MAIN steps. Errors on the
  inventory, on the trading speed (whole horizon and t ≥ 0.9, near maturity),
  on J and on V(0, q₀). 20 seeds at kT = 2 (robustness of the statistics).
* A-convergence (kT = 2): A ∈ T1_AS (+ ∞ for the PINN). Splits the error into
  the penalty bias |q^A − q^∞| (closed form) and the solver error. Each PINN
  trained at a finite A is also simulated on the policy's Euler grid
  (N = 200): both solvers are then compared on the *same* discrete problem.
* N-convergence (kT = 2): policy network for N ∈ N_GRID. Splits the error into
  the time-discretisation error J_N* − J* and the optimisation gap J − J_N*.
* hyper-parameters (kT = 2): one change at a time (width, depth, learning
  rate, batch, iterations).

Plus an ablation that documents a failure: the "plain" PINN ansatz and the
policy without pilot (kT = 2).

Error metrics
-------------
PINN: its feedback v = ∂_qV/(2η) is integrated with RK4 (N_EVAL steps), so the
reported error is the solver's, not the evaluator's.
Policy: simulated on its own Euler grid and compared with the exact optimum of
that discrete problem (`closed_form.lq_discrete`) and with the continuous one.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from .. import closed_form as cf
from ..config import T1_AS, T1_GAMMAS, SEEDS, t1_params
from ..model import ExecModel, integrate_deterministic, simulate
from ..pinn import train_pinn
from ..policy import evaluate, train_policy
from ..utils import (INK, SERIES, STYLE, budget, figsize, parallel_map, save_figure, save_table,
                     seed_everything)
from ._common import (A_POLICY, N_EVAL, N_MAIN, PINN_ITERS, POLICY_ITERS, SEEDS_ROBUST,
                      pinn_cfg, policy_cfg, save_tex_rows, tex_seconds, tex_unc)
from ._common import mean_std as _ms
from ._common import pm as _pm
from ._common import select as _select

N_GRID = (25, 50, 100, 200, 400)
GAMMA_STUDY = 0.8  # kT = 2
T_PLOT = np.linspace(0.0, 1.0, 201)
T_END = 0.9  # "near maturity": t ≥ T_END
# PINN iterations, as in T2–T4 (10⁴ until 2026-12-09: the J error was still
# divided by 10 when doubling them). In the job, so that the cache tells them apart.
PINN_ITERS_T1 = 20_000

HYPER = {  # one change at a time from the main settings; n_iter in units of the default
    "width=32": dict(width=32), "width=128": dict(width=128),
    "depth=2": dict(depth=2), "depth=4": dict(depth=4),
    "lr=1e-3": dict(lr=1e-3), "lr=1e-2": dict(lr=1e-2),
    "batch=256": dict(batch=256), "batch=4096": dict(batch=4096),  # PINN only
    "iters/2": dict(n_iter=0.5), "iters*2": dict(n_iter=2.0),
}
HYPER_LABELS = {
    "": "réglage principal", "width=32": "largeur 32", "width=128": "largeur 128",
    "depth=2": "2 couches", "depth=4": "4 couches", "lr=1e-3": r"taux $10^{-3}$",
    "lr=1e-2": r"taux $10^{-2}$", "batch=256": "lots de 256", "batch=4096": "lots de 4096",
    "iters/2": "itérations $\\div2$", "iters*2": "itérations $\\times2$",
}


def _hp(job: dict, default_iters: int) -> dict:
    hp = dict(HYPER.get(job.get("hp", ""), {}))
    if "n_iter" in hp:
        hp["n_iter"] = budget(int(hp["n_iter"] * default_iters))
    return hp


def _speed_errors(t: np.ndarray, v: np.ndarray, v_ref: np.ndarray) -> dict:
    """Relative errors on the speed: sup over [0, T) (scaled by sup|v*|), and
    pointwise relative error near maturity, sup over t ≥ T_END of |v/v* − 1|."""
    end = t >= T_END
    return {"err_v_sup": float(np.max(np.abs(v - v_ref)) / np.max(np.abs(v_ref))),
            "err_v_end": float(np.max(np.abs(v[end] / v_ref[end] - 1.0))),
            "v_err_plot": np.interp(T_PLOT, t, np.abs(v / v_ref - 1.0))}


# --------------------------------------------------------------------------- #
# Workers (top level: run in subprocesses)
# --------------------------------------------------------------------------- #


def _run_pinn(job: dict) -> dict:
    p = t1_params(job["gamma"], job["A"])
    g = seed_everything(job["seed"])
    it = job.get("iters", PINN_ITERS)
    r = train_pinn(p, pinn_cfg(**{"ansatz": job.get("ansatz", "pilot"), "n_iter": budget(it),
                                  **_hp(job, it)}), g)
    tr = integrate_deterministic(r.policy(), ExecModel(p), N_EVAL)
    t = tr.t.numpy()
    q = tr.q[:, 0, 0].numpy()
    v = tr.v[:, 0, 0].numpy()
    q_ref = cf.ac_inventory(t, p)
    J_ref = cf.ac_objective(p)
    J = tr.J.item()
    out = {
        **job, "solver": "PINN", "seconds": r.seconds,
        "final_loss": float(np.mean(r.losses[-100:])),
        "err_q_sup": float(np.max(np.abs(q - q_ref))),
        "rel_err_V0": r.value(0.0, [p.q0[0]]) / J_ref - 1.0,
        "rel_err_J": J / J_ref - 1.0,
        "abs_qT": abs(float(q[-1])),
        "q_plot": np.interp(T_PLOT, t, q),
        **_speed_errors(t[:-1], v, cf.ac_speed(t[:-1], p)),
        "curve": np.asarray(r.losses[::10]),
    }
    if not math.isinf(p.A):  # same discrete problem as the policy network
        with torch.no_grad():
            te = simulate(r.policy(), ExecModel(p), N_MAIN, 1)
        disc = cf.lq_discrete(p, N_MAIN)
        out["gap_euler"] = te.J.item() / disc["J"] - 1.0
        out["err_q_euler"] = float(np.max(np.abs(te.q[:, 0, 0].numpy() - disc["q"][:, 0])))
    return out


def _run_policy(job: dict) -> dict:
    p = t1_params(job["gamma"], job["A"])
    n = job["n_steps"]
    g = seed_everything(job["seed"])
    r = train_policy(p, policy_cfg(n, pilot=job.get("pilot", True), **_hp(job, POLICY_ITERS)), g)
    tr = evaluate(r.policy(), p, n)
    t = tr.t.numpy()
    q = tr.q[:, 0, 0].numpy()
    v = tr.v[:, 0, 0].numpy()
    disc = cf.lq_discrete(p, n)
    J, J_N, J_ref = tr.J.item(), disc["J"], cf.ac_objective(p)
    sp = _speed_errors(t[:-1], v, disc["v"][:, 0])  # against its own discrete optimum
    return {
        **job, "solver": "policy", "seconds": r.seconds,
        "err_q_sup": float(np.max(np.abs(q - cf.ac_inventory(t, p)))),
        "err_q_sup_discrete": float(np.max(np.abs(q - disc["q"][:, 0]))),
        "rel_err_J": J / J_ref - 1.0,
        "rel_gap_opt": J / J_N - 1.0,  # > 0: worse than the discrete optimum
        "rel_err_disc": J_N / J_ref - 1.0,
        "abs_qT": abs(float(q[-1])),
        "q_plot": np.interp(T_PLOT, t, q),
        **sp,
        "err_v_sup_cont": float(np.max(np.abs(v - cf.ac_speed(t[:-1], p)))
                                / np.max(np.abs(cf.ac_speed(t[:-1], p)))),
        "curve": np.asarray(r.objectives[::10]),
    }


def _run(job: dict) -> dict:
    return _run_pinn(job) if job["solver"] == "PINN" else _run_policy(job)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _jobs() -> list[dict]:
    jobs: list[dict] = []
    for gamma in T1_GAMMAS:
        seeds = SEEDS_ROBUST if gamma == GAMMA_STUDY else SEEDS
        for s in seeds:
            jobs.append({"study": "main", "solver": "PINN", "gamma": gamma, "A": math.inf, "seed": s})
            jobs.append({"study": "main", "solver": "policy", "gamma": gamma, "A": A_POLICY,
                         "n_steps": N_MAIN, "seed": s})
    for A in (*T1_AS, math.inf):
        for s in SEEDS:
            jobs.append({"study": "A", "solver": "PINN", "gamma": GAMMA_STUDY, "A": A, "seed": s})
            if not math.isinf(A):
                jobs.append({"study": "A", "solver": "policy", "gamma": GAMMA_STUDY, "A": A,
                             "n_steps": N_MAIN, "seed": s})
    for n in N_GRID:
        for s in SEEDS:
            jobs.append({"study": "N", "solver": "policy", "gamma": GAMMA_STUDY, "A": A_POLICY,
                         "n_steps": n, "seed": s})
    for s in SEEDS:
        jobs.append({"study": "ablation", "solver": "PINN", "gamma": GAMMA_STUDY, "A": 100.0,
                     "ansatz": "plain", "seed": s})
        jobs.append({"study": "ablation", "solver": "policy", "gamma": GAMMA_STUDY, "A": A_POLICY,
                     "n_steps": N_MAIN, "pilot": False, "seed": s})
        for hp in HYPER:
            jobs.append({"study": "hyper", "solver": "PINN", "gamma": GAMMA_STUDY, "A": math.inf,
                         "hp": hp, "seed": s})
            if not hp.startswith("batch"):
                jobs.append({"study": "hyper", "solver": "policy", "gamma": GAMMA_STUDY,
                             "A": A_POLICY, "n_steps": N_MAIN, "hp": hp, "seed": s})
    for j in jobs:
        if j["solver"] == "PINN":
            j["iters"] = PINN_ITERS_T1
    return jobs


def _cost(job: dict) -> float:
    c = job["n_steps"] if job["solver"] == "policy" else 200
    hp = job.get("hp", "")
    return c * (2 if hp == "iters*2" else 3 if hp == "batch=4096" else 1)


def run() -> None:
    jobs = _jobs()
    # Longest jobs first for a better load balance (a PINN run costs about as
    # much as a policy run with N = 100); results are looked up by key, not order.
    jobs.sort(key=lambda j: -_cost(j))
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs, cache="t1")

    _main_outputs(results)
    _convergence_A_outputs(results)
    _convergence_N_outputs(results)
    _hyper_outputs(results)
    _ablation_outputs(results)
    _training_curves(results)
    _d1_outputs()


def _main_runs(results, solver, gamma, seeds=SEEDS):
    return [r for r in _select(results, study="main", solver=solver, gamma=gamma)
            if r["seed"] in seeds]


def _main_outputs(results: list[dict]) -> None:
    rows, tex = [], []
    fig, axes = plt.subplots(2, 3, figsize=figsize(1.0, 0.33), sharex=True,
                             gridspec_kw=dict(height_ratios=(1, 1.3)))
    for j, gamma in enumerate(T1_GAMMAS):
        p_inf = t1_params(gamma, math.inf)
        kT = p_inf.k * p_inf.T
        q_exact = cf.ac_inventory(T_PLOT, p_inf)
        ax, axe = axes[0, j], axes[1, j]
        ax.plot(T_PLOT, q_exact, **STYLE["exact"], label="formule fermée")
        for solver, lab in (("PINN", "PINN ($A=\\infty$)"), ("policy", "politique ($A=10^3$, $N=200$)")):
            rs = _main_runs(results, solver, gamma)
            Q = np.stack([r["q_plot"] for r in rs])
            ax.plot(T_PLOT, Q.mean(0), **STYLE[solver], label=lab)
            E = np.stack([r["v_err_plot"] for r in rs]) + 1e-16
            axe.semilogy(T_PLOT, np.median(E, 0), **STYLE[solver])
            axe.fill_between(T_PLOT, E.min(0), E.max(0), color=STYLE[solver]["color"],
                             alpha=0.2, lw=0)
            e_inf = [{"e": float(np.max(np.abs(r["q_plot"] - q_exact)))} for r in rs]
            row = {"kT": kT, "solver": solver, "A": rs[0]["A"],
                   "N": rs[0].get("n_steps", f"RK4 {N_EVAL}"),
                   "sup|q - q*_inf|": _pm(e_inf, "e"),
                   "sup|v - v*| / sup|v*|": _pm(rs, "err_v_sup"),
                   "sup_{t>=0.9} |v/v* - 1|": _pm(rs, "err_v_end"),
                   "rel err J (vs J*_A)": _pm(rs, "rel_err_J"),
                   "rel err V(0,q0)": _pm(rs, "rel_err_V0") if solver == "PINN" else "-",
                   "opt gap (discrete)": _pm(rs, "rel_gap_opt") if solver == "policy" else "-",
                   "|q_T|": _pm(rs, "abs_qT"),
                   "time [s]": _pm(rs, "seconds")}
            rows.append(row)
            tex.append([f"{kT:g}" if solver == "PINN" else "",
                        "PINN" if solver == "PINN" else "politique",
                        tex_unc(*_ms(e_inf, "e")), tex_unc(*_ms(rs, "err_v_sup")),
                        tex_unc(*_ms(rs, "err_v_end")), tex_unc(*_ms(rs, "rel_err_J")),
                        tex_unc(*_ms(rs, "rel_err_V0")) if solver == "PINN"
                        else tex_unc(*_ms(rs, "rel_gap_opt")),
                        tex_seconds(rs)])
        ax.set(title=f"$kT={kT:g}$", ylabel="$q_t$" if j == 0 else None)
        axe.axvspan(T_END, 1.0, color="#efefef", lw=0)
        axe.set(xlabel="$t$", ylabel="$|v_t/v^*_t-1|$" if j == 0 else None)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3,
               fontsize=7.5)
    save_figure(fig, "t1_inventory")
    save_table(rows, "t1_main")
    save_tex_rows(tex, "t1_main")
    # robustness: 20 seeds at kT = 2
    rob = []
    for solver, key in (("PINN", "rel_err_J"), ("policy", "rel_gap_opt")):
        for seeds, lab in ((SEEDS, "5 seeds"), (SEEDS_ROBUST, "20 seeds")):
            rs = _main_runs(results, solver, GAMMA_STUDY, seeds)
            q_inf = cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, math.inf))
            e = [{"e": float(np.max(np.abs(r["q_plot"] - q_inf)))} for r in rs]
            rob.append({"solver": solver, "seeds": lab, "sup|q-q*|": _pm(e, "e"),
                        "max over seeds": f"{max(x['e'] for x in e):.3g}",
                        "J error": _pm(rs, key), "worst J error": f"{max(r[key] for r in rs):.3g}"})
    save_table(rob, "t1_robust")


def _budget_outputs(results: list[dict]) -> list[list[str]]:
    """kT = 2: both solvers on the same discrete problem (A = 10³, N = 200), and the
    exact split of the error into penalty bias and time discretisation."""
    p_inf, p_A = t1_params(GAMMA_STUDY, math.inf), t1_params(GAMMA_STUDY, A_POLICY)
    J_inf, J_A = cf.ac_objective(p_inf), cf.ac_objective(p_A)
    J_NA = cf.lq_discrete(p_A, N_MAIN)["J"]
    pinn_inf = _main_runs(results, "PINN", GAMMA_STUDY)
    pinn_A = _select(results, study="A", solver="PINN", A=A_POLICY)
    pol = _main_runs(results, "policy", GAMMA_STUDY)
    rows = [
        {"quantity": "penalty bias J*_A / J*_inf - 1 (exact)", "value": J_A / J_inf - 1},
        {"quantity": "time discretisation J*_{N,A} / J*_A - 1 (exact)", "value": J_NA / J_A - 1},
        {"quantity": "PINN (A=inf, RK4) J / J*_inf - 1", "value": _pm(pinn_inf, "rel_err_J")},
        {"quantity": "PINN (A=1e3) on the Euler grid N=200: J / J*_{N,A} - 1",
         "value": _pm(pinn_A, "gap_euler")},
        {"quantity": "PINN (A=1e3) on the Euler grid: sup|q - q_{N,A}*|",
         "value": _pm(pinn_A, "err_q_euler")},
        {"quantity": "policy (A=1e3, N=200): J / J*_{N,A} - 1", "value": _pm(pol, "rel_gap_opt")},
        {"quantity": "policy: sup|q - q_{N,A}*|", "value": _pm(pol, "err_q_sup_discrete")},
    ]
    save_table(rows, "t1_budget")
    # LaTeX: appended to the hyperparameter table (same units), see _hyper_outputs
    return [
        [r"\midrule"],
        [r"\multicolumn{5}{@{}l}{\emph{Problème discret commun}, contre $q^*_{N,A}$ et $J^*_{N,A}$} \\"],
        [r"$A=10^3$, $N=200$", tex_unc(*_ms(pinn_A, "err_q_euler"), exp=-3),
         tex_unc(*_ms(pinn_A, "gap_euler"), exp=-5),
         tex_unc(*_ms(pol, "err_q_sup_discrete"), exp=-3),
         tex_unc(*_ms(pol, "rel_gap_opt"), exp=-5)],
        [r"\multicolumn{5}{@{}l}{Biais de pénalité exact $J^*_A/J^*_\infty-1="
         + tex_unc(J_A / J_inf - 1, digits=2)[1:-1] + r"$} \\"],
        [r"\multicolumn{5}{@{}l}{Discrétisation exacte $J^*_{N,A}/J^*_A-1="
         + tex_unc(J_NA / J_A - 1, digits=2)[1:-1] + r"$} \\"],
    ]


def _med_range(samples: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """Median and min–max error bars over seeds, for log-scale plots: a positive
    error with a ± std bar can reach below zero, which a log axis cannot show."""
    med = np.array([np.median(x) for x in samples])
    lo = med - np.array([np.min(x) for x in samples])
    hi = np.array([np.max(x) for x in samples]) - med
    return med, np.vstack([lo, hi])


def _convergence_A_outputs(results: list[dict]) -> None:
    As = np.array(T1_AS)
    q_inf = cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, math.inf))
    bias = [float(np.max(np.abs(cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, A)) - q_inf)))
            for A in As]
    rows = []
    fig, ax = plt.subplots(figsize=figsize(0.5, 0.31))
    ax.loglog(As, bias, color=INK, marker="o", ms=3, lw=1.4, label=r"biais $\sup|q^A-q^\infty|$")
    for solver, key, lab in (
        ("PINN", "err_q_sup", r"PINN, erreur / $q^A$"),
        ("policy", "err_q_sup_discrete", r"politique, erreur / $q^A_N$"),
    ):
        m, s = _med_range([[r[key] for r in _select(results, study="A", solver=solver, A=float(A))]
                           for A in As])
        ax.errorbar(As, m, yerr=s, color=STYLE[solver]["color"], ls=STYLE[solver]["ls"],
                    marker="s" if solver == "PINN" else "^", ms=3, capsize=2, lw=1.2, label=lab)
    rs_inf = _select(results, study="A", solver="PINN", A=math.inf)
    ax.axhline(_ms(rs_inf, "err_q_sup")[0], color=SERIES[0], lw=0.8, label=r"PINN à $A=\infty$")
    ax.loglog(As, 0.055 / As, color=INK, ls=":", lw=0.8, label=r"$0.055/A$")
    ax.set(xlabel="$A$", ylabel="erreur sur l'inventaire (sup en $t$)")
    # legend above the axes: inside, it covers the curves whatever the corner
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0.2), mode="expand",
              ncol=2, borderaxespad=0, frameon=False)
    save_figure(fig, "t1_convergence_A")
    for A, b in zip((*As, math.inf), (*bias, 0.0)):
        rp = _select(results, study="A", solver="PINN", A=float(A))
        rq = _select(results, study="A", solver="policy", A=float(A))
        rows.append({
            "A": A, "J*_A": cf.ac_objective(t1_params(GAMMA_STUDY, A)),
            "penalty bias sup|q^A-q^inf|": b,
            "PINN sup|q-q^A|": _pm(rp, "err_q_sup"),
            "PINN rel err J": _pm(rp, "rel_err_J"),
            "PINN on Euler N=200: gap": _pm(rp, "gap_euler") if rq else "-",
            "policy sup|q-q_N^A|": _pm(rq, "err_q_sup_discrete") if rq else "-",
            "policy opt gap": _pm(rq, "rel_gap_opt") if rq else "-",
        })
    save_table(rows, "t1_convergence_A")


def _convergence_N_outputs(results: list[dict]) -> None:
    Ns = np.array(N_GRID)
    rows = []
    disc, tot, gap = [], [], []
    for n in Ns:
        rs = _select(results, study="N", n_steps=int(n))
        disc.append(abs(rs[0]["rel_err_disc"]))
        tot.append([abs(r["rel_err_J"]) for r in rs])
        gap.append([abs(r["rel_gap_opt"]) for r in rs])
        rows.append({"N": int(n), "|J_N*/J* - 1| (discretisation)": disc[-1],
                     "|J/J* - 1| (total)": _pm(rs, "rel_err_J"),
                     "J/J_N* - 1 (optimisation gap)": _pm(rs, "rel_gap_opt"),
                     "time [s]": _pm(rs, "seconds")})
    fig, ax = plt.subplots(figsize=figsize(0.5, 0.31))
    ax.loglog(Ns, disc, color=INK, marker="o", ms=3, lw=1.4,
              label="discrétisation (exacte)")
    tot, gap = _med_range(tot), _med_range(gap)
    ax.errorbar(Ns, tot[0], yerr=tot[1], color=SERIES[1], marker="^",
                ms=3, capsize=2, lw=1.2, ls="--", label="politique : totale")
    ax.errorbar(Ns, gap[0], yerr=gap[1], color=SERIES[2], marker="v",
                ms=3, capsize=2, lw=1.2, ls=":", label="politique : optimisation")
    ax.loglog(Ns, disc[0] * Ns[0] / Ns, color=INK, ls=":", lw=0.8, label=r"$O(1/N)$")
    ax.set(xlabel="nombre de pas $N$", ylabel="erreur relative sur $J$", xticks=list(N_GRID),
           xticklabels=[str(n) for n in N_GRID])
    ax.minorticks_off()
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(0, 1.02, 1, 0.2), mode="expand",
              ncol=2, borderaxespad=0, frameon=False)
    save_figure(fig, "t1_convergence_N")
    save_table(rows, "t1_convergence_N")


def _hyper_outputs(results: list[dict]) -> None:
    """kT = 2, one change at a time; the main settings are the main study."""
    q_inf = cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, math.inf))
    rows, tex = [], []
    for hp, label in HYPER_LABELS.items():
        cells = [label]
        row = {"variant": label}
        for solver, key in (("PINN", "rel_err_J"), ("policy", "rel_gap_opt")):
            if hp:
                rs = _select(results, study="hyper", solver=solver, hp=hp)
            else:
                rs = _main_runs(results, solver, GAMMA_STUDY)
            if not rs:
                cells += ["--", "--"]
                row[f"{solver} sup|q-q*|"] = row[f"{solver} J error"] = "-"
                continue
            e = [{"e": float(np.max(np.abs(r["q_plot"] - q_inf)))} for r in rs]
            row[f"{solver} sup|q-q*|"] = _pm(e, "e")
            row[f"{solver} J error"] = _pm(rs, key)
            row[f"{solver} time [s]"] = _pm(rs, "seconds")
            cells += [tex_unc(*_ms(e, "e"), exp=-3), tex_unc(*_ms(rs, key), exp=-5)]
        rows.append(row)
        if not hp.startswith("batch"):  # PINN only, no effect beyond the seed spread: csv only
            tex.append(cells)
    # robustness: main settings over 20 seeds, mean ± std and worst seed
    rob = {"mean": ["20 graines"], "worst": ["20 graines, la pire"]}
    for solver, key in (("PINN", "rel_err_J"), ("policy", "rel_gap_opt")):
        rs = _main_runs(results, solver, GAMMA_STUDY, SEEDS_ROBUST)
        e = [{"e": float(np.max(np.abs(r["q_plot"] - q_inf)))} for r in rs]
        rob["mean"] += [tex_unc(*_ms(e, "e"), exp=-3), tex_unc(*_ms(rs, key), exp=-5)]
        rob["worst"] += [tex_unc(max(x["e"] for x in e) * 1e3, digits=2),
                         tex_unc(max(abs(r[key]) for r in rs) * 1e5, digits=2)]
    save_table(rows, "t1_hyper")
    save_tex_rows(tex + [rob["mean"], rob["worst"]] + _budget_outputs(results), "t1_hyper")


def _ablation_outputs(results: list[dict]) -> None:
    rows, tex = [], []
    for ansatz, study, lab in (("plain", "ablation", r"PINN, départ $-Aq^2$"),
                               ("pilot", "A", "PINN, pilote")):
        rs = _select(results, study=study, solver="PINN", A=100.0)
        rows.append({"solver": f"PINN, ansatz={ansatz}", "A": 100.0,
                     "sup|q-q^A|": _pm(rs, "err_q_sup"), "rel err J": _pm(rs, "rel_err_J"),
                     "time [s]": _pm(rs, "seconds")})
        tex.append([lab, tex_unc(*_ms(rs, "err_q_sup")),
                    tex_unc(*_ms(rs, "rel_err_J"))])
    for pilot in (False, True):
        study = "ablation" if not pilot else "main"
        rs = [r for r in _select(results, study=study, solver="policy",
                                 gamma=GAMMA_STUDY, A=A_POLICY)
              if r.get("pilot", True) == pilot and r["seed"] in SEEDS]
        rows.append({"solver": f"policy, pilot={pilot}", "A": A_POLICY,
                     "sup|q-q^A|": _pm(rs, "err_q_sup"), "rel err J": _pm(rs, "rel_err_J"),
                     "sup|q-q_{N,A}*|": _pm(rs, "err_q_sup_discrete"),
                     "J/J*_{N,A} - 1": _pm(rs, "rel_gap_opt"),
                     "time [s]": _pm(rs, "seconds")})
        tex.append(["politique, pilote" if pilot else "politique sans pilote", tex_unc(*_ms(rs, "err_q_sup_discrete")),
                    tex_unc(*_ms(rs, "rel_gap_opt"))])
    save_table(rows, "t1_ablation")
    save_tex_rows(tex, "t1_ablation")


def _training_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.32))
    for c, gamma in zip(SERIES, T1_GAMMAS):
        kT = t1_params(gamma).k
        rs = _main_runs(results, "PINN", gamma)
        C = np.stack([r["curve"] for r in rs])
        it = np.arange(C.shape[1]) * 10
        axes[0].semilogy(it, np.median(C, 0), color=c, label=f"$kT={kT:g}$")
        axes[0].fill_between(it, C.min(0), C.max(0), color=c, alpha=0.2, lw=0)
        rs = _main_runs(results, "policy", gamma)
        J_N = cf.lq_discrete(t1_params(gamma, A_POLICY), N_MAIN)["J"]
        C = np.stack([np.abs(r["curve"] / J_N - 1.0) for r in rs]) + 1e-16
        axes[1].semilogy(it[: C.shape[1]], np.median(C, 0), color=c, label=f"$kT={kT:g}$")
        axes[1].fill_between(it[: C.shape[1]], C.min(0), C.max(0), color=c, alpha=0.2, lw=0)
    axes[0].set(xlabel="itération", ylabel="résidu HJB normalisé (MSE)", title="PINN")
    axes[1].set(xlabel="itération", ylabel=r"$|J/J^*_N-1|$", title="Politique")
    axes[0].legend(fontsize=7)
    save_figure(fig, "t1_training")


def _d1_outputs() -> None:
    """D1, closed form (A = ∞): split of the optimal cost into impact and risk,
    against TWAP (impact η q₀²/T, risk γσ²q₀²T/6)."""
    t = np.linspace(0.0, 1.0, 200_001)
    rows, tex = [], []
    for gamma in T1_GAMMAS:
        p = t1_params(gamma, math.inf)
        q, v = cf.ac_inventory(t, p), cf.ac_speed(t, p)
        eta, risk_c = p.eta_vec[0], 0.5 * p.gamma * p.sigma[0] ** 2
        impact = float(np.trapezoid(eta * v**2, t))
        risk = float(np.trapezoid(risk_c * q**2, t))
        tw_imp, tw_risk = eta * p.q0[0] ** 2 / p.T, p.gamma * p.sigma[0] ** 2 * p.T / 6
        kT = p.k * p.T
        rows.append({"kT": kT, "k": p.k, "half-life ln2/k": math.log(2) / p.k,
                     "q*(T/2)": float(cf.ac_inventory(np.array([0.5]), p)[0]),
                     "impact cost": impact, "risk cost": risk, "J* (exact)": cf.ac_objective(p),
                     "impact share": impact / (impact + risk),
                     "TWAP impact": tw_imp, "TWAP risk": tw_risk, "TWAP J": -(tw_imp + tw_risk)})
        r = rows[-1]
        tex.append([f"{kT:g}", f"{r['half-life ln2/k']:.2f}", f"{r['q*(T/2)']:.3f}",
                    f"{impact:.3f}", f"{risk:.3f}", f"{100 * r['impact share']:.0f}\\,\\%",
                    f"{tw_imp:.3f}", f"{tw_risk:.3f}"])
    save_table(rows, "t1_d1")
    save_tex_rows(tex, "t1_d1")
