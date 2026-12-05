"""T1 — validation against Almgren–Chriss, d = 1.

Three studies, each over 5 seeds:

* main: kT ∈ {0.5, 2, 5}. PINN at A = ∞ (pilot ansatz) against the subject's
  formula; policy network at A = A_POLICY with N = N_MAIN steps.
* A-convergence (kT = 2): A ∈ T1_AS (+ ∞ for the PINN). Splits the error into
  the penalty bias |q^A − q^∞| (closed form) and the solver error.
* N-convergence (kT = 2): policy network for N ∈ N_GRID. Splits the error into
  the time-discretisation error J_N* − J* and the optimisation gap J − J_N*.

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
from ..model import ExecModel, integrate_deterministic
from ..pinn import train_pinn
from ..policy import evaluate, train_policy
from ..utils import fmt_pm, parallel_map, save_figure, save_table, seed_everything
from ._common import A_POLICY, N_EVAL, N_MAIN, pinn_cfg, policy_cfg
from ._common import mean_std as _ms
from ._common import pm as _pm
from ._common import select as _select

N_GRID = (25, 50, 100, 200, 400)
GAMMA_STUDY = 0.8  # kT = 2
T_PLOT = np.linspace(0.0, 1.0, 201)


# --------------------------------------------------------------------------- #
# Workers (top level: run in subprocesses)
# --------------------------------------------------------------------------- #


def _run_pinn(job: dict) -> dict:
    p = t1_params(job["gamma"], job["A"])
    g = seed_everything(job["seed"])
    r = train_pinn(p, pinn_cfg(ansatz=job.get("ansatz", "pilot")), g)
    tr = integrate_deterministic(r.policy(), ExecModel(p), N_EVAL)
    t = tr.t.numpy()
    q = tr.q[:, 0, 0].numpy()
    q_ref = cf.ac_inventory(t, p)
    J_ref = cf.ac_objective(p)
    J = tr.J.item()
    return {
        **job, "solver": "PINN", "seconds": r.seconds,
        "final_loss": float(np.mean(r.losses[-100:])),
        "err_q_sup": float(np.max(np.abs(q - q_ref))),
        "rel_err_V0": r.value(0.0, [p.q0[0]]) / J_ref - 1.0,
        "rel_err_J": J / J_ref - 1.0,
        "abs_qT": abs(float(q[-1])),
        "q_plot": np.interp(T_PLOT, t, q),
        "curve": np.asarray(r.losses[::10]),
    }


def _run_policy(job: dict) -> dict:
    p = t1_params(job["gamma"], job["A"])
    n = job["n_steps"]
    g = seed_everything(job["seed"])
    r = train_policy(p, policy_cfg(n, pilot=job.get("pilot", True)), g)
    tr = evaluate(r.policy(), p, n)
    t = tr.t.numpy()
    q = tr.q[:, 0, 0].numpy()
    disc = cf.lq_discrete(p, n)
    J, J_N, J_ref = tr.J.item(), disc["J"], cf.ac_objective(p)
    return {
        **job, "solver": "policy", "seconds": r.seconds,
        "err_q_sup": float(np.max(np.abs(q - cf.ac_inventory(t, p)))),
        "err_q_sup_discrete": float(np.max(np.abs(q - disc["q"][:, 0]))),
        "rel_err_J": J / J_ref - 1.0,
        "rel_gap_opt": J / J_N - 1.0,  # > 0: worse than the discrete optimum
        "rel_err_disc": J_N / J_ref - 1.0,
        "abs_qT": abs(float(q[-1])),
        "q_plot": np.interp(T_PLOT, t, q),
        "curve": np.asarray(r.objectives[::10]),
    }


def _run(job: dict) -> dict:
    return _run_pinn(job) if job["solver"] == "PINN" else _run_policy(job)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def run() -> None:
    jobs: list[dict] = []
    for gamma in T1_GAMMAS:
        for s in SEEDS:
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

    # Longest jobs first for a better load balance (a PINN run costs about as
    # much as a policy run with N = 100); results are looked up by key, not order.
    jobs.sort(key=lambda j: -(j["n_steps"] if j["solver"] == "policy" else 100))
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs)

    _main_outputs(results)
    _convergence_A_outputs(results)
    _convergence_N_outputs(results)
    _ablation_outputs(results)
    _training_curves(results)


def _main_outputs(results: list[dict]) -> None:
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for j, gamma in enumerate(T1_GAMMAS):
        p_inf = t1_params(gamma, math.inf)
        kT = p_inf.k * p_inf.T
        q_exact = cf.ac_inventory(T_PLOT, p_inf)
        ax, axe = axes[0, j], axes[1, j]
        ax.plot(T_PLOT, q_exact, "k-", lw=2, label="exact (A = ∞)")
        for solver, style in (("PINN", "C0--"), ("policy", "C1:")):
            rs = _select(results, study="main", solver=solver, gamma=gamma)
            Q = np.stack([r["q_plot"] for r in rs])
            ax.plot(T_PLOT, Q.mean(0), style, lw=2, label=solver)
            err = np.abs(Q - q_exact)
            axe.semilogy(T_PLOT, err.mean(0) + 1e-16, style, label=solver)
            axe.fill_between(T_PLOT, err.min(0) + 1e-16, err.max(0) + 1e-16,
                             color=style[:2], alpha=0.2)
            e_inf = [{"e": float(np.max(np.abs(r["q_plot"] - q_exact)))} for r in rs]
            row = {"kT": kT, "solver": solver, "A": rs[0]["A"],
                   "N": rs[0].get("n_steps", f"RK4 {N_EVAL}"),
                   "sup|q - q*_inf|": _pm(e_inf, "e"),
                   "rel err J (vs J*_A)": _pm(rs, "rel_err_J"),
                   "rel err V(0,q0)": _pm(rs, "rel_err_V0") if solver == "PINN" else "-",
                   "opt gap (discrete)": _pm(rs, "rel_gap_opt") if solver == "policy" else "-",
                   "|q_T|": _pm(rs, "abs_qT"),
                   "time [s]": _pm(rs, "seconds")}
            rows.append(row)
        ax.set(title=f"kT = {kT:g}", ylabel="q(t)" if j == 0 else None)
        axe.set(xlabel="t", ylabel="|q(t) − q*(t)|" if j == 0 else None)
        if j == 0:
            ax.legend()
    fig.suptitle("T1 — PINN (A = ∞) and policy network (A = 10³, N = 200) vs Almgren–Chriss, 5 seeds")
    save_figure(fig, "t1_inventory")
    save_table(rows, "t1_main")


def _convergence_A_outputs(results: list[dict]) -> None:
    As = np.array(T1_AS)
    q_inf = cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, math.inf))
    bias = [float(np.max(np.abs(cf.ac_inventory(T_PLOT, t1_params(GAMMA_STUDY, A)) - q_inf)))
            for A in As]
    rows = []
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(As, bias, "k-o", label="penalty bias sup|q^A − q^∞| (exact)")
    for solver, key, style, lab in (
        ("PINN", "err_q_sup", "C0s--", "PINN error vs q^A"),
        ("policy", "err_q_sup_discrete", "C1^:", "policy error vs discrete optimum"),
    ):
        m, s = zip(*[_ms(_select(results, study="A", solver=solver, A=float(A)), key) for A in As])
        ax.errorbar(As, m, yerr=s, fmt=style, capsize=3, label=lab)
    rs_inf = _select(results, study="A", solver="PINN", A=math.inf)
    ax.axhline(_ms(rs_inf, "err_q_sup")[0], color="C0", lw=1, label="PINN at A = ∞")
    ax.loglog(As, 1.0 / As, "k:", lw=1, label="1/A")
    ax.set(xlabel="A", ylabel="sup-norm error on q", title="T1 — convergence as A → ∞ (kT = 2)")
    ax.legend(fontsize=8)
    save_figure(fig, "t1_convergence_A")
    for A, b in zip((*As, math.inf), (*bias, 0.0)):
        rp = _select(results, study="A", solver="PINN", A=float(A))
        rq = _select(results, study="A", solver="policy", A=float(A))
        rows.append({
            "A": A, "J*_A": cf.ac_objective(t1_params(GAMMA_STUDY, A)),
            "penalty bias sup|q^A-q^inf|": b,
            "PINN sup|q-q^A|": _pm(rp, "err_q_sup"),
            "PINN rel err J": _pm(rp, "rel_err_J"),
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
        tot.append(_ms([{"e": abs(r["rel_err_J"])} for r in rs], "e"))
        gap.append(_ms([{"e": abs(r["rel_gap_opt"])} for r in rs], "e"))
        rows.append({"N": int(n), "|J_N*/J* - 1| (discretisation)": disc[-1],
                     "|J/J* - 1| (total)": _pm(rs, "rel_err_J"),
                     "J/J_N* - 1 (optimisation gap)": _pm(rs, "rel_gap_opt"),
                     "time [s]": _pm(rs, "seconds")})
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(Ns, disc, "k-o", label="discretisation |J_N*/J* − 1| (exact)")
    ax.errorbar(Ns, [m for m, _ in tot], yerr=[s for _, s in tot], fmt="C1^-", capsize=3,
                label="policy, total |J/J* − 1|")
    ax.errorbar(Ns, [m for m, _ in gap], yerr=[s for _, s in gap], fmt="C2v--", capsize=3,
                label="policy, optimisation gap |J/J_N* − 1|")
    ax.loglog(Ns, disc[0] * Ns[0] / Ns, "k:", lw=1, label="O(1/N)")
    ax.set(xlabel="number of time steps N", ylabel="relative error on J",
           title=f"T1 — policy network vs N (kT = 2, A = {A_POLICY:g})")
    ax.legend(fontsize=8)
    save_figure(fig, "t1_convergence_N")
    save_table(rows, "t1_convergence_N")


def _ablation_outputs(results: list[dict]) -> None:
    rows = []
    for ansatz, study in (("plain", "ablation"), ("pilot", "A")):
        rs = _select(results, study=study, solver="PINN", A=100.0)
        rows.append({"solver": f"PINN, ansatz={ansatz}", "A": 100.0,
                     "sup|q-q^A|": _pm(rs, "err_q_sup"), "rel err J": _pm(rs, "rel_err_J"),
                     "time [s]": _pm(rs, "seconds")})
    for pilot in (False, True):
        study = "ablation" if not pilot else "main"
        rs = [r for r in _select(results, study=study, solver="policy",
                                 gamma=GAMMA_STUDY, A=A_POLICY) if r.get("pilot", True) == pilot]
        rows.append({"solver": f"policy, pilot={pilot}", "A": A_POLICY,
                     "sup|q-q^A|": _pm(rs, "err_q_sup"), "rel err J": _pm(rs, "rel_err_J"),
                     "time [s]": _pm(rs, "seconds")})
    save_table(rows, "t1_ablation")


def _training_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for gamma in T1_GAMMAS:
        kT = t1_params(gamma).k
        rs = _select(results, study="main", solver="PINN", gamma=gamma)
        C = np.stack([r["curve"] for r in rs])
        it = np.arange(C.shape[1]) * 10
        axes[0].semilogy(it, np.median(C, 0), label=f"kT = {kT:g}")
        axes[0].fill_between(it, C.min(0), C.max(0), alpha=0.2)
        rs = _select(results, study="main", solver="policy", gamma=gamma)
        J_N = cf.lq_discrete(t1_params(gamma, A_POLICY), N_MAIN)["J"]
        C = np.stack([np.abs(r["curve"] / J_N - 1.0) for r in rs]) + 1e-16
        axes[1].semilogy(it[: C.shape[1]], np.median(C, 0), label=f"kT = {kT:g}")
        axes[1].fill_between(it[: C.shape[1]], C.min(0), C.max(0), alpha=0.2)
    axes[0].set(xlabel="iteration", ylabel="normalised HJB residual (MSE)", title="PINN training")
    axes[1].set(xlabel="iteration", ylabel="|J_train / J_N* − 1|", title="Policy training")
    axes[0].legend()
    save_figure(fig, "t1_training")
