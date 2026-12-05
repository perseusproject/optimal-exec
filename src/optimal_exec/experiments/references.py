"""Closed-form references (no training): T1 profiles, convergence in A, T2, T4 circle."""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np

from .. import closed_form as cf
from ..config import T1_AS, T1_GAMMAS, T2_RHOS, T4_CIRCLE_J, t1_params, t2_params, t4_params
from ..utils import save_figure, save_table


def run() -> None:
    t = np.linspace(0.0, 1.0, 401)

    # ---- T1: optimal inventory for kT in {0.5, 2, 5} ---------------------- #
    fig, ax = plt.subplots(figsize=(5, 3.5))
    rows = []
    for g in T1_GAMMAS:
        p = t1_params(g, A=math.inf)
        ax.plot(t, cf.ac_inventory(t, p), label=f"kT = {p.k * p.T:g}")
        rows.append({"gamma": g, "kT": p.k * p.T, "J_star": cf.ac_objective(p)})
    ax.plot(t, 1 - t, "k:", lw=1, label="TWAP")
    ax.set(xlabel="t", ylabel="q*(t)", title="T1 — Almgren–Chriss, A = ∞")
    ax.legend()
    save_figure(fig, "ref_t1_inventory")
    save_table(rows, "ref_t1_objective")

    # ---- T1: convergence of q^A to q^∞ ------------------------------------ #
    fig, ax = plt.subplots(figsize=(5, 3.5))
    rows = []
    As = np.array(T1_AS)
    for g in T1_GAMMAS:
        q_inf = cf.ac_inventory(t, t1_params(g, math.inf))
        J_inf = cf.ac_objective(t1_params(g, math.inf))
        errs = []
        for A in As:
            p = t1_params(g, A)
            err = float(np.max(np.abs(cf.ac_inventory(t, p) - q_inf)))
            errs.append(err)
            rows.append({"gamma": g, "A": A, "sup_err_q": err,
                         "J_A": cf.ac_objective(p), "J_inf": J_inf})
        ax.loglog(As, errs, "o-", label=f"kT = {t1_params(g).k:g}")
    ax.loglog(As, 1.0 / As, "k:", lw=1, label="1/A")
    ax.set(xlabel="A", ylabel="sup |q^A − q^∞|", title="T1 — convergence as A → ∞")
    ax.legend()
    save_figure(fig, "ref_t1_convergence_A")
    save_table(rows, "ref_t1_convergence_A")

    # ---- T2: cross hedging ----------------------------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharex=True)
    J_alone = cf.ac_objective(t1_params(0.8, math.inf))  # asset 1 only, η₁ = 0.1
    rows = []
    for rho in T2_RHOS:
        p = t2_params(rho, A=math.inf)
        q, _ = cf.lq_inventory(t, p)
        axes[0].plot(t, q[:, 0], label=f"ρ = {rho:g}")
        axes[1].plot(t, q[:, 1], label=f"ρ = {rho:g}")
        J = cf.lq_objective(p)
        rows.append({"rho": rho, "J_star": J, "J_asset1_only": J_alone,
                     "gain": J - J_alone, "gain_pct": 100 * (J - J_alone) / abs(J_alone)})
    axes[0].set(xlabel="t", ylabel="q₁*(t)", title="T2 — asset 1")
    axes[1].set(xlabel="t", ylabel="q₂*(t)", title="T2 — asset 2 (hedge)")
    axes[1].legend()
    save_figure(fig, "ref_t2_inventory")
    save_table(rows, "ref_t2_gain")

    # ---- T4: circle benchmark -------------------------------------------- #
    rows = []
    tt = np.linspace(0.0, 1.0, 20001)
    for symmetric in (False, True):
        p = t4_params(symmetric=symmetric, A=math.inf)
        for direction in (1, -1):
            q, v = cf.circle_path(tt, direction)
            rows.append({
                "Gamma": "symmetric" if symmetric else "(1 2; 0 1)",
                "direction": direction,
                "J_quadrature": cf.path_objective(tt, q, v, p),
                "J_exact": cf.circle_objective_exact(p, direction),
                "subject_target": T4_CIRCLE_J,
            })
    save_table(rows, "ref_t4_circle")
