"""T2 — cross hedging, d = 2.

q₀ = (1, 0), γ = 0.8, η = (0.1, 0.01), σ = (1, 1), ρ ∈ {0, 0.5, 0.9}.

(a) Closed form (A = ∞, `closed_form.lq_inventory`): q̈ = ½γ η⁻¹Σ q decouples
    along the eigenvectors of η^{-1/2}Ση^{-1/2}; compared with the PINN
    (A = ∞) and the policy network (A = 10³, N = 200), 5 seeds each, 20 at
    ρ = 0.9 (robustness of the statistics).
(b) Gain from access to asset 2: J*_{d=2} − J*_{asset 1 only}, exact and as
    estimated by each solver. The baseline is the exact optimum with asset 1
    only *of the problem the solver solves*: continuous Almgren–Chriss (A = ∞)
    for the PINN, the Euler problem (N, A = 10³, `lq_discrete`) for the policy.
    Each solver's errors are measured against its own exact optimum
    (continuous for the PINN, discrete for the policy, as in T1).

Numerical studies (5 seeds each):
* PINN sampling domain × iterations at ρ = 0.9 (where q₂* leaves the T1 box);
* cost of the hedge η₂ ∈ [10⁻³, 1] at ρ = 0.9: the hedge speed v₂ = ∂_{q₂}V/2η₂
  amplifies gradient errors by 1/η₂. What does it cost in hedge path, in J
  and in the estimated gain?
* off-grid points where several parameters move together (ρ, η₂, γ, σ₂,
  ρ < 0): does each solver still find the exact gain?

Material for D2:
* σ₂ only enters through η₂/σ₂² (x₂ = σ₂q₂ rescales the problem): the gain is
  a function of (ρ, η₂/σ₂², γ), the hedge position scales like 1/σ₂;
* hedge ratio q₂/q₁ against the static minimum-variance hedge −ρσ₁/σ₂;
* map of the gain (in % of the cost of liquidating asset 1 alone) over
  (ρ, η₂/σ₂²): when is the cross hedge not worth it?
* short-sale limit q₂ ≥ −c: exact optimum of the discrete problem
  (`deterministic.best_floored_schedule`) and policy network trained with the
  limit (projection in `simulate`).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LogNorm

from .. import closed_form as cf
from ..config import SEEDS, T2_RHOS, t1_params, t2_params
from ..deterministic import best_floored_schedule
from ..model import ExecModel, integrate_deterministic
from ..pinn import train_pinn
from ..policy import evaluate, train_policy
from ..utils import (INK, SEQ_CMAP, SERIES, STYLE, budget, figsize, parallel_map, save_figure,
                     save_table, seed_everything)
from ._common import (A_POLICY, N_EVAL, N_MAIN, SEEDS_ROBUST, mean_std, pinn_cfg, pm,
                      policy_cfg, save_tex_rows, tex_unc)

T_PLOT = np.linspace(0.0, 1.0, 201)
# PINN sampling domain (q range in units of q₀, std of the pilot band):
# * "T1": the T1 settings; at ρ = 0.9 the hedge q₂* reaches −0.44, outside;
# * "wide" (main): covers the hedge; "wider": control for very cheap hedges.
DOMAINS = {"T1": dict(q_range=(-0.25, 1.25), pilot_noise=0.1),
           "wide": dict(q_range=(-0.75, 1.25), pilot_noise=0.3),
           "wider": dict(q_range=(-1.25, 1.25), pilot_noise=0.3)}
DOMAIN_LABELS = {"T1": r"$[-0.25,1.25]^2$, pilote $0.1$", "wide": r"$[-0.75,1.25]^2$, pilote $0.3$",
                 "wider": r"$[-1.25,1.25]^2$, pilote $0.3$"}
PINN_ITERS_T2 = 20_000
# each PINN seed trains PINN_STARTS initialisations and keeps the lowest final
# residual (no reference used, as in T4): at cheap hedges, some initialisations
# converge to another solution of the HJB, with a residual ≥ 4 times larger.
# Start 0 has no "start" key (the runs made before the selection stay cached).
# At η₂ ≤ 3·10⁻³, 6 to 8 trainings in 10 are spurious: two starts are not enough.
# A seed whose best residual stays above LOSS_MAX gets further starts, up to
# MAX_STARTS. The threshold uses no reference either: over all T2 trainings, the
# spurious ones end at ≥ 1.8·10⁻⁴, the others at ≤ 4.8·10⁻⁵.
PINN_STARTS = 2
MAX_STARTS = 8
LOSS_MAX = 1e-4
DOMAIN_STUDY = (("T1", 10_000), ("T1", 20_000), ("wide", 10_000), ("wide", 20_000),
                ("wide", 40_000), ("wider", 20_000))
ETA2_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 1.0)
# rows of the report's table: the cheap hedges (where the PINN fails), the main case and the
# expensive end; η₂ = 0.03 and 0.1 only interpolate (csv only)
ETA2_REPORT = (0.001, 0.003, 0.01, 1.0)
# off-grid points (η₂ = 1 at ρ = 0.9 comes from the η₂ study)
OFFGRID = (
    ("faible corrélation", dict(rho=0.2)),
    ("couverture chère", dict(rho=0.9, eta2=1.0)),
    ("faible aversion", dict(rho=0.9, gamma=0.05)),
    (r"$\sigma_2=2$, $\eta_2=0.04$", dict(rho=0.9, sigma2=2.0, eta2=0.04)),
    ("conjoint", dict(rho=0.7, eta2=0.003, gamma=2.0)),
    (r"$\rho<0$, $\sigma_2=\frac12$", dict(rho=-0.6, eta2=0.02, gamma=1.5, sigma2=0.5)),
)
OFFGRID_REPORT = ("faible corrélation", "faible aversion")  # D2: when the hedge is not worth it
SHORT_RHOS = (0.5, 0.9)
SHORT_C_POLICY = (0.0, 0.1, 0.2)
SHORT_C_REF = tuple(np.round(np.linspace(0.0, 0.5, 26), 3))


def _job(solver: str, seed: int, rho: float, eta2: float = 0.01, gamma: float = 0.8,
         sigma2: float = 1.0, c: float = math.inf, dom: str = "wide",
         iters: int = PINN_ITERS_T2) -> dict:
    """Canonical job: a run shared by several studies is trained once."""
    j = dict(solver=solver, seed=seed, rho=rho, eta2=eta2, gamma=gamma, sigma2=sigma2, c=c)
    if solver == "PINN":
        j.update(dom=dom, iters=iters)
    return j


def _params(job: dict, A: float):
    p = t2_params(job["rho"], A).with_(eta=(0.1, job["eta2"]), gamma=job["gamma"],
                                      sigma=(1.0, job["sigma2"]))
    if math.isfinite(job["c"]):
        p = p.with_(q_min=(-math.inf, -job["c"]))
    return p


def _base(gamma: float, discrete: bool) -> float:
    """Exact objective when only asset 1 can be traded (σ₁ = 1, η₁ = 0.1)."""
    if discrete:
        return cf.lq_discrete(t1_params(gamma, A_POLICY), N_MAIN)["J"]
    return cf.ac_objective(t1_params(gamma, math.inf))


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _run(job: dict) -> dict:
    if job["solver"] == "ref":
        r = best_floored_schedule(_params(job, A_POLICY), N_MAIN)
        return {**job, "J": r["J"], "success": r["success"],
                "gain": r["J"] - _base(job["gamma"], True)}
    g = seed_everything(job["seed"] + 1000 * job.get("start", 0))
    if job["solver"] == "PINN":
        p = _params(job, math.inf)
        cfg = pinn_cfg(n_iter=budget(job["iters"]), **DOMAINS[job["dom"]])
        r = train_pinn(p, cfg, g)
        tr = integrate_deterministic(r.policy(), ExecModel(p), N_EVAL)
        t = tr.t.numpy()
        q_ref, _ = cf.lq_inventory(t, p)
        J_ref = cf.lq_objective(p)
        extra = {"rel_err_V0": r.value(0.0, p.q0) / J_ref - 1.0,
                 "final_loss": float(np.mean(r.losses[-100:])),
                 "curve": np.asarray(r.losses[::10])}
        base = _base(job["gamma"], False)
    else:
        p = _params(job, A_POLICY)
        r = train_policy(p, policy_cfg(N_MAIN), g)
        tr = evaluate(r.policy(), p, N_MAIN)
        t = tr.t.numpy()
        ref = (cf.lq_discrete(p, N_MAIN) if p.q_min is None
               else best_floored_schedule(p, N_MAIN))
        q_ref, J_ref = ref["q"], ref["J"]
        extra = {"curve": np.asarray(r.objectives[::10]), "min_q2": float(tr.q[:, 0, 1].min())}
        if p.q_min is None:  # distance to the continuous solution, for the record
            q_cont, _ = cf.lq_inventory(t, p.with_(A=math.inf))
            extra["err_q2_sup_cont"] = float(np.max(np.abs(tr.q[:, 0, 1].numpy() - q_cont[:, 1])))
        base = _base(job["gamma"], True)
    q = tr.q[:, 0, :].numpy()  # (n+1, 2)
    J = tr.J.item()
    scale2 = float(np.max(np.abs(q_ref[:, 1])))
    return {
        **job, **extra, "seconds": r.seconds, "J": J,
        "rel_err_J": J / J_ref - 1.0,  # vs the solver's own exact optimum
        "err_q1_sup": float(np.max(np.abs(q[:, 0] - q_ref[:, 0]))),
        "err_q2_sup": float(np.max(np.abs(q[:, 1] - q_ref[:, 1]))),
        "rel_err_q2": float(np.max(np.abs(q[:, 1] - q_ref[:, 1]))) / scale2 if scale2 > 1e-9
        else math.nan,
        "max_abs_q2": float(np.max(np.abs(q[:, 1]))),
        "abs_qT": float(np.max(np.abs(q[-1]))),
        "gain": J - base,
        "gain_exact": J_ref - base,
        "gain_pct": 100.0 * (J - base) / abs(base),
        "gain_exact_pct": 100.0 * (J_ref - base) / abs(base),
        "q_plot": np.stack([np.interp(T_PLOT, t, q[:, i]) for i in range(2)], axis=1),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _jobs() -> list[dict]:
    jobs = []
    for s in SEEDS_ROBUST:
        for rho in T2_RHOS:
            if s in SEEDS or rho == 0.9:
                jobs += [_job("PINN", s, rho), _job("policy", s, rho)]
    for s in SEEDS:
        for dom, it in DOMAIN_STUDY:
            jobs.append(_job("PINN", s, 0.9, dom=dom, iters=it))
        for e in ETA2_GRID:
            jobs += [_job("PINN", s, 0.9, eta2=e), _job("policy", s, 0.9, eta2=e)]
        jobs.append(_job("PINN", s, 0.9, eta2=ETA2_GRID[0], dom="wider"))
        for _, kw in OFFGRID:
            jobs += [_job("PINN", s, **kw), _job("policy", s, **kw)]
        for rho in SHORT_RHOS:
            for c in SHORT_C_POLICY:
                jobs.append(_job("policy", s, rho, c=c))
    for rho in SHORT_RHOS:
        for c in SHORT_C_REF:
            jobs.append({"solver": "ref", "seed": 0, "rho": rho, "eta2": 0.01, "gamma": 0.8,
                         "sigma2": 1.0, "c": float(c)})
    jobs += [{**j, "start": k} for j in jobs if j["solver"] == "PINN"
             for k in range(1, PINN_STARTS)]
    unique = {repr(sorted(j.items())): j for j in jobs}
    return list(unique.values())


def run() -> None:
    jobs = _jobs()
    jobs.sort(key=lambda j: {"policy": 0, "PINN": 1, "ref": 2}[j["solver"]]
              - j.get("iters", 0) / 1e5)
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs, cache="t2")
    base = [j for j in jobs if j["solver"] == "PINN" and "start" not in j]
    for k in range(PINN_STARTS, MAX_STARTS):  # restart the seeds still above LOSS_MAX
        extra = []
        for j in base:
            ts = [r for r in results if all(r.get(a) == v for a, v in j.items())]
            if len(ts) == k and min(r["final_loss"] for r in ts) > LOSS_MAX:
                extra.append({**j, "start": k})
        if not extra:
            break
        print(f"[t2] start {k}: {len(extra)} seeds above the residual threshold", flush=True)
        results += parallel_map(_run, extra, cache="t2")
    _main_outputs(results)
    _sensitivity_outputs(results)
    _d2_outputs(results)
    _training_curves(results)


def trainings(results: list[dict], solver: str, seeds=SEEDS, **kw) -> list[dict]:
    """Every training of `solver` with the canonical parameters `kw` (all starts)."""
    want = _job(solver, 0, **kw)
    want.pop("seed")
    return [r for r in results if r["seed"] in seeds
            and all(r.get(k) == v for k, v in want.items())]


def runs(results: list[dict], solver: str, seeds=SEEDS, **kw) -> list[dict]:
    """One run per seed; for the PINN, the initialisation with the lowest final
    residual (selection without reference)."""
    best: dict[int, dict] = {}
    for r in trainings(results, solver, seeds, **kw):
        if r["seed"] not in best or ("final_loss" in r
                                     and r["final_loss"] < best[r["seed"]]["final_loss"]):
            best[r["seed"]] = r
    return [best[s] for s in sorted(best)]


def _exact_cell(x: float) -> str:
    """An exact gain, three significant digits; a zero gain is computed as ±1e-12
    (round-off): print 0."""
    return "$0$" if abs(x) < 1e-9 else tex_unc(x, digits=3)


def _spurious(r: dict) -> bool:
    """PINN converged to another solution of the HJB: J more than doubled (|q₂| ≈ 10).

    Observable without the closed form: the final residual is then ≥ 1.8·10⁻⁴,
    against ≤ 4.6·10⁻⁵ for every other run of T2.
    """
    return r["rel_err_J"] > 1.0


def _ok(rs: list[dict]) -> list[dict]:
    return [r for r in rs if not _spurious(r)]


def _main_outputs(results: list[dict]) -> None:
    rows, tex = [], []
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.25), sharex=True)
    for c, rho in zip(SERIES, T2_RHOS):
        q_ex, _ = cf.lq_inventory(T_PLOT, t2_params(rho, math.inf))
        for i in range(2):
            axes[i].plot(T_PLOT, q_ex[:, i], color=c, lw=2.2, alpha=0.35)
        for solver in ("PINN", "policy"):
            Q = np.stack([r["q_plot"] for r in runs(results, solver, rho=rho)])
            for i in range(2):
                axes[i].plot(T_PLOT, Q[:, :, i].mean(0), color=c, ls=STYLE[solver]["ls"],
                             lw=1.1)
        for seeds, lab in ((SEEDS, "5"), (SEEDS_ROBUST, "20")):
            if lab == "20" and rho != 0.9:
                continue
            for solver in ("PINN", "policy"):
                rs = runs(results, solver, seeds, rho=rho)
                rows.append({
                    "rho": rho, "seeds": len(rs), "solver": solver,
                    "A": "inf" if solver == "PINN" else A_POLICY,
                    "N": f"RK4 {N_EVAL}" if solver == "PINN" else N_MAIN,
                    "sup|q1-q1*| (own ref)": pm(rs, "err_q1_sup"),
                    "sup|q2-q2*| (own ref)": pm(rs, "err_q2_sup"),
                    "sup|q2-q2*| (continuous)": pm(rs, "err_q2_sup_cont") if solver == "policy"
                    else pm(rs, "err_q2_sup"),
                    "J/J*_own - 1": pm(rs, "rel_err_J"),
                    "rel err V(0,q0)": pm(rs, "rel_err_V0") if solver == "PINN" else "-",
                    "gain [% cost]": pm(rs, "gain_pct"),
                    "exact gain [% cost]": f"{rs[0]['gain_exact_pct']:.4g}",
                    "worst |gain error| [% cost]":
                        f"{max(abs(r['gain_pct'] - r['gain_exact_pct']) for r in rs):.2g}",
                    "|q_T|": pm(rs, "abs_qT"), "time [s]": pm(rs, "seconds")})
                if rho == 0.9 and lab == "5":  # a subset of the 20 seeds: csv only
                    continue
                # fixed units per column; the estimated gain is given by its error (in
                # 10⁻³ point): « 21.0222 ± 0.0006 against 21.0233 » only says that
                gain_err = [{"x": r["gain_pct"] - r["gain_exact_pct"]} for r in rs]
                tex.append([f"{rho:g}" + (" (20 graines)" if lab == "20" else "")
                            if solver == "PINN" else "",
                            "PINN" if solver == "PINN" else "politique",
                            tex_unc(*mean_std(rs, "err_q1_sup"), exp=-3),
                            tex_unc(*mean_std(rs, "err_q2_sup"), exp=-3),
                            tex_unc(*mean_std(rs, "rel_err_J"), exp=-5),
                            _exact_cell(rs[0]["gain_exact_pct"]),
                            tex_unc(*mean_std(gain_err, "x"), exp=-3)])
    for ax, lab in zip(axes, ("$q_{1,t}$ (actif à liquider)", "$q_{2,t}$ (actif de couverture)")):
        ax.set(xlabel="$t$", title=lab)
    h = [plt.Line2D([], [], color=c, lw=1.5, label=f"$\\rho={r:g}$")
         for c, r in zip(SERIES, T2_RHOS)]
    h += [plt.Line2D([], [], color=INK, lw=2.2, alpha=0.35, label="formule fermée"),
          plt.Line2D([], [], color=INK, ls="--", lw=1.1, label="PINN"),
          plt.Line2D([], [], color=INK, ls=":", lw=1.1, label="politique")]
    fig.legend(handles=h, loc="outside upper center", ncol=6, fontsize=7.5)
    save_figure(fig, "t2_inventory")
    save_table(rows, "t2_main")
    save_tex_rows(tex, "t2_main")


def _gain_err(rs: list[dict]) -> list[dict]:
    """Error on the estimated gain, in % of the solver's own exact gain."""
    return [{"e": 100 * (r["gain"] / r["gain_exact"] - 1)} for r in rs]


def _init_row(ts: list[dict]) -> dict:
    """Spurious trainings among all the initialisations, before the selection."""
    return {"spurious trainings (all starts)": f"{sum(map(_spurious, ts))}/{len(ts)}"}


def _sens_row(rs: list[dict]) -> dict:
    ok, bad = _ok(rs), [r for r in rs if _spurious(r)]
    row = {"spurious (J/J* > 2)": f"{len(bad)}/{len(rs)}",
           "sup|q2-q2*| (others)": pm(ok, "err_q2_sup"), "relative (others)": pm(ok, "rel_err_q2"),
           "J/J* - 1 (others)": pm(ok, "rel_err_J"),
           "gain error [% of the gain] (others)": pm(_gain_err(ok), "e"),
           "time [s]": pm(rs, "seconds")}
    if "final_loss" in rs[0]:
        row["max final loss (others)"] = max(r["final_loss"] for r in ok)
        row["min final loss (spurious)"] = min((r["final_loss"] for r in bad), default=math.nan)
    return row


def _sens_tex(rs: list[dict]) -> list[str]:
    """Statistics over the non-spurious seeds; † marks a cell with spurious seeds.

    When most seeds are spurious, a mean ± std over the one or two others means
    nothing: the cell gives the count only.
    """
    ok = _ok(rs)
    n_bad = len(rs) - len(ok)
    if 2 * len(ok) < len(rs):
        return [f"\\multicolumn{{2}}{{c}}{{{n_bad} graines fausses sur {len(rs)}}}"]
    # fixed units per column: hedge error in %, gain error in 10⁻² % of the gain (the
    # error on J is the gain error times gain/J*: not repeated)
    cells = [tex_unc(*mean_std([{"x": 100 * r["rel_err_q2"]} for r in ok], "x"), exp=0),
             tex_unc(*mean_std(_gain_err(ok), "e"), exp=-2)]
    if n_bad:
        cells[0] += r"\rlap{$^\dagger$}"
    return cells


def _sensitivity_outputs(results: list[dict]) -> None:
    """ρ = 0.9: PINN domain × iterations, then cost of the hedge η₂ (both solvers)."""
    # LaTeX: one table, three blocks with the same columns (η₂, joint variation, domain)
    def head(text: str) -> list[list[str]]:
        return [[r"\midrule"], [f"\\multicolumn{{6}}{{@{{}}l}}{{{text}}} \\\\"]]

    dom_rows, dom_tex = [], []
    for dom, it in DOMAIN_STUDY:
        rs = runs(results, "PINN", rho=0.9, dom=dom, iters=it)
        dom_rows.append({"study": "domain", "domain": dom, "iterations": it, **_sens_row(rs),
                         **_init_row(trainings(results, "PINN", rho=0.9, dom=dom, iters=it))})
        if it != PINN_ITERS_T2 or dom == "wider":  # report: T1's domain against ours; csv: all
            continue
        lo = DOMAINS[dom]["q_range"][0]
        dom_tex.append([f"$[{lo:g},1.25]^2$, ${DOMAINS[dom]['pilot_noise']:g}$",
                        "", *_sens_tex(rs), "", ""])
    save_table(dom_rows, "t2_domain")

    rows, tex = [], []
    for e in ETA2_GRID:
        in_report = e in ETA2_REPORT  # the intermediate costs only interpolate: csv only
        cells = [f"$\\eta_2={e:g}$",
                 _exact_cell(runs(results, 'PINN', rho=0.9, eta2=e)[0]['gain_exact_pct'])]
        for solver in ("PINN", "policy"):
            rs = runs(results, solver, rho=0.9, eta2=e)
            rows.append({"eta2": e, "solver": solver, **_sens_row(rs),
                         **_init_row(trainings(results, solver, rho=0.9, eta2=e))})
            cells += _sens_tex(rs)
        if in_report:
            tex.append(cells)
    rs = runs(results, "PINN", rho=0.9, eta2=ETA2_GRID[0], dom="wider")
    rows.append({"eta2": ETA2_GRID[0], "solver": "PINN, wider domain", **_sens_row(rs),
                 **_init_row(trainings(results, "PINN", rho=0.9, eta2=ETA2_GRID[0],
                                       dom="wider"))})
    lo = DOMAINS["wider"]["q_range"][0]
    tex.insert(1, [f"$\\eta_2={ETA2_GRID[0]:g}$, $[{lo:g},1.25]^2$", "", *_sens_tex(rs),
                   "", ""])  # right under the same η₂ on the main domain
    save_table(rows, "t2_eta2")
    save_tex_rows(
        head(r"\emph{Coût de la couverture} ($\rho=0.9$)")[1:] + tex
        + head(r"\emph{Corrélation ou aversion au risque faibles}") + _offgrid_outputs(results)
        + head(r"\emph{PINN : domaine de $q/q_0$ et écart-type de la bande pilote}"
               r" ($\rho=0.9$, $\eta_2=0.01$)") + dom_tex,
        "t2_sens")
    # slope of the PINN hedge error in η₂ (log-log least squares over seeds)
    x, y = [], []
    for e in ETA2_GRID:
        for r in _ok(runs(results, "PINN", rho=0.9, eta2=e)):
            x.append(math.log(e))
            y.append(math.log(r["err_q2_sup"]))
    slope = np.polyfit(x, y, 1)[0] if len(set(x)) > 1 else math.nan
    save_table([{"fit": "log sup|q2 - q2*| vs log eta2, PINN, rho = 0.9, spurious runs excluded",
                 "slope": slope}],
               "t2_eta2_slope")


def _offgrid_outputs(results: list[dict]) -> list[list[str]]:
    rows, tex = [], []
    for label, kw in OFFGRID:
        rp, rq = runs(results, "PINN", **kw), runs(results, "policy", **kw)
        par = ", ".join(f"{k}={v:g}" for k, v in kw.items())
        rows.append({"point": label, "params": par,
                     "exact gain [% cost]": rp[0]["gain_exact_pct"],
                     "PINN spurious (J/J* > 2)": f"{len(rp) - len(_ok(rp))}/{len(rp)}",
                     "PINN gain [% cost] (others)": pm(_ok(rp), "gain_pct"),
                     "policy gain [% cost]": pm(rq, "gain_pct"),
                     "policy exact (discrete)": rq[0]["gain_exact_pct"],
                     "PINN gain error [% of gain] (others)": pm(_gain_err(_ok(rp)), "e"),
                     "policy gain error [% of gain]": pm(_gain_err(rq), "e"),
                     "PINN sup|q2-q2*| (others)": pm(_ok(rp), "err_q2_sup"),
                     "policy sup|q2-q2*|": pm(rq, "err_q2_sup"),
                     "max|q2*|": float(np.max(np.abs(cf.lq_inventory(
                         T_PLOT, _params(_job('PINN', 0, **kw), math.inf))[0][:, 1])))})
        if label not in OFFGRID_REPORT:  # η₂ = 1 is in the η₂ block; the joint variations: csv only
            continue
        pretty = {"rho": r"\rho", "eta2": r"\eta_2", "gamma": r"\gamma", "sigma2": r"\sigma_2"}
        tex.append(["$" + ",\\,".join(f"{pretty[k]}={v:g}" for k, v in kw.items()) + "$",
                    _exact_cell(rp[0]["gain_exact_pct"]), *_sens_tex(rp), *_sens_tex(rq)])
    save_table(rows, "t2_offgrid")
    return tex


def _gain_pct(rho: float, eta2: float, gamma: float = 0.8, sigma2: float = 1.0) -> float:
    p = _params(dict(rho=rho, eta2=eta2, gamma=gamma, sigma2=sigma2, c=math.inf), math.inf)
    base = cf.ac_objective(t1_params(gamma, math.inf))
    return 100.0 * (cf.lq_objective(p) - base) / abs(base)


def _d2_outputs(results: list[dict]) -> None:
    """Closed form + short-sale limit: hedge ratio, gain map, gain(c)."""
    fig, axes = plt.subplots(1, 3, figsize=figsize(1.0, 0.29),
                             gridspec_kw=dict(width_ratios=(1, 1.25, 1)))
    # (a) hedge ratio, ρ = 0.9, for several costs of the hedge
    t = np.linspace(0.0, 0.995, 400)
    cmap = plt.get_cmap(SEQ_CMAP)
    e2s = (1e-4, 1e-3, 1e-2, 1e-1)
    hedge_rows = []
    for k, e2 in enumerate(e2s):
        p = _params(dict(rho=0.9, eta2=e2, gamma=0.8, sigma2=1.0, c=math.inf), math.inf)
        q, _ = cf.lq_inventory(t, p)
        axes[0].plot(t, q[:, 1] / q[:, 0], color=cmap(0.35 + 0.6 * k / (len(e2s) - 1)), lw=1.4,
                     label=f"${e2:g}$")
    for rho in (0.5, 0.9):
        for e2 in (1e-4, 1e-2):
            p = _params(dict(rho=rho, eta2=e2, gamma=0.8, sigma2=1.0, c=math.inf), math.inf)
            tt = np.array([0.999])
            q, _ = cf.lq_inventory(np.linspace(0, 1, 4001), p)
            qe, _ = cf.lq_inventory(tt, p)
            k_modes, _ = cf.lq_modes(p)
            hedge_rows.append({"rho": rho, "eta2": e2, "q2/q1 at t=0.999": qe[0, 1] / qe[0, 0],
                               "min q2": q[:, 1].min(),
                               "argmin t": float(np.linspace(0, 1, 4001)[q[:, 1].argmin()]),
                               "slow mode k1": float(np.min(k_modes)),
                               "k sqrt(1-rho^2)": t1_params(0.8).k * math.sqrt(1 - rho**2)})
    axes[0].axhline(-0.9, color=INK, ls=":", lw=0.9)
    axes[0].text(0.02, -0.86, r"$-\rho\sigma_1/\sigma_2$", fontsize=7)
    axes[0].set(xlabel="$t$", ylabel="$q_2/q_1$", title=r"Ratio de couverture, $\rho=0.9$",
                ylim=(-1.0, 0.02))
    # short labels under a title: the legend stays above the slowest curve (≈ -0.45)
    axes[0].legend(fontsize=6.5, loc="upper right", title=r"$\eta_2/\sigma_2^2$",
                   title_fontsize=6.5)
    save_table(hedge_rows, "t2_hedge")
    # (b) gain map over (ρ, η₂/σ₂²); σ₂ only enters through η₂/σ₂²
    rhos = np.linspace(0.0, 0.99, 67)
    ratios = np.logspace(-3, 1, 61)
    G = np.array([[_gain_pct(r, e) for r in rhos] for e in ratios])
    axes[1].set_yscale("log")  # before clabel: the inline gaps are cut in display space
    im = axes[1].pcolormesh(rhos, ratios, np.clip(G, 0.1, 100), norm=LogNorm(0.1, 100),
                            cmap=SEQ_CMAP, shading="auto", rasterized=True)
    cs = axes[1].contour(rhos, ratios, G, levels=[1, 5, 20], colors=INK, linewidths=0.8)
    # labels placed away from the T2 points (the 20 % line passes through ρ = 0.9)
    axes[1].clabel(cs, fmt="%g %%", fontsize=6.5,
                   manual=[(0.2, 0.01), (0.43, 0.003), (0.8, 0.003)])
    for rho in T2_RHOS:
        axes[1].plot(rho, 0.01, "o", color=SERIES[1], ms=4)
    axes[1].set(yscale="log", xlabel=r"$\rho$", ylabel=r"$\eta_2/\sigma_2^2$",
                title=r"Gain (% du coût), $\gamma=0.8$")
    fig.colorbar(im, ax=axes[1], pad=0.02, fraction=0.06)
    # σ₂ collapse, exact: the gain at (σ₂, η₂ = r σ₂²) is the same for all σ₂
    sig_rows = [{"sigma2": s, "eta2": 0.01 * s**2, "rho": 0.9, "gain [% cost]": _gain_pct(0.9, 0.01 * s**2, sigma2=s),
                 "min q2": float(cf.lq_inventory(np.linspace(0, 1, 2001), _params(
                     dict(rho=0.9, eta2=0.01 * s**2, gamma=0.8, sigma2=s, c=math.inf),
                     math.inf))[0][:, 1].min())} for s in (0.5, 1.0, 2.0)]
    save_table(sig_rows, "t2_sigma")
    # (c) short-sale limit q₂ ≥ −c (discrete problem A = 10³, N = 200)
    rows, tex = [], []
    for col, rho in zip((SERIES[0], SERIES[1]), SHORT_RHOS):
        refs = sorted((r for r in results if r["solver"] == "ref" and r["rho"] == rho),
                      key=lambda r: r["c"])
        base = _base(0.8, True)
        cs_ = np.array([r["c"] for r in refs])
        g = np.array([100 * r["gain"] / abs(base) for r in refs])
        axes[2].plot(cs_, g, color=col, lw=1.4, label=f"exact, $\\rho={rho:g}$")
        g_inf = runs(results, "policy", rho=rho)[0]["gain_exact_pct"]
        axes[2].axhline(g_inf, color=col, ls=":", lw=0.8)
        for c in SHORT_C_POLICY:
            rs = runs(results, "policy", rho=rho, c=c)
            m, s = mean_std(rs, "gain_pct")
            axes[2].errorbar(c, m, yerr=s, color=col, marker="^", ms=4, capsize=2, lw=1,
                             label="politique" if (c, rho) == (SHORT_C_POLICY[0], SHORT_RHOS[0])
                             else None)
            rows.append({"rho": rho, "c": c, "exact gain [% cost]": rs[0]["gain_exact_pct"],
                         "policy gain [% cost]": pm(rs, "gain_pct"),
                         "share of the unconstrained gain": rs[0]["gain_exact"] / (
                             g_inf / 100 * abs(base)),
                         "policy sup|q-q*|": pm(rs, "err_q2_sup"),
                         "policy min q2": pm(rs, "min_q2"),
                         "J/J* - 1": pm(rs, "rel_err_J")})
            tex.append([f"{rho:g}" if c == SHORT_C_POLICY[0] else "", f"{c:g}",
                        _exact_cell(rs[0]["gain_exact_pct"]), tex_unc(m, s),
                        tex_unc(*mean_std(rs, "rel_err_J"))])
        rows.append({"rho": rho, "c": "inf", "exact gain [% cost]": g_inf})
        if not all(r["success"] for r in refs):
            print(f"[t2] warning: a floored reference did not converge at rho = {rho}")
    axes[2].set(xlabel="limite de vente à découvert $c$", ylabel="gain (% du coût)",
                title=r"Contrainte $q_2\geq-c$")
    axes[2].legend(fontsize=6.5, loc="center right")  # between the two plateaus
    save_figure(fig, "t2_d2")
    save_table(rows, "t2_short")
    save_tex_rows(tex, "t2_short")
    grid = [{"rho": r, "eta2": e, "gamma": g, "gain_pct": _gain_pct(r, e, g)}
            for r in (0.2, 0.5, 0.9) for e in (0.001, 0.01, 0.1, 1.0) for g in (0.05, 0.8, 5.0)]
    save_table(grid, "t2_gain_grid")


def _training_curves(results: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=figsize(1.0, 0.3))
    for c, rho in zip(SERIES, T2_RHOS):
        rs = runs(results, "PINN", rho=rho)
        C = np.stack([r["curve"] for r in rs])
        it = np.arange(C.shape[1]) * 10
        axes[0].semilogy(it, np.median(C, 0), color=c, label=f"$\\rho={rho:g}$")
        axes[0].fill_between(it, C.min(0), C.max(0), color=c, alpha=0.2, lw=0)
        rs = runs(results, "policy", rho=rho)
        J_N = cf.lq_discrete(t2_params(rho, A_POLICY), N_MAIN)["J"]
        C = np.stack([np.abs(r["curve"] / J_N - 1.0) for r in rs]) + 1e-16
        it = np.arange(C.shape[1]) * 10
        axes[1].semilogy(it, np.median(C, 0), color=c, label=f"$\\rho={rho:g}$")
        axes[1].fill_between(it, C.min(0), C.max(0), color=c, alpha=0.2, lw=0)
    axes[0].set(xlabel="itération", ylabel="résidu HJB normalisé (MSE)", title="PINN")
    axes[1].set(xlabel="itération", ylabel=r"$|J/J^*_N-1|$", title="Politique")
    axes[0].legend(fontsize=7)
    save_figure(fig, "t2_training")
