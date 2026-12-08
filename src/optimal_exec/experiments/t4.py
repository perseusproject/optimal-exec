"""T4 — cross impact and price manipulation, d = 2.

q₀ = 0, γ = 0.01, η = (0.1, 0.1), Σ = I, |qᵢ| ≤ 1, Γ = (1 2; 0 1), and its
symmetric part (1 1; 1 1) for (b).

Reference: `deterministic.best_round_trip`, the best deterministic path in the
box (L-BFGS-B with exact bounds, several starts). The problem is deterministic
(q₀ = 0, J has no noise), so this is the optimum up to local optima.

Solvers:
* policy network, A = 10³, N = 200, position projected on the box. Trained
  from initial positions spread over the box (64 paths) for 2/3 of the
  iterations, then fine-tuned from q₀ = 0. Trained from q₀ = 0 only, it stays
  at the stationary point q ≡ 0 (ablation, reported as a failure).
* PINN, A = ∞, HJB posed on the box with the state-constraint condition on
  its faces (`PINNConfig.state_constraint`): collocation in the box, 20 % of
  the points on the faces, where the sup of the Hamiltonian runs over inward
  speeds only. Each seed trains PINN_STARTS initialisations and keeps the one
  with the lowest final loss (like the multi-start of the reference): one
  training in ten converges to a spurious solution, with a 4× higher loss.
  Its feedback is simulated with the projection (N = 2000).

Validation of the PINN beyond J: value V_θ(0, q) and J from 16 starts at
|q| = 0.3 (references by L-BFGS-B), residual of the constrained HJB on a grid
of the box, and distance of the loop to the reference loop. The problem is
invariant under 90° rotations (η₁ = η₂, Σ = I, square box; the antisymmetric
part of Γ is rotation invariant and the symmetric part integrates to 0 on a
round trip), so there are 4 optimal loops: each loop is compared with the
closest rotation of the reference.

Studies (each over ≥ 5 seeds):
* treatment of the constraint (10 seeds, one initialisation): penalty
  −κΣ(|qᵢ| − 1)₊² (κ = 100) on [−1.5, 1.5]² (first version) or [−1.1, 1.1]²;
  box without the face condition (control); box with it;
* sensitivity of the PINN (width, depth, batch, iterations, share of face points);
* 20 seeds for both solvers.

D4 material: J*(b) = b² J*(1) for the bound b (homogeneity, φ = 1, q₀ = 0);
training of the policy without the constraint (J → ∞); profit as a function of
the antisymmetric part ε of Γ = Γₛ + εK, K = (0 1; −1 0): a loop is profitable
only if ε > 2πη/T (isoperimetric bound), checked with the policy network.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from ..config import SEEDS, T4_CIRCLE_J, t4_params
from ..deterministic import best_round_trip
from ..model import ExecModel, simulate
from ..pinn import hjb_residual, train_pinn
from ..policy import evaluate, train_policy
from ..utils import (GREY, INK, SERIES, STYLE, budget, figsize, parallel_map, save_figure,
                     save_table, seed_everything)
from ._common import (SEEDS_ROBUST, mean_std, pinn_cfg, pm, policy_cfg, save_tex_rows, select,
                      tex_seconds, tex_unc)

A_POLICY_T4 = 1e3
N_POLICY = 200
N_EVAL_PINN = 2000
KAPPA = 100.0
PINN_ITERS_T4 = 20_000
PINN_STARTS = 2
SEEDS_CMP = tuple(range(10))  # comparison of the constraint treatments
BOUNDS = (0.25, 0.5, 1.0, 2.0, 4.0)
POLICY_KW = dict(q0_spread=1.0, n_paths=64, spread_fraction=2 / 3)
FREE_ITERS = 1500  # unconstrained policy: diverges, no need for more
RING = 0.3 * np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)], 1)
EPS_GRID = tuple(round(float(e), 2) for e in np.arange(0.0, 1.501, 0.05))
ETA_GRID = (0.05, 0.1, 0.2)
EPS_POLICY = (0.5, 0.8)  # below / above the threshold 2πη/T ≈ 0.63 (η = 0.1)
ROT = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotation by 90°

PINN_CFGS = {  # treatment of the position constraint |qᵢ| ≤ 1
    "penalty 1.5": dict(box_penalty=KAPPA, q_range=(-1.5, 1.5)),
    "penalty 1.1": dict(box_penalty=KAPPA, q_range=(-1.1, 1.1)),
    "box, no BC": dict(state_constraint=True, face_condition=False),
    "box + BC": dict(state_constraint=True),
}
CFG_LABELS = {
    "penalty 1.5": r"pénalité, $q\in[-1.5,1.5]^2$",
    "penalty 1.1": r"pénalité, $q\in[-1.1,1.1]^2$",
    "box, no BC": r"boîte, sans condition au bord",
    "box + BC": r"boîte + condition au bord",
}
VARIANTS = {  # sensitivity of the main PINN ("" = main settings)
    "": {}, "width=32": dict(width=32), "width=128": dict(width=128),
    "depth=2": dict(depth=2), "depth=4": dict(depth=4),
    "batch=256": dict(batch=256), "batch=4096": dict(batch=4096),
    "iters=10000": dict(n_iter=10_000), "iters=40000": dict(n_iter=40_000),
    "faces=0.05": dict(frac_boundary=0.05), "faces=0.5": dict(frac_boundary=0.5),
}
VARIANT_LABELS = {
    "": "réglage principal", "width=32": "largeur 32", "width=128": "largeur 128",
    "depth=2": "2 couches", "depth=4": "4 couches", "batch=256": "lots de 256",
    "batch=4096": "lots de 4096", "iters=10000": r"$10^4$ itérations",
    "iters=40000": r"$4\cdot10^4$ itérations", "faces=0.05": r"5\,\% des points sur les faces",
    "faces=0.5": r"50\,\% sur les faces",
}


def gamma_eps(eps: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Γ = Γₛ + εK with Γₛ = (1 1; 1 1), K = (0 1; −1 0); ε = 1 is the subject's Γ."""
    return ((1.0, 1.0 + eps), (1.0 - eps, 1.0))


def _gamma_name(sym: bool) -> str:
    return "symmetric (1 1; 1 1)" if sym else "(1 2; 0 1)"


# --------------------------------------------------------------------------- #
# Workers
# --------------------------------------------------------------------------- #


def _residuals(net) -> dict:
    """|normalised residual| of the HJB with the face condition on a 41² grid of
    the closed box (the penalty vanishes in the box: same equation for all)."""
    g = np.linspace(-1.0, 1.0, 41)
    Q1, Q2 = np.meshgrid(g, g, indexing="ij")
    q = torch.tensor(np.stack([Q1.ravel(), Q2.ravel()], 1))
    sup, rad = np.maximum(np.abs(Q1), np.abs(Q2)), np.hypot(Q1, Q2)
    old = net.face_condition
    net.face_condition = True
    out = {"origin": [], "interior": [], "faces": []}
    try:
        for t in (0.1, 0.5, 0.9):
            tt = torch.full((q.shape[0], 1), t, dtype=torch.float64)
            res = hjb_residual(net, tt, q.clone(), None).detach().abs().numpy().reshape(41, 41)
            out["origin"].append(res[rad < 0.2].mean())
            out["interior"].append(res[(rad >= 0.2) & (sup < 0.9)].mean())
            out["faces"].append(res[sup == 1.0].mean())
    finally:
        net.face_condition = old
    return {k: float(np.mean(v)) for k, v in out.items()}


def _pinn(job: dict) -> dict:
    p = t4_params(symmetric=job["sym"], A=math.inf)
    over = {**PINN_CFGS[job["cfg"]], **VARIANTS[job.get("var", "")]}
    over["n_iter"] = budget(over.get("n_iter", PINN_ITERS_T4))
    r = train_pinn(p, pinn_cfg(frac_pilot=0.0, **over),
                   seed_everything(job["seed"] + 1000 * job["start"]))
    m, pol = ExecModel(p), r.policy()
    with torch.no_grad():
        tr = simulate(pol, m, N_EVAL_PINN, 1)
        ring = simulate(pol, m, N_EVAL_PINN, len(RING), q_init=torch.tensor(RING),
                        keep_paths=False)
        V_ring = r.net(torch.zeros(len(RING), 1), torch.tensor(RING)).numpy()
    q = tr.q[:, 0, :].numpy()
    return {**job, "seconds": r.seconds, "J": tr.J.item(), "q": q, "t": tr.t.numpy(),
            "V00": r.value(0.0, [0.0, 0.0]),
            "v00": pol(torch.zeros(1, 1), torch.zeros(1, 2), None).numpy()[0],
            "J_ring": ring.J.numpy(), "V_ring": V_ring,
            "max_abs_q": float(np.abs(q).max()),
            "abs_qT": max(float(np.abs(q[-1]).max()), float(ring.q[-1].abs().max())),
            "final_loss": float(np.mean(r.losses[-200:])), "res": _residuals(r.net),
            "curve": np.asarray(r.losses[::10])}


def _policy(job: dict) -> dict:
    kind, sym, seed = job["kind"], job.get("sym", False), job["seed"]
    g = seed_everything(seed)
    if kind == "free":  # no position constraint: the objective is unbounded
        p = t4_params(symmetric=False, A=A_POLICY_T4, q_bound=None)
        r = train_policy(p, policy_cfg(N_POLICY, **{**POLICY_KW, "n_iter": budget(FREE_ITERS),
                                                    "q_scale": 1.0}), g)
        return {**job, "seconds": r.seconds, "curve": np.asarray(r.objectives)}
    p = t4_params(symmetric=sym, A=A_POLICY_T4)
    if "eps" in job:
        p = p.with_(Gamma=gamma_eps(job["eps"]))
    kw = POLICY_KW if kind == "policy" else {}
    r = train_policy(p, policy_cfg(N_POLICY, **kw), g)
    tr = evaluate(r.policy(), p, N_POLICY)
    q = tr.q[:, 0, :].numpy()
    return {**job, "seconds": r.seconds, "J": tr.J.item(), "q": q, "t": tr.t.numpy(),
            "max_abs_q": float(np.abs(q).max()), "abs_qT": float(np.abs(q[-1]).max()),
            "curve": np.asarray(r.objectives[::10])}


def _ref_job(job: dict) -> dict:
    """Best deterministic round trip (L-BFGS-B, `starts` starting paths)."""
    p = t4_params(symmetric=job.get("sym", False), A=job["A"], q_bound=job.get("b", 1.0))
    if "eps" in job:
        p = p.with_(Gamma=gamma_eps(job["eps"]), eta=(job["eta"], job["eta"]))
    if "q0" in job:
        p = p.with_(q0=tuple(job["q0"]))
    r = best_round_trip(p, job["N"], n_starts=job["starts"])
    return {**job, "J": r["J"], "q": r["q"], "t": r["t"], "v": r["v"], "success": r["success"]}


def _run(job: dict) -> dict:
    if job["kind"] == "pinn":
        return _pinn(job)
    if job["kind"] == "ref":
        return _ref_job(job)
    return _policy(job)


def _cost(job: dict) -> float:
    """Rough cost, to start the longest jobs first."""
    if job["kind"] == "ref":
        return 3.0 if job["N"] > 1000 else 0.1
    if job["kind"] == "pinn":
        v = job.get("var", "")
        return 3.0 if v == "batch=4096" else 2.0 if v == "iters=40000" else 1.0
    return 3.0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def _ref_jobs() -> list[dict]:
    jobs = []
    for sym in (False, True):
        jobs.append({"kind": "ref", "sym": sym, "A": A_POLICY_T4, "N": N_POLICY, "starts": 8})
        jobs.append({"kind": "ref", "sym": sym, "A": math.inf, "N": N_EVAL_PINN, "starts": 4})
    for i in range(8):  # J*(−q₀) = J*(q₀)
        jobs.append({"kind": "ref", "A": math.inf, "N": N_EVAL_PINN, "starts": 8,
                     "q0": [round(float(x), 12) for x in RING[i]]})
    for b in BOUNDS:
        jobs.append({"kind": "ref", "A": A_POLICY_T4, "N": N_POLICY, "starts": 8, "b": b})
    for eta in ETA_GRID:
        for eps in EPS_GRID:
            jobs.append({"kind": "ref", "A": A_POLICY_T4, "N": N_POLICY, "starts": 8,
                         "eps": eps, "eta": eta})
    return jobs


def _pinn_jobs() -> list[dict]:
    jobs = []
    for start in range(PINN_STARTS):
        for s in SEEDS_ROBUST:
            jobs.append({"kind": "pinn", "sym": False, "cfg": "box + BC", "seed": s, "start": start})
        for s in SEEDS:
            jobs.append({"kind": "pinn", "sym": True, "cfg": "box + BC", "seed": s, "start": start})
            for var in VARIANTS:
                if var:
                    jobs.append({"kind": "pinn", "sym": False, "cfg": "box + BC", "var": var,
                                 "seed": s, "start": start})
    for cfg in ("penalty 1.5", "penalty 1.1", "box, no BC"):
        for s in SEEDS_CMP:
            jobs.append({"kind": "pinn", "sym": False, "cfg": cfg, "seed": s, "start": 0})
    for s in SEEDS:
        jobs.append({"kind": "pinn", "sym": True, "cfg": "penalty 1.5", "seed": s, "start": 0})
    return jobs


def _policy_jobs() -> list[dict]:
    jobs = [{"kind": "policy", "sym": False, "seed": s} for s in SEEDS_ROBUST]
    for s in SEEDS:
        jobs.append({"kind": "policy", "sym": True, "seed": s})
        jobs.append({"kind": "policy_no_spread", "sym": False, "seed": s})
        jobs.append({"kind": "free", "seed": s})
        for eps in EPS_POLICY:
            jobs.append({"kind": "policy", "sym": False, "eps": eps, "seed": s})
    return jobs


def run() -> None:
    jobs = _ref_jobs() + _pinn_jobs() + _policy_jobs()
    jobs.sort(key=lambda j: -_cost(j))
    torch.set_num_threads(1)
    results = parallel_map(_run, jobs, cache="t4")
    refs = [r for r in results if r["kind"] == "ref"]
    res = [r for r in results if r["kind"] != "ref"]
    _main_table(res, refs)
    _constraint_table(res, refs)
    _sensitivity_table(res, refs)
    _decomposition(refs)
    _loop_figure(res, refs)
    _d4(res, refs)


# --------------------------------------------------------------------------- #
# Selections and metrics
# --------------------------------------------------------------------------- #


def _find_ref(refs: list[dict], **where) -> dict:
    """The unique reference matching `where` (keys absent from `where` must be absent)."""
    keys = ("sym", "A", "N", "q0", "b", "eps", "eta")
    out = [r for r in refs if all(r.get(k) == where.get(k) for k in keys)]
    if len(out) != 1:
        raise LookupError(f"{len(out)} references for {where}")
    return out[0]


def _ring_refs(refs: list[dict]) -> np.ndarray:
    base = [_find_ref(refs, A=math.inf, N=N_EVAL_PINN, q0=[round(float(x), 12) for x in RING[i]])["J"]
            for i in range(8)]
    return np.array(base + base)


def pinn_runs(results: list[dict], cfg: str = "box + BC", var: str = "", sym: bool = False,
              seeds=SEEDS, starts: int = PINN_STARTS) -> list[dict]:
    """One run per seed: among the first `starts` initialisations, the one with
    the lowest final loss (no reference involved)."""
    best: dict[int, dict] = {}
    for r in results:
        if (r["kind"] == "pinn" and r["cfg"] == cfg and r.get("var", "") == var
                and r["sym"] == sym and r["seed"] in seeds and r["start"] < starts):
            if r["seed"] not in best or r["final_loss"] < best[r["seed"]]["final_loss"]:
                best[r["seed"]] = r
    return [best[s] for s in sorted(best)]


def _policy_runs(results: list[dict], seeds=SEEDS, **where) -> list[dict]:
    rs = [r for r in select(results, **where) if r["seed"] in seeds and "eps" not in r]
    return sorted(rs, key=lambda r: r["seed"])


def _spurious(r: dict, J_ref: float) -> bool:
    return abs(r["V00"] / J_ref - 1.0) > 0.5


def _align(q: np.ndarray, q_ref: np.ndarray) -> tuple[np.ndarray, int]:
    """Rotate q by −k·90° onto the closest rotation of the reference loop."""
    d = [np.abs(q - q_ref @ np.linalg.matrix_power(ROT, k).T).max() for k in range(4)]
    k = int(np.argmin(d))
    return q @ np.linalg.matrix_power(ROT, k), k


def _loop_metrics(r: dict, ref: dict) -> dict:
    """Shape (Hausdorff) and speed distances to the reference loop, after rotation."""
    q, k = _align(r["q"], ref["q"])
    a, b = q[::4], ref["q"][::4]
    D = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    h = r["t"][1] - r["t"][0]
    v = np.linalg.norm(np.diff(r["q"], axis=0), axis=1) / h
    v_ref = np.linalg.norm(ref["v"], axis=1)
    return {"hausdorff": float(max(D.min(0).max(), D.min(1).max())),
            "err_speed": float(np.abs(v - v_ref).max() / v_ref.max()), "rotation": 90 * k}


def _with_metrics(rs: list[dict], ref: dict, ring: np.ndarray | None = None) -> list[dict]:
    out = []
    for r in rs:
        x = {**r, **_loop_metrics(r, ref), "ratio": r["J"] / ref["J"]}
        if ring is not None:
            x["ring_J"] = float(np.mean(r["J_ring"] / ring))
            x["ring_V"] = float(np.mean(np.abs(r["V_ring"] / ring - 1.0)))
            x["rel_V00"] = r["V00"] / ref["J"] - 1.0
            x["res_interior"] = r["res"]["interior"]
            x["res_faces"] = r["res"]["faces"]
            x["speed00"] = float(np.hypot(*r["v00"]))
        out.append(x)
    return out


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #


def _main_table(res: list[dict], refs: list[dict]) -> None:
    ref_pol = _find_ref(refs, sym=False, A=A_POLICY_T4, N=N_POLICY)
    ref_pinn = _find_ref(refs, sym=False, A=math.inf, N=N_EVAL_PINN)
    ring = _ring_refs(refs)
    pol = _with_metrics(_policy_runs(res, kind="policy", sym=False), ref_pol)
    pinn = _with_metrics(pinn_runs(res), ref_pinn, ring)
    pol20 = _with_metrics(_policy_runs(res, SEEDS_ROBUST, kind="policy", sym=False), ref_pol)
    pinn20 = _with_metrics(pinn_runs(res, seeds=SEEDS_ROBUST), ref_pinn, ring)
    nosp = _policy_runs(res, kind="policy_no_spread", sym=False)
    pol_s = _policy_runs(res, kind="policy", sym=True)
    pinn_s = pinn_runs(res, sym=True)
    rows = []
    for label, rs, ref in (("policy (A=1e3, N=200)", pol, ref_pol),
                           ("PINN (A=inf, N=2000)", pinn, ref_pinn),
                           ("policy, 20 seeds", pol20, ref_pol),
                           ("PINN, 20 seeds", pinn20, ref_pinn)):
        rows.append({"Gamma": _gamma_name(False), "solver": label, "J": pm(rs, "J"),
                     "J ref": ref["J"], "J/J ref": pm(rs, "ratio"),
                     "J / J circle": f"{mean_std(rs, 'J')[0] / T4_CIRCLE_J:.3f}",
                     "Hausdorff to ref loop": pm(rs, "hausdorff"),
                     "speed error": pm(rs, "err_speed"),
                     "rotations": " ".join(str(r["rotation"]) for r in rs),
                     "min J/J ref": f"{min(r['ratio'] for r in rs):.4f}",
                     "V00/J*-1": pm(rs, "rel_V00") if "rel_V00" in rs[0] else "-",
                     "max |q|": pm(rs, "max_abs_q"), "|q_T|": pm(rs, "abs_qT"),
                     "time [s]": pm(rs, "seconds")})
    for label, rs in (("policy, trained from q0 = 0 only", nosp),
                      ("policy, symmetric Gamma", pol_s), ("PINN, symmetric Gamma", pinn_s)):
        rows.append({"Gamma": "-", "solver": label, "J": pm(rs, "J"), "J ref": "-",
                     "J/J ref": "-", "J / J circle": "-", "Hausdorff to ref loop": "-",
                     "speed error": "-", "rotations": "-", "min J/J ref": "-",
                     "V00/J*-1": pm(rs, "V00") if "V00" in rs[0] else "-",
                     "max |q|": pm(rs, "max_abs_q"), "|q_T|": pm(rs, "abs_qT"),
                     "time [s]": pm(rs, "seconds")})
    save_table(rows, "t4_main")

    def ms(rs, k):
        return tex_unc(*mean_std(rs, k))

    ref_s = _find_ref(refs, sym=True, A=A_POLICY_T4, N=N_POLICY)
    tex = [
        [r"\multirow{4}{*}{$\begin{psmallmatrix}1&2\\0&1\end{psmallmatrix}$}",
         r"référence ($10^3$, 200)", tex_unc(ref_pol["J"], digits=5), "$1$", "--", "--", "--"],
        ["", r"politique ($10^3$, 200)", ms(pol, "J"), ms(pol, "ratio"), ms(pol, "hausdorff"),
         ms(pol, "err_speed"), tex_seconds(pol)],
        ["", r"PINN ($\infty$, 2000)", ms(pinn, "J"), ms(pinn, "ratio"), ms(pinn, "hausdorff"),
         ms(pinn, "err_speed"), tex_seconds(pinn)],
        ["", r"politique, sans dispersion de $q_0$", ms(nosp, "J"),
         ms([{"x": r["J"] / ref_pol["J"]} for r in nosp], "x"), "--", "--", tex_seconds(nosp)],
        [r"\midrule"],
        [r"\multirow{3}{*}{$\begin{psmallmatrix}1&1\\1&1\end{psmallmatrix}$}",
         # the optimum is q ≡ 0, J* = 0: the computed ±1e-13 is round-off
         "référence", "$0$" if abs(ref_s["J"]) < 1e-10 else tex_unc(ref_s["J"]),
         "--", "--", "--", "--"],
        ["", "politique", ms(pol_s, "J"), "--", "--", "--", tex_seconds(pol_s)],
        ["", "PINN", ms(pinn_s, "J"), "--", "--", "--", tex_seconds(pinn_s)],
    ]
    save_tex_rows(tex, "t4_main")


def _constraint_table(res: list[dict], refs: list[dict]) -> None:
    """Treatment of the position constraint, 10 seeds (one initialisation)."""
    ref = _find_ref(refs, sym=False, A=math.inf, N=N_EVAL_PINN)
    ring = _ring_refs(refs)
    rows, tex = [], []
    variants = [(c, 1) for c in PINN_CFGS] + [("box + BC", PINN_STARTS)]
    for cfg, starts in variants:
        rs = _with_metrics(pinn_runs(res, cfg=cfg, seeds=SEEDS_CMP, starts=starts), ref, ring)
        ok = [r for r in rs if not _spurious(r, ref["J"])]
        sym = pinn_runs(res, cfg=cfg, sym=True, starts=starts)
        label = CFG_LABELS[cfg] + (f", {starts} initialisations" if starts > 1 else "")
        rows.append({"treatment": label, "seeds": len(rs),
                     "spurious (|V00/J*-1| > 0.5)": len(rs) - len(ok),
                     "J/J* (all)": pm(rs, "ratio"), "J/J* (others)": pm(ok, "ratio"),
                     "V00/J*-1 (others)": pm(ok, "rel_V00"),
                     "J/J* from |q|=0.3 (others)": pm(ok, "ring_J"),
                     "|V/J*-1| at |q|=0.3 (others)": pm(ok, "ring_V"),
                     "residual interior": pm(rs, "res_interior"),
                     "residual faces": pm(rs, "res_faces"),
                     "final loss (others)": pm(ok, "final_loss"),
                     "final loss (spurious)": pm([r for r in rs if r not in ok], "final_loss")
                     if len(ok) < len(rs) else "-",
                     "sym: V00": pm(sym, "V00") if sym else "-",
                     "sym: J": pm(sym, "J") if sym else "-"})
        tex.append([label, f"{len(rs) - len(ok)}/{len(rs)}", tex_unc(*mean_std(ok, "ratio")),
                    tex_unc(*mean_std(ok, "rel_V00")), tex_unc(*mean_std(ok, "ring_J")),
                    tex_unc(*mean_std(rs, "res_faces")),
                    tex_unc(*mean_std(sym, "V00")) if sym else "--"])
    save_table(rows, "t4_pinn_constraint")
    save_tex_rows(tex, "t4_pinn_constraint")


def _sensitivity_table(res: list[dict], refs: list[dict]) -> None:
    ref = _find_ref(refs, sym=False, A=math.inf, N=N_EVAL_PINN)
    ring = _ring_refs(refs)
    rows, tex = [], []
    for var, label in VARIANT_LABELS.items():
        rs = _with_metrics(pinn_runs(res, var=var), ref, ring)
        trainings = [r for r in res if r["kind"] == "pinn" and r["cfg"] == "box + BC"
                     and r.get("var", "") == var and not r["sym"] and r["seed"] in SEEDS]
        n_sp = sum(_spurious(r, ref["J"]) for r in trainings)
        # a seed whose two initialisations are both spurious is a failure of the
        # selection: counted apart, as in the constraint table (a mean ± std over a
        # bimodal sample would describe neither mode)
        ok = [r for r in rs if not _spurious(r, ref["J"])]
        rows.append({"variant": label, "J/J* (all)": pm(rs, "ratio"),
                     "failed seeds (selected run spurious)": f"{len(rs) - len(ok)}/{len(rs)}",
                     "J/J* (others)": pm(ok, "ratio"), "V00/J*-1 (others)": pm(ok, "rel_V00"),
                     "J/J* from |q|=0.3 (others)": pm(ok, "ring_J"),
                     "|V/J*-1| at |q|=0.3 (others)": pm(ok, "ring_V"),
                     "spurious trainings": f"{n_sp}/{len(trainings)}",
                     "time [s]": pm(rs, "seconds")})
        tex.append([label, f"{len(rs) - len(ok)}/{len(rs)}", tex_unc(*mean_std(ok, "ratio")),
                    tex_unc(*mean_std(ok, "rel_V00")), f"{n_sp}/{len(trainings)}",
                    tex_seconds(rs), ""])
    save_table(rows, "t4_pinn_sensitivity")
    save_tex_rows(tex, "t4_pinn_sensitivity")


def _decomposition(refs: list[dict]) -> None:
    p = t4_params(A=A_POLICY_T4)
    ref = _find_ref(refs, sym=False, A=A_POLICY_T4, N=N_POLICY)
    q, v, h = ref["q"], ref["v"], p.T / N_POLICY
    qm = 0.5 * (q[1:] + q[:-1])
    gain = h * np.einsum("ni,ij,nj->", qm, p.Gamma_mat, v)
    gain_sym = h * np.einsum("ni,ij,nj->", qm, 0.5 * (p.Gamma_mat + p.Gamma_mat.T), v)
    temp = h * (p.eta_vec * v**2).sum()
    risk = h * 0.5 * p.gamma * (q[:-1] ** 2).sum()
    sat = float(np.mean(np.abs(q).max(1) >= 1.0 - 1e-9))
    area = 0.5 * float(np.sum(q[:-1, 0] * q[1:, 1] - q[1:, 0] * q[:-1, 1]))
    save_table([{"J": ref["J"], "impact gain": gain, "of which symmetric part": gain_sym,
                 "temporary impact cost": temp, "risk penalty": risk,
                 "terminal penalty": p.A * float(q[-1] @ q[-1]),
                 "share of steps at the bound": sat, "signed area": area}], "t4_decomposition")
    save_tex_rows([[f"\\multicolumn{{5}}{{@{{}}l}}{{Boucle optimale ($\\varepsilon=1$) : $J={ref['J']:.4f}$ = gain "
                    f"${gain:.4f}$ $-$ impact ${temp:.4f}$ $-$ risque ${risk:.4f}$ $-$ pénalité "
                    f"${p.A * float(q[-1] @ q[-1]):.4f}$}} \\\\"],
                   [f"\\multicolumn{{5}}{{@{{}}l}}{{\\quad gain : partie symétrique "
                    f"{tex_unc(gain_sym, digits=1)} ; $2\\times$aire orientée $={2 * area:.4f}$}} \\\\"]],
                  "t4_decomposition")


def _loop_figure(res: list[dict], refs: list[dict]) -> None:
    ref_pol = _find_ref(refs, sym=False, A=A_POLICY_T4, N=N_POLICY)
    ref_pinn = _find_ref(refs, sym=False, A=math.inf, N=N_EVAL_PINN)
    pol = _policy_runs(res, kind="policy", sym=False)
    pinn = pinn_runs(res)
    # printed at 62 % of the text width, beside the D4 panel (t4_d4)
    fig, axes = plt.subplots(1, 2, figsize=figsize(0.62, 0.3),
                             gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.add_patch(plt.Rectangle((-1, -1), 2, 2, fill=False, ls="-", lw=0.6, color=GREY))
    tt = np.linspace(0, 1, 400)
    circ = 0.5 * np.stack([np.cos(2 * np.pi * tt) - 1, np.sin(2 * np.pi * tt)], 1)
    ax.plot(circ[:, 0], circ[:, 1], color=GREY, lw=1, ls="-.", label="cercle du sujet")
    ax.plot(ref_pol["q"][:, 0], ref_pol["q"][:, 1], **STYLE["exact"], label="référence")
    for k in (30, 90, 150):
        ax.annotate("", xy=ref_pol["q"][k + 4], xytext=ref_pol["q"][k],
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
    # the A = ∞ reference is one of the 4 rotations of the plotted (A = 10³) one
    step = (len(ref_pinn["q"]) - 1) // (len(ref_pol["q"]) - 1)
    _, k0 = _align(ref_pinn["q"][::step], ref_pol["q"])
    for solver, rs, ref in (("policy", pol, ref_pol), ("PINN", pinn, ref_pinn)):
        for i, r in enumerate(rs):
            qa, _ = _align(r["q"], ref["q"])
            if solver == "PINN":
                qa = qa @ np.linalg.matrix_power(ROT, k0)
            ax.plot(qa[:, 0], qa[:, 1], **{**STYLE[solver], "lw": 1.0},
                    label=("politique" if solver == "policy" else "PINN") if i == 0 else None)
    ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal", xlabel="$q_1$",
           ylabel="$q_2$", title="Boucles alignées")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=4, fontsize=7)
    ax = axes[1]
    for solver, rs, ref, lab in (("exact", None, ref_pol, "référence"),
                                 ("policy", pol, ref_pol, "politique"),
                                 ("PINN", pinn, ref_pinn, "PINN")):
        if rs is None:
            ax.plot(ref["t"][:-1], np.linalg.norm(ref["v"], axis=1), **STYLE["exact"], label=lab)
            continue
        for i, r in enumerate(rs):
            h = r["t"][1] - r["t"][0]
            v = np.linalg.norm(np.diff(r["q"], axis=0), axis=1) / h
            ax.plot(r["t"][:-1], v, **{**STYLE[solver], "lw": 1.0})
    ax.set(xlabel="$t$", ylabel=r"$|v_t|$", title="Vitesse de trading")
    save_figure(fig, "t4_loop")


def _d4(res: list[dict], refs: list[dict]) -> None:
    # (1) homogeneity in the bound b
    rows = []
    for b in BOUNDS:
        J = _find_ref(refs, A=A_POLICY_T4, N=N_POLICY, b=b)["J"]
        rows.append({"bound b": b, "J*(b)": J, "J*(b) / b^2": J / b**2})
    save_table(rows, "t4_bound")
    # (2) threshold in the antisymmetric part of Γ
    thr_rows = []
    # one panel, printed beside the loop figure; the unconstrained training is
    # reported in the D4 table (range of J over the seeds)
    fig, ax = plt.subplots(figsize=figsize(0.37, 0.3))
    for c, eta in zip(SERIES, ETA_GRID):
        J = np.array([_find_ref(refs, A=A_POLICY_T4, N=N_POLICY, eps=e, eta=eta)["J"]
                      for e in EPS_GRID])
        x = np.array(EPS_GRID) / eta
        ax.plot(x, J / eta, color=c, marker="o", ms=2.5, lw=1.2, label=f"$\\eta={eta:g}$")
        for e, j in zip(EPS_GRID, J):
            thr_rows.append({"eta": eta, "eps": e, "eps/eta": e / eta, "J*": j})
    ax.axvline(2 * np.pi, ymax=0.5, color=INK, ls=":", lw=1)
    ax.text(2 * np.pi + 0.4, ax.get_ylim()[1] * 0.12, r"$2\pi$", fontsize=8)
    for e in EPS_POLICY:
        rs = [r for r in res if r["kind"] == "policy" and r.get("eps") == e]
        m, s = mean_std(rs, "J")
        ax.errorbar([e / 0.1], [m / 0.1], yerr=[s / 0.1], fmt="s", color=INK, ms=4, capsize=2,
                    mfc="white", label="politique (5 graines)" if e == EPS_POLICY[0]
                    else None)
        thr_rows.append({"eta": 0.1, "eps": e, "eps/eta": e / 0.1,
                         "J*": f"policy {pm(rs, 'J')}"})
    ax.set(xlabel=r"asymétrie $\varepsilon T/\eta$", ylabel=r"$J^*\,T/\eta$",
           title=r"D4 : profit selon l'asymétrie")
    ax.legend(fontsize=6.5, loc="upper left")
    save_figure(fig, "t4_d4")
    save_table(thr_rows, "t4_threshold")
    # threshold: where J*(ε) leaves 0, by a straight line through the first
    # positive points, against the circle bound 2πη/T + γT/(2π)
    p = t4_params(A=A_POLICY_T4)
    tex, rows_thr = [], []
    for eta in ETA_GRID:
        J = np.array([_find_ref(refs, A=A_POLICY_T4, N=N_POLICY, eps=e, eta=eta)["J"]
                      for e in EPS_GRID])
        eps = np.array(EPS_GRID)
        pos = np.flatnonzero(J > 1e-6)
        theory = 2 * np.pi * eta / p.T + p.gamma * p.T / (2 * np.pi)
        num, below = math.nan, math.nan
        if len(pos) >= 2:
            i = pos[:3]
            a, b = np.polyfit(eps[i], J[i], 1)
            num = -b / a
            below = float(np.abs(J[: pos[0]]).max()) if pos[0] > 0 else math.nan
        rows_thr.append({"eta": eta, "threshold theory": theory, "threshold numerical": num,
                         "max |J*| below": below})
        pol = ["--", "--"]
        if eta == 0.1:  # the policy network, below and above the threshold
            below_rs, above_rs = ([r for r in res if r["kind"] == "policy" and r.get("eps") == e]
                                  for e in EPS_POLICY)
            J_above = _find_ref(refs, A=A_POLICY_T4, N=N_POLICY, eps=EPS_POLICY[1], eta=eta)["J"]
            pol = [tex_unc(*mean_std(below_rs, "J")),
                   tex_unc(*mean_std([{"x": r["J"] / J_above} for r in above_rs], "x"))]
        # below the threshold J* = 0 up to round-off (|J*| < 1e-12, csv): not a column
        tex.append([f"{eta:g}", f"{theory:.3f}", f"{num:.3f}", *pol])
    bounds = [_find_ref(refs, A=A_POLICY_T4, N=N_POLICY, b=b)["J"] / b**2 for b in BOUNDS]
    free = sorted((r for r in res if r["kind"] == "free"), key=lambda r: r["seed"])
    final = [float(r["curve"][-1]) for r in free]
    tex.append(["\\midrule"])
    b_set = ", ".join(f"{b:g}" for b in BOUNDS)
    spread = (max(bounds) - min(bounds)) / min(bounds)
    b_val = f"$={np.mean(bounds):.4f}$ (écart relatif {tex_unc(max(spread, 1e-16), digits=1)})"
    tex.append([f"\\multicolumn{{5}}{{@{{}}l}}{{Homogénéité : $J^*(b)/b^2$ {b_val} pour "
                f"$b\\in\\{{{b_set}\\}}$}} \\\\"])
    # J of an unbounded training only tells that it keeps growing: its spread over
    # seeds is meaningless, so the range over the seeds is given
    tex.append([f"\\multicolumn{{5}}{{@{{}}l}}{{Politique sans contrainte : $J$ de ${min(final):.0f}$ à "
                f"${max(final):.0f}$ après {FREE_ITERS} itérations (5 graines)}} \\\\"])
    rows_thr.append({"eta": "J*(b)/b^2, b in " + str(BOUNDS),
                     "threshold theory": min(bounds), "threshold numerical": max(bounds)})
    rows_thr.append({"eta": "unconstrained policy, final training J (5 seeds)",
                     "threshold theory": float(np.mean(final)),
                     "threshold numerical": float(np.std(final, ddof=1))})
    save_table(rows_thr, "t4_d4")
    save_tex_rows(tex, "t4_d4")
    save_table([{"seed": r["seed"], "J after training": float(r["curve"][-1]),
                 "J at iteration 500": float(r["curve"][min(500, len(r["curve"]) - 1)])}
                for r in free], "t4_unconstrained")
