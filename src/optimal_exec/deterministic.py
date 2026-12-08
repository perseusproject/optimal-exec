"""Best deterministic (open-loop) schedule, d = 1 — the benchmark of T3.

For a schedule v(t) that does not react to Y, the expected cost is exact:

    E[η_t |v_t|^{1+φ}] = |v_t|^{1+φ} E[η̄ e^{Y_t}] =: |v_t|^{1+φ} η_eff(t),
    η_eff(t) = η̄ exp( m(t) + s²(t)/2 ),  m(t) = y₀ e^{−βt},
    s²(t) = ν² (1 − e^{−2βt}) / (2β).

So the best deterministic schedule solves a *deterministic* problem with a
time-varying impact coefficient, without Monte-Carlo noise. We solve it on the
same Euler grid as `model.simulate` (left-point rule):

    max_v  Σᵢ h [ −η_eff(tᵢ)|vᵢ|^{1+φ} − (γ/2) σ² qᵢ² ] − A q_N²,  q_{i+1} = qᵢ + h vᵢ,

by L-BFGS in float64. With A = ∞ the constraint q_N = 0 is built into the
parametrisation: vᵢ = −q₀/T + uᵢ − mean(u).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from .config import ExecParams
from .model import Policy


def expected_eta(t, params: ExecParams) -> np.ndarray:
    """η_eff(t) = E[η_t] (constant η without stochastic liquidity)."""
    t = np.asarray(t, dtype=float)
    liq = params.liquidity
    if liq is None:
        return np.full_like(t, params.eta_vec[0])
    m = liq.y0 * np.exp(-liq.beta * t)
    s2 = liq.nu**2 * (1.0 - np.exp(-2.0 * liq.beta * t)) / (2.0 * liq.beta)
    return liq.eta_bar * np.exp(m + 0.5 * s2)


def best_deterministic_schedule(
    params: ExecParams, n_steps: int, tol: float = 1e-14, max_rounds: int = 50
) -> dict:
    """Optimal open-loop schedule on the Euler grid. Returns t, q, v, J."""
    if params.d != 1 or params.Gamma is not None:
        raise ValueError("deterministic schedule implemented for d = 1, Gamma = 0")
    T, q0, phi = params.T, params.q0[0], params.phi
    h = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    kw = dict(dtype=torch.float64)
    eta = torch.tensor(expected_eta(t[:-1], params), **kw)
    risk = 0.5 * params.gamma * params.sigma[0] ** 2
    hard = math.isinf(params.A)

    u = torch.zeros(n_steps, **kw, requires_grad=True)

    def speeds(u: Tensor) -> Tensor:
        base = torch.full((n_steps,), -q0 / T, **kw)
        return base + (u - u.mean() if hard else u)

    def objective(u: Tensor) -> Tensor:
        v = speeds(u)
        q = q0 + h * torch.cat([torch.zeros(1, **kw), torch.cumsum(v, 0)])
        J = h * (-(eta * v.abs() ** (1.0 + phi)) - risk * q[:-1] ** 2).sum()
        if not hard:
            J = J - params.A * q[-1] ** 2
        return J

    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=500, tolerance_grad=tol,
                            tolerance_change=tol, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = -objective(u)
        loss.backward()
        return loss

    prev = math.inf
    for _ in range(max_rounds):
        loss = opt.step(closure).item()
        if abs(prev - loss) <= tol * max(1.0, abs(loss)):
            break
        prev = loss
    with torch.no_grad():
        v = speeds(u).numpy()
        J = objective(u).item()
    q = q0 + h * np.concatenate([[0.0], np.cumsum(v)])
    return {"t": t, "q": q, "v": v, "J": J, "eta_eff": expected_eta(t, params)}


def schedule_policy(schedule: dict) -> Policy:
    """Open-loop policy replaying a schedule on its own grid (ignores q and y)."""
    v = torch.as_tensor(schedule["v"], dtype=torch.float64)
    T = float(schedule["t"][-1])
    n = v.numel()

    def pol(t: Tensor, q: Tensor, y: Tensor | None) -> Tensor:
        i = min(int(round(t.reshape(-1)[0].item() / T * n)), n - 1)
        return v[i].to(q.dtype).expand_as(q).clone()

    return pol


# --------------------------------------------------------------------------- #
# T4: best deterministic round trip under the position constraint
# --------------------------------------------------------------------------- #


def discrete_objective(q: Tensor, params: ExecParams) -> Tensor:
    """J of a path q (shape (N+1, d)) on the Euler grid, exactly as `simulate`
    computes it for deterministic η: left-point impact and risk, midpoint
    cross-impact gain, terminal penalty −A|q_N|² (0 if A = ∞)."""
    n = q.shape[0] - 1
    h = params.T / n
    kw = dict(dtype=q.dtype)
    G = torch.tensor(params.Gamma_mat, **kw)
    S = torch.tensor(params.Sigma, **kw)
    eta = torch.tensor(params.eta_vec, **kw)
    v = (q[1:] - q[:-1]) / h
    qm = 0.5 * (q[1:] + q[:-1])
    gain = ((qm @ G) * v).sum(-1)
    temp = (eta * v.abs() ** (1.0 + params.phi)).sum(-1)
    risk = 0.5 * params.gamma * ((q[:-1] @ S) * q[:-1]).sum(-1)
    J = h * (gain - temp - risk).sum()
    if not math.isinf(params.A):
        J = J - params.A * (q[-1] ** 2).sum()
    return J


def best_round_trip(params: ExecParams, n_steps: int, n_starts: int = 8, seed: int = 0) -> dict:
    """Maximise J over deterministic paths with |qᵢ| ≤ q_bound (box), q(0) = q₀.

    The problem is not concave (Γ ≠ Γᵀ makes the gain an indefinite
    quadratic form, and q ≡ 0 is a stationary point), so L-BFGS-B is started
    from both circles of the subject and from random paths; the best local
    optimum is returned. With A = ∞ the endpoint q_N = 0 is imposed.
    """
    from scipy.optimize import minimize

    d, b, T = params.d, params.q_bound, params.T
    if b is None:
        raise ValueError("best_round_trip needs a position bound q_bound")
    hard = math.isinf(params.A)
    t = np.linspace(0.0, T, n_steps + 1)
    q0 = torch.tensor(params.q0_vec, dtype=torch.float64)
    n_free = n_steps - 1 if hard else n_steps

    def full_path(x: np.ndarray) -> Tensor:
        inner = torch.as_tensor(x, dtype=torch.float64).reshape(n_free, d)
        parts = [q0[None], inner] + ([torch.zeros(1, d, dtype=torch.float64)] if hard else [])
        return torch.cat(parts)

    def fun(x: np.ndarray):
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        J = discrete_objective(full_path_t(xt), params)
        (-J).backward()
        return -J.item(), xt.grad.numpy().copy()

    def full_path_t(xt: Tensor) -> Tensor:
        inner = xt.reshape(n_free, d)
        parts = [q0[None], inner] + ([torch.zeros(1, d, dtype=torch.float64)] if hard else [])
        return torch.cat(parts)

    rng = np.random.default_rng(seed)
    starts = []
    w = 2.0 * np.pi * t / T
    for direction in (1, -1):
        circ = 0.5 * b * np.stack([np.cos(w) - 1.0, direction * np.sin(w)], axis=1)
        starts.append(circ[1:n_free + 1])
    while len(starts) < n_starts:
        starts.append(rng.uniform(-b, b, size=(n_free, d)) * np.sin(np.pi * t[1:n_free + 1] / T)[:, None])

    best = None
    for x0 in starts:
        res = minimize(fun, x0.ravel(), jac=True, method="L-BFGS-B",
                       bounds=[(-b, b)] * (n_free * d),
                       options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-15, "gtol": 1e-11})
        if best is None or -res.fun > best["J"]:
            best = {"J": -res.fun, "x": res.x, "success": res.success, "message": res.message}
    q = full_path(best["x"]).numpy()
    return {"t": t, "q": q, "v": np.diff(q, axis=0) / (T / n_steps), "J": best["J"],
            "success": best["success"], "n_starts": n_starts}


# --------------------------------------------------------------------------- #
# D2: optimal schedule under a short-sale limit (lower bound per asset)
# --------------------------------------------------------------------------- #


def best_floored_schedule(params: ExecParams, n_steps: int) -> dict:
    """Maximise J over paths on the Euler grid with qᵢ ≥ q_minᵢ (Γ = 0, φ = 1).

    The objective is then a concave quadratic and the constraint set convex:
    the optimum is unique and L-BFGS-B from one start finds it. It is the
    exact optimum of the discrete problem that `simulate` poses with
    `params.q_min`; without a finite floor it coincides with
    `closed_form.lq_discrete`. With A = ∞ the endpoint q_N = 0 is imposed.
    """
    from scipy.optimize import minimize

    if params.q_min is None:
        raise ValueError("best_floored_schedule needs params.q_min")
    if params.phi != 1.0 or np.any(params.Gamma_mat != 0.0) or params.liquidity is not None:
        raise ValueError("best_floored_schedule needs phi = 1, Gamma = 0, constant eta")
    d, T = params.d, params.T
    hard = math.isinf(params.A)
    n_free = n_steps - 1 if hard else n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    q0 = torch.tensor(params.q0_vec, dtype=torch.float64)
    end = [torch.zeros(1, d, dtype=torch.float64)] if hard else []

    def path(xt: Tensor) -> Tensor:
        return torch.cat([q0[None], xt.reshape(n_free, d)] + end)

    def fun(x: np.ndarray):
        xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        J = discrete_objective(path(xt), params)
        (-J).backward()
        return -J.item(), xt.grad.numpy().copy()

    lo = [None if not np.isfinite(m) else float(m) for m in params.q_min]
    x0 = np.maximum(np.outer(1.0 - t[1:n_free + 1] / T, params.q0_vec),
                    np.nan_to_num(np.asarray(params.q_min, float), neginf=-np.inf))
    res = minimize(fun, x0.ravel(), jac=True, method="L-BFGS-B",
                   bounds=[(lo[i % d], None) for i in range(n_free * d)],
                   options={"maxiter": 50000, "maxfun": 100000, "ftol": 1e-16, "gtol": 1e-12})
    q = path(torch.tensor(res.x)).numpy()
    return {"t": t, "q": q, "v": np.diff(q, axis=0) / (T / n_steps), "J": -res.fun,
            "success": bool(res.success), "message": res.message}
