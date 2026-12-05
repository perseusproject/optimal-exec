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
