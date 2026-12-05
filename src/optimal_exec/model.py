"""Torch building blocks shared by the PINN and the policy solvers.

* `ExecModel`: rewards, explicit Hamiltonian and optimal speed of the HJB.
* `simulate`: Euler simulation of a feedback policy v(t, q, y) and its J.

Explicit Hamiltonian (lecture 7, trick 3). For p = ∂_qV and η > 0,

    sup_v [ p v − η |v|^{1+φ} ] = φ/(1+φ) · p · v*(p),
    v*(p) = sign(p) (|p| / ((1+φ)η))^{1/φ}.

φ = 1: v* = p/(2η) and the sup is p²/(4η). φ = 1/2: the sup is (4/27)|p|³/η².
The HJB of the general model then reads

    ∂ₜV + Σᵢ H(∂_{qᵢ}V + (Γᵀq)ᵢ ; ηᵢ) − (γ/2) qᵀΣq + L_Y V = 0,

with L_Y V = −βy ∂_yV + ½ν² ∂²_yV under stochastic liquidity (T3).

Note: J does not involve S, so the price need not be simulated. Without
stochastic liquidity the problem is deterministic.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .config import ExecParams

# policy(t, q, y) -> v ; t: (n, 1), q: (n, d), y: (n, 1) or None ; v: (n, d)
Policy = Callable[[Tensor, Tensor, Tensor | None], Tensor]


def optimal_speed(p: Tensor, eta: Tensor, phi: float) -> Tensor:
    """argmax_v [p v − η|v|^{1+φ}], elementwise."""
    if phi == 1.0:
        return p / (2.0 * eta)
    expo = 1.0 / phi - 1.0
    if expo < 0:  # φ > 1: v* ∝ |p|^{1/φ}, infinite slope (and NaN gradient) at p = 0
        return torch.sign(p) * (p.abs() / ((1.0 + phi) * eta)) ** (1.0 / phi)
    return p * p.abs() ** expo / ((1.0 + phi) * eta) ** (1.0 / phi)


def hamiltonian(p: Tensor, eta: Tensor, phi: float) -> Tensor:
    """sup_v [p v − η|v|^{1+φ}], elementwise."""
    return phi / (1.0 + phi) * p * optimal_speed(p, eta, phi)


class ExecModel:
    """Torch view of `ExecParams` (float64, cpu by default)."""

    def __init__(self, params: ExecParams, device: str | torch.device = "cpu"):
        if math.isinf(params.A):
            raise ValueError("numerical solvers need a finite A")
        self.params = params
        kw = dict(dtype=torch.float64, device=device)
        self.d = params.d
        self.T = params.T
        self.phi = params.phi
        self.gamma = params.gamma
        self.A = params.A
        self.q0 = torch.tensor(params.q0_vec, **kw)
        self.eta = torch.tensor(params.eta_vec, **kw)
        self.Sigma = torch.tensor(params.Sigma, **kw)
        self.Gamma = torch.tensor(params.Gamma_mat, **kw)
        self.liquidity = params.liquidity

    # -- liquidity ---------------------------------------------------------- #

    def eta_at(self, y: Tensor | None) -> Tensor:
        """η, or η̄ e^{y} under stochastic liquidity. Shape broadcasts to (n, d)."""
        if self.liquidity is None:
            return self.eta
        if y is None:
            raise ValueError("stochastic liquidity needs y")
        return self.liquidity.eta_bar * torch.exp(y)

    # -- rewards ------------------------------------------------------------ #

    def running_reward(self, q: Tensor, v: Tensor, y: Tensor | None = None) -> Tensor:
        """qᵀΓv − Σᵢ ηᵢ|vᵢ|^{1+φ} − (γ/2) qᵀΣq, shape (n,)."""
        gain = ((q @ self.Gamma) * v).sum(-1)
        temp = (self.eta_at(y) * v.abs() ** (1.0 + self.phi)).sum(-1)
        risk = 0.5 * self.gamma * ((q @ self.Sigma) * q).sum(-1)
        return gain - temp - risk

    def terminal_reward(self, q: Tensor) -> Tensor:
        """−A |q_T|², shape (n,)."""
        return -self.A * (q**2).sum(-1)

    # -- HJB pieces --------------------------------------------------------- #

    def hjb_hamiltonian(self, q: Tensor, dV_dq: Tensor, y: Tensor | None = None) -> Tensor:
        """sup_v [ (∂_qV + Γᵀq)·v − Σᵢ ηᵢ|vᵢ|^{1+φ} ] − (γ/2) qᵀΣq, shape (n,)."""
        p = dV_dq + q @ self.Gamma  # (q @ Γ)_j = (Γᵀq)_j
        h = hamiltonian(p, self.eta_at(y), self.phi).sum(-1)
        return h - 0.5 * self.gamma * ((q @ self.Sigma) * q).sum(-1)

    def feedback(self, q: Tensor, dV_dq: Tensor, y: Tensor | None = None) -> Tensor:
        """Optimal speed v*(t, q, y) read from the value function gradient."""
        return optimal_speed(dV_dq + q @ self.Gamma, self.eta_at(y), self.phi)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #


@dataclass
class Trajectories:
    t: Tensor  # (N+1,)
    q: Tensor  # (N+1, n, d)
    v: Tensor  # (N, n, d)
    y: Tensor | None  # (N+1, n, 1)
    running: Tensor  # (n,)  ∫ running reward dt
    terminal: Tensor  # (n,)  −A |q_T|²

    @property
    def J(self) -> Tensor:
        """Pathwise objective, shape (n,). Its mean estimates J(v)."""
        return self.running + self.terminal


def simulate(
    policy: Policy,
    model: ExecModel,
    n_steps: int,
    n_paths: int,
    generator: torch.Generator | None = None,
    keep_paths: bool = True,
) -> Trajectories:
    """Euler scheme q_{i+1} = q_i + v_i h, left-point rule for the reward.

    Y is simulated with its exact OU transition. Gradients flow through the
    policy, so `simulate(...).J.mean()` can be maximised directly.
    The policy only sees (t_i, q_i, y_i): no look-ahead.
    """
    T, d = model.T, model.d
    h = T / n_steps
    dev, dt = model.q0.device, model.q0.dtype
    q = model.q0.expand(n_paths, d).clone()
    y = None
    liq = model.liquidity
    if liq is not None:
        y = torch.full((n_paths, 1), liq.y0, dtype=dt, device=dev)
        decay = math.exp(-liq.beta * h)
        sd = liq.nu * math.sqrt((1 - math.exp(-2 * liq.beta * h)) / (2 * liq.beta))

    running = torch.zeros(n_paths, dtype=dt, device=dev)
    qs, vs, ys = [q], [], [y]
    for i in range(n_steps):
        t = torch.full((n_paths, 1), i * h, dtype=dt, device=dev)
        v = policy(t, q, y)
        running = running + model.running_reward(q, v, y) * h
        q = q + v * h
        if y is not None:
            xi = torch.randn(n_paths, 1, dtype=dt, device=dev, generator=generator)
            y = y * decay + sd * xi
        if keep_paths:
            qs.append(q)
            vs.append(v)
            ys.append(y)

    t_grid = torch.linspace(0.0, T, n_steps + 1, dtype=dt, device=dev)
    if keep_paths:
        q_all, v_all = torch.stack(qs), torch.stack(vs)
        y_all = torch.stack(ys) if liq is not None else None
    else:
        q_all, v_all, y_all = q[None], torch.empty(0), None
    return Trajectories(t_grid, q_all, v_all, y_all, running, model.terminal_reward(q))
