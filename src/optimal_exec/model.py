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

    def __init__(
        self,
        params: ExecParams,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
    ):
        self.params = params
        kw = dict(dtype=dtype, device=device)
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
        """−A |q_T|², shape (n,).

        With A = ∞ (PINN with the pilot ansatz) the constraint q_T = 0 is not
        priced here: this returns 0 and |q_T| must be reported separately.
        """
        if math.isinf(self.A):
            return torch.zeros(q.shape[:-1], dtype=q.dtype, device=q.device)
        return -self.A * (q**2).sum(-1)

    # -- HJB pieces --------------------------------------------------------- #

    def hjb_hamiltonian(
        self, q: Tensor, dV_dq: Tensor, y: Tensor | None = None, state_constraint: bool = False
    ) -> Tensor:
        """sup_v [ (∂_qV + Γᵀq)·v − Σᵢ ηᵢ|vᵢ|^{1+φ} ] − (γ/2) qᵀΣq, shape (n,).

        state_constraint=True (T4): where |qᵢ| ≥ q_bound the sup runs over the
        speeds that do not leave the box only, vᵢ ≤ 0 at qᵢ = +b and vᵢ ≥ 0 at
        qᵢ = −b (state-constraint condition, Soner 1986). The sup is separable
        and v*(p) has the sign of p, so this amounts to replacing pᵢ by
        min(pᵢ, 0) at qᵢ = +b and by max(pᵢ, 0) at qᵢ = −b. Inside the box nothing
        changes.
        """
        p = dV_dq + q @ self.Gamma  # (q @ Γ)_j = (Γᵀq)_j
        if state_constraint:
            b = self.params.q_bound
            if b is None:
                raise ValueError("state_constraint needs params.q_bound")
            p = torch.where(q >= b, p.clamp_max(0.0), p)
            p = torch.where(q <= -b, p.clamp_min(0.0), p)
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
    q_init: Tensor | None = None,
    y_init: Tensor | None = None,
) -> Trajectories:
    """Euler scheme q_{i+1} = q_i + v_i h, left-point rule for the reward.

    Cross impact (Γ ≠ 0): the gain qᵀΓv is evaluated at the midpoint
    (q_i + q_{i+1})/2, i.e. the left-point reward plus ½h vᵀΓv. Then for a
    symmetric Γ the discrete gain Σ q_midᵀΓΔq = ½q_NᵀΓq_N − ½q_0ᵀΓq_0 is an exact
    difference, as in continuous time; the left-point rule would add a spurious
    cost −½h Σ vᵀΓv h. Γ = 0 in T1–T3, so nothing changes there.

    Position constraint (`params.q_bound`, T4): the position is projected on
    the box, q_{i+1} = clip(q_i + h v_i), and the effective speed
    (q_{i+1} − q_i)/h is the one that is paid for. A lower bound per asset
    (`params.q_min`, short-sale limit of D2) is enforced the same way.

    Y is simulated with its exact OU transition, from Y₀ = liquidity.y0 or
    from `y_init` (one value per path). Gradients flow through the
    policy, so `simulate(...).J.mean()` can be maximised directly.
    The policy only sees (t_i, q_i, y_i): no look-ahead.
    """
    T, d = model.T, model.d
    h = T / n_steps
    dev, dt = model.q0.device, model.q0.dtype
    q = model.q0.expand(n_paths, d).clone() if q_init is None else q_init.clone()
    y = None
    liq = model.liquidity
    if liq is not None:
        y = (torch.full((n_paths, 1), liq.y0, dtype=dt, device=dev) if y_init is None
             else y_init.clone())
        decay = math.exp(-liq.beta * h)
        sd = liq.nu * math.sqrt((1 - math.exp(-2 * liq.beta * h)) / (2 * liq.beta))

    running = torch.zeros(n_paths, dtype=dt, device=dev)
    qs, vs, ys = [q], [], [y]
    bound = model.params.q_bound
    floor = (None if model.params.q_min is None
             else torch.tensor(model.params.q_min, dtype=dt, device=dev))
    cross = bool(model.Gamma.abs().max() > 0)
    for i in range(n_steps):
        t = torch.full((n_paths, 1), i * h, dtype=dt, device=dev)
        v = policy(t, q, y)
        if bound is not None:
            v = ((q + v * h).clamp(-bound, bound) - q) / h
        if floor is not None:
            v = (torch.maximum(q + v * h, floor) - q) / h
        r = model.running_reward(q, v, y)
        if cross:
            r = r + 0.5 * h * ((v @ model.Gamma) * v).sum(-1)
        running = running + r * h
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


def integrate_deterministic(policy: Policy, model: ExecModel, n_steps: int) -> Trajectories:
    """RK4 on (q, ∫ running reward) for a feedback policy, deterministic η only.

    Used to *evaluate* a continuous-time feedback (e.g. the PINN's) without
    the O(h) error of the Euler scheme, so that the reported error is the
    solver's, not the evaluator's. Returns a single path (n = 1).
    """
    if model.liquidity is not None:
        raise ValueError("integrate_deterministic needs deterministic liquidity")
    if model.params.q_bound is not None or model.params.q_min is not None:
        raise ValueError("integrate_deterministic does not handle the position constraint; "
                         "use simulate")
    T, d = model.T, model.d
    h = T / n_steps
    dt, dev = model.q0.dtype, model.q0.device

    def f(t: float, q: Tensor) -> tuple[Tensor, Tensor]:
        tt = torch.full((1, 1), t, dtype=dt, device=dev)
        v = policy(tt, q, None)
        return v, model.running_reward(q, v)

    q = model.q0.reshape(1, d).clone()
    running = torch.zeros(1, dtype=dt, device=dev)
    qs, vs = [q], []
    for i in range(n_steps):
        t = i * h
        v1, r1 = f(t, q)
        v2, r2 = f(t + h / 2, q + h / 2 * v1)
        if i == n_steps - 1:
            # Last step: explicit midpoint rule, so that the feedback is never
            # evaluated at t = T, where it is singular when A = ∞ (v ≈ −q/(T−t)).
            # Local error O(h³), once: does not affect the global order.
            q = q + h * v2
            running = running + h * r2
        else:
            v3, r3 = f(t + h / 2, q + h / 2 * v2)
            v4, r4 = f(t + h, q + h * v3)
            q = q + h / 6 * (v1 + 2 * v2 + 2 * v3 + v4)
            running = running + h / 6 * (r1 + 2 * r2 + 2 * r3 + r4)
        qs.append(q)
        vs.append(v1)
    t_grid = torch.linspace(0.0, T, n_steps + 1, dtype=dt, device=dev)
    return Trajectories(t_grid, torch.stack(qs), torch.stack(vs), None, running,
                        model.terminal_reward(q))
