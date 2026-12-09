"""Solver (i): PINN on the HJB equation of the value function.

HJB (see `model.py`), with state x = (q, y) and explicit Hamiltonian:

    ∂ₜV + Σᵢ H(∂_{qᵢ}V + (Γᵀq)ᵢ ; ηᵢ(y)) − (γ/2) qᵀΣq [− βy ∂_yV + ½ν² ∂²_yV] = 0,
    V(T, q, y) = −A |q|².

Choices (lecture 7, "three tricks"):
1. Hard terminal condition, V_θ = g(t, q) + (1 − t/T) · c · Φ_θ(t/T, q/q_s, y/y_s),
   so only the PDE residual is penalised (w is not needed). Two choices of g:
   * ansatz="plain": g = −A|q|². Fails for large A: the exact V leaves −Aq²
     within a boundary layer of width η/A, so this starting point is wrong by a
     factor A(T − t)/η everywhere else. The normalised residual then saturates
     at 1 (vanishing gradient) and V_θ stays ≈ −Aq² (FAILURES.md, E2).
   * ansatz="pilot" (default, φ = 1): g is the exact value of the pure-impact
     problem (γ = 0, Γ = 0), g = −Σᵢ A ηᵢ qᵢ² / (ηᵢ + A(T − t)), and −Σᵢ ηᵢqᵢ²/(T − t)
     when A = ∞. g carries the whole singularity; Φ_θ only learns the smooth
     correction due to risk aversion (and to Γ). A = ∞ is then allowed.
     For A = ∞ the pilot extends to any φ and to stochastic liquidity (T3):
     g = −Σᵢ ηᵢ(y)|qᵢ|^{1+φ}/(T − t)^φ, the cost of liquidating at constant
     speed with η frozen at its current value, which solves the pure-impact
     HJB without the y-dynamics. The correction then behaves like √(T − t)
     near T; `sqrt_tau=True` adds √(1 − t/T) to the network inputs.
2. Collocation law ν: t ~ U[0, T]; q from a mixture of a uniform box and a
   noisy TWAP pilot q₀(1 − t/T); y ~ N(0, stationary OU variance) clipped.
   Position constraint (T4): either a penalty outside the box (`box_penalty`)
   or the HJB on the box with the state-constraint condition on its faces
   (`state_constraint`).
3. The sup over v is replaced by its closed form (`model.hamiltonian`).

Residual normalisation: near t = T the terms of the residual scale like A²q²/η.
With `normalise=True` the residual is divided by 1 + |∂ₜV| + |H|, which keeps
the loss O(1) when A is large (relative residual).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from .config import ExecParams
from .model import ExecModel, Policy
from .nets import MLP
from .utils import Timer


@dataclass
class PINNConfig:
    width: int = 64
    depth: int = 3
    n_iter: int = 4000
    batch: int = 1024
    lr: float = 2e-3
    lr_final: float = 1e-5
    q_range: tuple[float, float] = (-0.25, 1.25)  # uniform box, in units of q_scale
    frac_pilot: float = 0.5  # share of points around the TWAP pilot
    pilot_noise: float = 0.1  # in units of q_scale
    normalise: bool = True
    ansatz: str = "pilot"  # "pilot" or "plain", see module docstring
    q_scale: float | None = None  # default: max(|q0|_inf, q_bound)
    y_clip: float = 4.0  # in stationary standard deviations
    sqrt_tau: bool = False  # add √(1 − t/T) as an input feature
    # T4: the state constraint |qᵢ| ≤ q_bound is replaced by a running penalty
    # −κ Σᵢ (|qᵢ| − q_bound)₊² in the HJB (the unconstrained problem has V = +∞).
    box_penalty: float = 0.0
    # T4, alternative to the penalty: the HJB is posed on the box itself. q is
    # drawn in the box (q_range is ignored), a share `frac_boundary` of the
    # points is put on its faces (a share `frac_corner` of those on a corner),
    # and there the sup of the Hamiltonian only runs over inward speeds
    # (`ExecModel.hjb_hamiltonian`). No information then comes from outside the box.
    state_constraint: bool = False
    frac_boundary: float = 0.2
    frac_corner: float = 0.1
    # ablation: same collocation points, but the unconstrained sup on the faces
    face_condition: bool = True
    # diagnostics of the T4 loop (defaults: off). A share `frac_near_corner` of the
    # points is drawn within `near_corner_width` of a corner of the box (both
    # coordinates); a share `rar_frac` is resampled among `rar_pool` times as many
    # candidates with probability ∝ |residual| (residual-based adaptive sampling).
    frac_near_corner: float = 0.0
    near_corner_width: float = 0.2
    frac_near_face: float = 0.0  # same, one coordinate only: within the width of a face
    rar_frac: float = 0.0
    rar_pool: int = 4


class ValueNet(nn.Module):
    """V_θ(t, q, y) = g(t, q) + (1 − t/T) c Φ_θ(t/T, q/q_s, y/y_s)."""

    def __init__(self, model: ExecModel, cfg: PINNConfig):
        super().__init__()
        self.model = model
        p = model.params
        if cfg.ansatz not in ("pilot", "plain"):
            raise ValueError(f"unknown ansatz {cfg.ansatz!r}")
        if cfg.ansatz == "pilot" and not math.isinf(p.A) and (
                p.phi != 1.0 or p.liquidity is not None):
            raise NotImplementedError(
                "with a finite A the pilot ansatz needs phi = 1 and constant eta; use A = inf")
        if cfg.ansatz == "plain" and math.isinf(p.A):
            raise ValueError("plain ansatz needs a finite A")
        self.ansatz = cfg.ansatz
        self.q_scale = cfg.q_scale or max(float(abs(p.q0_vec).max()), p.q_bound or 0.0)
        if self.q_scale == 0.0:
            raise ValueError("set PINNConfig.q_scale when q0 = 0 and there is no q_bound")
        liq = model.liquidity
        # stationary std of Y; 1 when Y is constant (ν = 0) to avoid 0/0
        self.y_scale = (liq.nu / math.sqrt(2 * liq.beta) if liq is not None and liq.nu > 0
                        else 1.0)
        self.v_scale = self.q_scale**2  # value scale: V ~ cost of liquidating q_s
        self.sqrt_tau = cfg.sqrt_tau
        self.box_penalty = cfg.box_penalty
        if cfg.box_penalty > 0 and p.q_bound is None:
            raise ValueError("box_penalty needs params.q_bound")
        self.state_constraint = cfg.state_constraint  # collocation in the box
        if cfg.state_constraint and p.q_bound is None:
            raise ValueError("state_constraint needs params.q_bound")
        # inward speeds only on the faces (the boundary condition itself)
        self.face_condition = cfg.state_constraint and cfg.face_condition
        in_dim = 1 + model.d + (1 if liq is not None else 0) + (1 if cfg.sqrt_tau else 0)
        self.phi = MLP(in_dim, 1, cfg.width, cfg.depth)

    def features(self, t: Tensor, q: Tensor, y: Tensor | None) -> Tensor:
        cols = [t / self.model.T, q / self.q_scale]
        if self.sqrt_tau:
            cols.append(torch.sqrt((1.0 - t / self.model.T).clamp_min(0.0)))
        if y is not None:
            cols.append(y / self.y_scale)
        return torch.cat(cols, dim=-1)

    def g(self, t: Tensor, q: Tensor, y: Tensor | None = None) -> Tensor:
        """Part of V that satisfies the terminal condition exactly, shape (n,)."""
        m = self.model
        if self.ansatz == "plain":
            return m.terminal_reward(q)
        tau = m.T - t  # (n, 1)
        if math.isinf(m.A):
            if m.phi == 1.0 and m.liquidity is None:
                return -(m.eta * q**2 / tau).sum(-1)
            return -(m.eta_at(y) * q.abs() ** (1.0 + m.phi) / tau**m.phi).sum(-1)
        return -(m.A * m.eta * q**2 / (m.eta + m.A * tau)).sum(-1)

    def forward(self, t: Tensor, q: Tensor, y: Tensor | None = None) -> Tensor:
        m = self.model
        out = self.phi(self.features(t, q, y)).squeeze(-1)
        return self.g(t, q, y) + (1.0 - t.squeeze(-1) / m.T) * self.v_scale * out


def hjb_residual(
    net: ValueNet, t: Tensor, q: Tensor, y: Tensor | None, normalise: bool = True
) -> Tensor:
    """HJB residual at collocation points, shape (n,). Builds the graph."""
    m = net.model
    t = t.requires_grad_(True)
    q = q.requires_grad_(True)
    inputs = [t, q] + ([y.requires_grad_(True)] if y is not None else [])
    V = net(t, q, y)
    grads = torch.autograd.grad(V.sum(), inputs, create_graph=True)
    V_t, V_q = grads[0].squeeze(-1), grads[1]
    ham = m.hjb_hamiltonian(q, V_q, y, state_constraint=net.face_condition)
    if net.box_penalty > 0:
        b = m.params.q_bound
        ham = ham - net.box_penalty * ((q.abs() - b).clamp_min(0.0) ** 2).sum(-1)
    res = V_t + ham
    scale = V_t.abs() + ham.abs()
    if y is not None:
        liq = m.liquidity
        V_y = grads[2]
        V_yy = torch.autograd.grad(V_y.sum(), y, create_graph=True)[0]
        gen = (-liq.beta * y * V_y + 0.5 * liq.nu**2 * V_yy).squeeze(-1)
        res = res + gen
        scale = scale + gen.abs()
    if normalise:
        res = res / (1.0 + scale.detach())
    return res


def sample_collocation(
    net: ValueNet, cfg: PINNConfig, n: int, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor, Tensor | None]:
    m = net.model
    kw = dict(dtype=m.q0.dtype, device=m.q0.device, generator=generator)
    t = torch.rand(n, 1, **kw) * m.T
    lo, hi = cfg.q_range
    if net.state_constraint:
        lo, hi = -m.params.q_bound / net.q_scale, m.params.q_bound / net.q_scale
    q_box = (lo + (hi - lo) * torch.rand(n, m.d, **kw)) * net.q_scale
    pilot = m.q0 * (1.0 - t / m.T)
    q_pil = pilot + cfg.pilot_noise * net.q_scale * torch.randn(n, m.d, **kw)
    use_pilot = torch.rand(n, 1, **kw) < cfg.frac_pilot
    q = torch.where(use_pilot, q_pil, q_box)
    if net.state_constraint:
        b = m.params.q_bound
        q = q.clamp(-b, b)
        # faces: one coordinate set to ±b; corners: all of them
        sign = torch.where(torch.rand(n, m.d, **kw) < 0.5, -1.0, 1.0).to(q.dtype)
        k = torch.randint(m.d, (n, 1), generator=generator, device=q.device)
        coord = torch.zeros(n, m.d, dtype=torch.bool, device=q.device).scatter_(1, k, True)
        on_bd = torch.rand(n, 1, **kw) < cfg.frac_boundary
        corner = torch.rand(n, 1, **kw) < cfg.frac_corner
        q = torch.where(on_bd & (coord | corner), sign * b, q)
        if cfg.frac_near_corner > 0:
            near = torch.rand(n, 1, **kw) < cfg.frac_near_corner
            s2 = torch.where(torch.rand(n, m.d, **kw) < 0.5, -1.0, 1.0).to(q.dtype)
            q_c = s2 * (b - cfg.near_corner_width * b * torch.rand(n, m.d, **kw))
            q = torch.where(near, q_c, q)
        if cfg.frac_near_face > 0:
            near = torch.rand(n, 1, **kw) < cfg.frac_near_face
            s1 = torch.where(torch.rand(n, 1, **kw) < 0.5, -1.0, 1.0).to(q.dtype)
            k1 = torch.randint(m.d, (n, 1), generator=generator, device=q.device)
            one = torch.zeros(n, m.d, dtype=torch.bool, device=q.device).scatter_(1, k1, True)
            x = s1 * (b - cfg.near_corner_width * b * torch.rand(n, 1, **kw))
            q = torch.where(near & one, x.expand_as(q), q)
    y = None
    if m.liquidity is not None:
        y = (net.y_scale * torch.randn(n, 1, **kw)).clamp(
            -cfg.y_clip * net.y_scale, cfg.y_clip * net.y_scale)
    return t, q, y


@dataclass
class PINNResult:
    net: ValueNet
    losses: list[float] = field(default_factory=list)
    seconds: float = 0.0

    def value(self, t: float, q, y: float | None = None) -> float:
        m = self.net.model
        tt = torch.tensor([[t]], dtype=m.q0.dtype)
        qq = torch.as_tensor(q, dtype=m.q0.dtype).reshape(1, m.d)
        yy = None if y is None else torch.tensor([[y]], dtype=m.q0.dtype)
        with torch.no_grad():
            return float(self.net(tt, qq, yy))

    def policy(self) -> Policy:
        """Feedback v*(t, q, y) = argmax_v [(∂_qV + Γᵀq)·v − Σ ηᵢ|vᵢ|^{1+φ}]."""
        net, m = self.net, self.net.model

        def pol(t: Tensor, q: Tensor, y: Tensor | None) -> Tensor:
            with torch.enable_grad():
                qq = q.detach().requires_grad_(True)
                V = net(t.detach(), qq, None if y is None else y.detach())
                V_q = torch.autograd.grad(V.sum(), qq)[0]
            return m.feedback(q.detach(), V_q, y).detach()

        return pol


def _rar(net, cfg, t, q, y, generator):
    """Replace a share `rar_frac` of the batch by points drawn among a pool of
    candidates with probability ∝ |residual| (no gradient flows through the choice)."""
    k = int(cfg.rar_frac * cfg.batch)
    tp, qp, yp = sample_collocation(net, cfg, cfg.rar_pool * k, generator)
    w = hjb_residual(net, tp, qp, yp, cfg.normalise).detach().abs() + 1e-12
    idx = torch.multinomial(w, k, replacement=False, generator=generator)
    t = torch.cat([t[k:], tp[idx].detach()])
    q = torch.cat([q[k:], qp[idx].detach()])
    if y is not None:
        y = torch.cat([y[k:], yp[idx].detach()])
    return t, q, y


def train_pinn(
    params: ExecParams,
    cfg: PINNConfig | None = None,
    generator: torch.Generator | None = None,
    log_every: int = 0,
) -> PINNResult:
    """Train V_θ by minimising the mean squared HJB residual (Adam, exp. decay)."""
    cfg = cfg or PINNConfig()
    model = ExecModel(params)
    net = ValueNet(model, cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.n_iter, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    res = PINNResult(net)
    with Timer() as tm:
        for it in range(cfg.n_iter):
            t, q, y = sample_collocation(net, cfg, cfg.batch, generator)
            if cfg.rar_frac > 0:
                t, q, y = _rar(net, cfg, t, q, y, generator)
            loss = hjb_residual(net, t, q, y, cfg.normalise).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            res.losses.append(loss.item())
            if log_every and it % log_every == 0:
                print(f"  pinn it {it:5d}  loss {loss.item():.3e}")
    res.seconds = tm.elapsed
    return res
