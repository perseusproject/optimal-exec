"""Solver (ii): policy network trained by simulation, as in deep hedging.

v_θ(t, q, y) is a feedback network. We simulate the Euler scheme of
`model.simulate` and maximise the Monte-Carlo estimate of J by gradient ascent
through the simulation (pathwise gradients). The policy only sees the current
state (t_i, q_i, y_i), so there is no information leak.

Inputs are normalised (t/T, q/q_s, y/y_s) and the output is scaled by
v_s = q_s/T (the TWAP speed).

Pilot (default): v_θ = v_pilot + v_s · MLP, with the pure-impact feedback
    v_pilot,i(t, q) = −A qᵢ / (ηᵢ + A(T − t)).
For γ = 0, Γ = 0, φ = 1 it is the exact optimum of the continuous problem and
also of its Euler discretisation (the discrete Riccati recursion gives
1/Pᵢ = 1/A + (T − tᵢ)/η). It keeps q_T ≈ 0 by construction, which removes the
stiff direction (∝ A) that the terminal penalty creates in parameter space.
Without it, Adam at lr = 5e-3 is unstable for A = 1e3 (gap 12.7 %, 0.29 % at
lr = 1e-3); at N = 200 there is no boundary layer to learn, since h ≫ η/A
(FAILURES.md, E3).
With stochastic liquidity the pilot uses η̄.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from .config import ExecParams
from .model import ExecModel, Policy, Trajectories, simulate
from .nets import MLP
from .utils import Timer


@dataclass
class PolicyConfig:
    width: int = 64
    depth: int = 3
    n_steps: int = 100
    n_paths: int = 1  # 1 is enough when the problem is deterministic (T1, T2, T4)
    n_iter: int = 3000
    lr: float = 5e-3
    lr_final: float = 1e-5
    q_scale: float | None = None  # default: max(|q0|_inf, q_bound)
    pilot: bool = True
    # T4: start the training paths from q₀ + U[−s, s]^d (path 0 stays at q₀),
    # so that the feedback is learned on the whole box and not only along the
    # current trajectory. 0 = all paths start at q₀.
    q0_spread: float = 0.0
    # fraction of the iterations that use the spread; the remaining ones
    # fine-tune on the actual problem (all paths from q₀)
    spread_fraction: float = 1.0
    # T3: start the training paths from Y₀ ~ U[y₀ − s, y₀ + s] (path 0 stays
    # at y₀), so that the feedback is learned for any initial liquidity state
    # and not only around the y₀ of the problem. 0 = all paths start at y₀.
    y0_spread: float = 0.0


class PolicyNet(nn.Module):
    def __init__(self, model: ExecModel, cfg: PolicyConfig):
        super().__init__()
        self.model = model
        p = model.params
        self.q_scale = cfg.q_scale or max(float(abs(p.q0_vec).max()), p.q_bound or 0.0)
        if self.q_scale == 0.0:
            raise ValueError("set PolicyConfig.q_scale when q0 = 0 and there is no q_bound")
        liq = model.liquidity
        # stationary std of Y; 1 when Y is constant (ν = 0) to avoid 0/0
        self.y_scale = (liq.nu / math.sqrt(2 * liq.beta) if liq is not None and liq.nu > 0
                        else 1.0)
        self.v_scale = self.q_scale / model.T
        self.pilot = cfg.pilot
        in_dim = 1 + model.d + (1 if liq is not None else 0)
        self.net = MLP(in_dim, model.d, cfg.width, cfg.depth)

    def forward(self, t: Tensor, q: Tensor, y: Tensor | None = None) -> Tensor:
        cols = [t / self.model.T, q / self.q_scale]
        if y is not None:
            cols.append(y / self.y_scale)
        v = self.v_scale * self.net(torch.cat(cols, dim=-1))
        if self.pilot:
            m = self.model
            v = v - m.A * q / (m.eta + m.A * (m.T - t))
        return v


@dataclass
class PolicyResult:
    net: PolicyNet
    cfg: PolicyConfig
    objectives: list[float] = field(default_factory=list)  # training J per iteration
    seconds: float = 0.0

    def policy(self) -> Policy:
        """The trained feedback, on cpu in float64 (evaluation precision)."""
        net = copy.deepcopy(self.net).to("cpu").to(torch.float64)  # mps has no float64
        net.model = ExecModel(self.net.model.params)

        def pol(t: Tensor, q: Tensor, y: Tensor | None) -> Tensor:
            return net(t, q, y).detach()

        return pol


def train_policy(
    params: ExecParams,
    cfg: PolicyConfig | None = None,
    generator: torch.Generator | None = None,
    log_every: int = 0,
    device: str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> PolicyResult:
    """Maximise the simulated objective J(v_θ) with Adam (exp. lr decay).

    `device="mps", dtype=torch.float32` trains on the Apple GPU (no float64
    there); `generator` must then live on that device. `PolicyResult.policy()`
    always returns a cpu/float64 copy for evaluation.
    """
    cfg = cfg or PolicyConfig()
    if math.isinf(params.A):
        raise ValueError("policy training needs a finite terminal penalty A")
    model = ExecModel(params, device=device, dtype=dtype)
    net = PolicyNet(model, cfg).to(device, dtype)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    gamma = (cfg.lr_final / cfg.lr) ** (1.0 / max(cfg.n_iter, 1))
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma)
    res = PolicyResult(net, cfg)
    with Timer() as tm:
        for it in range(cfg.n_iter):
            q_init = None
            if cfg.q0_spread > 0 and it < cfg.spread_fraction * cfg.n_iter:
                u = torch.rand(cfg.n_paths, model.d, dtype=dtype, device=device,
                               generator=generator)
                q_init = model.q0 + cfg.q0_spread * (2.0 * u - 1.0)
                q_init[0] = model.q0
            y_init = None
            if cfg.y0_spread > 0 and model.liquidity is not None:
                u = torch.rand(cfg.n_paths, 1, dtype=dtype, device=device, generator=generator)
                y_init = model.liquidity.y0 + cfg.y0_spread * (2.0 * u - 1.0)
                y_init[0] = model.liquidity.y0
            tr = simulate(net, model, cfg.n_steps, cfg.n_paths, generator, keep_paths=False,
                          q_init=q_init, y_init=y_init)
            J = tr.J.mean()
            opt.zero_grad(set_to_none=True)
            (-J).backward()
            opt.step()
            sched.step()
            res.objectives.append(J.item())
            if log_every and it % log_every == 0:
                print(f"  policy it {it:5d}  J {J.item():.6f}")
    res.seconds = tm.elapsed
    return res


def evaluate(
    policy: Policy,
    params: ExecParams,
    n_steps: int,
    n_paths: int = 1,
    generator: torch.Generator | None = None,
) -> Trajectories:
    """Simulate a trained policy without building a graph."""
    model = ExecModel(params)
    with torch.no_grad():
        return simulate(policy, model, n_steps, n_paths, generator)
