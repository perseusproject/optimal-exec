"""Settings and helpers shared by the experiments (same budgets for every task)."""

from __future__ import annotations

import numpy as np

from ..pinn import PINNConfig
from ..policy import PolicyConfig
from ..utils import budget, fmt_pm

PINN_ITERS = 10_000
POLICY_ITERS = 3000
LR = 5e-3
A_POLICY = 1e3  # terminal penalty used to train the policy network
N_MAIN = 200  # Euler steps of the policy network
N_EVAL = 2000  # RK4 steps to evaluate a PINN feedback


def pinn_cfg(**kw) -> PINNConfig:
    return PINNConfig(**{"n_iter": budget(PINN_ITERS), "lr": LR, **kw})


def policy_cfg(n_steps: int = N_MAIN, **kw) -> PolicyConfig:
    return PolicyConfig(**{"n_steps": n_steps, "n_iter": budget(POLICY_ITERS), "lr": LR, **kw})


def select(results: list[dict], **where) -> list[dict]:
    return [r for r in results if all(r.get(k) == v for k, v in where.items())]


def mean_std(rs: list[dict], key: str) -> tuple[float, float]:
    x = np.array([r[key] for r in rs], dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def pm(rs: list[dict], key: str) -> str:
    return fmt_pm(*mean_std(rs, key), digits=3)
