"""Checks of the D2 short-sale limit and of the T3 random initial liquidity state."""

import math

import numpy as np
import pytest
import torch

from optimal_exec import closed_form as cf
from optimal_exec.config import StochasticLiquidity, t1_params, t2_params, t3_params
from optimal_exec.deterministic import best_floored_schedule
from optimal_exec.model import ExecModel, simulate
from optimal_exec.policy import PolicyConfig, train_policy
from optimal_exec.utils import setup_torch

setup_torch()


def test_floor_projects_positions_and_charges_the_effective_speed():
    p = t2_params(0.9, 1e3).with_(q_min=(-math.inf, -0.1))
    tr = simulate(lambda t, q, y: torch.tensor([[0.0, -5.0]]).expand_as(q), ExecModel(p), 50, 1)
    assert tr.q[:, 0, 1].min().item() == pytest.approx(-0.1, abs=1e-15)
    assert torch.allclose(tr.v[-1, 0], torch.zeros(2, dtype=tr.v.dtype))  # stuck at the floor
    assert tr.q[:, 0, 0].min().item() == pytest.approx(1.0)  # asset 1 is not bounded


def test_closed_forms_refuse_a_floor():
    with pytest.raises(ValueError):
        cf.lq_discrete(t2_params(0.9, 1e3).with_(q_min=(-math.inf, 0.0)), 10)


@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_floored_schedule_matches_riccati_when_the_floor_is_slack(rho):
    p = t2_params(rho, 1e3)
    ref = cf.lq_discrete(p, 50)
    r = best_floored_schedule(p.with_(q_min=(-math.inf, -1.0)), 50)
    assert r["success"]
    assert r["J"] == pytest.approx(ref["J"], rel=1e-9)
    np.testing.assert_allclose(r["q"], ref["q"], atol=1e-6)


def test_no_short_selling_removes_the_cross_hedge_when_rho_is_positive():
    # with rho > 0 the hedge is a short position: c = 0 gives exactly asset 1 alone
    r = best_floored_schedule(t2_params(0.9, 1e3).with_(q_min=(-math.inf, 0.0)), 50)
    alone = cf.lq_discrete(t1_params(0.8, 1e3), 50)
    assert r["J"] == pytest.approx(alone["J"], rel=1e-9)
    assert np.abs(r["q"][:, 1]).max() < 1e-8


def test_simulate_starts_y_from_y_init():
    p = t3_params(A=1e3, liquidity=StochasticLiquidity(nu=0.0, beta=2.0))
    y0 = torch.tensor([[-1.0], [0.0], [0.7]], dtype=torch.float64)
    tr = simulate(lambda t, q, y: -q, ExecModel(p), 10, 3, y_init=y0)
    torch.testing.assert_close(tr.y[0], y0)
    torch.testing.assert_close(tr.y[-1], y0 * math.exp(-2.0))  # nu = 0: Y_T = Y_0 e^{-beta T}


def test_policy_training_with_a_y0_spread_runs():
    p = t3_params(A=1e3, liquidity=StochasticLiquidity(nu=1.0))
    cfg = PolicyConfig(n_steps=10, n_paths=8, n_iter=3, y0_spread=1.5)
    r = train_policy(p, cfg, torch.Generator().manual_seed(0))
    assert len(r.objectives) == 3 and all(np.isfinite(r.objectives))
