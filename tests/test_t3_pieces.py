"""Checks of the T3 building blocks (deterministic benchmark, pilot ansatz, devices)."""

import math

import numpy as np
import pytest
import torch

from optimal_exec import closed_form as cf
from optimal_exec.config import StochasticLiquidity, t1_params, t3_params
from optimal_exec.deterministic import best_deterministic_schedule, expected_eta, schedule_policy
from optimal_exec.model import ExecModel, simulate
from optimal_exec.pinn import PINNConfig, ValueNet, hjb_residual
from optimal_exec.policy import PolicyConfig, train_policy
from optimal_exec.utils import mc_ci95, seed_everything, setup_torch

setup_torch()


def test_deterministic_schedule_matches_exact_discrete_lq():
    p = t1_params(0.8, 1e3)
    s = best_deterministic_schedule(p, 200)
    assert s["J"] == pytest.approx(cf.lq_discrete(p, 200)["J"], rel=1e-10)
    s_inf = best_deterministic_schedule(t1_params(0.8, math.inf), 200)
    assert abs(s_inf["q"][-1]) < 1e-12


def test_expected_eta_matches_monte_carlo():
    p = t3_params(A=1e3)
    tr = simulate(lambda t, q, y: torch.zeros_like(q), ExecModel(p), 50, 200_000,
                  torch.Generator().manual_seed(0))
    mc = (0.1 * torch.exp(tr.y[:, :, 0])).mean(1).numpy()
    np.testing.assert_allclose(mc, expected_eta(tr.t.numpy(), p), rtol=1e-2)


def test_schedule_expected_value_matches_simulation():
    p = t3_params(A=1e3)
    s = best_deterministic_schedule(p, 50)
    tr = simulate(schedule_policy(s), ExecModel(p), 50, 100_000, torch.Generator().manual_seed(1))
    est = mc_ci95(tr.J)
    assert est.ci[0] - 1e-4 < s["J"] < est.ci[1] + 1e-4


@pytest.mark.parametrize("nu", [0.0, 1.0])
def test_generalised_pilot_solves_frozen_eta_pure_impact_hjb(nu):
    # γ = 0, Φ = 0: the residual reduces to the y-generator applied to g
    p = t3_params(A=math.inf, liquidity=StochasticLiquidity(nu=nu)).with_(gamma=0.0)
    net = ValueNet(ExecModel(p), PINNConfig(sqrt_tau=True))
    torch.nn.init.zeros_(net.phi.net[-1].weight)
    torch.nn.init.zeros_(net.phi.net[-1].bias)
    t = torch.rand(64, 1) * 0.99
    q = torch.randn(64, 1)
    y = 0.5 * torch.randn(64, 1)
    res = hjb_residual(net, t, q, y, normalise=False)
    g = net.g(t, q, y)
    expected = (-2.0 * y[:, 0] + 0.5 * nu**2) * g  # L_Y g with ∂_y g = ∂²_y g = g
    torch.testing.assert_close(res, expected, atol=1e-9, rtol=1e-9)


def test_pinn_inputs_finite_when_nu_is_zero():
    p = t3_params(A=math.inf, liquidity=StochasticLiquidity(nu=0.0))
    net = ValueNet(ExecModel(p), PINNConfig(sqrt_tau=True))
    V = net(torch.rand(8, 1) * 0.9, torch.rand(8, 1), torch.zeros(8, 1))
    assert torch.isfinite(V).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs the Apple GPU")
def test_policy_trained_on_gpu_evaluates_on_cpu_float64():
    p = t3_params(A=1e3)
    seed_everything(0)
    r = train_policy(p, PolicyConfig(n_steps=10, n_paths=32, n_iter=3),
                     torch.Generator(device="mps").manual_seed(0), device="mps",
                     dtype=torch.float32)
    pol = r.policy()
    v = pol(torch.zeros(4, 1), torch.ones(4, 1), torch.zeros(4, 1))
    assert v.dtype == torch.float64 and v.device.type == "cpu"
