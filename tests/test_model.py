import math

import numpy as np
import pytest
import torch

from optimal_exec import closed_form as cf
from optimal_exec.config import t1_params, t2_params, t3_params, t4_params
from optimal_exec.model import ExecModel, hamiltonian, optimal_speed, simulate
from optimal_exec.utils import mc_ci95, run_seeds, setup_torch

setup_torch()


@pytest.mark.parametrize("phi", [1.0, 0.5, 2.0])
def test_hamiltonian_is_the_sup(phi):
    eta = torch.tensor(0.1)
    p = torch.linspace(-2.0, 2.0, 41)
    vmax = 1.5 * optimal_speed(p, eta, phi).abs().max().item()
    v = torch.linspace(-vmax, vmax, 400001)
    brute = (p[:, None] * v[None, :] - eta * v.abs()[None, :] ** (1 + phi)).max(dim=1).values
    torch.testing.assert_close(hamiltonian(p, eta, phi), brute, atol=1e-6, rtol=1e-6)
    if phi == 0.5:
        torch.testing.assert_close(hamiltonian(p, eta, phi), 4 / 27 * p.abs() ** 3 / eta**2)


def test_optimal_speed_has_finite_gradient_at_zero():
    # φ ≤ 1 only: for φ > 1, v* ∝ |p|^{1/φ} is not differentiable at 0.
    for phi in (1.0, 0.5):
        p = torch.zeros(3, requires_grad=True)
        optimal_speed(p, torch.tensor(0.1), phi).sum().backward()
        assert torch.isfinite(p.grad).all()


def _ac_feedback(params):
    def policy(t, q, y):
        h = float(cf.ac_h(t[0, 0].item(), params))
        return -h * q / params.eta_vec[0]
    return policy


def test_simulated_closed_form_policy_recovers_value():
    p = t1_params(0.8, A=100.0)
    model = ExecModel(p)
    J = [simulate(_ac_feedback(p), model, n, n_paths=2).J.mean().item() for n in (500, 1000, 2000)]
    exact = cf.ac_objective(p)
    errs = [abs(j - exact) for j in J]
    assert errs[2] < errs[1] < errs[0]  # O(h) Euler error
    assert errs[2] / abs(exact) < 2e-3


def test_hjb_residual_of_exact_solution_vanishes():
    p = t2_params(0.9, A=50.0)
    model = ExecModel(p)
    tt = 0.3
    H = torch.tensor(cf.lq_H(tt, p))
    eps = 1e-5
    dH = torch.tensor((cf.lq_H(tt + eps, p) - cf.lq_H(tt - eps, p)) / (2 * eps))
    q = torch.randn(64, 2, dtype=torch.float64)
    dV_dt = -((q @ dH) * q).sum(-1)
    dV_dq = -2 * q @ H
    residual = dV_dt + model.hjb_hamiltonian(q, dV_dq)
    assert residual.abs().max() < 1e-6


def test_running_reward_with_cross_impact():
    model = ExecModel(t4_params())
    q = torch.tensor([[1.0, 0.0]])
    v = torch.tensor([[0.0, 1.0]])
    # qᵀΓv = Γ₁₂ = 2 ; temp = 0.1 ; risk = 0.005
    assert model.running_reward(q, v).item() == pytest.approx(2 - 0.1 - 0.005)


def test_stochastic_liquidity_simulation_and_seeds():
    p = t3_params(A=100.0)
    model = ExecModel(p)

    def twap(t, q, y):
        return -torch.ones_like(q) / p.T

    def one_seed(seed):
        g = torch.Generator().manual_seed(seed)
        tr = simulate(twap, model, n_steps=100, n_paths=4000, generator=g)
        assert tr.y.shape == (101, 4000, 1)
        return tr.J.mean().item()

    s = run_seeds(one_seed)
    # OU stationary variance ν²/2β = 0.25; E[η] at time t = η̄ exp(Var(Y_t)/2)
    g = torch.Generator().manual_seed(0)
    tr = simulate(twap, model, n_steps=200, n_paths=20000, generator=g)
    assert tr.y[-1].var().item() == pytest.approx(0.25 * (1 - math.exp(-4)), rel=0.05)
    est = mc_ci95(tr.J)
    assert est.ci[0] < est.mean < est.ci[1]
    assert s.std > 0 and np.isfinite(s.mean)
