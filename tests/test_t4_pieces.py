"""Checks of the T4 building blocks (midpoint cross impact, box projection, reference)."""

import math

import numpy as np
import pytest
import torch

from optimal_exec import closed_form as cf
from optimal_exec.config import t4_params
from optimal_exec.deterministic import best_round_trip, discrete_objective
from optimal_exec.model import ExecModel, simulate
from optimal_exec.utils import setup_torch

setup_torch()


def _replay(q: np.ndarray):
    v = torch.tensor(np.diff(q, axis=0) * (q.shape[0] - 1))

    def pol(t, qq, y):
        i = int(round(t[0, 0].item() * (q.shape[0] - 1)))
        return v[i].reshape(1, -1)
    return pol


def test_symmetric_impact_gain_vanishes_exactly_on_discrete_round_trip():
    p = t4_params(symmetric=True, q_bound=None, A=1e3)
    rng = np.random.default_rng(0)
    q = np.vstack([np.zeros((1, 2)), rng.normal(size=(49, 2)), np.zeros((1, 2))])
    m = ExecModel(p)
    tr = simulate(_replay(q), m, 50, 1)
    # J = −impact − risk only: the symmetric gain telescopes to 0
    v = np.diff(q, axis=0) * 50
    expected = -(0.1 * v**2).sum() / 50 - 0.5 * 0.01 * (q[:-1] ** 2).sum() / 50
    assert tr.J.item() == pytest.approx(expected, rel=1e-12)


def test_simulate_and_discrete_objective_agree():
    p = t4_params(A=1e3, q_bound=None)
    tt = np.linspace(0, 1, 101)
    q, _ = cf.circle_path(tt, +1)
    J_sim = simulate(_replay(q), ExecModel(p), 100, 1).J.item()
    J_ref = discrete_objective(torch.tensor(q), p).item()
    assert J_sim == pytest.approx(J_ref, rel=1e-12)
    assert J_ref == pytest.approx(0.58, abs=0.02)


def test_box_projection_keeps_positions_in_bounds():
    p = t4_params()
    tr = simulate(lambda t, q, y: torch.full_like(q, 10.0), ExecModel(p), 50, 3)
    assert tr.q.abs().max().item() <= 1.0 + 1e-12
    assert torch.allclose(tr.v[-1], torch.zeros_like(tr.v[-1]))  # stuck at the bound


def test_reference_round_trip_beats_circle_and_scales_like_b_squared():
    r1 = best_round_trip(t4_params(A=math.inf), 100, n_starts=2)
    r2 = best_round_trip(t4_params(A=math.inf, q_bound=2.0), 100, n_starts=2)
    assert r1["J"] > 0.58
    assert np.abs(r1["q"]).max() <= 1.0 + 1e-12
    assert r2["J"] == pytest.approx(4.0 * r1["J"], rel=1e-6)
    rs = best_round_trip(t4_params(symmetric=True, A=math.inf), 100, n_starts=2)
    assert abs(rs["J"]) < 1e-8


def test_state_constraint_hamiltonian_keeps_only_inward_speeds():
    m = ExecModel(t4_params(A=math.inf))
    q = torch.tensor([[1.0, 0.0], [-1.0, 1.0], [0.5, 0.0]])
    p = torch.tensor([[1.0, 1.0], [-1.0, -2.0], [1.0, 1.0]])  # target ∂_qV + Γᵀq
    dV = p - q @ m.Gamma
    H = m.hjb_hamiltonian(q, dV, state_constraint=True)
    risk = 0.5 * 0.01 * (q**2).sum(-1)
    # face q₁ = +1, p₁ > 0 points outward: the q₁ part is 0.
    # corner (−1, +1): p₁ < 0 points outward (part 0), p₂ < 0 inward (kept).
    expected = torch.tensor([1 / 0.4, 4 / 0.4, 2 / 0.4]) - risk
    torch.testing.assert_close(H, expected)
    torch.testing.assert_close(H[2], m.hjb_hamiltonian(q, dV)[2])  # inside: unchanged


def test_state_constraint_collocation_lies_in_the_box_with_faces_and_corners():
    from optimal_exec.pinn import PINNConfig, ValueNet, sample_collocation

    p = t4_params(A=math.inf)
    cfg = PINNConfig(state_constraint=True, frac_pilot=0.0, q_range=(-1.5, 1.5))
    net = ValueNet(ExecModel(p), cfg)
    _, q, _ = sample_collocation(net, cfg, 40_000, torch.Generator().manual_seed(0))
    on = q.abs() == 1.0
    assert q.abs().max().item() <= 1.0
    assert on.any(-1).double().mean().item() == pytest.approx(0.2, abs=0.01)
    assert on.all(-1).double().mean().item() == pytest.approx(0.02, abs=0.004)
    assert (q[on.any(-1)] > 0).double().mean().item() == pytest.approx(0.5, abs=0.02)
