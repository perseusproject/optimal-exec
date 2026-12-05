import math

import numpy as np
import pytest

from optimal_exec import closed_form as cf
from optimal_exec.config import T1_GAMMAS, T2_RHOS, t1_params, t2_params, t4_params

T = np.linspace(0.0, 1.0, 201)


@pytest.mark.parametrize("gamma", T1_GAMMAS)
def test_ac_infinite_A_matches_subject_formula(gamma):
    p = t1_params(gamma, A=math.inf)
    k = math.sqrt(gamma * 1.0 / (2 * 0.1))
    expected = np.sinh(k * (1 - T)) / np.sinh(k)
    np.testing.assert_allclose(cf.ac_inventory(T, p), expected, atol=1e-14)
    assert p.k == pytest.approx(k)


@pytest.mark.parametrize("gamma", T1_GAMMAS)
@pytest.mark.parametrize("A", [0.01, 0.1 * 2.0, 1.0, 1e3])  # tanh, const (γ=0.8), coth
def test_ac_h_solves_riccati(gamma, A):
    p = t1_params(gamma, A)
    t = np.linspace(0.0, 0.99, 50)
    eps = 1e-6
    dh = (cf.ac_h(t + eps, p) - cf.ac_h(t - eps, p)) / (2 * eps)
    h = cf.ac_h(t, p)
    np.testing.assert_allclose(dh, h**2 / 0.1 - gamma / 2, rtol=1e-5, atol=1e-6)
    assert cf.ac_h(1.0, p) == pytest.approx(A)


@pytest.mark.parametrize("gamma", T1_GAMMAS)
def test_ac_speed_is_feedback_and_derivative(gamma):
    p = t1_params(gamma, A=50.0)
    q, v = cf.ac_inventory(T, p), cf.ac_speed(T, p)
    np.testing.assert_allclose(v, -cf.ac_h(T, p) * q / 0.1, rtol=1e-10)
    eps = 1e-6
    t = np.linspace(0.01, 0.99, 50)
    dq = (cf.ac_inventory(t + eps, p) - cf.ac_inventory(t - eps, p)) / (2 * eps)
    np.testing.assert_allclose(dq, cf.ac_speed(t, p), rtol=1e-6)


def test_ac_converges_in_A():
    q_inf = cf.ac_inventory(T, t1_params(0.8, math.inf))
    errs = [np.max(np.abs(cf.ac_inventory(T, t1_params(0.8, A)) - q_inf)) for A in (10, 100, 1000)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] < 1e-3


@pytest.mark.parametrize("A", [5.0, 1e3, math.inf])
def test_lq_d1_matches_ac(A):
    p = t1_params(0.8, A)
    q, v = cf.lq_inventory(T, p)
    np.testing.assert_allclose(q[:, 0], cf.ac_inventory(T, p), atol=1e-8)
    np.testing.assert_allclose(v[:-1, 0], cf.ac_speed(T[:-1], p), rtol=1e-6, atol=1e-8)
    assert cf.lq_objective(p) == pytest.approx(cf.ac_objective(p), rel=1e-8)


def test_lq_rho0_does_not_use_asset2():
    p = t2_params(0.0, math.inf)
    q, _ = cf.lq_inventory(T, p)
    np.testing.assert_allclose(q[:, 1], 0.0, atol=1e-14)
    np.testing.assert_allclose(q[:, 0], cf.ac_inventory(T, t1_params(0.8, math.inf)), atol=1e-12)


@pytest.mark.parametrize("rho", T2_RHOS)
def test_lq_finite_A_converges_to_infinite_A(rho):
    q_inf, _ = cf.lq_inventory(T, t2_params(rho, math.inf))
    q_A, _ = cf.lq_inventory(T, t2_params(rho, 1e5))
    np.testing.assert_allclose(q_A, q_inf, atol=1e-4)
    assert cf.lq_objective(t2_params(rho, 1e5)) == pytest.approx(
        cf.lq_objective(t2_params(rho, math.inf)), rel=1e-4)


@pytest.mark.parametrize("rho", [0.5, 0.9])
def test_lq_infinite_A_satisfies_ode_and_objective(rho):
    p = t2_params(rho, math.inf)
    tt = np.linspace(0.0, 1.0, 20001)
    q, v = cf.lq_inventory(tt, p)
    np.testing.assert_allclose(q[-1], 0.0, atol=1e-12)
    # q'' = (γ/2) η⁻¹ Σ q
    acc = np.gradient(v, tt, axis=0)
    rhs = 0.5 * p.gamma * (q @ p.Sigma.T) / p.eta_vec
    np.testing.assert_allclose(acc[1:-1], rhs[1:-1], atol=1e-3)
    # J of the path = −q₀ᵀH(0)q₀; cross hedging must help when ρ ≠ 0
    assert cf.path_objective(tt, q, v, p) == pytest.approx(cf.lq_objective(p), rel=1e-6)
    assert cf.lq_objective(p) > cf.ac_objective(t1_params(0.8, math.inf))


def test_circle_benchmark():
    tt = np.linspace(0.0, 1.0, 20001)
    p = t4_params(A=math.inf)
    q, v = cf.circle_path(tt, +1)
    J = cf.path_objective(tt, q, v, p)
    assert J == pytest.approx(cf.circle_objective_exact(p, +1), abs=1e-6)
    assert J == pytest.approx(0.58, abs=0.01)
    q, v = cf.circle_path(tt, -1)
    assert cf.path_objective(tt, q, v, p) < 0
    # symmetric impact: the round trip earns no impact gain
    ps = t4_params(symmetric=True, A=math.inf)
    q, v = cf.circle_path(tt, +1)
    assert cf.path_objective(tt, q, v, ps) == pytest.approx(
        -0.1 * math.pi**2 - 0.0025, abs=1e-6)
