"""Fast checks of the solvers (small budgets; accuracy is measured in experiments/t1)."""

import math

import numpy as np
import pytest
import torch

from optimal_exec import closed_form as cf
from optimal_exec.config import t1_params, t2_params, t3_params
from optimal_exec.model import ExecModel, integrate_deterministic, simulate
from optimal_exec.pinn import PINNConfig, ValueNet, hjb_residual, train_pinn
from optimal_exec.policy import PolicyConfig, PolicyNet, evaluate, train_policy
from optimal_exec.utils import seed_everything, setup_torch

setup_torch()


@pytest.mark.parametrize("A", [1.0, 100.0, 1e4])
def test_lq_discrete_matches_simulated_feedback_and_converges(A):
    p = t1_params(0.8, A)
    disc = cf.lq_discrete(p, 200)
    v = torch.tensor(disc["v"])

    def pol(t, q, y):  # replay the discrete optimum
        i = int(round(t[0, 0].item() * 200))
        return v[i].reshape(1, 1)

    tr = simulate(pol, ExecModel(p), 200, 1)
    assert tr.J.item() == pytest.approx(disc["J"], rel=1e-12)
    errs = [abs(cf.lq_discrete(p, n)["J"] / cf.ac_objective(p) - 1) for n in (100, 200, 400)]
    assert errs[0] > errs[1] > errs[2]
    assert errs[1] / errs[2] == pytest.approx(2.0, rel=0.1)  # O(1/N)


def test_lq_discrete_multiasset():
    p = t2_params(0.9, 100.0)
    disc = cf.lq_discrete(p, 2000)
    assert disc["J"] == pytest.approx(cf.lq_objective(p), rel=5e-3)


def test_rk4_evaluator_is_fourth_order_on_exact_feedback():
    p = t1_params(5.0, 100.0)

    def pol(t, q, y):
        return -float(cf.ac_h(t[0, 0].item(), p)) * q / 0.1

    errs = [abs(integrate_deterministic(pol, ExecModel(p), n).J.item() / cf.ac_objective(p) - 1)
            for n in (200, 400)]
    assert errs[1] < 1e-6
    assert errs[0] / errs[1] > 8


def test_pilot_ansatz_has_exact_terminal_condition_and_zero_residual_when_gamma_0():
    for A in (10.0, math.inf):
        p = t1_params(0.8, A).with_(gamma=0.0)
        net = ValueNet(ExecModel(p), PINNConfig())
        torch.nn.init.zeros_(net.phi.net[-1].weight)
        torch.nn.init.zeros_(net.phi.net[-1].bias)
        t = torch.rand(64, 1) * 0.99
        q = torch.randn(64, 1)
        res = hjb_residual(net, t, q, None, normalise=False)
        assert res.abs().max() < 1e-9  # g solves the pure-impact HJB exactly
    p = t1_params(0.8, 10.0)
    net = ValueNet(ExecModel(p), PINNConfig())
    q = torch.randn(8, 1)
    torch.testing.assert_close(net(torch.ones(8, 1), q), -10.0 * q[:, 0] ** 2)


def test_pilot_policy_is_discrete_optimum_when_gamma_0():
    p = t1_params(0.8, 50.0).with_(gamma=0.0)
    net = PolicyNet(ExecModel(p), PolicyConfig())
    torch.nn.init.zeros_(net.net.net[-1].weight)
    torch.nn.init.zeros_(net.net.net[-1].bias)
    tr = evaluate(net, p, 100)
    assert tr.J.item() == pytest.approx(cf.lq_discrete(p, 100)["J"], rel=1e-12)


def test_solvers_learn_quickly_t1():
    p = t1_params(0.8, math.inf)
    r = train_pinn(p, PINNConfig(n_iter=600, lr=5e-3, batch=512), seed_everything(0))
    tr = integrate_deterministic(r.policy(), ExecModel(p), 400)
    assert abs(tr.J.item() / cf.ac_objective(p) - 1) < 2e-2
    assert abs(tr.q[-1].item()) < 1e-4

    p = t1_params(0.8, 1e3)
    r = train_policy(p, PolicyConfig(n_steps=50, n_iter=300), seed_everything(0))
    J = evaluate(r.policy(), p, 50).J.item()
    assert J / cf.lq_discrete(p, 50)["J"] - 1 < 1e-2


def test_solvers_run_with_stochastic_liquidity():
    p = t3_params(A=100.0)
    r = train_policy(p, PolicyConfig(n_steps=20, n_paths=64, n_iter=5), seed_everything(0))
    tr = evaluate(r.policy(), p, 20, n_paths=128, generator=torch.Generator().manual_seed(1))
    assert np.isfinite(tr.J.numpy()).all()
    r = train_pinn(p, PINNConfig(n_iter=5, ansatz="plain", batch=64), seed_everything(0))
    assert np.isfinite(r.losses).all()
