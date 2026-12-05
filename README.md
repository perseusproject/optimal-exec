# Optimal execution — LRR Projet 5

PINN on the HJB equation and policy networks for optimal execution
(impact, inventory risk, cross hedging, price manipulation).
Subject: `LRR_projets_validation.pdf`, pp. 13–14. Plan: [Roadmap.md](Roadmap.md).

## Usage

```bash
uv sync                                     # install
uv run pytest                               # checks closed forms, Hamiltonian, simulator
uv run python -m optimal_exec.make_all      # regenerate every figure and table into results/
uv run python -m optimal_exec.make_all t1           # a single experiment (~15 min on 10 cores)
uv run python -m optimal_exec.make_all t1 --quick   # smoke test, budgets / 10
```

## Layout

| Module | Content |
| --- | --- |
| `config.py` | `ExecParams`, task presets `t1_params` … `t4_params`, seeds, output paths |
| `closed_form.py` | Almgren–Chriss for finite/infinite A (T1), multi-asset LQ (T2), circle benchmark (T4) |
| `model.py` | `ExecModel` (rewards, explicit Hamiltonian, feedback), `simulate` (Euler + exact OU), `integrate_deterministic` (RK4 evaluator) |
| `nets.py` | `MLP` (tanh, Xavier) |
| `pinn.py` | solver (i): PINN on the HJB, hard terminal condition, pilot ansatz, A = ∞ allowed |
| `policy.py` | solver (ii): policy network trained through the simulation (pilot feedback + correction) |
| `utils.py` | seeding, `run_seeds` (mean ± std, ≥ 5 seeds), `mc_ci95`, `Timer`, table/figure writers |
| `experiments/` | one module per experiment, registered in `experiments/__init__.py` |
| `make_all.py` | runs every experiment and records timings |

All computations are in float64. Failures are logged in [FAILURES.md](FAILURES.md).
