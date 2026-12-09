# Optimal execution — LRR Projet 5

PINN on the HJB equation and policy networks for optimal execution
(impact, inventory risk, cross hedging, price manipulation).
Subject: `LRR_projets_validation.pdf`, pp. 13–14. Plan: [Roadmap.md](Roadmap.md).

## Usage

```bash
uv sync                                     # install
uv run pytest                               # checks closed forms, Hamiltonian, simulator
uv run python -m optimal_exec.make_all      # regenerate every figure and table into results/
uv run python -m optimal_exec.make_all t1           # a single experiment
uv run python -m optimal_exec.make_all t1 --quick   # smoke test, budgets / 10
uv run python -m optimal_exec.make_all t4 --fresh   # recompute, ignoring stored job results
```

Every number is a mean ± std over fixed seeds (5, or 20 for the robustness
checks) and every Monte-Carlo estimate comes with its 95 % CI. Each training
job stores its result in `results/raw/<quick|full>/<experiment>/` as soon as it
ends: an interrupted run resumes there, and a second run only redraws the
figures and tables. Use `--fresh` after changing the code of an experiment.
Figures (`results/figures/*.pdf`) are drawn at their printed size; LaTeX table
bodies (`results/tables/*.tex`) are `\input` by the report (`rapport/main.tex`).

Order of magnitude on 13 cores + Apple GPU, before the last budget changes:
T1 ≈ 40 min, T2 ≈ 35 min, T3 ≈ 1 h 30 (policy networks on the GPU),
T4 ≈ 1 h 15. Since then, the T1 PINN runs 2·10⁴ iterations (≈ 18 min for its
115 trainings) and the T2 PINN restarts bad seeds (≈ 7 min); the full timing is
to be measured by the final `make_all` run without cache. Killing `make_all` does
not kill its worker processes: check for orphans (`pgrep -f spawn_main`).

**Hardware.** The report's numbers were produced on an Apple M4 Pro. The T3
policy networks train on the Apple GPU (`mps`) in float32 when it is available,
and otherwise on the CPU in float64; every evaluation runs on the CPU in float64.
On a machine without an Apple GPU the pipeline runs unchanged, but T3 is slower
and its policy numbers can differ slightly from the report's (expected within
the Monte-Carlo CI: the float64 PINN already agrees with the float32 policy,
table 6 of the report). Every other experiment runs on the CPU in float64.

`diagnostics/` holds the one-off investigations behind [FAILURES.md](FAILURES.md)
(root causes of each failure, T4 boundary condition); their outputs go to
`results/diagnostics/` and are not needed for the report.

## Layout

| Module | Content |
| --- | --- |
| `config.py` | `ExecParams`, task presets `t1_params` … `t4_params`, seeds, output paths |
| `closed_form.py` | Almgren–Chriss for finite/infinite A (T1), multi-asset LQ (T2), circle benchmark (T4) |
| `model.py` | `ExecModel` (rewards, explicit Hamiltonian with optional state constraint, feedback), `simulate` (Euler + exact OU, position bounds by projection), `integrate_deterministic` (RK4 evaluator) |
| `nets.py` | `MLP` (tanh, Xavier) |
| `pinn.py` | solver (i): PINN on the HJB, hard terminal condition, pilot ansatz, A = ∞ allowed; T4: HJB on the box with the state-constraint condition on its faces |
| `deterministic.py` | best open-loop schedule (T3 benchmark), best round trip under the box constraint (T4 reference), optimum under a short-sale limit (D2) |
| `policy.py` | solver (ii): policy network trained through the simulation (pilot feedback + correction) |
| `utils.py` | seeding, `mc_ci95`, `Timer`, per-job result cache, parallel maps, print-size figure style, table/figure writers |
| `experiments/` | one module per experiment, registered in `experiments/__init__.py` |
| `make_all.py` | runs every experiment and records timings |

All computations are in float64. Failures are logged in [FAILURES.md](FAILURES.md).
