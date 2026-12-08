"""Regenerate every figure and table of the report.

    uv run python -m optimal_exec.make_all            # all experiments
    uv run python -m optimal_exec.make_all references # a subset
    uv run python -m optimal_exec.make_all t4 --fresh # recompute, ignore stored jobs

Writes results/figures, results/tables and results/tables/timings.csv. Each
training job stores its result in results/raw/<mode>/<experiment>/ as soon as
it ends: an interrupted run resumes there, and a second run only redraws the
figures and tables. Use --fresh after changing the code of an experiment.
"""

from __future__ import annotations

import argparse
import platform

import matplotlib

matplotlib.use("Agg")

import torch  # noqa: E402

from .experiments import EXPERIMENTS  # noqa: E402
from . import utils  # noqa: E402
from .utils import Timer, cache_dir, save_table, set_quick, setup_style, setup_torch  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*",
                        help=f"experiments to run among {list(EXPERIMENTS)} (default: all)")
    parser.add_argument("--quick", action="store_true",
                        help="divide training budgets by 10 (smoke test, not for the report)")
    parser.add_argument("--processes", type=int, default=None,
                        help="worker processes for seed-parallel runs (default: half the cores)")
    parser.add_argument("--fresh", action="store_true",
                        help="delete the stored job results of the selected experiments first")
    args = parser.parse_args(argv)
    names = args.names or list(EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"unknown experiments {sorted(unknown)}; choose among {list(EXPERIMENTS)}")

    setup_torch()
    setup_style()
    set_quick(args.quick)
    if args.fresh:
        import shutil

        for name in names:
            shutil.rmtree(cache_dir(name), ignore_errors=True)
    utils.PROCESSES = args.processes
    if args.quick:
        print("QUICK MODE: budgets / 10, results are not report-grade")
    print(f"python {platform.python_version()} | torch {torch.__version__} | "
          f"{platform.machine()} | threads {torch.get_num_threads()}")
    rows = []
    for name in names:
        print(f"[{name}] ...", flush=True)
        with Timer() as tm:
            EXPERIMENTS[name]()
        print(f"[{name}] done in {tm.elapsed:.1f} s")
        rows.append({"experiment": name, "seconds": round(tm.elapsed, 2)})
    save_table(rows, "timings" if names == list(EXPERIMENTS) else "timings_partial")


if __name__ == "__main__":
    main()
