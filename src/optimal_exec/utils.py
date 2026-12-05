"""Reproducibility, error bars, timing and output helpers.

Rules of the subject: every number is mean ± std over at least 5 seeds, and
every Monte-Carlo estimate comes with its 95 % confidence interval.
"""

from __future__ import annotations

import csv
import math
import random
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from .config import FIG_DIR, SEEDS, TABLE_DIR


def setup_torch(threads: int | None = None) -> None:
    """Double precision everywhere (PDE residuals need it)."""
    torch.set_default_dtype(torch.float64)
    if threads is not None:
        torch.set_num_threads(threads)


def seed_everything(seed: int) -> torch.Generator:
    """Seed python, numpy and torch; return a dedicated torch generator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return torch.Generator().manual_seed(seed)


# --------------------------------------------------------------------------- #
# Error bars
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class SeedSummary:
    """Mean ± std (ddof = 1) of a scalar over seeds."""

    values: tuple[float, ...]
    seeds: tuple[int, ...]

    @property
    def mean(self) -> float:
        return float(np.mean(self.values))

    @property
    def std(self) -> float:
        return float(np.std(self.values, ddof=1)) if len(self.values) > 1 else 0.0

    def __str__(self) -> str:
        return fmt_pm(self.mean, self.std)


def run_seeds(
    f: Callable[[int], float | dict[str, float]], seeds: Sequence[int] = SEEDS
) -> SeedSummary | dict[str, SeedSummary]:
    """Run f(seed) for each seed (after seeding everything).

    f returns a float, or a dict of floats (one summary per key).
    """
    if len(seeds) < 5:
        raise ValueError("the subject requires at least 5 seeds")
    outs = []
    for s in seeds:
        seed_everything(s)
        outs.append(f(s))
    seeds = tuple(seeds)
    if isinstance(outs[0], dict):
        return {
            key: SeedSummary(tuple(float(o[key]) for o in outs), seeds) for key in outs[0]
        }
    return SeedSummary(tuple(float(o) for o in outs), seeds)


@dataclass(frozen=True)
class MCEstimate:
    """Monte-Carlo mean with its 95 % confidence interval (normal approx.)."""

    mean: float
    half_width: float
    n: int

    @property
    def ci(self) -> tuple[float, float]:
        return self.mean - self.half_width, self.mean + self.half_width

    def __str__(self) -> str:
        return f"{self.mean:.4g} [{self.ci[0]:.4g}, {self.ci[1]:.4g}]"


def mc_ci95(samples: torch.Tensor | np.ndarray | Iterable[float]) -> MCEstimate:
    if isinstance(samples, torch.Tensor):
        samples = samples.detach().cpu().numpy()
    elif not isinstance(samples, np.ndarray):
        samples = list(samples)
    x = np.asarray(samples, dtype=float).ravel()
    n = x.size
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    return MCEstimate(float(np.mean(x)), 1.96 * sd / math.sqrt(n), n)


def fmt_pm(mean: float, std: float, digits: int = 4) -> str:
    return f"{mean:.{digits}g} ± {std:.2g}"


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #


@dataclass
class Timer:
    """`with Timer() as tm: ...` then `tm.elapsed` (seconds)."""

    elapsed: float = 0.0
    _start: float = field(default=0.0, repr=False)

    def __enter__(self) -> Timer:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._start


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #


def save_table(rows: Sequence[dict], name: str) -> None:
    """Write rows to results/tables/<name>.csv and <name>.md."""
    if not rows:
        raise ValueError("empty table")
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    cols = list(rows[0].keys())
    with open(TABLE_DIR / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def cell(x) -> str:
        return f"{x:.6g}" if isinstance(x, float) else str(x)

    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
    (TABLE_DIR / f"{name}.md").write_text("\n".join(lines) + "\n")


def save_figure(fig, name: str) -> None:
    """Write results/figures/<name>.pdf (for the report) and .png (preview)."""
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Parallel runs and quick mode
# --------------------------------------------------------------------------- #

_QUICK = False
PROCESSES: int | None = None  # set by make_all --processes


def set_quick(flag: bool) -> None:
    """Quick mode divides training budgets by 10 (smoke tests only)."""
    global _QUICK
    _QUICK = flag


def is_quick() -> bool:
    return _QUICK


def budget(n: int) -> int:
    return max(n // 10, 10) if _QUICK else n


def _worker_init(quick: bool) -> None:
    torch.set_num_threads(1)
    setup_torch()
    set_quick(quick)


def parallel_map(fn: Callable, jobs: Sequence, processes: int | None = None) -> list:
    """Map a top-level function over jobs in worker processes (1 torch thread each).

    Each job must seed itself (e.g. via `seed_everything(job["seed"])`), so the
    results do not depend on scheduling. Order of the results = order of jobs.
    """
    import multiprocessing as mp
    import os

    processes = processes or PROCESSES or max(1, min(len(jobs), (os.cpu_count() or 2) - 1))
    if processes == 1:
        _worker_init(_QUICK)
        return [fn(j) for j in jobs]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes, initializer=_worker_init, initargs=(_QUICK,)) as pool:
        return pool.map(fn, jobs, chunksize=1)


class AsyncMap:
    """`parallel_map` that runs in the background while the caller does other
    work (e.g. GPU training in the main process). Use as a context manager;
    `get()` returns the results in job order. Leaving the block terminates the
    pool and all its workers, even on error (no orphan processes)."""

    def __init__(self, fn: Callable, jobs: Sequence, processes: int | None = None):
        import multiprocessing as mp
        import os

        n = processes or PROCESSES or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
        self._pool = mp.get_context("spawn").Pool(n, initializer=_worker_init,
                                                  initargs=(_QUICK,))
        self._res = self._pool.map_async(fn, jobs, chunksize=1)

    def get(self) -> list:
        return self._res.get()

    def __enter__(self) -> AsyncMap:
        return self

    def __exit__(self, *exc) -> None:
        self._pool.terminate()
        self._pool.join()


def best_device() -> str:
    """'mps' (Apple GPU) when available, else 'cpu'."""
    return "mps" if torch.backends.mps.is_available() else "cpu"
