"""Settings and helpers shared by the experiments (same budgets for every task)."""

from __future__ import annotations

import numpy as np

from ..pinn import PINNConfig
from ..policy import PolicyConfig
from ..utils import budget, fmt_pm

PINN_ITERS = 10_000
POLICY_ITERS = 3000
LR = 5e-3
A_POLICY = 1e3  # terminal penalty used to train the policy network
N_MAIN = 200  # Euler steps of the policy network
N_EVAL = 2000  # RK4 steps to evaluate a PINN feedback


def pinn_cfg(**kw) -> PINNConfig:
    return PINNConfig(**{"n_iter": budget(PINN_ITERS), "lr": LR, **kw})


def policy_cfg(n_steps: int = N_MAIN, **kw) -> PolicyConfig:
    return PolicyConfig(**{"n_steps": n_steps, "n_iter": budget(POLICY_ITERS), "lr": LR, **kw})


def select(results: list[dict], **where) -> list[dict]:
    return [r for r in results if all(r.get(k) == v for k, v in where.items())]


def mean_std(rs: list[dict], key: str) -> tuple[float, float]:
    x = np.array([r[key] for r in rs], dtype=float)
    return float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0


def pm(rs: list[dict], key: str) -> str:
    return fmt_pm(*mean_std(rs, key), digits=3)


# --------------------------------------------------------------------------- #
# LaTeX tables (written next to the csv/md tables and \input by the report)
# --------------------------------------------------------------------------- #

SEEDS_ROBUST = tuple(range(20))  # robustness check of the 5-seed statistics


def tex_unc(mean: float, std: float | None = None, digits: int = 3,
            exp: int | None = None) -> str:
    r"""LaTeX "mean ± std", as the subject requires (rule 2): $1.0605\pm0.0007$,
    $(1.3\pm0.2)\cdot10^{-3}$. The std keeps one significant digit (two when it
    starts with 1) and the mean is rounded to the same decimal. Without std:
    `digits` significant digits (exact or deterministic values). With `exp`, the
    values are written in units of 10^exp (the column header states the unit)."""
    import math as _m

    if exp is not None:
        mean = mean / 10**exp
        std = None if std is None else std / 10**exp

    def sci(x: float) -> int:
        return int(_m.floor(_m.log10(abs(x)))) if x != 0 else 0

    if not np.isfinite(mean):  # empty selection
        return "--"
    if std is None or not np.isfinite(std) or std <= 1e-12 * abs(mean):  # no spread
        if mean == 0:
            return "$0$"
        e = sci(mean)
        if -3 <= e <= 3:
            return f"${mean:.{max(digits - 1 - e, 0)}f}$"
        return f"${mean / 10**e:.{digits - 1}f}\\cdot10^{{{e}}}$"
    e = sci(mean) if abs(mean) >= std else sci(std)
    shift = e if exp is None and not -2 <= e <= 2 else 0
    m, s = mean / 10**shift, std / 10**shift
    lead = int(f"{s:e}"[0])
    last = (1 if lead == 1 else 0) - sci(s)  # decimal place of the last digit shown
    if last < 0:  # std ≥ 10 (fixed unit): round to tens, hundreds…, not to units
        m, s = round(m, last), round(s, last)
    nd = max(last, 0)  # decimals shown
    body = f"{m:.{nd}f}\\pm{s:.{nd}f}"
    return f"${body}$" if shift == 0 else f"$({body})\\cdot10^{{{shift}}}$"


def tex_seconds(rs: list[dict], key: str = "seconds") -> str:
    """Mean wall-clock time, two significant digits and no spread: a run time
    depends on the machine and its load, not on the seed, so a ± over seeds
    would carry no information."""
    m = float(np.mean([r[key] for r in rs]))
    return f"{m:.2g}" if m < 100 else f"{m:.0f}"


def tex_unc_rs(rs: list[dict], key: str) -> str:
    return tex_unc(*mean_std(rs, key))


def save_tex_rows(rows: list[list[str]], name: str) -> None:
    """Write the body of a LaTeX tabular (rows joined by & and \\\\) to
    results/tables/<name>.tex; `\\midrule` rows are passed as ["\\midrule"]."""
    from ..config import TABLE_DIR

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    lines = [r[0] if len(r) == 1 and r[0].startswith("\\") else " & ".join(r) + r" \\"
             for r in rows]
    (TABLE_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n")
