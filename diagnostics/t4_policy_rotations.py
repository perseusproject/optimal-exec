"""Which of the 4 equivalent optimal loops (rotations by 90°) does each policy seed find?

Retrains the T4 policy exactly as in experiments/t4.py and compares each learned path
with the four rotations R^k q_ref of the reference loop (sup distance).
Run: `uv run python diagnostics/t4_policy_rotations.py` (≈ 5 min on 5 cores).
"""
import numpy as np
import torch

from optimal_exec.config import SEEDS, t4_params
from optimal_exec.deterministic import best_round_trip
from optimal_exec.experiments.t4 import _run
from optimal_exec.utils import parallel_map

if __name__ == "__main__":
    ref = best_round_trip(t4_params(A=1e3), 200)["q"]
    R = np.array([[0.0, -1.0], [1.0, 0.0]])
    rs = parallel_map(_run, [{"kind": "policy", "sym": False, "seed": s} for s in SEEDS])
    for r in rs:
        d = [np.abs(r["q"] - ref @ np.linalg.matrix_power(R, k).T).max() for k in range(4)]
        k = int(np.argmin(d))
        print(f"seed {r['seed']}: J = {r['J']:.5f}, closest rotation {90 * k:3d} deg "
              f"(sup distance {d[k]:.3f}; others {np.round(np.delete(d, k), 2)})")
