"""Summarise the root-cause runs of investigate.py."""
import glob
import pickle
from collections import defaultdict

import numpy as np

from pathlib import Path
D = Path(__file__).resolve().parents[1] / "results" / "diagnostics" / "root_causes"
R = [pickle.load(open(f, "rb")) for f in glob.glob(f"{D}/*.pkl")]
errs = [r for r in R if "error" in r]
for r in errs:
    print("ERROR", r["job"], r["error"])
by = defaultdict(list)
for r in R:
    if "error" not in r:
        by[r["job"]["kind"]].append(r)


def ms(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3g} ± {x.std(ddof=1) if len(x) > 1 else 0:.2g}"


print("\n=== T1 plain ansatz (kT = 2) ===")
g = defaultdict(list)
for r in by["t1plain"]:
    j = r["job"]
    key = (j["A"], "logtau" if j.get("logtau") else ("no-norm" if j.get("normalise") is False else "base"))
    g[key].append(r)
for k in sorted(g):
    rs = g[k]
    print(k, "err_q", ms([r["err_q"] for r in rs]), "| rel_V0", ms([r["rel_V0"] for r in rs]),
          "| rel_J", ms([r["rel_J"] for r in rs]), "| loss", ms([r["final_loss"] for r in rs]))
    print("    V rel err by tau:", {t: f"{np.mean([r['V_err_tau'][t] for r in rs]):.2g}"
                                   for t in rs[0]["V_err_tau"]})

print("\n=== T1 policy without pilot (kT = 2, N = 200) ===")
g = defaultdict(list)
for r in by["t1nopil"]:
    g[(r["job"]["A"], r["job"]["lr"])].append(r)
for k in sorted(g):
    rs = g[k]
    print(k, "gap", ms([r["gap"] for r in rs]), "| err_q", ms([r["err_q"] for r in rs]),
          "| v_last", ms([r["v_last"] for r in rs]), "vs", f"{rs[0]['vd_last']:.3g}",
          "| err_v_last", ms([r["err_v_last"] for r in rs]), "| err_v_rest", ms([r["err_v_rest"] for r in rs]))

print("\n=== T2 PINN ===")
g = defaultdict(list)
for r in by["t2"]:
    g[(r["job"]["rho"], r["job"]["cfg"])].append(r)
for k in sorted(g):
    rs = g[k]
    print(k, "err_q2", ms([r["err_q2"] for r in rs]), "at t", [round(r["t_err_q2"], 3) for r in rs],
          "| err_q1", ms([r["err_q1"] for r in rs]), "| rel_J", ms([r["rel_J"] for r in rs]),
          "| rel_V0", ms([r["rel_V0"] for r in rs]))

print("\n=== T3 PINN ===")
for nu in (1.0, 0.0):
    rs = [r for r in by["t3"] if r["job"]["nu"] == nu]
    if not rs:
        continue
    print(f"nu = {nu}, {len(rs)} seeds; V0 =", ms([r["V0"] for r in rs]))
    for N in (100, 300, 1000, 3000):
        x = [r["by_N"][N] for r in rs]
        print(f"  N={N:5d} J_det={x[0]['J_det']:.6f} J_adapt={ms([y['J_adapt'] for y in x])}"
              f" gain%={ms([y['gain_pct'] for y in x])} (hw {np.mean([y['diff_hw'] for y in x]):.1e})"
              f" V0/J_adapt-1={ms([r['V0'] / y['J_adapt'] - 1 for r, y in zip(rs, x)])}"
              f" sec={np.mean([y['sec'] for y in x]):.0f}")
    x = [r["policy_setting"] for r in rs]
    print("  policy setting (A=1e3, N=100): gain% =", ms([y["gain_pct"] for y in x]),
          "J_det", x[0]["J_det"])

print("\n=== T4 PINN ===")
for sym in (False, True):
    rs = sorted([r for r in by["t4pinn"] if r["job"]["sym"] == sym], key=lambda r: r["job"]["seed"])
    for r in rs:
        dv = np.array(r["dV_0.05"])
        print(f"sym={sym} seed={r['job']['seed']} J={r['J']:.4f} V00={r['V00']:.4f} v00={np.round(r['v00'], 3)}"
              f" t_leave={r['t_leave']:.3f} dV(0.05): min {dv.min():.4f} max {dv.max():.4f}"
              f" | J from 0.02·d: max {max(r['J_offset']):.4f} mean {np.mean(r['J_offset']):.4f}")

print("\n=== T4 policy from q0 = 0 ===")
g = defaultdict(list)
for r in by["t4pol"]:
    g[r["job"]["variant"]].append(r)
for k, rs in g.items():
    line = [f"{k:10s} J_final {ms([r['J'] for r in rs])}"]
    for i in (0, 10, 50, 200, 1000, 2999):
        line.append(f"it{i}: J {np.median([r['curve'][min(i, len(r['curve']) - 1)] for r in rs]):.2e}"
                    f" amp {np.median([r['amp'][min(i, len(r['amp']) - 1)] for r in rs]):.2e}")
    print(" | ".join(line))
