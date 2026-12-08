"""Summary of `t4_state_constraint.py` (one line per variant, mean ± std over seeds)."""
from __future__ import annotations

import glob
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    Path(__file__).resolve().parents[1] / "results" / "diagnostics" / "t4_state_constraint")
R = [pickle.load(open(f, "rb")) for f in glob.glob(str(D / "*.pkl"))]
for r in R:
    if "error" in r:
        print("ERROR", r["job"], r["error"])
R = [r for r in R if "error" not in r]

# references: J*(0) and, per set, J*(point i) = J*(point i + 8)
refs = [r for r in R if r["job"]["kind"] == "ref"]
J00 = next((r["J"] for r in refs if "set" not in r["job"]), 1.06397)  # fallback: t4_main
JREF = defaultdict(lambda: np.full(8, np.nan))
for r in refs:
    if "set" in r["job"]:
        JREF[r["job"]["set"]][r["job"]["i"]] = r["J"]
        if not r["success"]:
            print("ref not converged", r["job"])
SETS = ("r=0.3", "r=0.9", "faces")
print(f"J*(0) = {J00:.5f}")
for s in SETS:
    print(f"J* {s:6s}", np.round(JREF[s], 4))
J_star = np.concatenate([np.tile(JREF[s], 2) for s in SETS])
SL = {s: slice(16 * k, 16 * k + 16) for k, s in enumerate(SETS)}


def ms(x, f="{:.3f}"):
    x = np.asarray(x, float)
    return (f + " ± " + f).format(x.mean(), x.std(ddof=1) if len(x) > 1 else 0.0)


def spurious(r) -> bool:
    return abs(r["V00"] / J00 - 1) > 0.25 or r["J0"] / J00 < 0.5


by = defaultdict(list)
for r in R:
    if r["job"]["kind"] == "pinn":
        by[(r["job"]["sym"], r["job"]["cfg"])].append(r)

order = ["penalty 1.5", "penalty 1.1", "box, no BC", "box + BC", "box + BC, 5% faces",
         "box + BC, 50% faces"]
print("\n=== Γ = (1 2; 0 1): ratios to the reference, mean ± std over seeds ===")
for c in order:
    rs = sorted(by[(False, c)], key=lambda r: r["job"]["seed"])
    if not rs:
        continue
    ok = [r for r in rs if not spurious(r)]
    print(f"\n[{c}] {len(rs)} seeds, spurious {len(rs) - len(ok)}"
          f" (seeds {[r['job']['seed'] for r in rs if spurious(r)]})")
    print("  per seed J0/J*:", " ".join(f"{r['J0'] / J00:.3f}" for r in rs))
    print("  per seed V00/J*:", " ".join(f"{r['V00'] / J00:.3f}" for r in rs))
    for lab, grp in (("all", rs), ("non-spurious", ok)):
        if not grp:
            continue
        line = [f"  {lab:12s} J0/J* {ms([r['J0'] / J00 for r in grp])}",
                f"V00/J* {ms([r['V00'] / J00 for r in grp])}"]
        for s in SETS:
            jr = [np.mean(r["J_pts"][SL[s]] / J_star[SL[s]]) for r in grp]
            vr = [np.mean(np.abs(r["V_pts"][SL[s]] / J_star[SL[s]] - 1)) for r in grp]
            line.append(f"{s}: J/J* {ms(jr)}, |V/J*-1| {ms(vr)}")
        print(" | ".join(line))
    res = {k: [np.mean([r["res"][t][k] for t in r["res"]]) for r in rs]
           for k in ("origin", "interior", "near faces", "faces", "outward share", "outward speed")}
    print("  residual (|res| normalised, mean over t = 0.1, 0.5, 0.9):",
          ", ".join(f"{k} {ms(v)}" for k, v in res.items()))
    print(f"  final loss {ms([r['final_loss'] for r in rs], '{:.2e}')}"
          f" | |v(0,0)| {ms([np.hypot(*r['v00']) for r in rs], '{:.2f}')} (exact ≈ 5.6)"
          f" | max |q_T| {max(r['abs_qT'] for r in rs):.1e}"
          f" | train {ms([r['train_seconds'] for r in rs], '{:.0f}')} s")

print("\n=== Γ symmetric (J* = 0, V(0, 0) = 0) ===")
for c in ("penalty 1.5", "box + BC"):
    rs = sorted(by[(True, c)], key=lambda r: r["job"]["seed"])
    if not rs:
        continue
    print(f"[{c}] {len(rs)} seeds: J0 {ms([r['J0'] for r in rs], '{:.4f}')}"
          f" | V00 {ms([r['V00'] for r in rs], '{:.4f}')}"
          f" | max |q| on the path {ms([np.abs(r['path']).max() for r in rs], '{:.3f}')}"
          f" | residual interior {ms([np.mean([r['res'][t]['interior'] for t in r['res']]) for r in rs])}"
          f" faces {ms([np.mean([r['res'][t]['faces'] for t in r['res']]) for r in rs])}")
