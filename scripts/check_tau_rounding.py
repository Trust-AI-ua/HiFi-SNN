#!/usr/bin/env python3
"""Read-only check: does the 4-decimal rounding of the per-step temperatures in thresholds.json move early-exit steps?

results/journal_r2/exit_calibration/thresholds.json stores the C1 per-step temperatures as tau.round(4)
(scripts/r2_exit_calibration.py). per_seed.csv was computed with the unrounded temperatures; the neuromorphic runs
(scripts/neuro_confirm.py) read the rounded ones. This script refits the unrounded temperatures on validation with the
repository's own fit_tau (deterministic; checked to round to the stored values), applies the stored C1 gate to the
stored test prefix logits with both versions, and counts the test flows whose stopping step differs.

Reads: thresholds.json, results/prefix_outputs/<ds>/treespike/seed_<S>/{val,test}_prefix.npz,
       results/neuro/inputs/<ds>_seed<S>.npz (the 2,000-flow cohort, to count moved flows inside it).
Writes: one CSV (the path given). Nothing else.

    python3 -I scripts/check_tau_rounding.py <repo> <out.csv>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
sys.path.insert(0, str(REPO / "scripts"))
from r2_exit_calibration import fit_tau  # noqa: E402  (the fit that produced thresholds.json)

NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024"}


def softmax(z):          # as scripts/early_exit_sweep.py
    z = z - z.max(axis=2, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=2, keepdims=True)


def steps(z, tau, gate):
    p = softmax(z / tau[None, :, None])
    fired = p.max(2) >= gate
    return np.where(fired.any(1), fired.argmax(1), z.shape[1] - 1) + 1


thr = json.loads((REPO / "results/journal_r2/exit_calibration/thresholds.json").read_text())
rows = []
for ds in NAMES:
    for seed in (42, 43, 44, 45, 46):
        t = thr[f"{ds}/{seed}"]
        base = dict(benchmark=NAMES[ds], seed=seed, gate=t["gate_c1"])
        if t["gate_c1"] is None:
            rows.append(dict(base, flows_moved=0, largest_step_change=0, unrounded_mean=20.0, rounded_mean=20.0,
                             difference=0.0, flows_moved_in_cohort=0, note="gate not admitted: full window"))
            continue
        pre = REPO / f"results/prefix_outputs/{ds}/treespike/seed_{seed}"
        pv, pt = np.load(pre / "val_prefix.npz", allow_pickle=True), np.load(pre / "test_prefix.npz", allow_pickle=True)
        zv, zt, yv = pv["prefix_logits"].astype(np.float32), pt["prefix_logits"].astype(np.float32), pv["labels"]
        tau = np.array([fit_tau(zv[:, k], yv) for k in range(zv.shape[1])])
        if not np.allclose(tau.round(4), t["tau"], atol=0, rtol=0):
            raise SystemExit(f"{ds}/{seed}: refitted temperatures do not round to the stored ones")
        e_u = steps(zt, tau, t["gate_c1"])
        e_r = steps(zt, np.asarray(t["tau"]), t["gate_c1"])
        moved = np.flatnonzero(e_u != e_r)
        cohort = np.load(REPO / f"results/neuro/inputs/{ds}_seed{seed}.npz")["sample"]
        rows.append(dict(base, flows_moved=int(len(moved)), largest_step_change=int(np.abs(e_u - e_r).max()),
                         unrounded_mean=float(e_u.mean()), rounded_mean=float(e_r.mean()),
                         difference=float(e_u.mean() - e_r.mean()), flows_moved_in_cohort=int(np.isin(moved, cohort).sum()),
                         note=""))
R = pd.DataFrame(rows)
R.to_csv(OUT, index=False)
print(R.to_string(index=False))
print(f"\ntotal flows moved {int(R.flows_moved.sum())}; largest step change {int(R.largest_step_change.max())}; "
      f"largest |mean difference| {R.difference.abs().max():.6f} ({R.loc[R.difference.abs().idxmax(), 'benchmark']} "
      f"seed {R.loc[R.difference.abs().idxmax(), 'seed']}); moved flows inside the 2,000-flow cohorts {int(R.flows_moved_in_cohort.sum())}")
