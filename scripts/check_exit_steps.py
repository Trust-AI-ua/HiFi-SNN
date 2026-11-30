#!/usr/bin/env python3
"""Read-only check: full-test vs 2,000-flow-cohort early-exit stopping steps (C1 gate), flow by flow.

The full-test step vector is rebuilt exactly as scripts/neuro_confirm.py:exit_steps does (stored prefix logits,
stored per-step temperatures and gate; nothing is fitted), and compared with
  - results/journal_r2/exit_calibration/per_seed.csv (op C1-gate, mean_exit): the full-test means,
  - results/neuro/confirm/confirm.csv (mean_steps, mean_steps_full_test): the SANA-FE run summaries,
  - results/neuro/confirm/per_flow_<ds>_seed<S>_t2s_exit.csv (steps): the steps SANA-FE actually executed per flow.
Writes one CSV (the path given) and nothing else.

    python3 -I scripts/check_exit_steps.py <repo> <out.csv>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
CH = 4096
thr_all = json.loads((REPO / "results/journal_r2/exit_calibration/thresholds.json").read_text())
ps = pd.read_csv(REPO / "results/journal_r2/exit_calibration/per_seed.csv")
ps = ps[ps.op == "C1-gate"].set_index(["dataset", "seed"])
sel = pd.read_csv(REPO / "results/neuro/review/p5_selection/selected_policy.csv")
sel = sel[sel.policy == "C1-gate"].set_index(["dataset", "seed"])
conf = pd.read_csv(REPO / "results/neuro/confirm/confirm.csv")
conf = conf[conf.row == "t2s_exit"].set_index(["dataset", "seed"])
rows = []
for ds in ("edgeiiot", "toniot", "ciciot2023", "ciciomt2024"):
    for s in (42, 43, 44, 45, 46):
        thr = thr_all[f"{ds}/{s}"]
        z = np.load(REPO / f"results/neuro/inputs/{ds}_seed{s}.npz")
        T, samp, y = int(z["T"]), z["sample"], z["labels"]
        n_test = len(y)
        r = dict(dataset=ds, seed=s, n_test=n_test, n_cohort=len(samp), cohort_unique=len(np.unique(samp)),
                 cohort_min_per_class=int(np.bincount(y[samp]).min()), gate_c1=thr["gate_c1"])
        c = conf.loc[(ds, s)]
        r["confirm_mean_steps_cohort"] = c.mean_steps
        r["confirm_mean_steps_full_test"] = c.mean_steps_full_test
        r["per_seed_mean_exit_full_test"] = ps.loc[(ds, s)].mean_exit
        r["selected_policy_test_mean_exit"] = sel.loc[(ds, s)].test_mean_exit_step
        if thr["gate_c1"] is None:
            r.update(full_mean_rebuilt=float(T), cohort_mean_rebuilt=float(T), per_flow_file="none (gate disabled: full window)",
                     flows_compared=0, flows_equal=0, max_abs_diff=0)
            rows.append(r)
            continue
        p = np.load(REPO / f"results/prefix_outputs/{ds}/treespike/seed_{s}/test_prefix.npz")
        if not np.array_equal(p["labels"], y):
            raise SystemExit("prefix order differs")
        pl = p["prefix_logits"]
        tau = np.asarray(thr["tau"])[None, :, None]
        ex = np.empty(n_test, np.int64)
        for i in range(0, n_test, CH):
            zl = pl[i:i + CH].astype(np.float64) / tau
            zl -= zl.max(2, keepdims=True)
            pr = np.exp(zl); pr /= pr.sum(2, keepdims=True)
            fired = pr.max(2) >= thr["gate_c1"]
            ex[i:i + CH] = np.where(fired.any(1), fired.argmax(1), T - 1) + 1
        f = REPO / f"results/neuro/confirm/per_flow_{ds}_seed{s}_t2s_exit.csv"
        pf = pd.read_csv(f)
        if not np.array_equal(pf.flow.values, np.arange(len(samp))):
            raise SystemExit("per-flow file is not in cohort order")
        d = pf.steps.values - ex[samp]
        r.update(full_mean_rebuilt=ex.mean(), cohort_mean_rebuilt=ex[samp].mean(), per_flow_file=str(f.relative_to(REPO)),
                 flows_compared=len(pf), flows_equal=int((d == 0).sum()), max_abs_diff=int(np.abs(d).max()),
                 sanafe_executed_mean=pf.steps.mean(), sanafe_spike_match_all=bool(pf.matches.all()))
        rows.append(r)
R = pd.DataFrame(rows)
R["abs_diff_cohort_vs_full"] = (R.confirm_mean_steps_cohort - R.confirm_mean_steps_full_test).abs()
R.to_csv(OUT, index=False)
pd.set_option("display.width", 250)
print(R.drop(columns=["per_flow_file"]).round(4).to_string(index=False))
