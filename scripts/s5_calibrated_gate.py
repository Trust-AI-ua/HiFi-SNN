#!/usr/bin/env python3
"""Table S5(b), "deployed" rows, recomputed with the temperature-scaled (C1) early-exit gate.

The stored memory-inclusive sweep (results/deployment/energy_crossover_iot.csv, written by
scripts/deployment_energy2.py --iot from results/deployment/deployment_measurements.csv, commit 25956276) prices the
deployed Tree-to-Spike row with the UNCALIBRATED validation gate (results/early_exit/selected_test.csv). Every other
early-exit result in the paper uses the temperature-scaled gate (results/journal_r2/exit_calibration). This script
re-prices only the Tree-to-Spike t2s_exit rows of the four IoT benchmarks, seed 42, with the C1 gate and leaves every
other input, price and rule unchanged. It reads stored files only and writes to results/journal_r2/s5_calibrated_gate/.

How the measurement script uses the exit (scripts/deployment_measure.py, t2s_exit rows), reproduced here unchanged:
  - a MEAN stopping step, not per-flow steps: sops = mean over all test flows of cum_sops[:, round(mean_exit) - 1]
    from results/prefix_outputs/<ds>/treespike/seed_42/test_prefix.npz (cumulative SOPs of the full-window pass);
  - the unrounded mean_exit also sets the membrane-state term of scripts/deployment_energy2.py:row_energy;
  - the row is used only where the gate is admitted (make_dep_systems_table.deployed); otherwise t2s_full ships.
C1 gate, seed 42: mean_exit and gate from results/journal_r2/exit_calibration/per_seed.csv (op C1-gate) and
thresholds.json (gate_c1 None = exit disabled).

Guards (the run stops if one fails): the stored sweep is reproduced exactly from the stored measurements by the same
code; the stored t2s_full and t2s_exit SOPs are reproduced exactly from the prefix files at their stored mean steps;
per_seed.csv and thresholds.json agree on which seeds admit the gate.

    .venv/bin/python -I scripts/s5_calibrated_gate.py
Output: results/journal_r2/s5_calibrated_gate/{t2s_rows_c1.csv, energy_crossover_iot_c1.csv, comparison.csv,
        system_totals_nJ.csv, SUMMARY.md}
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from deployment_energy2 import IOT, table          # noqa: E402  (pricing and averaging, unchanged)
from make_dep_systems_table import deployed        # noqa: E402  (which Tree-to-Spike row ships)

OUT = REPO / "results/journal_r2/s5_calibrated_gate"
SEED = 42
SRAM = (5, 10, 20, 50, 100)
NAMES = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024"}


def sweep(d: pd.DataFrame) -> pd.DataFrame:
    """The deployed and full-window sweeps of deployment_energy2.py --iot, full precision kept beside the rounding."""
    rec = []
    dep = deployed(d)
    dep = dep[dep.dataset.isin(IOT)]
    fw = d[d.dataset.isin(IOT) & d.system.isin(["dnn_tree", "vanilla_snn", "t2s_full"])].copy()
    fw.loc[fw.system == "t2s_full", "system"] = "t2s_deployed"
    for cfg, x in (("deployed", dep), ("full_window", fw)):
        for reuse in (False, True):
            for s in SRAM:
                t = table(x, sram=s, reuse=reuse)
                rec.append(dict(config=cfg, model="reuse" if reuse else "cold", sram_pJ=s,
                                ratio=round(t["dnn_tree"] / t["t2s_deployed"], 2),
                                vs_vanilla_snn=round(t["vanilla_snn"] / t["t2s_deployed"], 2),
                                ratio_full=t["dnn_tree"] / t["t2s_deployed"],
                                vs_vanilla_snn_full=t["vanilla_snn"] / t["t2s_deployed"],
                                e_tot_t2s_nJ=t["t2s_deployed"] / 1000, e_tot_dnn_nJ=t["dnn_tree"] / 1000,
                                e_tot_vanilla_nJ=t["vanilla_snn"] / 1000))
    return pd.DataFrame(rec)


def main():
    meas = pd.read_csv(REPO / "results/deployment/deployment_measurements.csv", comment="#")
    meas = meas[meas.seed == SEED]
    stored = pd.read_csv(REPO / "results/deployment/energy_crossover_iot.csv")
    old = sweep(meas)
    chk = old.merge(stored, on=["config", "model", "sram_pJ"], suffixes=("", "_stored"))
    if len(chk) != len(stored) or not (np.isclose(chk.ratio, chk.ratio_stored) & np.isclose(chk.vs_vanilla_snn, chk.vs_vanilla_snn_stored)).all():
        raise SystemExit("guard: the stored sweep is not reproduced from the stored measurements")

    ps = pd.read_csv(REPO / "results/journal_r2/exit_calibration/per_seed.csv")
    ps = ps[(ps.op == "C1-gate") & (ps.seed == SEED)].set_index("dataset")
    thr = json.loads((REPO / "results/journal_r2/exit_calibration/thresholds.json").read_text())
    new = meas.copy()
    rows = []
    for ds in IOT:
        T = 20
        cs = np.load(REPO / f"results/prefix_outputs/{ds}/treespike/seed_{SEED}/test_prefix.npz", allow_pickle=True)["cum_sops"]
        T = cs.shape[1]
        full = meas[(meas.dataset == ds) & (meas.system == "t2s_full")].iloc[0]
        ex = meas[(meas.dataset == ds) & (meas.system == "t2s_exit")].iloc[0]
        at = lambda me: float(cs[:, max(0, min(int(round(me)) - 1, T - 1))].mean())   # deployment_measure.py, unchanged
        if float(cs[:, -1].mean()) != full.sops or at(ex.mean_exit) != ex.sops:
            raise SystemExit(f"guard: stored SOPs of {ds} are not reproduced from the prefix file")
        gate = thr[f"{ds}/{SEED}"]["gate_c1"]
        r = ps.loc[ds]
        if (gate is None) != (r.exit_share == 0):
            raise SystemExit(f"guard: thresholds.json and per_seed.csv disagree on gate admission for {ds}")
        me = float(T) if gate is None else float(r.mean_exit)
        i = new.index[(new.dataset == ds) & (new.system == "t2s_exit")][0]
        new.loc[i, ["mean_exit", "sops", "exit_disabled", "selected_theta"]] = [me, at(me), gate is None, gate if gate is not None else np.nan]
        rows.append(dict(benchmark=NAMES[ds], seed=SEED,
                         old_gate="uncalibrated", old_exit_admitted=not bool(ex.exit_disabled), old_theta=ex.selected_theta,
                         old_mean_exit=ex.mean_exit, old_sops_step=int(round(ex.mean_exit)), old_sops=ex.sops,
                         new_gate="temperature-scaled (C1)", new_exit_admitted=gate is not None, new_theta=gate,
                         new_mean_exit=me, new_sops_step=int(round(me)), new_sops=at(me), full_window_sops=full.sops))
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "t2s_rows_c1.csv", index=False)
    nw = sweep(new)
    if not np.allclose(nw[nw.config == "full_window"].ratio_full, old[old.config == "full_window"].ratio_full):
        raise SystemExit("full-window rows changed; they must not")
    nw[["config", "model", "sram_pJ", "ratio", "vs_vanilla_snn"]].to_csv(OUT / "energy_crossover_iot_c1.csv", index=False)
    C = old.merge(nw, on=["config", "model", "sram_pJ"], suffixes=("_old", "_new"))
    C["dnn_side_change"] = (C.ratio_full_old > 1) != (C.ratio_full_new > 1)
    C["vanilla_side_change"] = (C.vs_vanilla_snn_full_old > 1) != (C.vs_vanilla_snn_full_new > 1)
    C.to_csv(OUT / "comparison.csv", index=False)
    C[["config", "model", "sram_pJ"] + [c for c in C.columns if c.startswith("e_tot")]].to_csv(OUT / "system_totals_nJ.csv", index=False)

    # sentence figures, computed as scripts/make_numbers.py computes them (1 / the 2-decimal stored ratio)
    def multiples(df, model, srams):
        v = df[(df.config == "deployed") & (df.model == model) & df.sram_pJ.isin(srams)]
        return v.vs_vanilla_snn.tolist(), [1 / x for x in v.vs_vanilla_snn], [1 / x for x in v.vs_vanilla_snn_full]
    L = ["# Table S5(b), deployed rows, under the temperature-scaled early-exit gate", "",
         f"Seed {SEED}, the four IoT benchmarks, averaged across benchmarks before the ratio (unchanged). Source script: "
         "`scripts/s5_calibrated_gate.py`. Guards passed: the stored sweep and the stored SOPs are reproduced exactly.", "",
         "## Tree-to-Spike early-exit rows", "",
         "| Benchmark | Old gate (uncalibrated): mean step, SOPs | New gate (temperature-scaled): mean step, SOPs |", "|---|---|---|"]
    for r in R.itertuples():
        o = f"{r.old_mean_exit:.2f}, {r.old_sops:,.0f}" if r.old_exit_admitted else f"not admitted (20), {r.full_window_sops:,.0f}"
        n = f"{r.new_mean_exit:.2f}, {r.new_sops:,.0f}" if r.new_exit_admitted else f"not admitted (20), {r.full_window_sops:,.0f}"
        L.append(f"| {r.benchmark} | {o} | {n} |")
    L += ["", "SOPs are taken at the rounded mean step for all test flows (the measurement script's rule), not at "
          "each flow's own stopping step.", "", "## Deployed ratios (old -> new)", "",
          "| Memory model | SRAM (pJ) | DNN-Tree / Tree-to-Spike | Vanilla SNN / Tree-to-Spike |", "|---|--:|--:|--:|"]
    for r in C[C.config == "deployed"].itertuples():
        L.append(f"| {r.model} | {r.sram_pJ} | {r.ratio_old:.2f} -> {r.ratio_new:.2f} | {r.vs_vanilla_snn_old:.2f} -> {r.vs_vanilla_snn_new:.2f} |")
    L += ["", f"Any ratio crossing 1.00: DNN-Tree {'YES' if C.dnn_side_change.any() else 'NO'}, Vanilla SNN "
          f"{'YES' if C.vanilla_side_change.any() else 'NO'}. Full-window rows: unchanged (checked).", "", "## Sentence figures", ""]
    for lab, model, s in (("reuse-aware, 50 or 100 pJ", "reuse", (50, 100)), ("cold, 10 to 100 pJ", "cold", (10, 20, 50, 100))):
        for tag, df in (("old", old), ("new", nw)):
            v, inv, invf = multiples(df, model, s)
            L.append(f"- {lab}, {tag}: Vanilla / Tree-to-Spike {', '.join(f'{x:.2f}' for x in v)}; Tree-to-Spike = "
                     f"{min(inv):.2f} to {max(inv):.2f} times Vanilla (from the 2-decimal ratios; full precision "
                     f"{min(invf):.2f} to {max(invf):.2f})")
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
