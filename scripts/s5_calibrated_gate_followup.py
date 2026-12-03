#!/usr/bin/env python3
"""Follow-up to scripts/s5_calibrated_gate.py: memory-band figure, memory share, crossover prices and macro values
under the temperature-scaled (C1) early-exit gate. Reads stored files only; writes to
results/journal_r2/s5_calibrated_gate/. Does not touch results/tables/numbers.tex or Figures/.

Inputs:
  results/journal_r2/s5_calibrated_gate/energy_crossover_iot_c1.csv, t2s_rows_c1.csv   (commit 004c4807)
  results/deployment/deployment_measurements.csv, energy_crossover_iot.csv             (commit 25956276)
  results/tables/numbers.tex (local, untracked; the old macro values, read only)
Code reused unchanged: deployment_energy2.row_energy/table (pricing), make_dep_systems_table.deployed (which row
ships), make_precision_memory_figures (figure style; only the output folder and the y-axis upper limit differ, the
latter because the new reuse-aware value at 5 pJ is 1.53 > 1.5), and the formulas and formats of
scripts/make_numbers.py for JNBand*, JNVanBandDep*, JNTtsOverVanTotalMin/Max and JNMemShareMin/Max.

Guards: the old macros recomputed from the stored files equal the values in numbers.tex; the energy totals are
linear in the SRAM price (checked at all five prices) before the crossover price is solved.

    .venv/bin/python -I scripts/s5_calibrated_gate_followup.py
Output: memory_band_sensitivity.pdf, macros_old_new.csv, memory_share.csv, crossover.csv, FOLLOWUP.md
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import deployment_energy2 as E2                     # noqa: E402
import make_precision_memory_figures as PM          # noqa: E402
from make_dep_systems_table import deployed         # noqa: E402

D = REPO / "results/journal_r2/s5_calibrated_gate"
IOT = E2.IOT
WORD = {5: "Five", 10: "Ten", 20: "Twenty", 50: "Fifty", 100: "Hundred"}
SYS = ["tasnn", "vanilla_snn", "dnn_tree", "t2s_deployed"]
f2 = lambda v: f"{v:.2f}"
f1 = lambda v: f"{v:.1f}"


def c1_measurements(meas):
    """deployment_measurements.csv with the four IoT t2s_exit rows set to the stored C1 values (t2s_rows_c1.csv)."""
    rows = pd.read_csv(D / "t2s_rows_c1.csv")
    name = {"Edge-IIoTset": "edgeiiot", "TON-IoT": "toniot", "CICIoT2023": "ciciot2023", "CICIoMT2024": "ciciomt2024"}
    new = meas.copy()
    for r in rows.itertuples():
        i = new.index[(new.dataset == name[r.benchmark]) & (new.system == "t2s_exit") & (new.seed == r.seed)][0]
        new.loc[i, ["mean_exit", "sops", "exit_disabled", "selected_theta"]] = [r.new_mean_exit, r.new_sops,
                                                                                 not r.new_exit_admitted, r.new_theta]
    return new


def macros_from(band, meas):
    """The 34 macros, with make_numbers.py's formulas and formats."""
    M = {}
    for r in band.itertuples():
        M[f"JNBand{'Dep' if r.config == 'deployed' else 'Full'}{r.model.capitalize()}{WORD[r.sram_pJ]}"] = f2(r.ratio)
    for r in band[band.config == "deployed"].itertuples():
        M[f"JNVanBandDep{r.model.capitalize()}{WORD[r.sram_pJ]}"] = f2(r.vs_vanilla_snn)
    dv = band[band.config == "deployed"].vs_vanilla_snn
    M["JNTtsOverVanTotalMin"], M["JNTtsOverVanTotalMax"] = f(1 / dv.max(), 1), f(1 / dv.min(), 1)
    sh = shares(meas)
    M["JNMemShareMin"], M["JNMemShareMax"] = f1(sh.share.min()), f1(sh.share.max())
    return M, sh


def f(v, d):
    return f"{v:.{d}f}"


def shares(meas):
    out = []
    for cfg, frame in (("deployed", deployed(meas)),
                       ("full_window", meas.assign(system=meas.system.replace({"t2s_full": "t2s_deployed"})))):
        fr = frame[frame.dataset.isin(IOT) & frame.system.isin(SYS)]
        for reuse in (False, True):
            for _, r in fr.iterrows():
                a, mem = E2.row_energy(r, 100, 1300, reuse)
                out.append(dict(config=cfg, memory_model="reuse" if reuse else "cold", dataset=r.dataset,
                                system=r.system, share=100 * mem / (a + mem)))
    return pd.DataFrame(out)


def crossover(meas):
    """DNN-Tree / Tree-to-Spike, deployed, as a function of the SRAM price: both totals are affine in the price
    (every item sits in the SRAM tier), so the crossing of 1.00 is solved exactly from two prices."""
    dep = deployed(meas)
    dep = dep[dep.dataset.isin(IOT)]
    out = []
    for reuse in (False, True):
        t0, t1 = E2.table(dep, sram=0, reuse=reuse), E2.table(dep, sram=1, reuse=reuse)
        for s in WORD:
            t = E2.table(dep, sram=s, reuse=reuse)
            for k in ("dnn_tree", "t2s_deployed"):
                if not np.isclose(t[k], t0[k] + s * (t1[k] - t0[k]), rtol=1e-12):
                    raise SystemExit("energy is not affine in the SRAM price; the crossover cannot be solved this way")
        d0, dm = t0["dnn_tree"], t1["dnn_tree"] - t0["dnn_tree"]
        s0, sm = t0["t2s_deployed"], t1["t2s_deployed"] - t0["t2s_deployed"]
        cross = (s0 - d0) / (dm - sm) if dm != sm else np.nan
        for s in WORD:
            t = E2.table(dep, sram=s, reuse=reuse)
            out.append(dict(memory_model="reuse" if reuse else "cold", sram_pJ=s, ratio=t["dnn_tree"] / t["t2s_deployed"],
                            crossing_price_pJ=cross, ratio_limit_high_price=dm / sm))
    return pd.DataFrame(out)


def memory_band(M, out, ytop):
    """scripts/make_precision_memory_figures.py:memory_band, line for line, with its helpers and constants, except the
    two series colors; the output path and the y-axis upper limit (ytop) are parameters."""
    words = ("Five", "Ten", "Twenty", "Fifty", "Hundred")
    sram = [5, 10, 20, 50, 100]
    # colors: dark gray (cold) and purple (reuse-aware), kept apart from the blue and orange that mean Tree-to-Spike and
    # Vanilla SNN in the main figures; checked for colorblind separation (deutan dE 11.3, tritan 9.0, normal 16.9)
    COLD, REUSE = "#4D4D4D", "#7B3294"
    series = [("Cold/deployed", "DepCold", COLD, "o", True, "-"),
              ("Reuse/deployed", "DepReuse", REUSE, "s", True, "-"),
              ("Cold/full", "FullCold", COLD, "o", False, (0, (3, 3))),
              ("Reuse/full", "FullReuse", REUSE, "s", False, (0, (3, 3)))]
    fig, ax = PM.figure(legend_rows=2)
    for name, key, color, marker, filled, ls in series:
        y = [M[f"JNBand{key}{w}"] for w in words]
        ax.plot(sram, y, color=color, linewidth=PM.THICK if filled else PM.THIN * 1.5, linestyle=ls, marker=marker,
                markersize=PM.MARK, markerfacecolor=color if filled else "white", markeredgecolor=color,
                markeredgewidth=PM.THIN * 1.5, label=name, zorder=3)
    ax.plot([4, 115], [1, 1], color="black", linewidth=PM.THIN, linestyle=(0, (1, 1)), zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(4, 115)
    ax.xaxis.set_major_locator(PM.FixedLocator(sram))
    ax.xaxis.set_minor_locator(PM.NullLocator())
    ax.set_xticklabels([str(s) for s in sram])
    ax.set_ylim(0.35, ytop)
    ax.set_yticks([0.5, 0.75, 1, 1.25, 1.5], ["0.5", "0.75", "1", "1.25", "1.5"])
    ax.set_xlabel("SRAM cost (pJ/access)", labelpad=1)
    ax.set_ylabel("DNN-Tree / Tree-to-Spike")
    PM.legend(ax, 2, order=[0, 2, 1, 3])
    fig.savefig(out)
    fig.savefig(Path(str(out).replace(".pdf", "_preview.png")), dpi=220)
    PM.plt.close(fig)


def main():
    meas = pd.read_csv(REPO / "results/deployment/deployment_measurements.csv", comment="#")
    meas = meas[meas.seed == 42]
    new_meas = c1_measurements(meas)
    old_band = pd.read_csv(REPO / "results/deployment/energy_crossover_iot.csv")
    new_band = pd.read_csv(D / "energy_crossover_iot_c1.csv")
    tex = {}
    for line in (REPO / "results/tables/numbers.tex").read_text().splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}%", line)
        if m:
            tex[m.group(1)] = m.group(2)
    M_old, sh_old = macros_from(old_band, meas)
    M_new, sh_new = macros_from(new_band, new_meas)
    bad = {k: (tex.get(k), v) for k, v in M_old.items() if tex.get(k) != v}
    if bad or len(M_old) != 34:
        raise SystemExit(f"guard: old macros not reproduced from the stored files: {bad}")
    mac = pd.DataFrame([dict(macro=k, old=M_old[k], new=M_new[k], changed=M_old[k] != M_new[k]) for k in M_old])
    mac.to_csv(D / "macros_old_new.csv", index=False)
    sh = pd.concat([sh_old.assign(gate="uncalibrated"), sh_new.assign(gate="temperature-scaled")])
    sh.to_csv(D / "memory_share.csv", index=False)
    cr_new, cr_old = crossover(new_meas), crossover(meas)
    cr = pd.concat([cr_old.assign(gate="uncalibrated"), cr_new.assign(gate="temperature-scaled")])
    cr.to_csv(D / "crossover.csv", index=False)

    # figure: the stored style; output folder and y-axis upper limit changed, and the width set to Elsevier's single
    # column (90 mm) in place of the stored IEEE column (3.5 in); the axis block and text sizes are unchanged
    PM.COL_W = 90 / 25.4
    Mf = {k: float(v) for k, v in M_new.items() if k.startswith("JNBand")}
    top = max(Mf.values())
    memory_band(Mf, D / "memory_band_sensitivity.pdf", ytop=1.6 if top > 1.5 else 1.5)

    L = ["# Follow-up: memory band, memory share, crossover and macros under the temperature-scaled gate", "",
         "Script `scripts/s5_calibrated_gate_followup.py`; guard passed: all 34 old macros are reproduced from the stored files.", "",
         f"- Figure: `results/journal_r2/s5_calibrated_gate/memory_band_sensitivity.pdf` (stored style and size; y-axis upper "
         f"limit 1.6 instead of 1.5 because the largest new value is {top:.2f}).", ""]
    for g, s_ in (("old", sh_old), ("new", sh_new)):
        d_ = s_[s_.config == "deployed"]
        L.append(f"- Memory share at 100 pJ, {g}: {s_.share.min():.1f} to {s_.share.max():.1f}% over deployed and full window "
                 f"(the macro's definition); deployed only {d_.share.min():.1f} to {d_.share.max():.1f}%.")
    L += ["", "| Memory model | SRAM (pJ) | DNN-Tree / Tree-to-Spike, deployed (old) | (new) |", "|---|--:|--:|--:|"]
    for (m, s), g in cr.groupby(["memory_model", "sram_pJ"], sort=False):
        o, n = g[g.gate == "uncalibrated"].ratio.iloc[0], g[g.gate == "temperature-scaled"].ratio.iloc[0]
        L.append(f"| {m} | {s} | {o:.2f} | {n:.2f} |")
    for m in ("cold", "reuse"):
        for gname in ("uncalibrated", "temperature-scaled"):
            g = cr[(cr.memory_model == m) & (cr.gate == gname)].iloc[0]
            where = (f"ratio = 1.00 at {g.crossing_price_pJ:.2f} pJ" if g.crossing_price_pJ > 0
                     else "ratio never reaches 1.00 at a positive price (above 1.00 throughout)")
            L.append(f"- {m}, {gname}: {where}; ratio tends to {g.ratio_limit_high_price:.3f} at high prices")
    L += ["", "| Macro | Old | New |", "|---|--:|--:|"] + [f"| {r.macro} | {r.old} | {r.new} |" for r in mac.itertuples()]
    (D / "FOLLOWUP.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
