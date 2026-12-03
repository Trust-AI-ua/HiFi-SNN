#!/usr/bin/env python3
"""Manuscript figures from the exported figure data (no other inputs, no new analysis).

Reads only the four CSVs in results/journal_r2/figure_data/ (factorial_effects, chain_stages, matched_far,
fiveseed_frontier), written from stored results by scripts/export_script.py (first exported at dae4ab62; sources
and their commits in provenance_files.csv). The arithmetic is limited to what each figure displays: five-seed
means (and SDs across seeds for the frontier), means over the 20 benchmark-seed cells and the count of cells with
Tree-to-Spike ahead (matched FAR). Each displayed value is compared with the manuscript value it must reproduce; the
comparison is written to figure_values.csv and the script stops if any value differs after rounding.

    .venv/bin/python -I scripts/make_figures.py
Output: results/journal_r2/figure_data/images/{factorial,chain_stages,matched_far,frontier}.pdf (vector, Type 42
        fonts), previews/*.png and figure_values.csv
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "results/journal_r2/figure_data"
IMG, PRE = DATA / "images", DATA / "previews"
IMG.mkdir(exist_ok=True); PRE.mkdir(exist_ok=True)

# Okabe-Ito; validated (light surface): lightness band, chroma, CVD separation (worst deutan dE 11.0), contrast >= 3:1
C_T2S, C_VAN, C_GBDT = "#0072B2", "#D55E00", "#009E73"
GRAY, MUTED, GRID, SHADE = "#9a9a96", "#55554f", "#e4e4e0", "#e3edf7"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.edgecolor": "#333333", "savefig.bbox": "standard"})
# Elsevier final sizes (artwork guidelines): single column 90 mm, 1.5 column 140 mm, full width 190 mm. Each figure is
# drawn at its final width with 8-9 pt text, and saved without a tight bounding box so the page is exactly that size.
MM = 1 / 25.4
W_SINGLE, W_ONEHALF, W_FULL = 90 * MM, 140 * MM, 190 * MM
VALUES = []


def rec(fig, item, value, manuscript, nd=2, signed=False):
    got = f"{value:+.{nd}f}" if signed else f"{value:.{nd}f}"
    VALUES.append(dict(figure=fig, item=item, plotted=got, manuscript=manuscript, match=got == manuscript))


def grid(ax, axis="both"):
    ax.grid(axis=axis, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(IMG / f"{name}.pdf")
    fig.savefig(PRE / f"{name}.png", dpi=220)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ 1 factorial
def factorial():
    fe = pd.read_csv(DATA / "factorial_effects.csv")
    fe = fe[fe.metric == "macro_f1"]
    rows = [("encoder", "Encoder (tree vs raw)"), ("distillation_ranking", "Distillation (on vs off)"),
            ("window", "Window ($T$ = 25 vs $T$ = 20)"), ("encoder_x_window", "Encoder × window")]
    want = {"Edge-IIoTset": ["+6.92", "+1.13", "+1.59", "-1.46"], "CICIoMT2024": ["+14.89", "+0.94", "+1.25", "+2.21"]}
    fig, axes = plt.subplots(1, 2, figsize=(W_ONEHALF, 62 * MM), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, b in zip(axes, want):
        g = fe[fe.benchmark == b].set_index("factor")
        lo_all, hi_all = [], []
        for yi, (f, _), w in zip(y, rows, want[b]):
            r = g.loc[f]
            ax.errorbar(r.effect_mean, yi, xerr=[[r.effect_mean - r.ci95_low], [r.ci95_high - r.effect_mean]], fmt="o",
                        ms=4, color=C_T2S, ecolor=C_T2S, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=3)
            ax.annotate(f"{r.effect_mean:+.2f}".replace("-", "\u2212"), (r.ci95_high, yi), xytext=(4, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=8)
            lo_all.append(r.ci95_low); hi_all.append(r.ci95_high)
            rec("factorial.pdf", f"{b} {f} mean", r.effect_mean, w, signed=True)
        ax.axvline(0, color="#333333", lw=0.7, ls=(0, (3, 2)), zorder=1)
        span = max(hi_all) - min(min(lo_all), 0)
        ax.set_xlim(min(min(lo_all), 0) - 0.06 * span, max(hi_all) + 0.30 * span)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.text(0.0, 1.02, b, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in rows])
    fig.supxlabel("Effect on macro-F1 (points)", fontsize=9, y=0.02)
    fig.tight_layout(w_pad=1.2)
    save(fig, "factorial")


# ------------------------------------------------------------------------------------------------ 2 chain stages
def chain_stages():
    ch = pd.read_csv(DATA / "chain_stages.csv")
    e = ch[ch.benchmark == "Edge-IIoTset"]
    # stage -> (stage, backend) per detector; Vanilla's projected stage is the CPU float64 replay (Table 10)
    spec = {"Vanilla SNN": [("fp32_before_projection", "GPU_float32"), ("int8_projected_weights", "CPU_float64"),
                            ("integer_q8", "integer_numpy"), ("lava_fixed_point", "lava_emulation")],
            "Tree-to-Spike": [("fp32_before_projection", "GPU_float32"), ("int8_projected_weights", "GPU_float32"),
                              ("integer_q8", "integer_numpy"), ("lava_fixed_point", "lava_emulation")]}
    want = {"Vanilla SNN": ["75.39", "60.39", "59.78", "60.51"], "Tree-to-Spike": ["84.27", "83.94", "83.97", "83.95"]}
    col = {"Tree-to-Spike": C_T2S, "Vanilla SNN": C_VAN}
    mk = {"Tree-to-Spike": "o", "Vanilla SNN": "s"}
    labels = ["Float\n(GPU)", "Projected", "Integer", "Lava"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W_ONEHALF, 72 * MM), gridspec_kw=dict(width_ratios=[1.05, 1]))
    jit = dict(zip((42, 43, 44, 45, 46), (-0.10, -0.05, 0.0, 0.05, 0.10)))
    for det in ("Tree-to-Spike", "Vanilla SNN"):
        means = []
        for k, ((st, bk), w) in enumerate(zip(spec[det], want[det])):
            g = e[(e.detector == det) & (e.stage == st) & (e.replay_backend == bk)].sort_values("seed")
            assert len(g) == 5, (det, st, bk)
            a.scatter([k + jit[s] for s in g.seed], g.macro_f1, s=7, color=col[det], alpha=0.45, lw=0, zorder=2)
            means.append(g.macro_f1.mean())
            rec("chain_stages.pdf (a)", f"Edge-IIoTset {det} {labels[k].replace(chr(10), ' ')} five-seed mean", means[-1], w)
        a.plot(range(4), means, color=col[det], marker=mk[det], ms=4, lw=1.3, zorder=3, label=det)
    a.set_xticks(range(4)); a.set_xticklabels(labels)
    a.set_xlim(-0.35, 3.35)
    a.set_ylabel("Macro-F1 (%)")
    grid(a, "y")
    # (b) dumbbell, seed 42: float record (Tree-to-Spike: the deployed projected model) against the simulated network
    s42 = ch[ch.seed == 42]
    order = ["Edge-IIoTset", "TON-IoT", "CICIoT2023", "CICIoMT2024"]
    wantb = {("Tree-to-Spike", "Edge-IIoTset"): ("84.14", "84.11"), ("Tree-to-Spike", "TON-IoT"): ("92.71", "92.76"),
             ("Tree-to-Spike", "CICIoT2023"): ("79.28", "79.18"), ("Tree-to-Spike", "CICIoMT2024"): ("90.96", "90.73"),
             ("Vanilla SNN", "Edge-IIoTset"): ("77.04", "62.12"), ("Vanilla SNN", "TON-IoT"): ("90.98", "90.56"),
             ("Vanilla SNN", "CICIoT2023"): ("62.87", "62.48"), ("Vanilla SNN", "CICIoMT2024"): ("73.49", "73.98")}
    fl = {"Tree-to-Spike": ("int8_projected_weights", "GPU_float32"), "Vanilla SNN": ("fp32_before_projection", "GPU_float32")}
    yb = np.arange(len(order))[::-1]
    for det, dy in (("Tree-to-Spike", 0.16), ("Vanilla SNN", -0.16)):
        for yi, bm in zip(yb, order):
            g = s42[(s42.detector == det) & (s42.benchmark == bm)]
            f = g[(g.stage == fl[det][0]) & (g.replay_backend == fl[det][1])].macro_f1.iloc[0]
            s = g[g.stage == "lava_fixed_point"].macro_f1.iloc[0]
            b.plot([f, s], [yi + dy, yi + dy], color=col[det], lw=1.2, zorder=2)
            b.scatter(f, yi + dy, s=46, marker=mk[det], facecolor="white", edgecolor=col[det], lw=1.0, zorder=3)
            b.scatter(s, yi + dy, s=14, marker=mk[det], facecolor=col[det], edgecolor=col[det], lw=0.5, zorder=4)
            rec("chain_stages.pdf (b)", f"{bm} {det} float, seed 42", f, wantb[(det, bm)][0])
            rec("chain_stages.pdf (b)", f"{bm} {det} simulated, seed 42", s, wantb[(det, bm)][1])
    b.set_yticks(yb); b.set_yticklabels(order)
    b.set_ylim(-0.6, len(order) - 0.4)
    b.tick_params(axis="y", length=0)
    b.set_xlim(left=58)
    b.set_xlabel("Macro-F1 (%)")
    grid(b, "x")
    b.legend(handles=[Line2D([], [], ls="none", marker="o", ms=6, mfc="white", mec="#333333", label="Float, seed 42"),
                      Line2D([], [], ls="none", marker="o", ms=3.8, mfc="#333333", mec="#333333", label="Simulated, seed 42")],
             loc="center left", bbox_to_anchor=(0.0, 0.6), frameon=False, handletextpad=0.3, labelspacing=0.3, fontsize=8)
    for ax, lab in ((a, "(a)"), (b, "(b)")):
        ax.text(-0.02, 1.03, lab, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")
    h = [Line2D([], [], color=C_T2S, marker="o", ms=4, lw=1.3, label="Tree-to-Spike"),
         Line2D([], [], color=C_VAN, marker="s", ms=4, lw=1.3, label="Vanilla SNN")]
    fig.legend(handles=h, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    save(fig, "chain_stages")


# ------------------------------------------------------------------------------------------------ 3 matched FAR
def matched_far():
    mf = pd.read_csv(DATA / "matched_far.csv")
    targets = [0.1, 0.25, 0.5, 1.0, 2.0]
    want = {"GBDT 128KiB": ["89.02", "89.28", "88.79", "88.07", "87.46"],
            "Tree-to-Spike": ["82.78", "84.71", "85.46", "85.40", "85.29"]}
    wantk = [1, 0, 0, 0, 2]
    fig, ax = plt.subplots(figsize=(W_SINGLE, 62 * MM))
    m = {d: [] for d in want}
    ahead = []
    for i, t in enumerate(targets):
        q = mf[np.isclose(mf.target_far_pct, t)].pivot_table(index=["benchmark", "seed"], columns="detector", values="macro_f1")
        assert len(q) == 20
        for d in want:
            m[d].append(q[d].mean())
            rec("matched_far.pdf", f"{d} mean at {t:g}%", m[d][-1], want[d][i])
        ahead.append(int((q["Tree-to-Spike"] > q["GBDT 128KiB"]).sum()))
        VALUES.append(dict(figure="matched_far.pdf", item=f"cells with Tree-to-Spike ahead at {t:g}%", plotted=f"{ahead[-1]}/20",
                           manuscript=f"{wantk[i]}/20", match=ahead[-1] == wantk[i]))
    ax.plot(targets, m["GBDT 128KiB"], color=C_GBDT, marker="s", ms=4.5, lw=1.3, label="GBDT (128 KiB)", zorder=3)
    ax.plot(targets, m["Tree-to-Spike"], color=C_T2S, marker="o", ms=4.5, lw=1.3, label="Tree-to-Spike", zorder=3)
    for t, v, k in zip(targets, m["Tree-to-Spike"], ahead):
        ax.annotate(f"{k}/20", (t, v), xytext=(0, -11), textcoords="offset points", ha="center", va="center", fontsize=8)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(targets)); ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:g}"))
    ax.set_xlim(0.08, 2.5)
    lo = min(m["Tree-to-Spike"])
    ax.set_ylim(lo - 1.6, max(m["GBDT 128KiB"]) + 0.8)
    ax.set_xlabel("Target false-alarm rate (%)")
    ax.set_ylabel("Macro-F1 (%)")
    ax.text(0.99, 0.03, "k/20: benchmark-seed cells with Tree-to-Spike ahead", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=8, color=MUTED)
    grid(ax)
    ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), columnspacing=1.5, borderaxespad=0.2)
    fig.tight_layout()
    save(fig, "matched_far")


# ------------------------------------------------------------------------------------------------ 4 frontier
def frontier():
    ff = pd.read_csv(DATA / "fiveseed_frontier.csv")
    order = ["Edge-IIoTset", "TON-IoT", "CICIoT2023", "CICIoMT2024"]
    five = {"Edge-IIoTset": ["Tree-to-Spike, T = 10"], "TON-IoT": ["Tree-to-Spike, T = 10", "Tree-to-Spike, early exit"],
            "CICIoT2023": ["Tree-to-Spike, early exit"], "CICIoMT2024": ["Tree-to-Spike, early exit"]}
    t12 = {("Edge-IIoTset", "Tree-to-Spike, T = 10"): ("437", "11", "81.47", "0.42"),
           ("CICIoMT2024", "Tree-to-Spike, early exit"): ("309", "150", "88.57", "3.12"),
           ("CICIoT2023", "Tree-to-Spike, early exit"): ("595", "180", "74.93", "2.38"),
           ("TON-IoT", "Tree-to-Spike, T = 10"): ("720", "23", "93.58", "0.45"),
           ("TON-IoT", "Tree-to-Spike, early exit"): ("832", "66", "92.65", "0.21"),
           ("Edge-IIoTset", "Vanilla SNN, fixed point"): ("548", "23", "60.51", "5.02"),
           ("CICIoMT2024", "Vanilla SNN, fixed point"): ("413", "7", "72.70", "2.01"),
           ("CICIoT2023", "Vanilla SNN, fixed point"): ("455", "7", "61.48", "0.71"),
           ("TON-IoT", "Vanilla SNN, fixed point"): ("541", "6", "91.91", "1.12")}
    t11 = {("Edge-IIoTset", "Tree-to-Spike, production"): ("732", "84.11"), ("Edge-IIoTset", "Vanilla SNN, fixed point"): ("521", "62.12"),
           ("TON-IoT", "Tree-to-Spike, production"): ("1101", "92.76"), ("TON-IoT", "Tree-to-Spike, early exit"): ("871", "92.76"),
           ("TON-IoT", "Vanilla SNN, fixed point"): ("532", "90.56"), ("CICIoT2023", "Tree-to-Spike, production"): ("758", "79.18"),
           ("CICIoT2023", "Tree-to-Spike, early exit"): ("437", "78.55"), ("CICIoT2023", "Vanilla SNN, fixed point"): ("446", "62.48"),
           ("CICIoMT2024", "Tree-to-Spike, production"): ("602", "90.73"), ("CICIoMT2024", "Tree-to-Spike, early exit"): ("246", "89.80"),
           ("CICIoMT2024", "Vanilla SNN, fixed point"): ("423", "73.98")}
    text_vals = {("Edge-IIoTset", "Tree-to-Spike variant: T2S, T = 10"): ("430", "81.36"),
                 ("Edge-IIoTset", "Tree-to-Spike variant: T2S, T = 80"): (None, "85.82"),
                 ("CICIoMT2024", "Tree-to-Spike variant: T2S, T = 80"): (None, "94.35")}
    MK = {"window": "o", "pruning": "v", "channel budget": "s", "uniform": "D"}
    fig, axes = plt.subplots(2, 2, figsize=(W_FULL, 140 * MM))
    for ax, bm in zip(axes.flat, order):
        d = ff[ff.benchmark == bm]
        # the seed-42 frontier set: the 28 variants plus the seed-42 production, early-exit and Vanilla runs
        s42 = d[(d.n_seeds_available == 1) | ((d.seed == 42) & d.detector_variant.isin(
            ["Tree-to-Spike, production", "Tree-to-Spike, early exit", "Vanilla SNN, fixed point"]))]
        assert len(s42) == 10, (bm, len(s42))
        v = s42[s42.detector_variant == "Vanilla SNN, fixed point"].iloc[0]
        pts = [(r.energy_nJ, r.macro_f1) for r in s42.itertuples()]
        fivem = {}
        for name in five[bm] + ["Vanilla SNN, fixed point"]:
            g = d[(d.detector_variant == name) & (d.n_seeds_available == 5)]
            assert len(g) == 5, (bm, name)
            fivem[name] = (g.energy_nJ.mean(), g.energy_nJ.std(ddof=1), g.macro_f1.mean(), g.macro_f1.std(ddof=1))
            e, es, f, fs = fivem[name]
            pts += [(e - es, f - fs), (e + es, f + fs)]
            w = t12[(bm, name)]
            for lab, val, man, nd in (("energy mean", e, w[0], 0), ("energy SD", es, w[1], 0), ("macro-F1 mean", f, w[2], 2), ("macro-F1 SD", fs, w[3], 2)):
                rec("frontier.pdf (five-seed)", f"{bm} {name} {lab}", val, man, nd)
        E, F = zip(*pts)
        x0, x1 = min(E) / 1.2, max(E) * 1.3
        yr = max(F) - min(F)
        y0, y1 = min(F) - 0.08 * yr, max(F) + 0.14 * yr
        ax.set_xscale("log"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.add_patch(plt.Rectangle((x0, v.macro_f1), v.energy_nJ - x0, y1 - v.macro_f1, facecolor=SHADE, edgecolor="none", zorder=0))
        pf = s42[s42.pareto_seed42 == True].drop_duplicates(["energy_nJ", "macro_f1"]).sort_values("energy_nJ")
        ax.plot(pf.energy_nJ, pf.macro_f1, color=MUTED, lw=0.7, zorder=2)
        for r in s42[s42.n_seeds_available == 1].itertuples():
            ax.scatter(r.energy_nJ, r.macro_f1, marker=MK[r.frontier_variant_type], s=14, facecolor=GRAY, edgecolor="white", lw=0.4, zorder=3)
            if r.frontier_variant_type == "window":
                # label offset (points) and alignment; two labels moved off neighboring markers
                dx, dy, ha, va = {("CICIoMT2024", 10): (-3, 2.5, "right", "bottom"),
                                  ("CICIoT2023", 10): (-4, 0, "right", "center")}.get((bm, r.window_T), (3, 2.5, "left", "bottom"))
                ax.annotate(f"T{r.window_T}", (r.energy_nJ, r.macro_f1), xytext=(dx, dy), textcoords="offset points",
                            ha=ha, va=va, fontsize=8, color=MUTED, zorder=6)
            if (bm, r.detector_variant) in text_vals:
                e_, f_ = text_vals[(bm, r.detector_variant)]
                if e_:
                    rec("frontier.pdf (seed 42)", f"{bm} {r.detector_variant} energy", r.energy_nJ, e_, 0)
                rec("frontier.pdf (seed 42)", f"{bm} {r.detector_variant} macro-F1", r.macro_f1, f_)
        p = s42[s42.detector_variant == "Tree-to-Spike, production"].iloc[0]
        ex = s42[s42.detector_variant == "Tree-to-Spike, early exit"].iloc[0]
        ax.scatter(p.energy_nJ, p.macro_f1, marker="o", s=30, facecolor=C_T2S, edgecolor="white", lw=0.6, zorder=4)
        ha, dx, dy = ("center", 0, 4) if bm in ("CICIoMT2024", "Edge-IIoTset") else ("left", 3, 2.5)
        ax.annotate("T20", (p.energy_nJ, p.macro_f1), xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom",
                    fontsize=8, color=MUTED, zorder=6)
        if ex.exit_admitted_by_validation == "yes":
            ax.scatter(ex.energy_nJ, ex.macro_f1, marker="p", s=40, facecolor=C_T2S, edgecolor="white", lw=0.6, zorder=4)
        else:
            ax.text(0.98, 0.04, "early exit not admitted\nat seed 42 (= T20)", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=8, color=MUTED)
        ax.scatter(v.energy_nJ, v.macro_f1, marker="X", s=36, facecolor=C_VAN, edgecolor="white", lw=0.5, zorder=4)
        for r in (p, ex, v):
            if (bm, r.detector_variant) in t11 and not (r.detector_variant.endswith("early exit") and r.exit_admitted_by_validation != "yes"):
                e_, f_ = t11[(bm, r.detector_variant)]
                rec("frontier.pdf (seed 42)", f"{bm} {r.detector_variant} energy", r.energy_nJ, e_, 0)
                rec("frontier.pdf (seed 42)", f"{bm} {r.detector_variant} macro-F1", r.macro_f1, f_)
        for name, (e, es, f, fs) in fivem.items():
            c = C_VAN if name.startswith("Vanilla") else C_T2S
            m = "X" if name.startswith("Vanilla") else ("p" if name.endswith("early exit") else "o")
            ax.errorbar(e, f, xerr=es, yerr=fs, fmt="none", ecolor=c, elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=5)
            ax.scatter(e, f, marker=m, s=34, facecolor="white", edgecolor=c, lw=1.0, zorder=6)
        if bm == "CICIoT2023":
            ax.text(0.98, 0.05, "variants: 10 epochs (uniform: 20);\nproduction, early exit, Vanilla: 20",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
        ax.text(0.0, 1.02, bm, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
        ticks = [t for t in (200, 300, 500, 1000, 2000, 3000) if x0 <= t <= x1]
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:,.0f}"))
        grid(ax, "y")
    for ax in axes[1]:
        ax.set_xlabel("Energy per inference (nJ, SANA-FE)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1 (%)")
    h = [Line2D([], [], ls="none", marker="o", ms=4.5, mfc=C_T2S, mec="white", label="Tree-to-Spike, production (T20)"),
         Line2D([], [], ls="none", marker="p", ms=5.5, mfc=C_T2S, mec="white", label="Tree-to-Spike, early exit"),
         Line2D([], [], ls="none", marker="X", ms=5.5, mfc=C_VAN, mec="white", label="Vanilla SNN"),
         Line2D([], [], ls="none", marker="o", ms=4, mfc=GRAY, mec="white", label="Window ($T$ labeled)"),
         Line2D([], [], ls="none", marker="v", ms=4, mfc=GRAY, mec="white", label="Pruning ($q$ = 0.40)"),
         Line2D([], [], ls="none", marker="s", ms=4, mfc=GRAY, mec="white", label="Channel budget"),
         Line2D([], [], ls="none", marker="D", ms=3.5, mfc=GRAY, mec="white", label="Uniform allocation"),
         Line2D([], [], color=MUTED, marker="o", ms=4.5, mfc="white", mec=MUTED, lw=0.8, label="Hollow: five-seed mean ± SD"),
         Line2D([], [], color=MUTED, lw=0.7, label="Pareto front (seed 42)"),
         Patch(facecolor=SHADE, edgecolor="none", label="Beats Vanilla (seed 42)")]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=0.9, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0.09, 1, 1), h_pad=0.9, w_pad=0.9)
    save(fig, "frontier")


factorial(); chain_stages(); matched_far(); frontier()
V = pd.DataFrame(VALUES)
V.to_csv(DATA / "figure_values.csv", index=False)
print(f"{len(V)} plotted values compared; {int((~V.match).sum())} mismatches")
if (~V.match).any():
    print(V[~V.match].to_string())
    raise SystemExit(1)
