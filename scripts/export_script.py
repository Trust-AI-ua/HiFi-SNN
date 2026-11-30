#!/usr/bin/env python3
"""Export figure data for the EAAI manuscript from EXISTING run summaries only.

No training, no inference, no new analysis: every value is read from a stored file. The only arithmetic is
(a) reshaping, (b) unit scaling (fraction -> percent), and (c) means/SDs over stored per-seed values solely to
CHECK that the export reproduces a manuscript value (checks are written to manuscript_checks.csv, not exported
as data).

Paths are relative to the repository root. Every input is a tracked repository file (listed with its last commit in
provenance_files.csv); the Friedman cross-check reads the typed macro values from the tracked
results/tables/numbers_provenance.json.

    .venv/bin/python -I scripts/export_script.py
Output: results/journal_r2/figure_data/ (factorial_effects, factorial_cells_per_seed, chain_stages,
        lava_fidelity_seed42, matched_far, friedman_ranks, friedman_summary, fiveseed_frontier, provenance_files and
        manuscript_checks CSVs). scripts/make_figures.py draws the figures from four of them.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/journal_r2/figure_data"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 43, 44, 45, 46)
BENCH = {"edgeiiot": "Edge-IIoTset", "toniot": "TON-IoT", "ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024"}
HEAD = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True).stdout.strip()
SOURCES = {}          # export file -> set of (path, commit)
CHECKS = []           # (file, item, manuscript, export, ok)


def commit(rel):
    return subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h", "--", rel],
                          capture_output=True, text=True).stdout.strip() or "untracked"


def src(export, rel, script):
    SOURCES.setdefault(export, {})[rel] = (commit(rel), script)
    return REPO / rel


def check(export, item, manuscript, value, nd):
    """manuscript: the typed string; value: full precision; nd: decimals as typed."""
    got = f"{value:.{nd}f}"
    if manuscript.startswith("+") and not got.startswith("-"):
        got = "+" + got
    ok = got == manuscript or (got.lstrip("+") == manuscript.lstrip("+") and manuscript[0] not in "+-")
    CHECKS.append((export, item, manuscript, got, ok))


ms = lambda s: (s.mean(), s.std(ddof=1))

# ------------------------------------------------------------------------------------------------ 1 factorial
F1 = "factorial_effects.csv"
fe = pd.read_csv(src(F1, "results/journal_r2/factorial_effects.csv", "scripts/r2_summarize_steps5_6.py"))
NAME = {"E": "encoder", "K": "distillation_ranking", "W": "window", "ExK": "encoder_x_distillation_ranking",
        "ExW": "encoder_x_window", "KxW": "distillation_ranking_x_window",
        "ExKxW": "encoder_x_distillation_ranking_x_window"}
fx = pd.DataFrame(dict(benchmark=fe.dataset.map(BENCH), factor=fe.effect.map(NAME), metric=fe.metric,
                       effect_mean=fe["mean"], effect_sd=fe.sd, ci95_low=fe.ci_low, ci95_high=fe.ci_high,
                       n_seeds=fe.n_seeds, ci_includes_zero=(fe.ci_low <= 0) & (fe.ci_high >= 0),
                       reported_in_table=fe.effect.isin(["E", "K", "W", "ExW"]) & (fe.metric == "macro_f1")))
fx.to_csv(OUT / F1, index=False)
T7 = {("edgeiiot", "E"): ("+6.92", "+6.13", "+7.72"), ("ciciomt2024", "E"): ("+14.89", "+12.46", "+17.32"),
      ("edgeiiot", "K"): ("+1.13", "-0.52", "+2.78"), ("ciciomt2024", "K"): ("+0.94", "-0.43", "+2.31"),
      ("edgeiiot", "W"): ("+1.59", "+0.48", "+2.70"), ("ciciomt2024", "W"): ("+1.25", "-0.32", "+2.82"),
      ("edgeiiot", "ExW"): ("-1.46", "-2.77", "-0.14"), ("ciciomt2024", "ExW"): ("+2.21", "+0.33", "+4.09")}
for (ds, e), (m, lo, hi) in T7.items():
    r = fe[(fe.dataset == ds) & (fe.effect == e) & (fe.metric == "macro_f1")].iloc[0]
    for lab, man, v in (("mean", m, r["mean"]), ("ci95_low", lo, r.ci_low), ("ci95_high", hi, r.ci_high)):
        check(F1, f"Table 7 {BENCH[ds]} {NAME[e]} {lab}", man, v, 2)
for e in ("ExK", "KxW", "ExKxW"):
    for ds in ("edgeiiot", "ciciomt2024"):
        r = fe[(fe.dataset == ds) & (fe.effect == e) & (fe.metric == "macro_f1")].iloc[0]
        CHECKS.append((F1, f"Table 7 'other interactions include zero' {BENCH[ds]} {NAME[e]}", "includes zero",
                       f"[{r.ci_low:.2f}, {r.ci_high:.2f}]", bool(r.ci_low <= 0 <= r.ci_high)))
for e, man in (("E", ("-2.26", "-4.48", "-0.05")), ("K", ("+0.59", "+0.01", "+1.17"))):
    r = fe[(fe.dataset == "ciciomt2024") & (fe.effect == e) & (fe.metric == "far")].iloc[0]
    for lab, m, v in zip(("mean", "ci95_low", "ci95_high"), man, (r["mean"], r.ci_low, r.ci_high)):
        check(F1, f"Section 6.2 text, CICIoMT2024 {NAME[e]} effect on FAR {lab}", m, v, 2)
# per-seed CELLS (the stored inputs of the effects); per-seed EFFECTS were never written to disk
fc = pd.read_csv(src("factorial_cells_per_seed.csv", "results/journal_r2/factorial_cells.csv", "scripts/r2_summarize_steps5_6.py"))
pd.DataFrame(dict(benchmark=fc.dataset.map(BENCH), encoder=fc.encoder, distillation_ranking=fc.distillation,
                  window_T=fc["T"], seed=fc.seed, macro_f1=fc.macro_f1, far=fc.far, reused_run=fc.reused,
                  run_source=fc.source)).to_csv(OUT / "factorial_cells_per_seed.csv", index=False)
for ds in ("edgeiiot", "ciciomt2024"):
    g = fc[fc.dataset == ds]
    CHECKS.append(("factorial_cells_per_seed.csv", f"Table 7 caption {BENCH[ds]}: 40 cell-seeds, 30 reused", "40, 30",
                   f"{len(g)}, {int(g.reused.sum())}", len(g) == 40 and int(g.reused.sum()) == 30))

# ------------------------------------------------------------------------------------------------ 2 chain stages
C2 = "chain_stages.csv"
rows = []


def add(ds, det, order, stage, seed, f1, backend, rel, record, note=""):
    rows.append(dict(benchmark=BENCH[ds], detector=det, stage_order=order, stage=stage, seed=seed, macro_f1=f1,
                     replay_backend=backend, is_training_record=record, source_file=rel, note=note))


conf = pd.read_csv(src(C2, "results/neuro/confirm/confirm.csv", "scripts/neuro_confirm.py (summary: scripts/neuro_confirm_summary.py)"))
m3 = pd.read_csv(src(C2, "results/diagnostics/m3_fp32_models.csv", "scripts/eval_m3_fp32_models.py"))
ip = pd.read_csv(src(C2, "results/journal_r2/integer_per_seed.csv", "scripts/r2_integer_inference.py"))
sw = pd.read_csv(src(C2, "results/neuro/review/p1_stagewise/stage_f1.csv", "scripts/neuro_stagewise.py -> scripts/neuro_review_stagewise_summary.py"))
sw = sw[sw.split == "test"]
tv = pd.read_csv(src(C2, "results/neuro/review/a8_tuned_vanilla/tuned_vanilla.csv", "scripts/neuro_a8_tuned.py -> scripts/neuro_review_tuned_summary.py"))
for ds in BENCH:
    for s in SEEDS:
        # ---- Vanilla SNN
        rel = f"results/{ds}/SNN_LeakyParallel/latency/seed_{s}/results.json"
        rec = 100 * json.loads(src(C2, rel, "src/training (Vanilla SNN training run)").read_text())["test_plus"]["metrics"]["f1_macro"]
        add(ds, "Vanilla SNN", 1, "fp32_before_projection", s, rec, "GPU_float32", rel, True, "training record")
        mm = m3[(m3.model == "vanilla") & (m3.dataset == ds) & (m3.seed == s)].iloc[0]
        if abs(mm.fp_macro_f1 - rec) > 1e-9:
            raise SystemExit(f"m3 fp != record {ds} {s}")
        add(ds, "Vanilla SNN", 3, "int8_projected_weights", s, mm.int8_all_macro_f1, "GPU_float32",
            "results/diagnostics/m3_fp32_models.csv", False, "column int8_all_macro_f1 (every weight tensor projected); Supplementary Table S6")
        vrel = f"results/neuro/a2_lava/vanilla_int_{ds}{'' if s == 42 else f'_seed{s}'}.json"
        vi = json.loads(src(C2, vrel, "scripts/neuro_vanilla_int.py").read_text())
        if abs(vi["macro_f1_float_record"] - rec) > 1e-9:
            raise SystemExit(f"vanilla_int float record != record {ds} {s}")
        add(ds, "Vanilla SNN", 4, "integer_q8", s, vi["macro_f1_int_full_test"], "integer_numpy", vrel, False, "8-bit leak, Q = 8")
        cv = conf[(conf.dataset == ds) & (conf.seed == s) & (conf.row == "vanilla_fixed")].iloc[0]
        add(ds, "Vanilla SNN", 5, "lava_fixed_point", s, cv.simulated_macro_f1_full_test, "lava_emulation",
            "results/neuro/confirm/confirm.csv", False, "full test, bit-exact emulation validated against Lava on the 2,000-flow sample")
        # ---- Tree-to-Spike (production, 20 steps)
        rel = f"results/Tree-to-Spike/{ds}/seed_{s}/results.json"
        trec = 100 * json.loads(src(C2, rel, "src/training_treespike.py").read_text())["test_plus"]["metrics"]["f1_macro"]
        frel = f"results/diagnostics/val_curves/Tree-to-Spike/{ds}/runs/seed_{s}/test_fp32_int8.json"
        fj = json.loads(src(C2, frel, "deterministic rerun, results/diagnostics/val_curves (scripts/make_m3_table.py reads it)").read_text())
        if abs(fj["int8_macro_f1"] - trec) > 1e-9 or not fj["reproduced"]:
            raise SystemExit(f"fp32 rerun does not reproduce the record {ds} {s}")
        add(ds, "Tree-to-Spike", 1, "fp32_before_projection", s, fj["fp_macro_f1"], "GPU_float32", frel, False,
            "deterministic rerun whose int8 side reproduces the record exactly")
        add(ds, "Tree-to-Spike", 3, "int8_projected_weights", s, trec, "GPU_float32", rel, True, "training record (deployed checkpoint)")
        it = ip[(ip.dataset == ds) & (ip.seed == s)].iloc[0]
        if abs(it.tts_float - trec) > 1e-9:
            raise SystemExit(f"integer_per_seed float != record {ds} {s}")
        add(ds, "Tree-to-Spike", 4, "integer_q8", s, it.tts_int, "integer_numpy", "results/journal_r2/integer_per_seed.csv", False, "")
        ct = conf[(conf.dataset == ds) & (conf.seed == s) & (conf.row == "t2s_full")].iloc[0]
        add(ds, "Tree-to-Spike", 5, "lava_fixed_point", s, ct.simulated_macro_f1_full_test, "lava_emulation",
            "results/neuro/confirm/confirm.csv", False, "full test, bit-exact emulation validated against Lava on the 2,000-flow sample")
        # ---- Edge-IIoTset only: CPU replays from the stagewise run
        if ds == "edgeiiot":
            g = sw[sw.seed == s].set_index(["model", "stage"]).macro_f1
            relsw = "results/neuro/review/p1_stagewise/stage_f1.csv"
            for a, b in ((("vanilla", "float_gpu"), rec), (("vanilla", "integer_q8"), vi["macro_f1_int_full_test"]),
                         (("vanilla", "lava"), cv.simulated_macro_f1_full_test), (("t2s", "float"), trec),
                         (("t2s", "integer_q8"), it.tts_int), (("t2s", "lava"), ct.simulated_macro_f1_full_test)):
                if abs(g[a] - b) > 1e-9:
                    raise SystemExit(f"stagewise {a} != primary source, seed {s}: {g[a]} vs {b}")
            add(ds, "Vanilla SNN", 2, "fp32_replay", s, g[("vanilla", "float64")], "CPU_float64", relsw, False, "unprojected, NumPy float64 replay")
            add(ds, "Vanilla SNN", 3, "int8_projected_weights", s, g[("vanilla", "proj_w")], "CPU_float64", relsw, False,
                "both weight matrices projected, NumPy float64 replay; Table 10")
            add(ds, "Tree-to-Spike", 1, "fp32_before_projection", s, g[("t2s", "fp32")], "CPU_float32", relsw, False,
                "checkpoint_fp32.pt, torch CPU replay; Table 10")
        # ---- validation-tuned Vanilla SNN: only the Lava stage was run
        t = tv[(tv.dataset == ds) & (tv.seed == s)]
        if len(t):
            t = t.iloc[0]
            add(ds, "Vanilla SNN (validation-tuned scale)", 5, "lava_fixed_point", s, t.f1_tuned, "lava_emulation",
                "results/neuro/review/a8_tuned_vanilla/tuned_vanilla.csv", False, f"selected percentile p = {t.selected_p:g}")
            if abs(t.f1_original - cv.simulated_macro_f1_full_test) > 1e-9 or abs(t.f1_float - rec) > 1e-9:
                raise SystemExit(f"tuned summary disagrees with confirm/record {ds} {s}")
CH = pd.DataFrame(rows).sort_values(["benchmark", "detector", "seed", "stage_order", "replay_backend"])
CH.to_csv(OUT / C2, index=False)


def cm(ds, det, stage, backend):
    g = CH[(CH.benchmark == BENCH[ds]) & (CH.detector == det) & (CH.stage == stage) & (CH.replay_backend == backend)]
    assert len(g) == 5, (ds, det, stage, backend, len(g))
    return g.macro_f1


def c42(ds, det, stage, backend):
    g = CH[(CH.benchmark == BENCH[ds]) & (CH.detector == det) & (CH.stage == stage) & (CH.replay_backend == backend) & (CH.seed == 42)]
    return float(g.macro_f1.iloc[0])


# Table 10 (stage localization), Edge-IIoTset five-seed means
T10V = [("fp32_before_projection", "GPU_float32", "75.39"), ("int8_projected_weights", "CPU_float64", "60.39"),
        ("integer_q8", "integer_numpy", "59.78"), ("lava_fixed_point", "lava_emulation", "60.51")]
T10T = [("fp32_before_projection", "CPU_float32", "84.27"), ("int8_projected_weights", "GPU_float32", "83.94"),
        ("integer_q8", "integer_numpy", "83.97"), ("lava_fixed_point", "lava_emulation", "83.95")]
for (sv, bv, mv), (st_, bt, mt), d in zip(T10V, T10T, ("8.88", "23.55", "24.19", "23.44")):
    a, b = cm("edgeiiot", "Vanilla SNN", sv, bv).mean(), cm("edgeiiot", "Tree-to-Spike", st_, bt).mean()
    check(C2, f"Table 10 Vanilla {sv}", mv, a, 2)
    check(C2, f"Table 10 Tree-to-Spike {st_}", mt, b, 2)
    check(C2, f"Table 10 difference at {sv} (displayed means)", d, round(b, 2) - round(a, 2), 2)
check(C2, "Section 6.5 text: Vanilla loss at projection (Table 10 rows)", "15.00",
      cm("edgeiiot", "Vanilla SNN", "fp32_before_projection", "GPU_float32").mean() - cm("edgeiiot", "Vanilla SNN", "int8_projected_weights", "CPU_float64").mean(), 2)
check(C2, "Supplementary S6: Vanilla projected (GPU) mean", "60.48", cm("edgeiiot", "Vanilla SNN", "int8_projected_weights", "GPU_float32").mean(), 2)
check(C2, "Supplementary S6: Vanilla loss (GPU replay)", "14.91",
      cm("edgeiiot", "Vanilla SNN", "fp32_before_projection", "GPU_float32").mean() - cm("edgeiiot", "Vanilla SNN", "int8_projected_weights", "GPU_float32").mean(), 2)
check(C2, "CPU float64 unprojected replay mean (for the 15.11 same-replay loss)", "75.50", cm("edgeiiot", "Vanilla SNN", "fp32_replay", "CPU_float64").mean(), 2)
check(C2, "Student loss at projection (Table 10 rows)", "0.33",
      cm("edgeiiot", "Tree-to-Spike", "fp32_before_projection", "CPU_float32").mean() - cm("edgeiiot", "Tree-to-Spike", "int8_projected_weights", "GPU_float32").mean(), 2)
check(C2, "Student fp32: GPU rerun mean equals CPU replay mean", f"{cm('edgeiiot', 'Tree-to-Spike', 'fp32_before_projection', 'CPU_float32').mean():.2f}",
      cm("edgeiiot", "Tree-to-Spike", "fp32_before_projection", "GPU_float32").mean(), 2)
lv = cm("edgeiiot", "Vanilla SNN", "lava_fixed_point", "lava_emulation")
check(C2, "Section 6.5 text: fixed-point Vanilla range low", "54.5", lv.min(), 1)
check(C2, "Section 6.5 text: fixed-point Vanilla range high", "66.8", lv.max(), 1)
check(C2, "Section 6.6 text: five-seed float-to-Lava loss (proposed wording)", "14.88",
      cm("edgeiiot", "Vanilla SNN", "fp32_before_projection", "GPU_float32").mean() - lv.mean(), 2)
# Table 9 (seed 42, float vs simulated)
T9 = {"edgeiiot": ("84.14", "84.11", "-0.03", "77.04", "62.12", "-14.92"), "toniot": ("92.71", "92.76", "+0.05", "90.98", "90.56", "-0.42"),
      "ciciot2023": ("79.28", "79.18", "-0.10", "62.87", "62.48", "-0.38"), "ciciomt2024": ("90.96", "90.73", "-0.23", "73.49", "73.98", "+0.49")}
for ds, (tf, ts, td, vf, vs, vd) in T9.items():
    a, b = c42(ds, "Tree-to-Spike", "int8_projected_weights", "GPU_float32"), c42(ds, "Tree-to-Spike", "lava_fixed_point", "lava_emulation")
    c, d = c42(ds, "Vanilla SNN", "fp32_before_projection", "GPU_float32"), c42(ds, "Vanilla SNN", "lava_fixed_point", "lava_emulation")
    for lab, man, v in (("T2S float", tf, a), ("T2S simulated", ts, b), ("T2S change", td, b - a),
                        ("Vanilla float", vf, c), ("Vanilla simulated", vs, d), ("Vanilla change", vd, d - c)):
        check(C2, f"Table 9 {BENCH[ds]} {lab}", man, v, 2)
# Table 13 (tuned)
for ds, (man_o, man_t) in {"edgeiiot": ("60.51", "63.37"), "ciciomt2024": ("72.70", "73.19")}.items():
    check(C2, f"Table 13 {BENCH[ds]} original Vanilla", man_o, cm(ds, "Vanilla SNN", "lava_fixed_point", "lava_emulation").mean(), 2)
    check(C2, f"Table 13 {BENCH[ds]} tuned Vanilla", man_t, cm(ds, "Vanilla SNN (validation-tuned scale)", "lava_fixed_point", "lava_emulation").mean(), 2)
# integer execution text
dl = CH[(CH.detector == "Tree-to-Spike")].pivot_table(index=["benchmark", "seed"], columns=["stage", "replay_backend"], values="macro_f1")
dint = (dl[("integer_q8", "integer_numpy")] - dl[("int8_projected_weights", "GPU_float32")]).groupby("benchmark").mean()
check(C2, "Section 6.5 text: integer change, worst benchmark |mean|", "0.08", dint.abs().max(), 2)
check(C2, "Section 6.5 text: integer change, mean over benchmarks", "-0.03", dint.mean(), 2)

# Table 8 companion: Lava fidelity on the seed-42 sample (agreement, not macro-F1 stages)
L8 = "lava_fidelity_seed42.csv"
a2 = pd.read_csv(src(L8, "results/neuro/a2_lava/a2_lava.csv", "scripts/neuro_a2_lava.py"))
lf = pd.DataFrame(dict(benchmark=a2.dataset.map(BENCH), neuron_reset=a2.variant.map({"subtract": "delayed_subtractive", "zero": "reset_to_zero"}),
                       seed=42, n_flows=2000, agreement_with_integer_pct=a2.agree_int, macro_f1_lava=a2.f1_lava,
                       macro_f1_integer=a2.f1_int, macro_f1_change=a2.delta_f1, p5_pass=a2.R7_pass))
lf.to_csv(OUT / L8, index=False)
T8 = {"edgeiiot": ("99.70", "-0.36", "51.35", "-45.13", "pass"), "toniot": ("99.40", "+0.23", "36.55", "-63.36", "pass"),
      "ciciot2023": ("99.75", "+0.25", "92.70", "-22.98", "pass"), "ciciomt2024": ("99.85", "+0.69", "90.55", "-18.03", "fail")}
for ds, (ag, dc, agz, dcz, p5) in T8.items():
    s_ = a2[(a2.dataset == ds) & (a2.variant == "subtract")].iloc[0]
    z_ = a2[(a2.dataset == ds) & (a2.variant == "zero")].iloc[0]
    check(L8, f"Table 8 {BENCH[ds]} subtractive agreement", ag, s_.agree_int, 2)
    check(L8, f"Table 8 {BENCH[ds]} subtractive change", dc, s_.delta_f1, 2)
    check(L8, f"Table 8 {BENCH[ds]} reset-to-zero agreement", agz, z_.agree_int, 2)
    check(L8, f"Table 8 {BENCH[ds]} reset-to-zero change", dcz, z_.delta_f1, 2)
    CHECKS.append((L8, f"Table 8 {BENCH[ds]} P5", p5, "pass" if s_.R7_pass else "fail", (p5 == "pass") == bool(s_.R7_pass)))

# ------------------------------------------------------------------------------------------------ 3 matched FAR
M3F = "matched_far.csv"
mrows = []
for ds in BENCH:
    for s in SEEDS:
        rel = f"results/journal_r2/matched_far_sym/{ds}/seed_{s}.json"
        j = json.loads(src(M3F, rel, "scripts/r2_matched_far.py (summary: scripts/r2_matched_far_summarize.py)").read_text())
        for e in j["E_curve"]:
            for det, k in (("Tree-to-Spike", "t2s"), ("GBDT 128KiB", "gbdt")):
                mrows.append(dict(benchmark=BENCH[ds], seed=s, detector=det, target_far_pct=e["target_far"],
                                  achieved_far_test_pct=e[k]["far"], macro_f1=e[k]["macro_f1"], dr_test_pct=e[k]["dr"]))
        # the 1% sweep point must equal the separately stored 1% operating points (B: GBDT, D: Tree-to-Spike)
        one = [e for e in j["E_curve"] if abs(e["target_far"] - 1.0) < 1e-12][0]
        if abs(one["gbdt"]["macro_f1"] - j["B_far1"]["test"]["macro_f1"]) > 1e-9 or abs(one["t2s"]["macro_f1"] - j["D_t2s_far1"]["test"]["macro_f1"]) > 1e-9:
            raise SystemExit(f"1% sweep point != B/D operating point {ds} {s}")
MF = pd.DataFrame(mrows)
MF.to_csv(OUT / M3F, index=False)
T15 = {0.1: ("89.02", "82.78", 1), 0.25: ("89.28", "84.71", 0), 0.5: ("88.79", "85.46", 0), 1.0: ("88.07", "85.40", 0), 2.0: ("87.46", "85.29", 2)}
for tg, (g, t, n) in T15.items():
    q = MF[np.isclose(MF.target_far_pct, tg)].pivot_table(index=["benchmark", "seed"], columns="detector", values="macro_f1")
    check(M3F, f"Table 15 target {tg:g}% GBDT mean", g, q["GBDT 128KiB"].mean(), 2)
    check(M3F, f"Table 15 target {tg:g}% Tree-to-Spike mean", t, q["Tree-to-Spike"].mean(), 2)
    k = int((q["Tree-to-Spike"] > q["GBDT 128KiB"]).sum())
    CHECKS.append((M3F, f"Table 15 target {tg:g}% cells with Tree-to-Spike ahead", f"{n} of 20", f"{k} of {len(q)}", k == n and len(q) == 20))
cmo = MF[(MF.benchmark == "CICIoMT2024") & np.isclose(MF.target_far_pct, 1.0) & (MF.detector == "GBDT 128KiB")]
check(M3F, "Section 7.1 text: GBDT tuned for 1%, CICIoMT2024 test FAR", "4.24", cmo.achieved_far_test_pct.mean(), 2)
q1 = MF[np.isclose(MF.target_far_pct, 1.0) & (MF.detector == "Tree-to-Spike")]
check(M3F, "Section 7.1 text: thresholded Tree-to-Spike macro-F1 at 1%", "85.40", q1.macro_f1.mean(), 2)
check(M3F, "Section 7.1 text: thresholded Tree-to-Spike test FAR at 1%", "1.50", q1.achieved_far_test_pct.mean(), 2)
g1 = MF[np.isclose(MF.target_far_pct, 1.0) & (MF.detector == "GBDT 128KiB")]
check(M3F, "Table 14: GBDT tuned threshold FAR", "1.61", g1.achieved_far_test_pct.mean(), 2)

# ------------------------------------------------------------------------------------------------ 4 Friedman
FR = "friedman_ranks.csv"
md = src(FR, "results/tables/tab_iot_stats.md", "scripts/m9_iot.py").read_text().splitlines()
cells = pd.read_csv(src(FR, "results/diagnostics/per_seed_all_cells.csv", "scripts/m9_iot.py (input)"))
DET = {"treespike": "Tree-to-Spike", "dnn": "DNN-Tree", "vanilla": "Vanilla SNN", "tasnn": "TASNN"}
hdr = [h.strip() for h in md[0].strip("|").split("|")]
frows = []
for line in md[2:6]:
    parts = [p.strip() for p in line.strip("|").split("|")]
    for det, cell in zip(hdr[1:], parts[1:]):
        mean_txt, rest = cell.split(" ± ")
        sd_txt, rank_txt = rest.split(" (")
        key = [k for k, v in DET.items() if v == det][0]
        dsk = [k for k, v in BENCH.items() if v == parts[0]][0]
        c = cells[(cells.dataset == dsk) & (cells.model == key)]
        assert sorted(c.seed) == list(SEEDS)
        if f"{c.f1.mean():.2f}" != mean_txt:
            raise SystemExit(f"per_seed_all_cells mean != tab_iot_stats.md for {dsk} {key}")
        frows.append(dict(benchmark=parts[0], detector=det, mean_macro_f1=c.f1.mean(), sd_macro_f1=c.f1.std(ddof=1),
                          n_seeds=len(c), rank=float(rank_txt.rstrip(")"))))
FRD = pd.DataFrame(frows)
FRD.to_csv(OUT / FR, index=False)
T5 = {("Edge-IIoTset", "Tree-to-Spike"): "83.94", ("Edge-IIoTset", "DNN-Tree"): "80.60", ("Edge-IIoTset", "Vanilla SNN"): "75.39", ("Edge-IIoTset", "TASNN"): "78.37",
      ("TON-IoT", "Tree-to-Spike"): "92.98", ("TON-IoT", "DNN-Tree"): "94.06", ("TON-IoT", "Vanilla SNN"): "92.04", ("TON-IoT", "TASNN"): "90.37",
      ("CICIoT2023", "Tree-to-Spike"): "75.20", ("CICIoT2023", "DNN-Tree"): "74.75", ("CICIoT2023", "Vanilla SNN"): "62.72", ("CICIoT2023", "TASNN"): "60.00",
      ("CICIoMT2024", "Tree-to-Spike"): "89.42", ("CICIoMT2024", "DNN-Tree"): "89.24", ("CICIoMT2024", "Vanilla SNN"): "72.61", ("CICIoMT2024", "TASNN"): "74.18"}
for (b, d), man in T5.items():
    check(FR, f"Table 6 {b} {d} macro-F1", man, FRD[(FRD.benchmark == b) & (FRD.detector == d)].mean_macro_f1.iloc[0], 2)
import re
# primary: the tracked table written by scripts/m9_iot.py (values as printed there, already rounded)
src("friedman_summary.csv", "results/tables/tab_iot_stats.md", "scripts/m9_iot.py")
txt = "\n".join(md)
st = re.search(r"Friedman chi2_F = ([\d.]+) \(df 3\), exact p = ([\d.]+) \(asymptotic ([\d.]+)\); Iman-Davenport F_F = ([\d.]+), p = ([0-9]+\.[0-9]+)", txt).groups()
mr = dict(zip(hdr[1:], [p.strip() for p in [l for l in md if l.startswith("| **Mean rank**")][0].strip("|").split("|")][1:]))
# cross-check only: the typed macro values (numbers.tex itself is untracked; removed from the repository in 825295ba).
# numbers_provenance.json is the tracked record of every macro value, written with numbers.tex by make_numbers.py.
nt = json.loads(src("friedman_summary.csv", "results/tables/numbers_provenance.json", "scripts/make_numbers.py").read_text())["macros"]
mac = lambda n: nt[n]["value"]
summ = [dict(quantity="mean_rank", detector=d, value_as_reported=mr[d], numbers_tex_macro=f"JNMeanRank{m}", numbers_tex_value=mac(f"JNMeanRank{m}"))
        for d, m in (("Tree-to-Spike", "Tts"), ("DNN-Tree", "Dnn"), ("Vanilla SNN", "Van"), ("TASNN", "Tasnn"))]
for (q, m), v in zip((("friedman_chi2_df3", "JNFriedmanChi"), ("friedman_p_exact", "JNFriedmanPExact"), ("friedman_p_asymptotic", "JNFriedmanPAsym"),
                      ("iman_davenport_F", "JNImanDavenportF"), ("iman_davenport_p", "JNImanDavenportP")), st):
    summ.append(dict(quantity=q, detector="", value_as_reported=v, numbers_tex_macro=m, numbers_tex_value=mac(m)))
S = pd.DataFrame(summ)
S.to_csv(OUT / "friedman_summary.csv", index=False)
for r in S.itertuples():
    a, b = float(r.value_as_reported), float(r.numbers_tex_value)
    CHECKS.append(("friedman_summary.csv", f"tab_iot_stats.md equals numbers.tex for {r.quantity} {r.detector}".strip(), r.numbers_tex_value,
                   r.value_as_reported, abs(a - b) <= 0.5 * 10 ** -(len(r.numbers_tex_value.split(".")[1]) if "." in r.numbers_tex_value else 0) + 1e-12))
mac = lambda n: S[S.numbers_tex_macro == n].value_as_reported.iloc[0]
for d, man in (("Tree-to-Spike", "1.25"), ("DNN-Tree", "1.75"), ("Vanilla SNN", "3.50"), ("TASNN", "3.50")):
    check("friedman_summary.csv", f"Section 6.1 mean rank {d}", man, FRD[FRD.detector == d]["rank"].mean(), 2)
check("friedman_summary.csv", "Section 6.1 chi2_F", "9.90", float(mac("JNFriedmanChi")), 2)
check("friedman_summary.csv", "Section 6.1 exact p", "0.0062", float(mac("JNFriedmanPExact")), 4)

# ------------------------------------------------------------------------------------------------ 5 frontier
FF = "fiveseed_frontier.csv"
VAR = {"t2s_full": ("Tree-to-Spike, production", 20, "no"), "t2s_exit": ("Tree-to-Spike, early exit", 20, "yes"),
       "T10": ("Tree-to-Spike, T = 10", 10, "no"), "vanilla_fixed": ("Vanilla SNN, fixed point", 25, "no")}
frows = []
for r in conf.itertuples():
    name, T, ee = VAR[r.row]
    adm = "" if r.row != "t2s_exit" else ("yes" if pd.notna(r.exit_gate) else "no (full window)")
    frows.append(dict(benchmark=BENCH[r.dataset], detector_variant=name, seed=r.seed, window_T=T, early_exit=ee,
                      exit_admitted_by_validation=adm, exit_gate_theta=r.exit_gate if r.row == "t2s_exit" else np.nan,
                      mean_steps_sample=r.mean_steps, energy_nJ=r.energy_nJ_mean, energy_sd_over_flows_nJ=r.energy_nJ_sd,
                      latency_us=r.latency_us_mean, latency_sd_over_flows_us=r.latency_us_sd,
                      macro_f1=r.simulated_macro_f1_full_test, sanafe_spike_match=r.sanafe_match_rate, n_flows_simulated=r.n_sample,
                      n_seeds_available=5, source_file="results/neuro/confirm/confirm.csv"))
for r in tv.itertuples():
    frows.append(dict(benchmark=BENCH[r.dataset], detector_variant="Vanilla SNN, validation-tuned fixed point", seed=r.seed, window_T=25,
                      early_exit="no", exit_admitted_by_validation="", exit_gate_theta=np.nan, mean_steps_sample=25.0,
                      energy_nJ=r.energy_tuned_nJ, energy_sd_over_flows_nJ=np.nan, latency_us=r.latency_tuned_us,
                      latency_sd_over_flows_us=np.nan, macro_f1=r.f1_tuned, sanafe_spike_match=np.nan, n_flows_simulated=2000,
                      n_seeds_available=5, source_file="results/neuro/review/a8_tuned_vanilla/tuned_vanilla.csv"))
fr42 = pd.read_csv(src(FF, "results/neuro/frontier/frontier_seed42.csv", "scripts/neuro_frontier.py (table: scripts/neuro_frontier_figure.py)"))
for r in fr42[~fr42.variant_type.isin(["production", "early exit", "vanilla"])].itertuples():
    frows.append(dict(benchmark=BENCH[r.dataset], detector_variant=f"Tree-to-Spike variant: {r.network}", seed=42, window_T=int(r.T),
                      early_exit=r.early_exit, exit_admitted_by_validation="", exit_gate_theta=np.nan, mean_steps_sample=r.mean_steps,
                      energy_nJ=r.energy_nJ, energy_sd_over_flows_nJ=r.energy_sd, latency_us=r.latency_us, latency_sd_over_flows_us=np.nan,
                      macro_f1=r.macro_f1, sanafe_spike_match=np.nan, n_flows_simulated=2000, n_seeds_available=1,
                      source_file="results/neuro/frontier/frontier_seed42.csv"))
src(FF, "results/neuro/confirm/confirm.csv", "scripts/neuro_confirm.py (summary: scripts/neuro_confirm_summary.py)")
src(FF, "results/neuro/review/a8_tuned_vanilla/tuned_vanilla.csv", "scripts/neuro_a8_tuned.py -> scripts/neuro_review_tuned_summary.py")
FFD = pd.DataFrame(frows)
# training epochs: stored per seed-42 frontier row; the five-seed rows use the same checkpoints' training budget
ep = {}
for r in fr42.itertuples():
    key = {"production": "Tree-to-Spike, production", "early exit": "Tree-to-Spike, early exit", "vanilla": "Vanilla SNN, fixed point"}.get(r.variant_type)
    ep[(BENCH[r.dataset], key or f"Tree-to-Spike variant: {r.network}")] = int(r.epochs)
    if r.network == "T2S, T = 10":
        ep[(BENCH[r.dataset], "Tree-to-Spike, T = 10")] = int(r.epochs)
ep.update({(b, "Vanilla SNN, validation-tuned fixed point"): ep[(b, "Vanilla SNN, fixed point")] for b in BENCH.values()})
FFD.insert(5, "training_epochs", [ep.get((b, v), np.nan) for b, v in zip(FFD.benchmark, FFD.detector_variant)])
# the two seed-42 T = 10 frontier variants are the same networks as the five-seed T = 10 rows at seed 42
dup = []
for i, r in FFD.iterrows():
    if r.detector_variant == "Tree-to-Spike variant: T2S, T = 10":
        c = FFD[(FFD.benchmark == r.benchmark) & (FFD.detector_variant == "Tree-to-Spike, T = 10") & (FFD.seed == 42)]
        if len(c):
            same = abs(c.energy_nJ.iloc[0] - r.energy_nJ) < 1e-6 and abs(c.macro_f1.iloc[0] - r.macro_f1) < 1e-9
            CHECKS.append((FF, f"{r.benchmark} seed-42 T = 10 variant equals the five-seed T = 10 row at seed 42", "equal",
                           "equal" if same else "DIFFERENT", same))
            dup.append(i)
FFD["duplicate_of_fiveseed_row"] = FFD.index.isin(dup)
# stored seed-42 frontier attributes: variant type (marker), Pareto membership and dominance flag, as written by
# scripts/neuro_frontier_figure.py into frontier_seed42.csv; attached to the variant rows and to the five-seed
# rows at seed 42 that are the same networks (production, early exit, Vanilla, T = 10)
key42 = {}
for r in fr42.itertuples():
    b = BENCH[r.dataset]
    name = {"production": "Tree-to-Spike, production", "early exit": "Tree-to-Spike, early exit",
            "vanilla": "Vanilla SNN, fixed point"}.get(r.variant_type, f"Tree-to-Spike variant: {r.network}")
    key42[(b, name)] = (r.variant_type, bool(r.pareto), bool(r.dominates_vanilla))
    if r.network == "T2S, T = 10":
        key42[(b, "Tree-to-Spike, T = 10")] = key42[(b, name)]
att = [key42.get((b, v)) if s == 42 else None for b, v, s in zip(FFD.benchmark, FFD.detector_variant, FFD.seed)]
FFD["frontier_variant_type"] = [a[0] if a else "" for a in att]
FFD["pareto_seed42"] = [a[1] if a else np.nan for a in att]
FFD["dominates_vanilla_seed42"] = [a[2] if a else np.nan for a in att]
FFD.to_csv(OUT / FF, index=False)
# the seed-42 production/exit/vanilla rows of the frontier table must equal the five-seed run's seed 42
for r in fr42[fr42.variant_type.isin(["production", "early exit", "vanilla"])].itertuples():
    row = {"production": "t2s_full", "early exit": "t2s_exit", "vanilla": "vanilla_fixed"}[r.variant_type]
    c = conf[(conf.dataset == r.dataset) & (conf.seed == 42) & (conf.row == row)].iloc[0]
    ok = abs(c.energy_nJ_mean - r.energy_nJ) < 1e-6 and abs(c.simulated_macro_f1_full_test - r.macro_f1) < 1e-9
    CHECKS.append((FF, f"Frontier seed-42 {r.dataset} {row} equals five-seed run seed 42", "equal", "equal" if ok else "DIFFERENT", ok))
n_var = int((FFD.n_seeds_available == 1).sum())
CHECKS.append((FF, "Figure caption: 28 frontier variants", "28", str(n_var), n_var == 28))
q = lambda ds, v: FFD[(FFD.benchmark == BENCH[ds]) & (FFD.detector_variant == v)]
T12 = [("edgeiiot", "Tree-to-Spike, T = 10", "437", "11", "81.47", "0.42"), ("ciciomt2024", "Tree-to-Spike, early exit", "309", "150", "88.57", "3.12"),
       ("ciciot2023", "Tree-to-Spike, early exit", "595", "180", "74.93", "2.38"), ("toniot", "Tree-to-Spike, T = 10", "720", "23", "93.58", "0.45"),
       ("toniot", "Tree-to-Spike, early exit", "832", "66", "92.65", "0.21")]
VAN = {"edgeiiot": ("548", "23", "60.51", "5.02"), "ciciomt2024": ("413", "7", "72.70", "2.01"), "ciciot2023": ("455", "7", "61.48", "0.71"), "toniot": ("541", "6", "91.91", "1.12")}
for ds, v, e, esd, f, fsd in T12:
    g = q(ds, v)
    for lab, man, val, nd in (("energy mean", e, g.energy_nJ.mean(), 0), ("energy SD", esd, g.energy_nJ.std(ddof=1), 0),
                              ("macro-F1 mean", f, g.macro_f1.mean(), 2), ("macro-F1 SD", fsd, g.macro_f1.std(ddof=1), 2)):
        check(FF, f"Table 12 {BENCH[ds]} {v} {lab}", man, val, nd)
    vv = q(ds, "Vanilla SNN, fixed point")
    wins = int(((g.set_index("seed").macro_f1 > vv.set_index("seed").macro_f1) & (g.set_index("seed").energy_nJ <= vv.set_index("seed").energy_nJ)).sum())
    man = {"edgeiiot": 5, "ciciomt2024": 4, "ciciot2023": 2, "toniot": 0}[ds]
    CHECKS.append((FF, f"Table 12 {BENCH[ds]} {v} seeds won", f"{man} of 5", f"{wins} of 5", wins == man))
for ds, (e, esd, f, fsd) in VAN.items():
    g = q(ds, "Vanilla SNN, fixed point")
    for lab, man, val, nd in (("energy mean", e, g.energy_nJ.mean(), 0), ("energy SD", esd, g.energy_nJ.std(ddof=1), 0),
                              ("macro-F1 mean", f, g.macro_f1.mean(), 2), ("macro-F1 SD", fsd, g.macro_f1.std(ddof=1), 2)):
        check(FF, f"Table 12 {BENCH[ds]} Vanilla {lab}", man, val, nd)
for ds, v, man in (("edgeiiot", "Tree-to-Spike, T = 10", "5/5"), ("ciciomt2024", "Tree-to-Spike, early exit", "4/5")):
    g, t = q(ds, v).set_index("seed"), q(ds, "Vanilla SNN, validation-tuned fixed point").set_index("seed")
    w = int(((g.macro_f1 > t.macro_f1) & (g.energy_nJ <= t.energy_nJ)).sum())
    CHECKS.append((FF, f"Table 13 {BENCH[ds]} joint wins against tuned Vanilla", man, f"{w}/5", f"{w}/5" == man))
# Table 11 (seed 42 chip table)
T11 = [("edgeiiot", "Tree-to-Spike, production", "20", "732", "87", "58.6", "5.6", "84.11"), ("edgeiiot", "Vanilla SNN, fixed point", "25", "521", "53", "63.6", "2.9", "62.12"),
       ("toniot", "Tree-to-Spike, production", "20", "1101", "38", "85.5", "3.5", "92.76"), ("toniot", "Tree-to-Spike, early exit", "16.0", "871", "202", "68.5", "15.4", "92.76"),
       ("toniot", "Vanilla SNN, fixed point", "25", "532", "19", "67.9", "0.8", "90.56"), ("ciciot2023", "Tree-to-Spike, production", "20", "758", "43", "57.2", "3.0", "79.18"),
       ("ciciot2023", "Tree-to-Spike, early exit", "11.2", "437", "138", "33.0", "10.4", "78.55"), ("ciciot2023", "Vanilla SNN, fixed point", "25", "446", "42", "58.3", "2.4", "62.48"),
       ("ciciomt2024", "Tree-to-Spike, production", "20", "602", "42", "51.0", "1.9", "90.73"), ("ciciomt2024", "Tree-to-Spike, early exit", "6.0", "246", "79", "20.9", "6.1", "89.80"),
       ("ciciomt2024", "Vanilla SNN, fixed point", "25", "423", "60", "58.7", "3.4", "73.98")]
for ds, v, stp, e, esd, l, lsd, f in T11:
    g = q(ds, v)
    g = g[g.seed == 42].iloc[0]
    for lab, man, val in (("steps", stp, g.mean_steps_sample), ("energy", e, g.energy_nJ), ("energy SD over flows", esd, g.energy_sd_over_flows_nJ),
                          ("latency", l, g.latency_us), ("latency SD over flows", lsd, g.latency_sd_over_flows_us), ("macro-F1", f, g.macro_f1)):
        nd = len(man.split(".")[1]) if "." in man else 0
        check(FF, f"Table 11 {BENCH[ds]} {v} {lab}", man, val, nd)
g = q("edgeiiot", "Tree-to-Spike, early exit")
CHECKS.append((FF, "Table 11 Edge-IIoTset early exit: not admitted at seed 42", "not admitted",
               g[g.seed == 42].exit_admitted_by_validation.iloc[0], g[g.seed == 42].exit_admitted_by_validation.iloc[0].startswith("no")))
e10 = FFD[(FFD.benchmark == "Edge-IIoTset") & (FFD.detector_variant.str.endswith("T2S, T = 10")) & (FFD.seed == 42)]
if len(e10) == 1:
    e10 = e10.iloc[0]
    check(FF, "Section 6.6 text: Edge-IIoTset T = 10 seed-42 energy", "430", e10.energy_nJ, 0)
    check(FF, "Section 6.6 text: Edge-IIoTset T = 10 seed-42 macro-F1", "81.36", e10.macro_f1, 2)
    check(FF, "Section 6.6 text: Edge-IIoTset T = 10 seed-42 latency", "31", e10.latency_us, 0)

# ------------------------------------------------------------------------------------------------ provenance + checks
prov = []
for f, d in SOURCES.items():
    for rel, (c, script) in d.items():
        prov.append(dict(export_file=f, source_file=rel, source_last_commit=c, producing_script=script))
P = pd.DataFrame(prov)
# collapse the per-seed JSON families for readability
P["source_pattern"] = P.source_file.str.replace(r"seed_4[2-6]", "seed_<S>", regex=True).str.replace(r"_seed4[3-6]", "[_seed<S>]", regex=True)
P.to_csv(OUT / "provenance_files.csv", index=False)
K = pd.DataFrame(CHECKS, columns=["export_file", "manuscript_item", "manuscript_value", "export_value_rounded", "match"])
K.to_csv(OUT / "manuscript_checks.csv", index=False)
print(f"HEAD {HEAD}; {len(K)} checks, {int((~K.match).sum())} mismatches")
print(K[~K.match].to_string())
