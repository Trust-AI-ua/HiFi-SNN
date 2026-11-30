# Table S5(b), deployed rows, under the temperature-scaled early-exit gate

Seed 42, the four IoT benchmarks, averaged across benchmarks before the ratio (unchanged). Source script: `scripts/s5_calibrated_gate.py`. Guards passed: the stored sweep and the stored SOPs are reproduced exactly.

## Tree-to-Spike early-exit rows

| Benchmark | Old gate (uncalibrated): mean step, SOPs | New gate (temperature-scaled): mean step, SOPs |
|---|---|---|
| CICIoT2023 | not admitted (20), 11,686 | 10.93, 5,954 |
| CICIoMT2024 | 6.22, 3,421 | 5.77, 3,421 |
| Edge-IIoTset | not admitted (20), 10,302 | not admitted (20), 10,302 |
| TON-IoT | 16.18, 12,233 | 15.98, 12,233 |

SOPs are taken at the rounded mean step for all test flows (the measurement script's rule), not at each flow's own stopping step.

## Deployed ratios (old -> new)

| Memory model | SRAM (pJ) | DNN-Tree / Tree-to-Spike | Vanilla SNN / Tree-to-Spike |
|---|--:|--:|--:|
| cold | 5 | 0.98 -> 1.15 | 0.37 -> 0.44 |
| cold | 10 | 0.79 -> 0.93 | 0.36 -> 0.43 |
| cold | 20 | 0.69 -> 0.81 | 0.36 -> 0.43 |
| cold | 50 | 0.62 -> 0.74 | 0.36 -> 0.42 |
| cold | 100 | 0.60 -> 0.71 | 0.36 -> 0.42 |
| reuse | 5 | 1.36 -> 1.53 | 0.49 -> 0.56 |
| reuse | 10 | 1.18 -> 1.31 | 0.52 -> 0.58 |
| reuse | 20 | 1.07 -> 1.18 | 0.54 -> 0.59 |
| reuse | 50 | 1.00 -> 1.10 | 0.55 -> 0.60 |
| reuse | 100 | 0.98 -> 1.07 | 0.55 -> 0.61 |

Any ratio crossing 1.00: DNN-Tree YES, Vanilla SNN NO. Full-window rows: unchanged (checked).

## Sentence figures

- reuse-aware, 50 or 100 pJ, old: Vanilla / Tree-to-Spike 0.55, 0.55; Tree-to-Spike = 1.82 to 1.82 times Vanilla (from the 2-decimal ratios; full precision 1.81 to 1.82)
- reuse-aware, 50 or 100 pJ, new: Vanilla / Tree-to-Spike 0.60, 0.61; Tree-to-Spike = 1.64 to 1.67 times Vanilla (from the 2-decimal ratios; full precision 1.65 to 1.66)
- cold, 10 to 100 pJ, old: Vanilla / Tree-to-Spike 0.36, 0.36, 0.36, 0.36; Tree-to-Spike = 2.78 to 2.78 times Vanilla (from the 2-decimal ratios; full precision 2.75 to 2.79)
- cold, 10 to 100 pJ, new: Vanilla / Tree-to-Spike 0.43, 0.43, 0.42, 0.42; Tree-to-Spike = 2.33 to 2.38 times Vanilla (from the 2-decimal ratios; full precision 2.33 to 2.37)
