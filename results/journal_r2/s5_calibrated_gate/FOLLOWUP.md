# Follow-up: memory band, memory share, crossover and macros under the temperature-scaled gate

Script `scripts/s5_calibrated_gate_followup.py`; guard passed: all 34 old macros are reproduced from the stored files.

- Figure: `results/journal_r2/s5_calibrated_gate/memory_band_sensitivity.pdf` (stored style and size; y-axis upper limit 1.6 instead of 1.5 because the largest new value is 1.53).

- Memory share at 100 pJ, old: 92.3 to 99.7% over deployed and full window (the macro's definition); deployed only 92.3 to 99.7%.
- Memory share at 100 pJ, new: 92.3 to 99.7% over deployed and full window (the macro's definition); deployed only 92.3 to 99.7%.

| Memory model | SRAM (pJ) | DNN-Tree / Tree-to-Spike, deployed (old) | (new) |
|---|--:|--:|--:|
| cold | 5 | 0.98 | 1.15 |
| cold | 10 | 0.79 | 0.93 |
| cold | 20 | 0.69 | 0.81 |
| cold | 50 | 0.62 | 0.74 |
| cold | 100 | 0.60 | 0.71 |
| reuse | 5 | 1.36 | 1.53 |
| reuse | 10 | 1.18 | 1.31 |
| reuse | 20 | 1.07 | 1.18 |
| reuse | 50 | 1.00 | 1.10 |
| reuse | 100 | 0.98 | 1.07 |
- cold, uncalibrated: ratio = 1.00 at 4.69 pJ; ratio tends to 0.579 at high prices
- cold, temperature-scaled: ratio = 1.00 at 7.73 pJ; ratio tends to 0.684 at high prices
- reuse, uncalibrated: ratio = 1.00 at 51.20 pJ; ratio tends to 0.948 at high prices
- reuse, temperature-scaled: ratio never reaches 1.00 at a positive price (above 1.00 throughout); ratio tends to 1.035 at high prices

| Macro | Old | New |
|---|--:|--:|
| JNBandDepColdFive | 0.98 | 1.15 |
| JNBandDepColdTen | 0.79 | 0.93 |
| JNBandDepColdTwenty | 0.69 | 0.81 |
| JNBandDepColdFifty | 0.62 | 0.74 |
| JNBandDepColdHundred | 0.60 | 0.71 |
| JNBandDepReuseFive | 1.36 | 1.53 |
| JNBandDepReuseTen | 1.18 | 1.31 |
| JNBandDepReuseTwenty | 1.07 | 1.18 |
| JNBandDepReuseFifty | 1.00 | 1.10 |
| JNBandDepReuseHundred | 0.98 | 1.07 |
| JNBandFullColdFive | 0.75 | 0.75 |
| JNBandFullColdTen | 0.61 | 0.61 |
| JNBandFullColdTwenty | 0.53 | 0.53 |
| JNBandFullColdFifty | 0.48 | 0.48 |
| JNBandFullColdHundred | 0.46 | 0.46 |
| JNBandFullReuseFive | 1.11 | 1.11 |
| JNBandFullReuseTen | 0.99 | 0.99 |
| JNBandFullReuseTwenty | 0.91 | 0.91 |
| JNBandFullReuseFifty | 0.86 | 0.86 |
| JNBandFullReuseHundred | 0.84 | 0.84 |
| JNVanBandDepColdFive | 0.37 | 0.44 |
| JNVanBandDepColdTen | 0.36 | 0.43 |
| JNVanBandDepColdTwenty | 0.36 | 0.43 |
| JNVanBandDepColdFifty | 0.36 | 0.42 |
| JNVanBandDepColdHundred | 0.36 | 0.42 |
| JNVanBandDepReuseFive | 0.49 | 0.56 |
| JNVanBandDepReuseTen | 0.52 | 0.58 |
| JNVanBandDepReuseTwenty | 0.54 | 0.59 |
| JNVanBandDepReuseFifty | 0.55 | 0.60 |
| JNVanBandDepReuseHundred | 0.55 | 0.61 |
| JNTtsOverVanTotalMin | 1.8 | 1.6 |
| JNTtsOverVanTotalMax | 2.8 | 2.4 |
| JNMemShareMin | 92.3 | 92.3 |
| JNMemShareMax | 99.7 | 99.7 |
