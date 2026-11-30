# Window against drift: synthetic benchmark

`window_drift.py` measures how the window of `FTrheo` (`Window`) changes the error on the first-harmonic
modulus G* and on |σ₃/σ₁|, as a function of the drift, the noise and the number of periods analyzed N.
Results (from a run on the lab PC) are in `results/`. Run it with `python benchmarks/window_drift.py`.

Signal: strain-controlled sinusoid, 50 points per period, |G*| = 1, tan δ = 0.15, a third harmonic
|σ₃/σ₁| = 0.1, random phases, a constant stress offset, plus

- a drift of the stress, either linear or exponential (relaxing with a time constant of 0.3 N periods);
  r = drift per period / stress amplitude (for the exponential, total change r N over the window);
- white noise, σ = noise per sample / stress amplitude.

40 realizations per point; errors are RMS over realizations.

## Results

| | no window | Blackman-Harris | Hann | linear detrend, no window |
|---|---|---|---|---|
| error on G*, linear drift r = 0.01, no noise, N = 4 | 3.2e-3 | 3.7e-6 | 2.1e-4 | 5.7e-3 |
| same, N = 8 | 3.2e-3 | 1.6e-6 | 5.1e-5 | 1.5e-3 |
| same, N = 32 | 3.2e-3 | 3.0e-7 | 3.1e-6 | 9.1e-5 |
| same, exponential drift, N = 32 | 3.2e-3 | 3.0e-7 | | 4.8e-4 |
| noise only: error relative to no window | 1 | 1.42 | 1.22 | |

- **Without window, drift biases G\* by r/π, independently of N** (`window_drift_vs_N.png`): the analyzed
  stretch, repeated periodically, has a sawtooth of height r N, whose component at the first harmonic
  (bin N) is r N / (π N). Averaging longer does not reduce it. Same for |σ₃/σ₁| (about r/(3π) on σ₃).
- **Blackman-Harris removes this bias by a factor ~900 at N = 4, ~2000 at N = 8, 6000–10⁴ beyond N ≈ 30**,
  for linear and curved drift, on G* and on |σ₃/σ₁|. Hann (usable from N = 2) gains a factor 3 at N = 2,
  8 at N = 3, 15 at N = 4, then improves as N²; a linear detrend is worse than both and fails on curved drift.
- **Cost: noise.** The window weighs the center of the interval more, so random noise on G* grows by
  √ENBW: ×1.42 for Blackman-Harris, ×1.22 for Hann (`window_noise_vs_N.png`).
- **Break-even** (`window_gain_map*.png`): without window the rms noise on G* is 2σ/√(N P) (P points per
  period), with Blackman-Harris √2 times more; the window helps when the drift bias r/π exceeds the
  noise it adds, i.e. r ≳ 2πσ/√(N P). With P = 50 and N = 32: r ≳ 0.16 σ (σ = 0.01 → r ≈ 1.6·10⁻³;
  σ = 0.1 → r ≈ 1.6·10⁻²), as in the maps. The longer the analysis, the smaller the drift at which
  the window pays off. Where the window loses, it loses at most this factor 1.42 (gain 0.6–0.8 in the maps);
  where it wins, it can win by orders of magnitude.

## What FTrheo does with this

- The window is not applied (with a `WindowWarning`) when N ≤ K, where K is the number of bins over which
  the window spreads a harmonic (3 for Blackman-Harris, 1 for Hann): below that, the first harmonic would
  mix with the mean and the other harmonics.
- From N ≥ 2(K+1) (8 periods for Blackman-Harris), `FTrheo` also computes G* without window and measures
  the noise in the bins between harmonics (`opt['WindowDiagnostics']`). If the two results differ by less
  than twice what noise alone would give, no drift is detected and a `WindowWarning` says that the window
  only adds noise.
- Real data from the 2D shear cell: see `Fred/results/windowing` in the DSH_analyses repository.
