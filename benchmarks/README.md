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

- Default `Window=None`: no window, results identical to earlier versions.
- A window is not applied (with a `WindowWarning`) when N ≤ K, where K is the number of bins over which
  it spreads a harmonic (3 for Blackman-Harris, 1 for Hann): below that, the first harmonic would mix with
  the mean and the other harmonics.
- **Drift check** (`FTrheo.DriftDiagnostics`, run on every analysis, result in `opt['DriftDiagnostics']`):
  stress and strain over the analyzed periods are fitted by least squares with harmonics of the period
  (up to 10) plus a quadratic drift. The fitted drift, put through the transform with each strategy (no
  window, Hann, Blackman-Harris), gives the bias that strategy would leave; the fit residual gives the noise
  per sample σ, hence the noise on G*, 2σ/√L × √ENBW for L points. Expected error = √(bias² + noise²).
- `Window='auto'` uses the strategy with the smallest expected error if it beats no window by a factor
  1.25 (`WINDOW_GAIN_THRESHOLD`), otherwise no window.
- `WindowWarning`s: with `Window=None`, when `'auto'` would use a window (or, on a single period, when the
  drift bias exceeds twice the noise); with an explicit window, when no window is expected to be 1.25 times
  better.

## Window='auto'

`window_auto_map.png`, `window_auto_map_exponential.png`: error of `'auto'` relative to the best of the three
fixed choices for each case (drift, noise, N), and what it chose.

- With noise (σ ≥ 0.01), `'auto'` is within 1.25 times the best fixed choice in 98–100% of the cases
  (median 1.00, worst 1.46, near the break-even where all choices are similar). Compared with always using
  no window it is at worst 10% less accurate and up to 100 times more accurate; compared with always using
  Blackman-Harris it is 1.35 times more accurate (median) by avoiding the noise penalty when there is no drift.
- Limitation: with curved (exponential) drift and no noise at all, `'auto'` picks Hann where Blackman-Harris
  would be 10–30 times more accurate (the quadratic drift model leaves part of the curvature in the
  residual, which then looks like noise). Even then it is 60–1000 times more accurate than no window.

Real data from the 2D shear cell: see `Fred/results/windowing` in the DSH_analyses repository.
