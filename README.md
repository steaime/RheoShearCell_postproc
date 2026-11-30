# RheoShearCell_postproc

Python package `RSCpp` to read and analyze the rheology data recorded by the 2D shear cell
(Rheo-DLS and Rheo-SALS setups): the programmed protocol, the log of executed steps, and the
position and force recorded during each step.

## Installation

From the repository folder, in the environment where you analyze data:

    python -m pip install -e .

`-e` (editable) makes Python use the files of this folder, so a `git pull` or a branch change takes
effect without reinstalling. In a conda environment without internet access, add
`--no-deps --no-build-isolation` (numpy, scipy, pandas and matplotlib must already be installed).

Check with:

    python -c "import RSCpp; print(RSCpp.__version__, RSCpp.__file__)"

## Quick start

```python
from RSCpp import RheoConfig, AnalysisFuncs, FTrheo

prot = RheoConfig.RheoProtocol(r'path\to\run_folder')   # reads Config_Rheo.ini and expLog.txt
explog = prot.explogdata                                 # one row per executed step, with its FilePath
t, x, F = prot.ReadRheoData(0)                           # time [ms], position [mm], force reading of row 0

# first-harmonic moduli of all oscillations along Y, in Pa (gap 0.3 mm, surface 5.9 cm2, -2 N/unit)
params = {'F_scale': -2.0 / 5.9e-4, 'x_scale': 1 / 0.3, 'F_units': 'Pa', 'x_units': '1'}
res = AnalysisFuncs.BatchProcess(explog, filter_type=0, filter_axis=1, anal_type='FT', anal_params=params)
```

`examples/Tutorial_2DShearCell.ipynb` goes through a complete run included in `examples/09A_trimmed`.

## Files of a run

A run folder contains:

- `Config_Rheo.ini`: the protocol. An `[EXPERIMENT]` section (`AxisID`, `ProcRepeatTimes`, optional `Gap`)
  and one `[INTERVALn]` section per step, numbered from 1.
- `expLog.txt`: a readable summary of the protocol, a line of dashes, then a tab-separated table with one row
  per executed step: `ID, Time, Type, Name, Force, Displacement, Speed, Period, Offset, RelOffset, Phase,
  Duration, StartTime, StartedOn, EndedOn, StartPos, EndPos, StartForce, EndForce, Trigger, Active, Axis,
  StrainControlled`. Missing values are written `<err>` and read as NaN.
- one data file per step (or per point of a sweep), tab-separated, with the header
  `#  TIME  FPOS(0)  SF(0)  FPOS(1)  SF(1)  AIN(0)`: time (ms), position of axes 0 (X) and 1 (Y) in mm,
  force readings in instrument units, analog input.

`RheoProtocol` builds the list of expected data files from `Config_Rheo.ini` and pairs each expLog row
with its file by name. A row without a matching file gets an empty `FilePath` and a warning
(`strict=True` raises an error instead).

### Step types

| `Type` in Config_Rheo.ini | Keys read (besides `Name`, `AxisID`, `Active`, `RepeatTimes`) | Data files |
|---|---|---|
| `OSCILL_POS` | `Amplitude`, `Period`, `Offset` | `NN_Name.txt` |
| `OSCILL_FORCE` | `Amplitude`, `Period` | `NN_Name.txt` |
| `CIRCLE_POS` (both axes, axis 2 in expLog) | `Amplitude` (radius), `Period`, `Phase`, `Clockwise` | `NN_Name.txt` |
| `SWEEP_FREQ` | `Amplitude`, `MinFreq`, `MaxFreq`, `PointsPerDecade`, `FreqSort` | `NN_Name_000a.txt`, `NN_Name_001a.txt`, ... |
| `SWEEP_STRAIN`, `SWEEP_STRESS` | `AngularFrequency`, `MinAmplitude`, `MaxAmplitude`, `PointsPerDecade`, `AmpSort` | `NN_Name_000a.txt`, ... |
| `STEP_POS` | `Amplitude`, `Duration`, `ReverseAfter` | `NN_Name_POS.txt` (and `NN_Name_NEG.txt`) |
| `STEP_FORCE` | `Amplitude`, `Duration`, `StepTime`, `RecoveryTime`, `ReverseAfter` | `NN_Name_POS.txt` (and `_NEG`) |
| `STEP_RATE` | `ShearRate`, `TotalStrain`, `ReverseAfter` | `NN_Name_POS.txt` (and `_NEG`) |
| `SWEEP_RATE` | `MinShearRate`, `MaxShearRate`, `PointsPerDecade`, `RateSort`, `RunsPerShearRate`, `TotalStrain`, `ReverseAfter` | `NN_Name_000a.txt` (`_POS`/`_NEG` with `ReverseAfter`) |

`NN` is the interval number. With `RepeatTimes` > 1, a 4-digit repetition index is added
(`NN_Name_0000.txt`, `NN_Name_0001_POS.txt`); for sweeps the letter (`a`, `b`, ...) counts repetitions and
the 3 digits count sweep points. Sweeps have `floor(PointsPerDecade * log10(max/min)) + 1` points.
Steps with `OSR_Type = OSCILL_POS` (and `OSR_Amplitude`, `OSR_Period`) carry an orthogonal oscillation.

The `Type` column of the expLog is a number: 0 for strain-controlled oscillations (including each point of
a strain sweep), 2 for position steps, 3 for force steps, 11 for circles.

## Units and conventions

- **Columns.** `usecols` accepts column numbers or header names (`('TIME', 'FPOS(1)', 'SF(1)')`).
  The default, `'auto'`, reads `TIME`, `FPOS(axis)`, `SF(axis)` for the axis of the step;
  for circles `ReadRheoData(row)` returns time, X position, X force, Y position, Y force.
  Files without that header (older format) are read with columns (1, 2, 6) for axis 0 and (1, 5, 6) for axis 1.
- **Scaling.** In `AnalysisFuncs`, strain = (position − `x_offset`) × `x_scale` and
  stress = (reading − `F_offset`) × `F_scale`. For a strain, `x_scale` = 1 / gap [mm];
  for a stress, `F_scale` = force calibration [N/unit] / surface [m²].
- **Sign.** On the 2D shear cell the force reading is opposite to the stress, so calibration factors are
  negative (−2 N/unit on Y). With a signed `F_scale`, moduli are G = stress / strain with no extra sign.
  Without `F_scale` (the default, raw readings), FT and OSR results follow the older convention G = −F/x.
- **Moduli.** `FTrheo.FTrheo` returns G = F₁/x₁ (complex first harmonics over an integer number of periods,
  G′ = Re G, G″ = Im G) and a dict with the harmonic amplitudes: `Fn[k]` = F_k/F₁, `F0` the mean force,
  and the full spectra `F_fft`, `x_fft` (amplitudes, DC term = mean). Phases are referred to the first
  sample of the analysis window. The input arrays are not modified.
- **Window and drift.** `Window` (in `FTrheo`, `FTanalysisRheology`, `CalcTimeDependentModuli`;
  `anal_params['Window']` in `BatchProcess`) can multiply both signals by a window before the transform:
  `None` (default: no window, results identical to earlier versions), `'auto'`, or any
  `scipy.signal.get_window` name (`'hann'`, `'blackmanharris'`, ...).
  Without window, a drift of r times the stress amplitude per period biases G* by about r/π, however many
  periods are analyzed. Blackman-Harris removes 99.9% of this bias from 4 periods on, Hann less but from
  2 periods; both make random noise on G* larger (×1.42 and ×1.22). Every analysis runs a drift check
  (`opt['DriftDiagnostics']`): the signals are fitted with harmonics of the period plus a quadratic drift,
  and the expected error on G* is computed without window, with Hann and with Blackman-Harris.
  `'auto'` uses the best window if it is expected to reduce the error at least 1.25 times, otherwise no
  window. With `Window=None`, a `WindowWarning` says when `'auto'` would have used a window; with an
  explicit window, when no window would be better. A window spreading each harmonic over ±K bins
  (K = 3 for Blackman-Harris, 1 for Hann) is not applied on K periods or fewer.
  See `benchmarks/README.md`.
- **Batch results.** `BatchProcess(..., anal_type='FT')` returns one row per step with the columns
  `AnalysisFuncs.FT_RESULT_COLUMNS`: `StartedOn, Amplitude, Period, Offset, F_amp, F_phase, x_amp, x_phase,
  G_abs, G_phase, G_real, G_imag, F0, OSR_Period, OSR_Amp`. Unless `anal_params['nperiods']` is given, each
  file is analyzed over `Duration/Period − 2` periods starting after the first one.

## Modules

- `RheoConfig`: `RheoProtocol` (protocol, expLog table, reading step data), `RheoInterval`, `BuildSweep`.
- `IOfuncs`: `ReadRheoData`, column selection (`ResolveColumns`, `ReadHeader`).
- `FTrheo`: `FTrheo`, `FTanalysisRheology` (from a file), `CalcTimeDependentModuli` (sliding windows).
- `AnalysisFuncs`: `BatchProcess` over the rows of the expLog: `read`, `plot`, `FT`, `OSR`, `flowcurve`,
  `avgperiod`, `count`.
- `RheoCorr`: force calibration corrections (`ForceCorrection`, `LoadForceCalib`).

## Notebooks

- `examples/Tutorial_2DShearCell.ipynb`: runs on the example data in this repository.
- `DataAnalysis_Tutorial.ipynb`, `FourierAnalysis_Tutorial.ipynb`: older tutorials (OSR, flow curves,
  frequency sweeps) that read data from the lab computers; edit the data paths to run them.

`rDLSpp/` is legacy code kept for old notebooks; it is not part of the installed package.

## Tests

From the repository root, with numpy, scipy, pandas and matplotlib installed:

    python -m unittest discover -s tests -t .

`tests/fixtures/` holds `Config_Rheo.ini` and `expLog.txt` of a few real runs, with the list of
data files each run wrote; the tests recreate those files empty in a temporary folder.
