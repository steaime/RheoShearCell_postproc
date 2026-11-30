import bisect
import logging
import warnings

import numpy as np
from scipy import signal as spsig

from RSCpp import IOfuncs as iof

# Window applied before the Fourier transform (see FTrheo): None (no window, the default),
# 'auto' (chosen from a drift check), or a name accepted by scipy.signal.get_window.
WINDOW_DEFAULT = None
# Windows considered by Window='auto'
WINDOW_AUTO_CANDIDATES = ('hann', 'blackmanharris')
# A window (or no window) is recommended when its expected error on G* is at least this factor smaller
WINDOW_GAIN_THRESHOLD = 1.25
# A window spreads each harmonic over +/-K DFT bins; K is the last bin where the window spectrum
# exceeds WINDOW_LEAKAGE_TOL times its peak (K = 3 for Blackman-Harris, 1 for Hann).
WINDOW_LEAKAGE_TOL = 1e-4
# Drift check: the analyzed signals are fitted with harmonics of the period (up to DRIFT_FIT_HARMONICS)
# plus a polynomial of degree DRIFT_POLY_DEGREE in time (the drift)
DRIFT_FIT_HARMONICS = 10
DRIFT_POLY_DEGREE = 2
# Relative errors below this level are treated as zero (no drift and no noise: nothing to recommend)
DRIFT_ERROR_FLOOR = 1e-9


class WindowWarning(UserWarning):
    """Windowing advice: drift that a window would remove, a window that only adds noise,
    or a window that cannot be applied."""


def WindowSamples(window, npoints):
    """Periodic (DFT-even) window: scipy.signal.get_window(window, npoints, fftbins=True)."""
    return spsig.get_window(window, npoints, fftbins=True)


def WindowHalfWidth(w, tol=WINDOW_LEAKAGE_TOL):
    """Number of DFT bins K over which a periodic window spreads a sinusoid lying on an exact bin m:
    the windowed spectrum is non-negligible (> tol relative) only in bins m-K ... m+K."""
    W = np.abs(np.fft.rfft(w))
    big = np.nonzero(W > tol * W[0])[0]
    return int(big[-1]) if len(big) > 0 else 0


def WindowENBW(w):
    """Equivalent noise bandwidth of a window, in bins: the factor by which it multiplies the variance
    of white noise in an amplitude estimate (2.0 for Blackman-Harris, 1.5 for Hann)."""
    return len(w) * np.sum(w**2) / np.sum(w)**2


def CalcTimeDependentModuli(fname, Period=1.0, StartTime=0.25, StepTime=0.25, AnalyzePeriods=1, Duration=None, verbose=0, usecols='auto', F_scale=1.0, x_scale=1.0, F_units='N', x_units='mm', Window=WINDOW_DEFAULT, **loadtxt_kwargs):
    """First-harmonic modulus in sliding windows of AnalyzePeriods periods, shifted by StepTime periods.

    Returns an array with one row per window: (window start [s], Re(G), Im(G)), or None if
    the data are too short. With StepTime=0, a single window starting at StartTime.
    Window: see FTrheo.
    """
    t_list, x_list, f_list = iof.ReadRheoData(fname, usecols, unpack=True, **loadtxt_kwargs)
    if t_list is None:
        return None
    if StepTime==0:
        npoints = 1
    else:
        if Duration is None:
            Duration = (t_list[-1]-t_list[0])/1000
        Dur_periods = Duration/Period
        npoints = int(np.floor((Dur_periods-AnalyzePeriods-StartTime)/StepTime))
    if npoints > 0:
        res = np.empty((npoints, 3), dtype=float)
        for i in range(npoints):
            curt_periods = StartTime+i*StepTime
            G, _ = FTrheo(t_list, x_list, f_list, Period=Period, StartTime=curt_periods, AnalyzePeriods=AnalyzePeriods, FreqRecord=None, ForceCorrection=None,
                          HigherHarmonics=0, verbose=verbose, t_scale=1000.0, F_scale=F_scale, x_scale=x_scale, F_units=F_units, x_units=x_units, fname=fname,
                          Window=Window)
            res[i] = (curt_periods*Period, np.real(G), np.imag(G))
        return res
    else:
        return None


"""
Parameters:
----------
- fname:          string, full path of the file to be analyzed
- Period:         float, oscillation period, in seconds
- StartTime:      float, where to start the analysis, in units of the period.
- AnalyzePeriods: int, number of periods to analyze
- FreqRecord:     int, how many datapoints per second. If none, it will be calculated automatically
- ForceCorrection:RheoCorr.ForceCorrection or None
- usecols:        columns to read, see IOfuncs.ResolveColumns. Default: time, position and force of axis 0
- Window:         window applied before the Fourier transform, see FTrheo
"""
def FTanalysisRheology(fname, Period=1.0, StartTime=1.0, AnalyzePeriods=1, FreqRecord=None, ForceCorrection=None, HigherHarmonics=6, verbose=0, usecols='auto', F_scale=1.0, x_scale=1.0, F_units='N', x_units='mm', Window=WINDOW_DEFAULT, **loadtxt_kwargs):

    logging.debug('FTanalysisRheology processing file {0}. Period={1}, tRange=({2}-{3})'.format(fname, Period, StartTime, StartTime+AnalyzePeriods))

    # Load information on Rheodiff profiles
    # Also load raw data if different resampled profiles were saved on the same output file.
    t_list, x_list, f_list = iof.ReadRheoData(fname, usecols, unpack=True, **loadtxt_kwargs)

    return FTrheo(t_list, x_list, f_list, Period=Period, StartTime=StartTime, AnalyzePeriods=AnalyzePeriods, FreqRecord=FreqRecord, ForceCorrection=ForceCorrection, HigherHarmonics=HigherHarmonics, verbose=verbose, t_scale=1000.0,
                  F_scale=F_scale, x_scale=x_scale, F_units=F_units, x_units=x_units, fname=fname, Window=Window)


def AmplitudeSpectrum(y):
    """rfft normalized so that each entry is the complex amplitude of its harmonic:
    y = sum_k Re(A_k exp(i 2 pi k n / N)), with A_0 the mean of y."""
    spec = np.fft.rfft(y) / len(y) * 2
    spec[0] /= 2
    if len(y) % 2 == 0:
        spec[-1] /= 2
    return spec


def _fit_periodic_and_drift(y, NumPeriods):
    """Least-squares fit of y (one sample per point of the analysis window, NumPeriods periods) with
    harmonics of the period plus a polynomial in time.

    Returns (drift samples, complex first-harmonic amplitude, noise std per sample), or None if
    there are too few points per period to fit the first harmonic.
    """
    L = len(y)
    harmonics = int(min(DRIFT_FIT_HARMONICS, np.floor((L / NumPeriods - 1) / 2)))
    if harmonics < 1 or L <= 2 * harmonics + DRIFT_POLY_DEGREE + 1:
        return None
    n = np.arange(L)
    tau = 2.0 * n / max(L - 1, 1) - 1.0
    phase = 2 * np.pi * NumPeriods * n / L
    cols = [tau**d for d in range(DRIFT_POLY_DEGREE + 1)]
    for h in range(1, harmonics + 1):
        cols += [np.cos(h * phase), np.sin(h * phase)]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    drift = A[:, 1:DRIFT_POLY_DEGREE + 1] @ coef[1:DRIFT_POLY_DEGREE + 1]
    first = coef[DRIFT_POLY_DEGREE + 1] - 1j * coef[DRIFT_POLY_DEGREE + 2]
    resid = y - A @ coef
    noise = np.sqrt(np.sum(resid**2) / max(L - A.shape[1], 1))
    return drift, first, noise


def DriftDiagnostics(x_seg, f_seg, NumPeriods, candidates=WINDOW_AUTO_CANDIDATES):
    """Expected error on G* = F1/x1 for the analysis of x_seg, f_seg (NumPeriods periods) without window
    and with each candidate window.

    Both signals are fitted with harmonics of the period plus a quadratic drift (_fit_periodic_and_drift).
    For each strategy, the bias is the first harmonic that the fitted drift produces through that window
    (relative to the fitted first harmonic), and the noise is 2 sigma / sqrt(L) * sqrt(ENBW) (relative),
    from the residual noise sigma per sample. Expected error = sqrt(bias^2 + noise^2).

    Returns None if the fit is not possible, else a dict:
      'drift_per_period_stress', 'drift_per_period_strain': change of the fitted drift over the window,
          per period, relative to the first-harmonic amplitude of that signal
      'noise_stress', 'noise_strain': noise per sample, relative to the first-harmonic amplitude
      'bias', 'noise', 'error': dicts {strategy: relative value on G*}, strategy 'none' or a window name
          (windows that cannot be applied on NumPeriods periods are left out)
      'best': strategy with the smallest expected error
    """
    L = len(f_seg)
    fit_f = _fit_periodic_and_drift(f_seg, NumPeriods)
    fit_x = _fit_periodic_and_drift(x_seg, NumPeriods)
    if fit_f is None or fit_x is None:
        return None
    drift_f, F1, noise_f = fit_f
    drift_x, x1, noise_x = fit_x
    if abs(F1) == 0 or abs(x1) == 0:
        return None
    noise_rect = 2.0 / np.sqrt(L) * np.sqrt((noise_f / abs(F1))**2 + (noise_x / abs(x1))**2)
    res = {'drift_per_period_stress': (drift_f[-1] - drift_f[0]) / NumPeriods / abs(F1),
           'drift_per_period_strain': (drift_x[-1] - drift_x[0]) / NumPeriods / abs(x1),
           'noise_stress': noise_f / abs(F1), 'noise_strain': noise_x / abs(x1),
           'bias': {}, 'noise': {}, 'error': {}}
    for name in (None,) + tuple(c for c in candidates if c is not None):
        if name is None:
            w, enbw = np.ones(L), 1.0
        else:
            w = WindowSamples(name, L)
            if NumPeriods <= WindowHalfWidth(w):
                continue
            w = w / np.mean(w)
            enbw = WindowENBW(w)
        bias = abs(AmplitudeSpectrum(drift_f * w)[NumPeriods] / F1 - AmplitudeSpectrum(drift_x * w)[NumPeriods] / x1)
        noise = noise_rect * np.sqrt(enbw)
        key = 'none' if name is None else name
        res['bias'][key] = bias
        res['noise'][key] = noise
        res['error'][key] = np.sqrt(bias**2 + noise**2 + DRIFT_ERROR_FLOOR**2)
    res['best'] = min(res['error'], key=res['error'].get)
    return res


def _better_window(diag):
    """Window expected to reduce the error on G* by at least WINDOW_GAIN_THRESHOLD, or None."""
    if diag is None:
        return None
    best = diag['best']
    if best != 'none' and diag['error'][best] * WINDOW_GAIN_THRESHOLD <= diag['error']['none']:
        return best
    return None


def _select_window(Window, x_seg, f_seg, NumPeriods):
    """Window to apply (name or None) and the drift diagnostics, issuing the WindowWarnings."""
    candidates = WINDOW_AUTO_CANDIDATES
    if Window is not None and Window != 'auto' and Window not in candidates:
        candidates = candidates + (Window,)
    diag = DriftDiagnostics(x_seg, f_seg, NumPeriods, candidates)
    better = _better_window(diag)
    if Window is None or Window == 'auto':
        if Window is None and better is not None:
            warnings.warn('FTrheo: significant drift: without window it biases G*; a window ({0}) is expected to '
                          "reduce the error by at least {1:g} times. Use Window='auto' (see opt['DriftDiagnostics'])."
                          .format(better, WINDOW_GAIN_THRESHOLD), WindowWarning, stacklevel=3)
        elif diag is not None and len(diag['error']) == 1 and diag['bias']['none'] > 2 * diag['noise']['none'] \
                and diag['bias']['none'] > DRIFT_ERROR_FLOOR:
            warnings.warn('FTrheo: significant drift: without window it biases G*, and no window can be applied on '
                          "{0} period(s). Analyze at least 2 periods with Window='auto'.".format(NumPeriods),
                          WindowWarning, stacklevel=3)
        return (better if Window == 'auto' else None), diag
    w = WindowSamples(Window, len(f_seg))
    half_width = WindowHalfWidth(w)
    if NumPeriods <= half_width:
        warnings.warn('FTrheo: window {0} not applied to an analysis over {1} period(s): it spreads each harmonic '
                      'over +/-{2} bins, so the first harmonic (bin {1}) would mix with the mean, the drift and the '
                      'other harmonics. Analyze at least {3} periods to use it, or use a narrower window '
                      "('hann' works from 2 periods), or Window='auto'.".format(Window, NumPeriods, half_width, half_width+1),
                      WindowWarning, stacklevel=3)
        return None, diag
    if diag is not None and diag['error']['none'] * WINDOW_GAIN_THRESHOLD <= diag['error'][Window]:
        warnings.warn('FTrheo: no significant drift: window {0} is expected to increase the error on G* '
                      "(noise x{1:.2f}). Consider Window=None or 'auto' (see opt['DriftDiagnostics'])."
                      .format(Window, np.sqrt(WindowENBW(w))), WindowWarning, stacklevel=3)
    return Window, diag


def FTrheo(t_list, x_list, f_list, Period=1.0, StartTime=1.0, AnalyzePeriods=1, FreqRecord=None, ForceCorrection=None, HigherHarmonics=6, StrainControlled=True, verbose=0, t_scale=1.0, F_scale=1.0, x_scale=1.0, F_units='N', x_units='mm', fname=None, Window=WINDOW_DEFAULT):
    """Fourier analysis of one oscillatory signal over an integer number of periods.

    Parameters
    ----------
    t_list, x_list, f_list : time, strain (position) and stress (force) arrays. They are not modified.
    Period :         oscillation period, in seconds
    StartTime :      start of the analysis window, in units of the period (from t_list[0])
    AnalyzePeriods : number of periods to analyze
    FreqRecord :     datapoints per second. If None, computed from the median time step
    ForceCorrection: RheoCorr.ForceCorrection applied to the raw force, or None
    HigherHarmonics: number of force harmonics returned in 'Fn' (from harmonic 0)
    t_scale :        number of t_list units per second (1000 for times in ms)
    F_scale, x_scale:factors applied to f_list and x_list (after ForceCorrection)
    Window :         window multiplied to both signals before the transform, against drift:
                     - None (default): no window, as in earlier versions;
                     - 'auto': the strategy (no window, or one of WINDOW_AUTO_CANDIDATES) with the
                       smallest expected error on G*, if it beats no window by WINDOW_GAIN_THRESHOLD;
                     - any name accepted by scipy.signal.get_window, e.g. 'blackmanharris', 'hann'.
                     Without window, a drift of r times the stress amplitude per period biases G* by about
                     r/pi, however many periods are analyzed. A window removes most of this bias but makes
                     random noise on G* sqrt(ENBW) times larger (1.42 Blackman-Harris, 1.22 Hann), so it
                     pays off only when there is drift (see DriftDiagnostics and benchmarks/README.md).
                     Every analysis runs DriftDiagnostics; a WindowWarning is issued when, without window,
                     a window would reduce the expected error by WINDOW_GAIN_THRESHOLD, or when the chosen
                     window would increase it by that factor. A window spreading each harmonic over +/-K
                     bins (K=3 for Blackman-Harris, 1 for Hann) is not applied on K periods or fewer.
                     The window is periodic over the analyzed points and normalized to unit mean, so a
                     periodic signal gives the same amplitudes and phases as without window.
                     A time-varying modulus is averaged with the window weights.

    Returns
    -------
    G : complex first-harmonic modulus F1/x1 (NaN if the window does not fit in the data)
    dict with keys:
      'F', 'x' : complex amplitudes of the first harmonic of force and position
      'F0' :     average force (not weighted)
      'Fn' :     F_k/F_1 for k = 0 ... HigherHarmonics-1 (Fn[0] = F_fft[0]/F1)
      'F_fft', 'x_fft' : full amplitude spectra (see AmplitudeSpectrum); with a window, the DC term
                 is the window-weighted mean
      'fft_dw' : angular frequency step of the spectra
      'Window' : window actually applied (None if none)
      'DriftDiagnostics' : see DriftDiagnostics (None if it could not be computed)
    """
    ManualTimeDelay_sec = 0.0 # Eventually, consider a time delay between force and position readings

    t_list = np.asarray(t_list, dtype=float)
    x_list = np.array(x_list, dtype=float)
    f_list = np.array(f_list, dtype=float)

    if ForceCorrection is not None:
        f_list = ForceCorrection.Correct(f_list, x_list, inplace=True)

    f_list *= F_scale
    x_list *= x_scale

    if FreqRecord is None:
        FreqRecord = t_scale / np.median(np.diff(t_list))
        logging.debug('Auto-detected record frequency: {0:.3f} fps (t_scale={1}, t0={2:.3f}s, t1={3:.4f}s)'.format(FreqRecord, t_scale, t_list[0], t_list[1]))
    if Period is None:
        raise ValueError('Period cannot be None')
    else:
        logging.debug('Period: {0:.3f} s'.format(Period))

    # STEP 1: Load each dataset and select subsets equal to N oscillation periods
    # For each subset, calculate FFT and store it (amplitude and phase)
    # also, save time-averaged data in one file.
    # Note: in order to work properly with FFT algorithm,window must be defined with one open boundary: [t, t+NT)
    PointsPerPeriod = int(FreqRecord * Period)
    if PointsPerPeriod <= 0:
        raise ValueError('Error processing file {0}: Points per period={1}, FreqRecord={2}, Period={3}'.format(fname, PointsPerPeriod, FreqRecord, Period))
    WindowEdges = (StartTime, StartTime+AnalyzePeriods) # [t_min, t_max], in units of the period
    IndexEdges = [bisect.bisect(t_list-t_list[0], winedge*Period*t_scale) for winedge in WindowEdges]
    NumPeriods = int(WindowEdges[1] - WindowEdges[0])
    PointsPerWindow = IndexEdges[1] - IndexEdges[0]
    if NumPeriods <= 0 or PointsPerWindow <= 0 or PointsPerWindow < FreqRecord * Period * NumPeriods - 1:
        strerr = 'Error processing file {0} ({1} time points): PointsPerWindow={2} (IndexEdges={3})'.format(fname, len(t_list), PointsPerWindow, IndexEdges) +\
                 ', NumPeriods={0} (start: {1}, len: {2}, WindowEdges={3})'.format(NumPeriods, StartTime, AnalyzePeriods, WindowEdges) +\
                 ', PointsPerPeriod={0} (T={1}, {2} fps)'.format(PointsPerPeriod, Period, FreqRecord)
        logging.warning(strerr)
        return np.nan, {'F': np.nan, 'x': np.nan, 'F0': np.nan, 'Fn': [np.nan]*HigherHarmonics,
                        'F_fft': None, 'x_fft': None, 'fft_dw': np.nan, 'Window': None, 'DriftDiagnostics': None}
    else:
        smsg = 'FT analysis on {0} datapoints ({8} to {9}): [{5}, {6}, ..., {7}] millisec (period: {1}, record frequency: {2}, {3} periods, {4} points per window)'.format(len(t_list),
                            Period, FreqRecord, NumPeriods, PointsPerWindow, t_list[IndexEdges[0]]-t_list[0], t_list[IndexEdges[0]+1]-t_list[0], t_list[IndexEdges[1]-1]-t_list[0],
                            IndexEdges[0], IndexEdges[1]-1)
        if verbose>0:
            print(smsg)
        else:
            logging.debug(smsg)

        x_seg = x_list[IndexEdges[0]:IndexEdges[1]]
        f_seg = f_list[IndexEdges[0]:IndexEdges[1]]
        AvgForce = np.mean(f_seg)
        window_used, diagnostics = _select_window(Window, x_seg, f_seg, NumPeriods)
        if diagnostics is not None:
            logging.debug('FTrheo drift check ({0}): expected relative error on G* {1}; window used: {2}'.format(
                fname, {k: float('{0:.2g}'.format(v)) for k, v in diagnostics['error'].items()}, window_used))
        if window_used is None:
            PositionFFT = AmplitudeSpectrum(x_seg)
            ForceFFT = AmplitudeSpectrum(f_seg)
        else:
            w = WindowSamples(window_used, PointsPerWindow)
            w = w / np.mean(w)   # coherent gain 1: a periodic signal keeps its amplitudes
            PositionFFT = AmplitudeSpectrum(x_seg * w)
            ForceFFT = AmplitudeSpectrum(f_seg * w)

        # process first harmonic to get moduli
        if NumPeriods < len(PositionFFT):
            PositionFFT_FirstHarm = PositionFFT[NumPeriods]
            ForceFFT_FirstHarm = ForceFFT[NumPeriods]
            G_FirstHarm = ForceFFT_FirstHarm/PositionFFT_FirstHarm
        else:
            PositionFFT_FirstHarm = np.nan
            ForceFFT_FirstHarm = np.nan
            G_FirstHarm = np.nan

        F_HigherHarm = []
        for j_harm in range(HigherHarmonics):
            if NumPeriods*j_harm < len(ForceFFT) and NumPeriods < len(ForceFFT):
                F_HigherHarm.append(ForceFFT[NumPeriods*j_harm]/ForceFFT[NumPeriods])
            else:
                F_HigherHarm.append(np.nan)

        # Eventually correct G for time delay btw force and position readings
        PhaseDiff = 2*np.pi*ManualTimeDelay_sec*1.0/Period
        ComplexTransform = np.cos(PhaseDiff) + 1j*np.sin(PhaseDiff)
        G_FirstHarm *= ComplexTransform

        if verbose>1:
            k_units = F_units + '/' + x_units
            print('  F_amp   = ' + str(np.abs(ForceFFT_FirstHarm)) + ' ' + F_units)
            print('  F_phase = ' + str(np.angle(ForceFFT_FirstHarm)) + ' rad')
            print('  x_amp   = ' + str(np.abs(PositionFFT_FirstHarm)) + ' ' + x_units)
            print('  x_phase = ' + str(np.angle(PositionFFT_FirstHarm)) + ' rad')
            print('  k_amp   = ' + str(np.abs(G_FirstHarm)) + ' ' + k_units)
            print('  k_phase = ' + str(np.angle(G_FirstHarm)) + ' rad')
            print('  k_real  = ' + str(np.real(G_FirstHarm)) + ' ' + k_units)
            print('  k_imag  = ' + str(np.imag(G_FirstHarm)) + ' ' + k_units)
            print('  tandelta= ' + str(np.tan(np.angle(G_FirstHarm))))

        return G_FirstHarm, {'F': ForceFFT_FirstHarm, 'x': PositionFFT_FirstHarm,
                             'F0': AvgForce, 'Fn': F_HigherHarm, 'F_fft': ForceFFT,
                             'x_fft': PositionFFT, 'fft_dw': 2*np.pi/(Period*NumPeriods),
                             'Window': window_used, 'DriftDiagnostics': diagnostics}
