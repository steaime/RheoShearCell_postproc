import bisect
import logging
import warnings

import numpy as np
from scipy import signal as spsig

from RSCpp import IOfuncs as iof

# Window applied before the Fourier transform (see FTrheo). None: no window (rectangular).
WINDOW_DEFAULT = 'blackmanharris'
# A window spreads each harmonic over +/-K DFT bins; K is the last bin where the window spectrum
# exceeds WINDOW_LEAKAGE_TOL times its peak (K = 3 for Blackman-Harris, 1 for Hann).
WINDOW_LEAKAGE_TOL = 1e-4
# With a window, the result without window is computed too. If they differ by less than
# WINDOW_DRIFT_THRESHOLD times the difference expected from noise alone, no drift is detected
# and a WindowWarning says that the window only adds noise.
WINDOW_DRIFT_THRESHOLD = 2.0


class WindowWarning(UserWarning):
    """The window requested for a Fourier analysis was not applied, or was applied in poor conditions."""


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
    of white noise in an amplitude estimate (2.0 for Blackman-Harris)."""
    return len(w) * np.sum(w**2) / np.sum(w)**2


def CalcTimeDependentModuli(fname, Period=1.0, StartTime=0.25, StepTime=0.25, AnalyzePeriods=1, Duration=None, verbose=0, usecols='auto', F_scale=1.0, x_scale=1.0, F_units='N', x_units='mm', Window=WINDOW_DEFAULT, **loadtxt_kwargs):
    """First-harmonic modulus in sliding windows of AnalyzePeriods periods, shifted by StepTime periods.

    Returns an array with one row per window: (window start [s], Re(G), Im(G)), or None if
    the data are too short. With StepTime=0, a single window starting at StartTime.
    Window: see FTrheo (not applied when AnalyzePeriods is too small, e.g. 1 period).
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


def _choose_window(Window, npoints, NumPeriods):
    """(window samples, half width K) to apply, or (None, None), with a WindowWarning when the requested window is dropped."""
    if Window is None:
        return None, None
    w = WindowSamples(Window, npoints)
    half_width = WindowHalfWidth(w)
    if NumPeriods <= half_width:
        warnings.warn('FTrheo: window {0} not applied to an analysis over {1} period(s): it spreads each harmonic '
                      'over +/-{2} bins, so the first harmonic (bin {1}) would mix with the mean, the drift and the '
                      'other harmonics. Analyze at least {3} periods to use it, or use a narrower window '
                      "('hann' works from 2 periods).".format(Window, NumPeriods, half_width, half_width+1),
                      WindowWarning, stacklevel=3)
        return None, None
    return w, half_width


def _window_diagnostics(x_seg, f_seg, PositionFFT, ForceFFT, NumPeriods, half_width, enbw):
    """Compare the windowed first harmonic with the one without window, against the noise.

    The noise is measured in the windowed spectra, in the bins between harmonics that no harmonic
    reaches (needs NumPeriods >= 2(K+1)), below the 4th harmonic. Returns None if there are no such bins.
    Without drift, G*(no window) - G*(window) is noise with rms sqrt(ENBW-1) times the noise without window.
    """
    k = np.arange(len(ForceFFT))
    clean = (k > half_width) & (k < 4 * NumPeriods) & (k % NumPeriods > half_width) & (k % NumPeriods < NumPeriods - half_width)
    if not np.any(clean):
        return None
    G_win = ForceFFT[NumPeriods] / PositionFFT[NumPeriods]
    G_rect = AmplitudeSpectrum(f_seg)[NumPeriods] / AmplitudeSpectrum(x_seg)[NumPeriods]
    noise_win = np.sqrt(np.mean(np.abs(ForceFFT[clean])**2) / np.abs(ForceFFT[NumPeriods])**2 +
                        np.mean(np.abs(PositionFFT[clean])**2) / np.abs(PositionFFT[NumPeriods])**2)
    noise_rect = noise_win / np.sqrt(enbw)
    diff = np.abs(G_rect - G_win) / np.abs(G_win)
    expected = np.sqrt(max(enbw - 1, 0)) * noise_rect
    return {'G_nowindow': G_rect, 'difference': diff, 'noise_window': noise_win, 'noise_nowindow': noise_rect,
            'drift_detected': bool(diff > WINDOW_DRIFT_THRESHOLD * expected)}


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
    Window :         window multiplied to both signals before the transform, to reduce the leakage of a
                     drift (non-periodic part of the signals) into the harmonics: any name accepted by
                     scipy.signal.get_window (default 'blackmanharris'), or None for no window.
                     The window is periodic over the analyzed points, and spectra are divided by its mean,
                     so a periodic signal gives the same amplitudes as without window.
                     A window spreads each harmonic over +/-K bins (K=3 for Blackman-Harris): it is not
                     applied (WindowWarning) when AnalyzePeriods <= K, e.g. on a single period.
                     With a window, random noise on the result grows by sqrt(ENBW) (1.42 for
                     Blackman-Harris), so it pays off only when drift leaks more than noise: without
                     window, a drift of r times the stress amplitude per period biases G* by about r/pi.
                     When AnalyzePeriods >= 2(K+1), the result without window is also computed and
                     compared with the noise measured between harmonics ('WindowDiagnostics'); if the
                     difference is within noise, a WindowWarning says that the window only adds noise.
                     A time-varying modulus is averaged with the window weights (more weight to the
                     center of the analyzed interval).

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
      'WindowDiagnostics' : None, or (window applied on >= 2(K+1) periods) a dict with
                 'G_nowindow' (G* without window), 'difference' (|G* without - with window| / |G*|),
                 'noise_window', 'noise_nowindow' (relative rms noise expected on G* with and without
                 window, measured between harmonics) and 'drift_detected' (difference larger than
                 WINDOW_DRIFT_THRESHOLD times what noise alone would give)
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
                        'F_fft': None, 'x_fft': None, 'fft_dw': np.nan, 'Window': None, 'WindowDiagnostics': None}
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
        w, half_width = _choose_window(Window, PointsPerWindow, NumPeriods)
        diagnostics = None
        if w is None:
            PositionFFT = AmplitudeSpectrum(x_seg)
            ForceFFT = AmplitudeSpectrum(f_seg)
        else:
            w = w / np.mean(w)   # coherent gain 1: a periodic signal keeps its amplitudes
            PositionFFT = AmplitudeSpectrum(x_seg * w)
            ForceFFT = AmplitudeSpectrum(f_seg * w)
            if NumPeriods < len(PositionFFT):
                diagnostics = _window_diagnostics(x_seg, f_seg, PositionFFT, ForceFFT, NumPeriods, half_width, WindowENBW(w))
            if diagnostics is not None and not diagnostics['drift_detected'] and diagnostics['noise_nowindow'] > 1e-6:
                warnings.warn('FTrheo: no drift detected above the noise: window {0} brings no benefit here and makes '
                              'the noise on the moduli {1:.2f} times larger. Consider Window=None (see '
                              "opt['WindowDiagnostics']).".format(Window, np.sqrt(WindowENBW(w))), WindowWarning, stacklevel=2)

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
                             'Window': None if w is None else Window, 'WindowDiagnostics': diagnostics}
