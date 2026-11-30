import logging
import unittest
import warnings

import numpy as np

from RSCpp import FTrheo as ft
from tests import util

logging.disable(logging.CRITICAL)

PERIOD = 2.0     # s
FPS = 50         # points per second
G_TRUE = 100 + 30j
X1 = -0.05j      # x = 0.05 sin(w t)
F0 = 0.4
H3 = 0.1 * np.exp(0.3j)   # third harmonic of the force, relative to the first
WINDOWS = (None, 'blackmanharris')


def synthetic(nper=10, t0_ms=4840723878.0):
    """Times in ms like the real files (integer ms from an arbitrary origin)."""
    t_ms = t0_ms + np.arange(int(nper * PERIOD * FPS)) * (1000 / FPS)
    t_s = (t_ms - t_ms[0]) / 1000
    F1 = G_TRUE * X1
    x, f = util.oscillation(t_s, PERIOD, X1, F1, harmonics={0: F0, 3: H3 * F1})
    return t_ms, x, f


def analyze(t, x, f, **kwargs):
    params = dict(Period=PERIOD, StartTime=1, AnalyzePeriods=8, t_scale=1000.0, HigherHarmonics=5)
    params.update(kwargs)
    return ft.FTrheo(t, x, f, **params)


def window_warnings(func, *args, **kwargs):
    """Call func, return (its result, list of WindowWarning messages)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        res = func(*args, **kwargs)
    return res, [str(w.message) for w in caught if issubclass(w.category, ft.WindowWarning)]


class TestFTrheo(unittest.TestCase):

    def test_moduli_and_harmonics(self):
        t, x, f = synthetic()
        for window in WINDOWS:
            with self.subTest(window=window):
                G, opt = analyze(t, x, f, Window=window)
                self.assertEqual(opt['Window'], window)
                self.assertAlmostEqual(G, G_TRUE, places=9)
                # amplitudes are referred to the first sample of the window
                i0 = np.searchsorted(t - t[0], 1 * PERIOD * 1000, side='right')
                rot = np.exp(2j * np.pi * (t[i0] - t[0]) / 1000 / PERIOD)
                self.assertAlmostEqual(opt['x'], X1 * rot, places=12)
                self.assertAlmostEqual(opt['F0'], F0, places=12)
                self.assertAlmostEqual(opt['F_fft'][0], F0, places=12)
                Fn = opt['Fn']
                self.assertAlmostEqual(Fn[0], F0 / (G_TRUE * X1 * rot), places=9)
                self.assertAlmostEqual(Fn[1], 1, places=12)
                self.assertAlmostEqual(Fn[2], 0, places=9)
                self.assertAlmostEqual(Fn[3], H3 * rot**2, places=9)

    def test_scale_factors(self):
        for window in WINDOWS:
            G, _ = analyze(*synthetic(), F_scale=-2.0, x_scale=1 / 0.3, Window=window)
            self.assertAlmostEqual(G, G_TRUE * -2.0 * 0.3, places=9)

    def test_inputs_not_modified(self):
        t, x, f = synthetic()
        t0, x0, f0 = t.copy(), x.copy(), f.copy()
        analyze(t, x, f, F_scale=-2.0, x_scale=3.0)
        np.testing.assert_array_equal(t, t0)
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(f, f0)

    def test_integer_inputs(self):
        t, x, f = synthetic()
        G, _ = analyze(t.astype(np.int64), np.round(x * 1e6).astype(np.int64), np.round(f * 1e6).astype(np.int64), F_scale=2.0)
        self.assertAlmostEqual(G, 2 * G_TRUE, delta=1e-3 * abs(G_TRUE))

    def test_jitter_on_second_sample(self):
        t, x, f = synthetic()
        t[1] = t[0] + 1.0  # 1 ms instead of 20 ms: the sampling rate must not come from the first two samples
        G, _ = analyze(t, x, f)
        self.assertAlmostEqual(G, G_TRUE, places=9)

    def test_failure_has_same_keys(self):
        _, ok = analyze(*synthetic())
        G, bad = analyze(*synthetic(), AnalyzePeriods=50)
        self.assertTrue(np.isnan(G))
        self.assertEqual(set(ok), set(bad))
        self.assertEqual(len(bad['Fn']), 5)


class TestWindow(unittest.TestCase):

    def test_window_properties(self):
        self.assertEqual(ft.WindowHalfWidth(ft.WindowSamples('blackmanharris', 1000)), 3)
        self.assertEqual(ft.WindowHalfWidth(ft.WindowSamples('hann', 1000)), 1)
        self.assertEqual(ft.WindowHalfWidth(ft.WindowSamples('boxcar', 1000)), 0)
        self.assertAlmostEqual(ft.WindowENBW(ft.WindowSamples('blackmanharris', 1000)), 2.0, delta=0.01)

    def test_linear_drift_rejected(self):
        nper = 20
        t, x, f = synthetic(nper=nper)
        F1 = abs(G_TRUE * X1)
        drift = 0.5 * F1 * (t - t[0]) / (t[-1] - t[0])   # force drifts by half the oscillation amplitude
        errors = {}
        for window in WINDOWS:
            G, _ = analyze(t, x, f + drift, AnalyzePeriods=16, Window=window)
            errors[window] = abs(G / G_TRUE - 1)
        # rectangular window: the drift (a sawtooth once made periodic) leaks ~ D / (pi N) into the first harmonic
        expected = 0.5 * 16 / nper / (np.pi * 16)
        self.assertAlmostEqual(errors[None], expected, delta=0.3 * expected)
        self.assertLess(errors['blackmanharris'], 1e-3 * errors[None])

    def test_drift_in_both_signals(self):
        t, x, f = synthetic(nper=20)
        ramp = (t - t[0]) / (t[-1] - t[0])
        G_rect, _ = analyze(t, x + 0.02 * ramp, f + 10 * ramp, AnalyzePeriods=16, Window=None)
        G_win, _ = analyze(t, x + 0.02 * ramp, f + 10 * ramp, AnalyzePeriods=16, Window='blackmanharris')
        self.assertGreater(abs(G_rect / G_TRUE - 1), 1e-2)
        self.assertLess(abs(G_win / G_TRUE - 1), 1e-4)

    def test_default_is_no_window(self):
        t, x, f = synthetic(nper=20)
        f = f + abs(G_TRUE * X1) * (t - t[0]) / (t[-1] - t[0])          # with drift
        G, opt = analyze(t, x, f, AnalyzePeriods=16)
        self.assertIsNone(opt['Window'])
        # same arithmetic as before windowing existed
        i0, i1 = np.searchsorted(t - t[0], [PERIOD * 1000, 17 * PERIOD * 1000], side='right')
        G_old = ft.AmplitudeSpectrum(f[i0:i1])[16] / ft.AmplitudeSpectrum(x[i0:i1])[16]
        self.assertEqual(G, G_old)

    def test_not_applied_on_few_periods(self):
        t, x, f = synthetic()
        for nper in (1, 2, 3):
            with self.subTest(periods=nper):
                (G, opt), msgs = window_warnings(analyze, t, x, f, AnalyzePeriods=nper, Window='blackmanharris')
                self.assertIsNone(opt['Window'])
                self.assertEqual(len(msgs), 1)
                self.assertIn('not applied', msgs[0])
                G_rect, _ = analyze(t, x, f, AnalyzePeriods=nper, Window=None)
                self.assertEqual(G, G_rect)

    def test_applied_from_four_periods(self):
        t, x, f = synthetic(nper=12)
        for nper in (4, 7):
            with self.subTest(periods=nper):
                (G, opt), msgs = window_warnings(analyze, t, x, f, AnalyzePeriods=nper, Window='blackmanharris')
                self.assertEqual(opt['Window'], 'blackmanharris')
                self.assertEqual(msgs, [])          # periodic signal without noise: nothing to warn about
                self.assertAlmostEqual(G, G_TRUE, places=9)

    def test_other_window(self):
        t, x, f = synthetic()
        (G, opt), msgs = window_warnings(analyze, t, x, f, AnalyzePeriods=2, Window='hann')
        self.assertEqual(opt['Window'], 'hann')
        self.assertAlmostEqual(G, G_TRUE, places=9)
        (G, opt), msgs = window_warnings(analyze, t, x, f, AnalyzePeriods=1, Window='hann')
        self.assertIsNone(opt['Window'])


class TestDriftCheck(unittest.TestCase):

    def setUp(self):
        self.t, self.x, self.f = synthetic(nper=20)
        F1 = abs(G_TRUE * X1)
        self.noise = 0.05 * F1 * np.random.default_rng(1).standard_normal(len(self.t))
        self.ramp = F1 * (self.t - self.t[0]) / (self.t[-1] - self.t[0])   # stress changes by its amplitude in 20 periods

    def run_ft(self, f, **kwargs):
        params = dict(AnalyzePeriods=16)
        params.update(kwargs)
        return window_warnings(analyze, self.t, self.x, f, **params)

    def test_predicted_bias(self):
        (G, opt), _ = self.run_ft(self.f + self.ramp)
        diag = opt['DriftDiagnostics']
        self.assertAlmostEqual(diag['drift_per_period_stress'], 1 / 20, delta=1e-3)
        self.assertAlmostEqual(diag['bias']['none'], abs(G / G_TRUE - 1), delta=0.02 * abs(G / G_TRUE - 1))
        self.assertLess(diag['bias']['blackmanharris'], 1e-3 * diag['bias']['none'])

    def test_predicted_noise(self):
        (G, opt), _ = self.run_ft(self.f + self.noise)
        diag = opt['DriftDiagnostics']
        self.assertAlmostEqual(diag['noise_stress'], 0.05, delta=0.005)
        self.assertLess(abs(G / G_TRUE - 1), 3 * diag['noise']['none'])
        self.assertAlmostEqual(diag['noise']['blackmanharris'] / diag['noise']['none'], np.sqrt(2.0), delta=0.02)

    def test_no_window_warns_on_drift(self):
        (G, opt), msgs = self.run_ft(self.f + self.noise + self.ramp)
        self.assertIsNone(opt['Window'])
        self.assertEqual(len(msgs), 1)
        self.assertIn('significant drift', msgs[0])
        for f in (self.f, self.f + self.noise):
            _, msgs = self.run_ft(f)
            self.assertEqual(msgs, [])

    def test_no_window_warns_on_one_period(self):
        t, x, f = synthetic(nper=3)
        f = f + 2 * abs(G_TRUE * X1) * (t - t[0]) / (t[-1] - t[0])
        (G, opt), msgs = window_warnings(analyze, t, x, f, AnalyzePeriods=1)
        self.assertEqual(len(msgs), 1)
        self.assertIn('no window can be applied', msgs[0])

    def test_auto(self):
        # noise only: no window
        (G, opt), msgs = self.run_ft(self.f + self.noise, Window='auto')
        self.assertIsNone(opt['Window'])
        self.assertEqual(msgs, [])
        # drift and noise: a window, closer to the true modulus
        (G, opt), msgs = self.run_ft(self.f + self.noise + self.ramp, Window='auto')
        self.assertIn(opt['Window'], ft.WINDOW_AUTO_CANDIDATES)
        self.assertEqual(msgs, [])
        G_none, _ = analyze(self.t, self.x, self.f + self.noise + self.ramp, AnalyzePeriods=16)
        self.assertLess(abs(G / G_TRUE - 1), 0.5 * abs(G_none / G_TRUE - 1))
        # few periods: only Hann can be applied
        (G, opt), msgs = self.run_ft(self.f + self.ramp, Window='auto', AnalyzePeriods=3)
        self.assertEqual(opt['Window'], 'hann')

    def test_explicit_window_warns_without_drift(self):
        (G, opt), msgs = self.run_ft(self.f + self.noise, Window='blackmanharris')
        self.assertEqual(opt['Window'], 'blackmanharris')
        self.assertEqual(len(msgs), 1)
        self.assertIn('no significant drift', msgs[0])
        _, msgs = self.run_ft(self.f + self.noise + self.ramp, Window='blackmanharris')
        self.assertEqual(msgs, [])


class TestAmplitudeSpectrum(unittest.TestCase):

    def test_dc_and_nyquist(self):
        n = np.arange(8)
        y = 1.5 + 0.7 * np.cos(np.pi * n) + 0.2 * np.cos(2 * np.pi * n / 8)
        spec = ft.AmplitudeSpectrum(y)
        self.assertAlmostEqual(spec[0], 1.5)
        self.assertAlmostEqual(spec[1], 0.2)
        self.assertAlmostEqual(spec[-1], 0.7)


if __name__ == '__main__':
    unittest.main()
