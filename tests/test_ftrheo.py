import logging
import unittest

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


def synthetic(nper=10, t0_ms=4840723878.0):
    """Times in ms like the real files (integer ms from an arbitrary origin)."""
    t_ms = t0_ms + np.arange(int(nper * PERIOD * FPS)) * (1000 / FPS)
    t_s = (t_ms - t_ms[0]) / 1000
    F1 = G_TRUE * X1
    x, f = util.oscillation(t_s, PERIOD, X1, F1, harmonics={0: F0, 3: H3 * F1})
    return t_ms, x, f


class TestFTrheo(unittest.TestCase):

    def analyze(self, t, x, f, **kwargs):
        params = dict(Period=PERIOD, StartTime=1, AnalyzePeriods=5, t_scale=1000.0, HigherHarmonics=5)
        params.update(kwargs)
        return ft.FTrheo(t, x, f, **params)

    def test_moduli_and_harmonics(self):
        t, x, f = synthetic()
        G, opt = self.analyze(t, x, f)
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
        G, _ = self.analyze(*synthetic(), F_scale=-2.0, x_scale=1 / 0.3)
        self.assertAlmostEqual(G, G_TRUE * -2.0 * 0.3, places=9)

    def test_inputs_not_modified(self):
        t, x, f = synthetic()
        t0, x0, f0 = t.copy(), x.copy(), f.copy()
        self.analyze(t, x, f, F_scale=-2.0, x_scale=3.0)
        np.testing.assert_array_equal(t, t0)
        np.testing.assert_array_equal(x, x0)
        np.testing.assert_array_equal(f, f0)

    def test_integer_inputs(self):
        t, x, f = synthetic()
        G, _ = self.analyze(t.astype(np.int64), np.round(x * 1e6).astype(np.int64), np.round(f * 1e6).astype(np.int64), F_scale=2.0)
        self.assertAlmostEqual(G, 2 * G_TRUE, delta=1e-3 * abs(G_TRUE))

    def test_jitter_on_second_sample(self):
        t, x, f = synthetic()
        t[1] = t[0] + 1.0  # 1 ms instead of 20 ms: the sampling rate must not come from the first two samples
        G, _ = self.analyze(t, x, f)
        self.assertAlmostEqual(G, G_TRUE, places=9)

    def test_failure_has_same_keys(self):
        _, ok = self.analyze(*synthetic())
        G, bad = self.analyze(*synthetic(), AnalyzePeriods=50)
        self.assertTrue(np.isnan(G))
        self.assertEqual(set(ok), set(bad))
        self.assertEqual(len(bad['Fn']), 5)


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
