"""Checks on the example run in examples/09A_trimmed (real data, subsampled)."""
import logging
import os
import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np

import RSCpp
from RSCpp import AnalysisFuncs as af
from RSCpp import RheoConfig as rc

logging.disable(logging.CRITICAL)

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples', '09A_trimmed')
PARAMS_Y = {'F_scale': -2.0 / 5.9e-4, 'x_scale': 1 / 0.3}


class TestExampleRun(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.prot = rc.RheoProtocol(EXAMPLE, strict=True)
        cls.explog = cls.prot.explogdata

    def test_version(self):
        self.assertRegex(RSCpp.__version__, r'^\d+\.\d+\.\d+')

    def test_all_rows_have_files(self):
        self.assertEqual(len(self.explog), 30)
        self.assertTrue(self.explog['FilePath_exists'].all())

    def test_linear_moduli(self):
        # full-resolution values from the Fred analysis: G' = 525.5 Pa, G'' = 75.8 Pa
        rows = self.explog[self.explog['Name'] == '07_LinTest']
        res = af.BatchProcess(rows, anal_type='FT', anal_params=PARAMS_Y)
        cols = af.FT_RESULT_COLUMNS
        self.assertAlmostEqual(res[0, cols.index('G_real')], 525.5, delta=0.03 * 525.5)
        self.assertAlmostEqual(res[0, cols.index('G_imag')], 75.8, delta=0.1 * 75.8)

    def test_sweep_softens(self):
        rows = self.explog[self.explog['Name'].str.startswith('05_Training')]
        res = af.BatchProcess(rows, anal_type='FT', anal_params=PARAMS_Y)
        Gp = res[:, af.FT_RESULT_COLUMNS.index('G_real')]
        self.assertEqual(len(Gp), 21)
        self.assertTrue(np.all(Gp > 0))
        self.assertLess(Gp[0], 0.5 * Gp[-1])   # largest amplitude first: yielded


if __name__ == '__main__':
    unittest.main()
