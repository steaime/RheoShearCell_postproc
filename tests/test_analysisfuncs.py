import logging
import os
import tempfile
import unittest

import matplotlib
matplotlib.use('Agg')
import numpy as np

from RSCpp import AnalysisFuncs as af
from RSCpp import RheoConfig as rc
from tests import util

logging.disable(logging.CRITICAL)

C_FORCE = -2.0             # force per reading unit: the reading is opposite to the force
G_A = 100 + 30j            # force/position modulus of the Y oscillations
G_B = 300 + 50j            # modulus in the second half of 02_OscillY2
G_X = 40 + 8j              # modulus of the X (OSR) oscillation
FPS = 20

CONFIG = """[EXPERIMENT]
AxisID = 1

[INTERVAL1]
Name = OscillY
Type = OSCILL_POS
Amplitude = 0.05
Period = 2
Duration = 20
Offset = 0

[INTERVAL2]
Name = OscillY2
Type = OSCILL_POS
Amplitude = 0.05
Period = 2
Duration = 40
Offset = 0

[INTERVAL3]
Name = OSR
Type = OSCILL_POS
Amplitude = 0.05
Period = 1
Duration = 20
Offset = 0
OSR_Type = OSCILL_POS
OSR_Amplitude = 0.02
OSR_Period = 4
"""

EXPLOG_COLUMNS = ['ID', 'Time', 'Type', 'Name', 'Force', 'Displacement', 'Speed', 'Period', 'Offset', 'RelOffset', 'Phase',
                  'Duration', 'StartTime', 'StartedOn', 'EndedOn', 'StartPos', 'EndPos', 'StartForce', 'EndForce',
                  'Trigger', 'Active', 'Axis', 'StrainControlled']


def explog_row(idx, name, period, duration, started):
    values = [idx, started + duration, 0, name, '<err>', 0.05, 0.1, period, 0, 1, 0, duration, 0, started,
              started + duration, 12, 12, 0, 0, 0, 1, 1, 1]
    return '\t'.join(str(v) for v in values)


def reading(F):
    """Force reading corresponding to force F."""
    return F / C_FORCE


class TestBatchProcess(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        folder = cls.tmp.name
        with open(os.path.join(folder, 'Config_Rheo.ini'), 'w') as f:
            f.write(CONFIG)
        with open(os.path.join(folder, 'expLog.txt'), 'w') as f:
            f.write('03 INTERVALS (REPEATED 1x)\nSAVE RESULTS IN FOLDER: test\n-------------------------------------------\n')
            f.write('\t'.join(EXPLOG_COLUMNS) + '\n')
            f.write(explog_row(1, '01_OscillY', 2, 20, 0) + '\n')
            f.write(explog_row(2, '02_OscillY2', 2, 40, 21) + '\n')
            f.write(explog_row(3, '03_OSR', 1, 20, 62) + '\n')
        rng = np.random.default_rng(0)

        def write(name, duration, yperiod, G_of_t, xperiod=None):
            k = np.arange(int(duration * FPS))
            t_s = k / FPS
            y, _ = util.oscillation(t_s, yperiod, -0.05j, 0)
            Fy = np.real(G_of_t(t_s) * -0.05j * np.exp(2j * np.pi * t_s / yperiod))
            if xperiod is None:
                x, Fx = util.oscillation(t_s, 3.0, 0.01, 7.0)
            else:
                x, Fx = util.oscillation(t_s, xperiod, -0.02j, G_X * -0.02j)
            util.write_data_file(os.path.join(folder, name), 4840723878.0 + k * (1000 / FPS), 12 + x, reading(Fx),
                                 12 + y, reading(Fy), ain0=rng.normal(scale=0.01, size=len(t_s)))

        write('01_OscillY.txt', 20, 2, lambda t: G_A)
        # the analysis window starts one sample after t = 2 s: switch at 20.025 s, so that
        # each modulus lasts exactly 9 periods of the 18-period window
        write('02_OscillY2.txt', 40, 2, lambda t: np.where(t < 20.025, G_A, G_B))
        write('03_OSR.txt', 20, 1, lambda t: G_A, xperiod=4)
        cls.prot = rc.RheoProtocol(folder, strict=True)
        cls.explog = cls.prot.explogdata

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_read_uses_axis_of_step(self):
        data = np.loadtxt(self.explog['FilePath'][0])
        t, x, F = af.BatchProcess(self.explog, filter_name='01_', anal_type='read')[0]
        np.testing.assert_array_equal(x, data[:, 4])   # FPOS(1)
        np.testing.assert_array_equal(F, data[:, 5])   # SF(1)
        t, x, F = self.prot.ReadRheoData(0)
        np.testing.assert_array_equal(x, data[:, 4])
        np.testing.assert_array_equal(F, data[:, 5])

    def test_read_with_usecols(self):
        res = af.BatchProcess(self.explog, filter_name='01_', anal_type='read', usecols=('TIME', 'FPOS(1)', 'SF(1)'),
                              anal_params={'F_scale': C_FORCE, 'x_offset': 12})
        t, x, F = res[0]
        self.assertAlmostEqual(np.max(x), 0.05, places=3)
        self.assertAlmostEqual(np.max(F), abs(G_A) * 0.05, delta=0.05)

    def ft(self, **kwargs):
        res = af.BatchProcess(self.explog, anal_type='FT', **kwargs)
        return res[:, af.FT_RESULT_COLUMNS.index('G_real')] + 1j * res[:, af.FT_RESULT_COLUMNS.index('G_imag')]

    def test_ft_calibrated_force(self):
        G = self.ft(filter_name='01_', anal_params={'F_scale': C_FORCE})
        self.assertAlmostEqual(G[0], G_A, places=6)

    def test_ft_raw_readings_legacy_sign(self):
        G = self.ft(filter_name='01_')
        self.assertAlmostEqual(G[0], -G_A / C_FORCE, places=6)
        res = af.BatchProcess(self.explog, filter_name='01_', anal_type='FT')
        self.assertAlmostEqual(res[0, af.FT_RESULT_COLUMNS.index('G_phase')], np.angle(G_A), places=6)

    def test_nperiods_per_file(self):
        # without window, so that the two halves of the 40 s file weigh exactly the same
        params = {'F_scale': C_FORCE, 'Window': None}
        G = self.ft(filter_name='OscillY', anal_params=params)
        self.assertEqual(params, {'F_scale': C_FORCE, 'Window': None})
        self.assertAlmostEqual(G[0], G_A, places=6)
        # 40 s file: 18 periods from t = 2 s, half of them at G_A and half at G_B
        # (with the 8 periods of the first file, it would be G_A)
        self.assertAlmostEqual(G[1], (G_A + G_B) / 2, places=6)

    def test_window_parameter(self):
        for window in (None, 'auto', 'blackmanharris', 'hann'):
            G = self.ft(filter_name='01_', anal_params={'F_scale': C_FORCE, 'Window': window})
            self.assertAlmostEqual(G[0], G_A, places=6)
        # a time-varying modulus is averaged with the window weights: still between G_A and G_B
        G = self.ft(filter_name='02_', anal_params={'F_scale': C_FORCE, 'Window': 'blackmanharris'})
        self.assertTrue(G_A.real < G[0].real < G_B.real)

    def test_osr_uses_orthogonal_axis(self):
        osr = [x.OSR for x in self.prot.UnpackedIntervals()]
        res = af.BatchProcess(self.explog, filter_name='OSR', anal_type='OSR',
                              anal_params={'F_scale': C_FORCE, 'OSRparam_list': osr})
        G = res[0, af.FT_RESULT_COLUMNS.index('G_real')] + 1j * res[0, af.FT_RESULT_COLUMNS.index('G_imag')]
        self.assertAlmostEqual(G, G_X, places=6)
        self.assertEqual(res[0, af.FT_RESULT_COLUMNS.index('OSR_Period')], 4)

    def test_count_and_empty_paths(self):
        explog = self.explog.copy()
        explog.loc[1, 'FilePath'] = ''
        self.assertEqual(af.BatchProcess(explog, anal_type='count'), 2)


if __name__ == '__main__':
    unittest.main()
