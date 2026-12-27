import logging
import os
import tempfile
import unittest

import numpy as np

from RSCpp import IOfuncs as iof
from tests import util

logging.disable(logging.CRITICAL)


class TestColumns(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        n = 40
        # every column has a different value, so we can tell which one was read
        self.cols = {'TIME': 1000.0 + 50 * np.arange(n), 'FPOS(0)': np.full(n, 2.0), 'SF(0)': np.full(n, 3.0),
                     'FPOS(1)': np.full(n, 4.0), 'SF(1)': np.full(n, 5.0), 'AIN(0)': np.full(n, 6.0)}
        args = [self.cols[k] for k in ('TIME', 'FPOS(0)', 'SF(0)', 'FPOS(1)', 'SF(1)', 'AIN(0)')]
        self.fname = os.path.join(self.tmp.name, '01_Test.txt')
        util.write_data_file(self.fname, *args)
        self.legacy = os.path.join(self.tmp.name, '02_Legacy.txt')
        util.write_data_file(self.legacy, *args, header=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_header(self):
        self.assertEqual(iof.ReadHeader(self.fname), util.DATA_HEADER)
        self.assertIsNone(iof.ReadHeader(self.legacy))
        self.assertIsNone(iof.ReadHeader(os.path.join(self.tmp.name, 'missing.txt')))

    def test_auto_columns(self):
        self.assertEqual(iof.ResolveColumns(self.fname, 'auto', axis=0), (1, 2, 3))
        self.assertEqual(iof.ResolveColumns(self.fname, 'auto', axis=1), (1, 4, 5))
        self.assertEqual(iof.ResolveColumns(self.fname, 'auto', axis=2), (1, 2, 3, 4, 5))
        self.assertEqual(iof.ResolveColumns(self.legacy, 'auto', axis=0), (1, 2, 6))
        self.assertEqual(iof.ResolveColumns(self.legacy, 'auto', axis=1), (1, 5, 6))

    def test_auto_columns_with_motor_current(self):
        both = ['TIME', 'FPOS(0)', 'FVEL(0)', 'S_I(0)', 'FPOS(1)', 'FVEL(1)', 'S_I(1)', 'SF(0)', 'SF(1)']
        for names, expected in ((both, ((1, 2, 8), (1, 5, 9), (1, 2, 8, 5, 9))), (both[:-2], None)):
            fname = os.path.join(self.tmp.name, '03_Current.txt')
            with open(fname, 'w') as f:
                f.write('#\t' + '\t'.join(names) + '\n0' + ''.join('\t{0}'.format(i + 1) for i in range(len(names))) + '\n')
            for axis in (0, 1, 2):
                if expected is None:
                    # neither the current nor another column can be taken for the force
                    with self.assertRaises(ValueError):
                        iof.ResolveColumns(fname, 'auto', axis=axis)
                else:
                    self.assertEqual(iof.ResolveColumns(fname, 'auto', axis=axis), expected[axis])

    def test_named_columns(self):
        self.assertEqual(iof.ResolveColumns(self.fname, ('TIME', 'sf(1)', 6)), (1, 5, 6))
        self.assertEqual(iof.ResolveColumns(self.fname, 'AIN(0)'), 6)
        self.assertEqual(iof.ResolveColumns(self.fname, (1, 2)), (1, 2))
        self.assertEqual(iof.ResolveColumns(self.fname, 3), 3)
        self.assertIsNone(iof.ResolveColumns(self.fname, None))
        with self.assertRaises(ValueError):
            iof.ResolveColumns(self.fname, ('TIME', 'FORCE'))
        with self.assertRaises(ValueError):
            iof.ResolveColumns(self.legacy, ('TIME', 'SF(0)'))

    def test_read_default_is_force_not_analog_input(self):
        t, x, f = iof.ReadRheoData(self.fname)
        np.testing.assert_array_equal(t, self.cols['TIME'])
        np.testing.assert_array_equal(x, self.cols['FPOS(0)'])
        np.testing.assert_array_equal(f, self.cols['SF(0)'])
        t, x, f = iof.ReadRheoData(self.fname, axis=1)
        np.testing.assert_array_equal(f, self.cols['SF(1)'])

    def test_read_names(self):
        x, f = iof.ReadRheoData(self.fname, usecols=('FPOS(1)', 'SF(1)'))
        np.testing.assert_array_equal(x, self.cols['FPOS(1)'])
        np.testing.assert_array_equal(f, self.cols['SF(1)'])

    def test_read_missing_file(self):
        missing = os.path.join(self.tmp.name, 'missing.txt')
        self.assertEqual(iof.ReadRheoData(missing), [None, None, None])
        self.assertEqual(iof.ReadRheoData(missing, axis=2), [None] * 5)
        self.assertIsNone(iof.ReadRheoData(missing, usecols=None))
        self.assertIsNone(iof.ReadRheoData(missing, usecols=1))

    def test_decimate(self):
        res = iof.ReadRheoData(self.fname, unpack=False, decimate=4)
        self.assertEqual(res.shape[1], 3)
        self.assertEqual(len(iof.ReadRheoData(self.fname, decimate=4)), 3)


class TestFindFileParams(unittest.TestCase):

    def test_empty_path(self):
        self.assertIsNone(iof.find_file_params('', None))


if __name__ == '__main__':
    unittest.main()
