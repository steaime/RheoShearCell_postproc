import logging
import os
import re
import shutil
import tempfile
import unittest

import numpy as np

from RSCpp import RheoConfig as rc
from tests import util

logging.disable(logging.CRITICAL)


class TestBuildSweep(unittest.TestCase):

    def test_training_sweep(self):
        amps = rc.BuildSweep(0.012, 1.2, 10, 'DESC')
        self.assertEqual(len(amps), 21)
        self.assertAlmostEqual(amps[0], 1.2)
        self.assertAlmostEqual(amps[-1], 0.012)
        self.assertTrue(np.all(np.diff(amps) < 0))

    def test_point_count(self):
        self.assertEqual(rc.SweepPointCount(0.012, 1.2, 10), 21)
        self.assertEqual(rc.SweepPointCount(1.2, 0.012, 10), 21)
        # 5 * log10(50) = 8.49: floor, not ceil
        self.assertEqual(rc.SweepPointCount(1, 50, 5), 9)
        self.assertEqual(len(rc.BuildSweep(1, 50, 5, 'ASC')), 9)

    def test_last_point_is_not_lost(self):
        # without a tolerance, rounding loses the maximum of these sweeps, which the program runs
        for minval, maxval, ppd in [(0.00011, 0.011, 1), (0.00011, 0.011, 10), (0.0007, 0.7, 5), (0.012, 1.2, 10), (0.1, 100, 6)]:
            with self.subTest(minval=minval, maxval=maxval, ppd=ppd):
                n_steps = int(round(ppd * np.log10(maxval / minval)))
                self.assertEqual(rc.SweepPointCount(minval, maxval, ppd), n_steps + 1)
                sweep = rc.BuildSweep(minval, maxval, ppd, 'DESC')
                self.assertEqual(len(sweep), n_steps + 1)
                self.assertAlmostEqual(sweep[0] / maxval, 1)

    def test_interval_count_matches_sweep(self):
        for minamp, maxamp, ppd in [(0.012, 1.2, 10), (1, 50, 5), (0.01, 0.5, 7)]:
            interval = rc.RheoInterval('SWEEP_STRAIN', AxID=1, namebase='05_X', freq=1.0, minamp=minamp, maxamp=maxamp,
                                       ppd=ppd, sort='ASC', offset=0, reptimes=1)
            self.assertEqual(interval.numamps, len(interval.unpackIntervals()))

    def test_return_sweeps(self):
        self.assertEqual(len(rc.BuildSweep(1, 100, 1, 'ASCDESC')), 5)
        self.assertEqual(len(rc.BuildSweep(1, 100, 1, 'ASCDESC', duplicate_return=True)), 6)
        self.assertEqual(len(rc.BuildSweep(1, 100, 1, 'DESCASC')), 5)


class TestMatchExpLogRows(unittest.TestCase):

    def test_names_to_files(self):
        files = ['01_GotoX.txt', '03_Preshear_0000_POS.txt', '03_Preshear_0001_POS.txt', '04_Stop_POS.txt',
                 '05_Training_000a.txt', '05_Training_001a.txt', '06_Unload_POS.txt', '08_HomeX.txt']
        rows = ['01_GotoX', '03_Preshear', '03_Preshear', '04_Stop', '05_Training_000', '05_Training_001',
                '06_Unload', '07_Circle', '08_HomeX']
        self.assertEqual(rc.MatchExpLogRows(rows, files), [0, 1, 2, 3, 4, 5, 6, -1, 7])

    def test_no_loose_prefix(self):
        self.assertEqual(rc.MatchExpLogRows(['01_Goto'], ['01_GotoX.txt']), [-1])
        self.assertEqual(rc.MatchExpLogRows(['05_Training_00'], ['05_Training_000a.txt']), [-1])


class TestFixtureRuns(unittest.TestCase):
    """Protocols of real runs, with empty data files named as on disk."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folders = {run: util.make_run_folder(run, cls.tmp.name) for run in util.FIXTURE_RUNS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def protocol(self, run, **kwargs):
        return rc.RheoProtocol(self.folders[run], **kwargs)

    def test_unpacked_files_match_disk(self):
        for run in util.FIXTURE_RUNS:
            with self.subTest(run=run):
                names = [os.path.basename(p) for p in self.protocol(run).GetFullFilenames()]
                self.assertEqual(sorted(names), sorted(util.read_file_list(run)))

    def test_explog_rows_match_files(self):
        for run in util.FIXTURE_RUNS:
            with self.subTest(run=run):
                el = self.protocol(run, strict=True).explogdata
                n_files = len(util.read_file_list(run))
                self.assertEqual(len(el), 0 if run.startswith('02G') else n_files)
                for name, fpath, exists in zip(el['Name'], el['FilePath'], el['FilePath_exists']):
                    stem = os.path.splitext(os.path.basename(fpath))[0]
                    self.assertTrue(stem.startswith(name), (name, fpath))
                    self.assertTrue(exists, fpath)
                self.assertEqual(len(set(el['FilePath'])), len(el))

    def test_circle_rows(self):
        for run, circle, nxt in [('05C_Amp0.01', '07_Circle_CCW_Y+', '08_HomeX'),
                                 ('07A_Amp0.20', '08_Circle_CCW_Y+', '09_HomeX')]:
            with self.subTest(run=run):
                prot = self.protocol(run)
                el = prot.explogdata
                row = el[el['Name'] == circle].iloc[0]
                self.assertEqual(os.path.basename(row['FilePath']), circle + '.txt')
                self.assertEqual(row['Axis'], 2)
                self.assertEqual(row['Type'], 11)
                row = el[el['Name'] == nxt].iloc[0]
                self.assertEqual(os.path.basename(row['FilePath']), nxt + '.txt')
                interval = [x for x in prot.intervals if x.type == 'CIRCLE_POS'][0]
                self.assertEqual(interval.axID, rc.RC_AXIS_BOTH)
                self.assertAlmostEqual(interval.period, 2)
                self.assertFalse(interval.clockwise)

    def test_training_sweep_matches_header(self):
        for run in ('07A_Amp0.20', '09A_Amp0.20'):
            with self.subTest(run=run):
                with open(os.path.join(self.folders[run], 'expLog.txt')) as f:
                    m = re.search(r'STRAIN SWEEP : (\S+) \[.*\((\d+) amplitudes\)', f.read())
                prot = self.protocol(run)
                sweep = [x for x in prot.intervals if x.type == 'SWEEP_STRAIN'][0]
                self.assertEqual(sweep.namebase, m.group(1))
                self.assertEqual(sweep.numamps, int(m.group(2)))
                n_files = len([p for p in prot.GetFullFilenames() if os.path.basename(p).startswith(m.group(1) + '_')])
                self.assertEqual(n_files, int(m.group(2)))

    def test_numeric_columns(self):
        el = self.protocol('05C_Amp0.01').explogdata
        self.assertTrue(np.issubdtype(el['Axis'].dtype, np.integer))
        self.assertTrue(np.issubdtype(el['Type'].dtype, np.integer))
        self.assertTrue(np.isnan(el['Force'].iloc[0]))  # '<err>' in the file
        self.assertAlmostEqual(el['Force'][el['Name'] == '05_Unload'].iloc[0], -0.007)

    def test_repnum(self):
        # step IDs restart inside sweeps, but these protocols are executed once
        for run in util.FIXTURE_RUNS:
            with self.subTest(run=run):
                el = self.protocol(run).explogdata
                self.assertTrue(np.all(el['RepNum'] == 0))

    def test_get_axis(self):
        prot = self.protocol('05C_Amp0.01')
        self.assertEqual([prot.GetAxis(i) for i in range(len(prot.explogdata))], [0, 1, 1, 1, 1, 1, 1, 2, 0, 1])

    def test_to_string(self):
        for run in util.FIXTURE_RUNS:
            with self.subTest(run=run):
                text = self.protocol(run).ToString(unpacked=True)
                self.assertIn('STEP_FORCE', text)

    def test_copy(self):
        for run in util.FIXTURE_RUNS:
            for interval in self.protocol(run).UnpackedIntervals():
                with self.subTest(run=run, interval=interval.filename):
                    dup = interval.Copy()
                    self.assertIsNot(dup, interval)
                    self.assertEqual(dup.__dict__, interval.__dict__)


class TestSimulatedRuns(unittest.TestCase):
    """Runs of RheoDLS on a simulated controller: the files expected are those that the program wrote."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.protocols = {run: rc.RheoProtocol(util.make_run_folder(run, cls.tmp.name, root=util.SIMULATED), strict=True)
                         for run in util.SIMULATED_RUNS}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_files_in_order(self):
        for run, prot in self.protocols.items():
            with self.subTest(run=run):
                self.assertEqual([os.path.basename(p) for p in prot.GetFullFilenames()], util.read_file_list(run, util.SIMULATED))

    def test_explog_rows_match_files(self):
        for run, prot in self.protocols.items():
            with self.subTest(run=run):
                self.assertEqual([os.path.basename(p) for p in prot.explogdata['FilePath']], util.read_file_list(run, util.SIMULATED))

    def test_values_of_each_file(self):
        # amplitude, period and speed that the protocol gives to a file are those that the program wrote in its row
        for run, prot in self.protocols.items():
            for interval, (_, row) in zip(prot.UnpackedIntervals(), prot.explogdata.iterrows()):
                with self.subTest(run=run, file=interval.filename):
                    if interval.type == 'STEP_RATE':
                        self.assertAlmostEqual(abs(row['Speed']) / interval.rate, 1, places=3)
                    elif interval.type in ('OSCILL_POS', 'OSCILL_FORCE'):
                        amplitude = row['Displacement' if interval.type == 'OSCILL_POS' else 'Force']
                        self.assertAlmostEqual(amplitude / interval.amplitude, 1, places=3)
                        self.assertAlmostEqual(row['Period'] / interval.period, 1, places=3)

    def test_repnum(self):
        for run, n_rep in (('Sweeps', 2), ('OneFileProtocol', 2), ('OneWaySweeps', 1), ('MissingKeys', 1)):
            with self.subTest(run=run):
                rep = self.protocols[run].explogdata['RepNum'].values
                self.assertEqual(rep.tolist(), np.repeat(np.arange(n_rep), len(rep) // n_rep).tolist())


class TestExpLogProblems(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_explog(self):
        folder = util.make_run_folder('02C_Amp0.10', self.tmp.name)
        os.remove(os.path.join(folder, 'expLog.txt'))
        prot = rc.RheoProtocol(folder)
        self.assertIsNone(prot.explogdata)
        self.assertEqual(len(prot.GetFullFilenames()), 9)

    def test_unknown_interval_type(self):
        folder = util.make_run_folder('05C_Amp0.01', self.tmp.name)
        config = os.path.join(folder, 'Config_Rheo.ini')
        with open(config) as f:
            text = f.read()
        with open(config, 'w') as f:
            f.write(text.replace('CIRCLE_POS', 'SPIRAL_POS'))
        el = rc.RheoProtocol(folder).explogdata
        fnames = dict(zip(el['Name'], [os.path.basename(p) for p in el['FilePath']]))
        self.assertEqual(fnames['07_Circle_CCW_Y+'], '')
        self.assertEqual(fnames['08_HomeX'], '08_HomeX.txt')
        self.assertEqual(fnames['09_HomeY'], '09_HomeY.txt')
        with self.assertRaises(ValueError):
            rc.RheoProtocol(folder, strict=True)


if __name__ == '__main__':
    unittest.main()
