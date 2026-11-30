"""Helpers shared by the tests.

tests/fixtures/<run>/ holds Config_Rheo.ini and expLog.txt copied from real runs
(2D shear cell, carbopol experiments of Nov 2026), plus files.txt, the list of data files
that the run wrote. Tests copy a run into a temporary folder and create those data files empty.
"""
import os
import shutil

import numpy as np

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures')
FIXTURE_RUNS = sorted(d for d in os.listdir(FIXTURES) if os.path.isdir(os.path.join(FIXTURES, d)))

DATA_HEADER = ['#', 'TIME', 'FPOS(0)', 'SF(0)', 'FPOS(1)', 'SF(1)', 'AIN(0)']


def read_file_list(run):
    with open(os.path.join(FIXTURES, run, 'files.txt')) as f:
        return [line.strip() for line in f if line.strip()]


def make_run_folder(run, parent):
    """Copy fixture `run` into `parent`, creating its data files empty. Returns the new folder."""
    dst = os.path.join(parent, run)
    os.makedirs(dst)
    for fname in ('Config_Rheo.ini', 'expLog.txt'):
        shutil.copy(os.path.join(FIXTURES, run, fname), dst)
    for name in read_file_list(run):
        open(os.path.join(dst, name), 'w').close()
    return dst


def write_data_file(fpath, t_ms, pos0, sf0, pos1, sf1, ain0=None, header=True):
    """Write a data file in the current format: # TIME FPOS(0) SF(0) FPOS(1) SF(1) AIN(0)."""
    n = len(t_ms)
    if ain0 is None:
        ain0 = np.full(n, 0.123)
    data = np.column_stack([np.arange(n), t_ms, pos0, sf0, pos1, sf1, ain0])
    np.savetxt(fpath, data, delimiter='\t', fmt=['%d'] + ['%.9f'] * 6,
               header='\t'.join(DATA_HEADER[1:]) if header else '', comments='#\t' if header else '')


def oscillation(t_s, period, X1, F1, harmonics=None):
    """Position and force with complex first-harmonic amplitudes X1, F1: x = Re(X1 exp(i w t)).

    harmonics: dict {k: complex amplitude} added to the force at harmonic k (k=0 is the mean).
    """
    w = 2 * np.pi / period
    x = np.real(X1 * np.exp(1j * w * t_s))
    f = np.real(F1 * np.exp(1j * w * t_s))
    for k, amp in (harmonics or {}).items():
        f = f + np.real(amp * np.exp(1j * k * w * t_s))
    return x, f
