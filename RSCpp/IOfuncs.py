import os
import re
import numpy as np
import logging
from pathlib import Path
from RSCpp import SharedFunctions as sf

# Columns read when usecols='auto', for each axis ID, in data files with a header line like
#   #  TIME  FPOS(0)  SF(0)  FPOS(1)  SF(1)  AIN(0)
# Axis 2 (circles) moves both axes, so both are read.
AXIS_COLUMN_NAMES = {0: ('TIME', 'FPOS(0)', 'SF(0)'),
                     1: ('TIME', 'FPOS(1)', 'SF(1)'),
                     2: ('TIME', 'FPOS(0)', 'SF(0)', 'FPOS(1)', 'SF(1)')}
# Columns used by older files, whose header has none of the names above:
# time, position, force (position of axis 1 in column 5, force always in column 6)
LEGACY_AXIS_COLUMNS = {0: (1, 2, 6), 1: (1, 5, 6)}
# Files written by the version of RheoDLS of 23 December 2026 have the current of the motors S_I (in A), but not the force SF.
# SF = S_I * full-scale force / full-scale current of the motor controller. Later versions write both
FORCE_PER_CURRENT = {0: 69.0 / 10.0, 1: 2.2 / 2.9}


def ReadHeader(fname, comments='#', delimiter='\t'):
    """Column names from the first line of a data file.

    Returns None if the file does not exist or its first line is not a comment line.
    """
    if not os.path.isfile(fname):
        return None
    with open(fname, 'r', errors='replace') as f:
        line = f.readline()
    if not line.startswith(comments):
        return None
    return [s.strip() for s in line.rstrip('\r\n').split(delimiter)]


def ResolveColumns(fname, usecols, axis=0):
    """Turn usecols into column indices that np.loadtxt understands.

    Parameters
    ----------
    fname :   data file; its header line is used to look up column names
    usecols : - None: all columns
              - 'auto': the columns of AXIS_COLUMN_NAMES[axis], looked up in the header.
                If the header does not have them (older file format), LEGACY_AXIS_COLUMNS[axis].
                ValueError if the file has the motor current S_I and not the force (see FORCE_PER_CURRENT)
              - an int or a column name: a single column
              - a sequence mixing ints and column names (case insensitive)
    axis :    axis ID, only used with usecols='auto'
    """
    if usecols is None:
        return None
    if isinstance(usecols, str) and usecols == 'auto':
        names = AXIS_COLUMN_NAMES[axis]
        header = ReadHeader(fname)
        upper = [h.upper() for h in header] if header is not None else []
        if all(n in upper for n in names):
            return tuple(upper.index(n) for n in names)
        current = [n.replace('SF(', 'S_I(') for n in names]
        if all(n in upper for n in current):
            factors = ', '.join('{0:.4g} for axis {1}'.format(f, ax) for ax, f in FORCE_PER_CURRENT.items() if 'S_I({0})'.format(ax) in current)
            raise ValueError('File {0} has the motor current S_I and not the force SF: pass usecols={1} and multiply the current by {2}'.format(fname, tuple(current), factors))
        if axis not in LEGACY_AXIS_COLUMNS:
            raise ValueError('File {0} has no header with columns {1}: pass usecols explicitly'.format(fname, names))
        logging.debug('File {0}: no {1} columns in header, using legacy columns {2}'.format(fname, names, LEGACY_AXIS_COLUMNS[axis]))
        return LEGACY_AXIS_COLUMNS[axis]
    single = isinstance(usecols, (str, int, np.integer))
    cols = [usecols] if single else list(usecols)
    if any(isinstance(c, str) for c in cols):
        header = ReadHeader(fname)
        if header is None:
            raise ValueError('File {0} has no header line: column names {1} cannot be resolved'.format(fname, usecols))
        upper = [h.upper() for h in header]
        res = []
        for c in cols:
            if isinstance(c, str):
                if c.upper() not in upper:
                    raise ValueError('Column {0} not found in header of file {1} ({2})'.format(c, fname, header))
                res.append(upper.index(c.upper()))
            else:
                res.append(int(c))
        cols = res
    return cols[0] if single else tuple(cols)


def ReadRheoData(fname, usecols='auto', unpack=True, decimate=1, axis=0, **loadtxt_kwargs):
    """Reads a text file with output of a rheology experiment

    Parameters
    ----------
    fname :     full path of the filename with rheology data
    usecols :   select the columns that should be read: see ResolveColumns.
                The default, 'auto', reads time, position and force of the given axis
                (TIME, FPOS(axis), SF(axis) in files with a header line)
    unpack :    if True, it will return each column as a separate 1D array
                otherwise, it will return a 2D array
    decimate :  if > 1, average every `decimate` consecutive points
    axis :      axis ID used with usecols='auto'
    loadtxt_kwargs : other kwargs to be passed to np.loadtxt
    """
    if os.path.isfile(fname):
        usecols = ResolveColumns(fname, usecols, axis=axis)
        if usecols is None:
            strlog = 'Reading all columns from file ' + str(fname)
        else:
            strlog = 'Reading columns ' + str(usecols) + ' from file ' + str(fname)
        if unpack:
            strlog += ' (unpack)'
        logging.debug(strlog)
        res = np.loadtxt(fname, delimiter='\t', usecols=usecols, unpack=unpack, **loadtxt_kwargs)
        if decimate>1:
            if res.ndim == 1:
                return sf.Decimate(res, q=decimate, q_meaning='resc_f')[1]
            if unpack:
                return [sf.Decimate(arr, q=decimate, q_meaning='resc_f')[1] for arr in res]
            return np.array([sf.Decimate(arr, q=decimate, q_meaning='resc_f')[1] for arr in res.T]).T
        else:
            return res
    else:
        logging.error('ReadData error: file ' + str(fname) + ' does not exist')
        if isinstance(usecols, str) and usecols == 'auto':
            ncols = len(AXIS_COLUMN_NAMES[axis])
        elif usecols is None or isinstance(usecols, (str, int, np.integer)):
            ncols = 1
        else:
            ncols = len(usecols)
        if unpack and ncols > 1:
            return [None]*ncols
        else:
            return None

def extract_suffix_info(filename):
    stem = Path(filename).stem  # filename without extension

    m = re.search(r'_(\d+)$', stem)
    if not m:
        return 0, 0

    n = int(m.group(1))
    suffix_length = len(m.group(0))  # includes the leading "_"

    return n, suffix_length

def find_namebase(fpath, ret_suffix=False, rep_len=None, ext_len=4):
    if rep_len is None:
        rep_len = 1
    cur_fname = os.path.basename(fpath)[:-ext_len]
    nrep, suflen = extract_suffix_info(cur_fname)

    if cur_fname[-4-suflen-rep_len:-suflen-rep_len] in ['_POS', '_NEG']:
        suff = cur_fname[-4-suflen-rep_len:]
        cur_fname = cur_fname[:-4-suflen-rep_len]
    else:
        if rep_len+suflen == 0:
            suff = ''
        else:
            suff = cur_fname[-rep_len-suflen:]

    logging.debug('filename processed to return filename (without extension) "{0}", namebase "{1}", suffix "{2}" (rep_len=={3})'.format(os.path.basename(fpath)[:-ext_len], cur_fname, suff, rep_len))

    if ret_suffix:
        return cur_fname, suff
    else:
        return cur_fname

def find_file_params(fname, explog_data, rep_len=None):
    """Row of the expLog table whose FilePath is fname (None if there is none)."""
    if not fname:
        return None
    if rep_len is None:
        rep_len = 1
    cur_namebase, suffix = find_namebase(fname, ret_suffix=True, rep_len=rep_len)
    logging.debug('find_params: filtering ExpLog data records where Name contains {0} and suffix is {1} (filename: {2})'.format(cur_namebase, suffix, fname))
    find_params = explog_data[explog_data['FilePath'] == fname]
    if len(find_params)==1:
        return find_params.iloc[0]
    elif len(find_params)>0:
        if suffix[-3:] == 'POS':
            return find_params.iloc[0]
        elif suffix[-3:] == 'NEG':
            return find_params.iloc[1]
        else:
            return find_params.iloc[0]
    else:
        logging.debug('find_params ({0}) has len==0'.format(cur_namebase))
        return None
