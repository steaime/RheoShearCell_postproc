import io
import os
import re
import copy
import logging
import numpy as np
import pandas as pd
import configparser

from RSCpp import IOfuncs as iof

RC_INTERVAL_PREFIX = 'INTERVAL'
RC_INTERVAL_IDLEN = 3
RC_INTERVAL_REPLEN = 4
RC_INTSUFFIX_POS = 'POS'
RC_INTSUFFIX_NEG = 'NEG'
RC_INTTYPES = {}
RC_AXIS_BOTH = 2  # axis ID of steps moving both axes (CIRCLE_POS), as written in expLog.txt
EXPLOG_NA_VALUES = ['<err>']
SWEEP_END_TOLERANCE = 1e-6  # RheoDLS runs a last point that is above the maximum by less than this fraction (rounding)

def SweepPointCount(minval, maxval, ppd):
    """Number of points of a logarithmic sweep between minval and maxval with ppd points per decade."""
    minval, maxval = min(minval, maxval), max(minval, maxval)
    return int(np.floor(ppd * np.log10(maxval * (1 + SWEEP_END_TOLERANCE) / minval))+1)

def BuildSweep(minval, maxval, ppd, sort_type, duplicate_return=False):
    if minval > maxval:
        tmp = minval
        minval = maxval
        maxval = tmp
    numvals = SweepPointCount(minval, maxval, ppd)
    unique_vals = []
    for i in range(numvals):
        cur_val = minval * np.power(10, i * 1.0 / ppd)
        if cur_val <= maxval * (1 + SWEEP_END_TOLERANCE):
            unique_vals.append(cur_val)
    res = []
    if (sort_type == 'ASC' or sort_type == 'ASCDESC'):
        res += unique_vals
    if (sort_type == 'DESC' or  sort_type == 'ASCDESC' or sort_type == 'DESCASC'):
        if sort_type == 'ASCDESC' and not duplicate_return:
            res += unique_vals[:-1][::-1]
        else:
            res += unique_vals[::-1]
    if (sort_type == 'DESCASC'):
        if duplicate_return:
            res += unique_vals
        else:
            res += unique_vals[1:]
    return res

def GetIntervalFilenames(int_list, froot, hide_disabled=True):
    res = []
    for i, cur_int in enumerate(int_list):
        if cur_int.filename is None:
            logging.error('Unpacked RheoInterval #' + str(i) + ' has no filename associated (namebase: ' + str(cur_int.namebase) + ')')
        else:
            if cur_int.active or hide_disabled==False:
                res.append(os.path.join(froot, cur_int.filename))
    return res

def MatchExpLogRows(row_names, fpaths):
    """Pair each expLog row with its data file.

    The data file of a step is named after the step, possibly followed by a sweep letter
    and/or an underscore suffix: '05_Training_000' -> '05_Training_000a.txt',
    '03_Preshear' -> '03_Preshear_0000_POS.txt'. Rows and files are both in execution order,
    so each row takes the first file, after the one taken by the previous row, whose name matches.

    Returns a list with, for each row, the index of its file in fpaths, or -1 if none matches.
    """
    stems = [os.path.splitext(os.path.basename(p))[0] for p in fpaths]
    res = []
    next_idx = 0
    for name in row_names:
        pattern = re.compile(re.escape(str(name).strip()) + r'[a-z]?(?:_.*)?$')
        match_idx = next((k for k in range(next_idx, len(stems)) if pattern.match(stems[k])), -1)
        res.append(match_idx)
        if match_idx >= 0:
            next_idx = match_idx + 1
    return res


class RheoProtocol():

    def __init__(self, config_folder, config_fname='Config_Rheo.ini', explog_fname='expLog.txt', config_comments=';', strict=False):
        """Rheology protocol read from Config_Rheo.ini, with the expLog.txt table of executed steps.

        strict : if True, raise ValueError when an expLog row has no matching data file
                 in the protocol (otherwise its FilePath is left empty and a warning is logged)
        """
        self.intervals = []
        self.upacked_intervals = None
        self.config_folder = config_folder
        self.config_fname = config_fname
        self.explog_fname = explog_fname
        self.LoadFromConfigFile(os.path.join(config_folder, config_fname), comment_prefix=config_comments)
        self.explogdata = None
        if explog_fname is not None:
            self.LoadExpLog(strict=strict)

    def __repr__(self):
        return '<RheoProtocol (' + str(len(self.intervals)) + ' intervals)>'
    
    def __str__(self):
        return '<RheoProtocol (' + str(len(self.intervals)) + ' intervals)>'
    
    def ToString(self, unpacked=False):
        str_res  = '\n|--------------------|'
        str_res += '\n| RheoProtocol class |'
        str_res += '\n|--------------------|'
        str_res += '\n| > Folder    : ' + str(self.config_folder)
        str_res += '\n| > AxisID    : ' + str(self.axID)
        str_res += '\n| > Gap       : ' + str(self.gap)
        str_res += '\n| > OutFolder : ' + str(self.outfolder)        
        str_res += '\n| > ' + str(len(self.intervals)) + ' Intervals'
        if unpacked:
            int_list = self.UnpackedIntervals()
        else:
            int_list = self.intervals
        if unpacked:
            str_res += ' (' + str(len(int_list)) + ' sub-intervals):'
        for i in range(len(int_list)):
            str_res += '\n|   [' + str(i).zfill(3) + '] ' + int_list[i].ToString()
        return str_res

    def UnpackedIntervals(self):
        if self.upacked_intervals is None:
            self.upacked_intervals = []
            for cur_int in self.intervals:
                if cur_int.active:
                    for sub_int in cur_int.unpackIntervals(self.fext):
                        sub_int.proc_rep = getattr(cur_int, 'proc_rep', 0)
                        self.upacked_intervals.append(sub_int)
        return self.upacked_intervals

    def CountIntervals(self, unpacked=True, check_explog=False):
        if unpacked:
            res = len(self.UnpackedIntervals())
            if check_explog and self.explogdata is not None:
                logrows = self.explogdata.shape[0]
                if logrows != res:
                    logging.warning('RheoConfig has ' + str(res) + ' unpacked intervals generated from config file ' + str(self.config_fname) +\
                                 ' and ' + str(logrows) + ' rows in expLog file ' + str(self.explog_fname))
                    return min(res, logrows)
            return res
        else:
            return len(self.intervals)
        
    def FilterIntervals(self, filter_params={}, unpacked=True):
        res = []
        if unpacked:
            int_list = self.UnpackedIntervals()
        else:
            int_list = self.intervals
        for cur_int in int_list:
            do_add = True
            if do_add and 'type' in filter_params:
                do_add = cur_int.type == filter_params['type']
            if do_add and 'axID' in filter_params:
                do_add = cur_int.axID == filter_params['axID']
            if do_add and 'active' in filter_params:
                do_add = cur_int.active == filter_params['active']
            if do_add and 'name_contains' in filter_params:
                do_add = filter_params['name_contains'] in cur_int.filename
            if do_add and 'hasOSR' in filter_params:
                do_add = cur_int.HasOSR() == filter_params['hasOSR']
            if do_add:
                res.append(cur_int)
        return res

    def GetFullFilenames(self, use_froot=None, hide_disabled=True):
        if use_froot is None:
            use_froot = self.config_folder
        return GetIntervalFilenames(self.UnpackedIntervals(), use_froot, hide_disabled=hide_disabled)
    
    def LoadExpLog(self, fname=None, fheadersep='------------------------', force_reload=False, load_fnames=True, strict=False):
        """Read the table of executed steps at the end of expLog.txt into self.explogdata (a DataFrame).

        Numeric columns are numbers, with NaN where the file says '<err>'.
        With load_fnames, three columns are added:
        - FilePath:        data file of the row (see MatchExpLogRows), '' if no file of the protocol matches
        - FilePath_exists: whether that file exists
        - RepNum:          repetition of the whole protocol (ProcRepeatTimes) the row belongs to
        strict : raise ValueError if a row has no matching file, instead of logging a warning

        Returns self.explogdata, or None if the file is missing or has no table.
        """
        if force_reload or self.explogdata is None:
            if fname is None:
                fname = os.path.join(self.config_folder, self.explog_fname)
            if not os.path.isfile(fname):
                logging.error('No expLog file found at path ' + str(fname))
                return None
            with open(fname, 'r', errors='replace') as f:
                lines = f.readlines()
            start = 0
            if fheadersep is not None:
                start = next((i+1 for i, line in enumerate(lines) if fheadersep in line), None)
                if start is None:
                    logging.error('No table found in expLog file {0} (no line with separator "{1}")'.format(fname, fheadersep))
                    return None
            table = ''.join(lines[start:])
            if table.strip() == '':
                logging.error('No table found in expLog file ' + str(fname))
                return None
            res = pd.read_csv(io.StringIO(table), sep='\t', na_values=EXPLOG_NA_VALUES, dtype={'Name': str})
            logging.info(str(len(res)) + ' rows read from expLog file ' + str(fname))
            if load_fnames:
                int_list = [x for x in self.UnpackedIntervals() if x.filename is not None and x.active]
                list_names = GetIntervalFilenames(int_list, self.config_folder)
                file_idx = MatchExpLogRows(res['Name'], list_names)
                fpaths, rep_nums = [], []
                for i, k in enumerate(file_idx):
                    if k < 0:
                        msg = 'expLog row {0} ({1}) matches no data file of the protocol in {2}'.format(i, res['Name'].iloc[i], self.config_fname)
                        if strict:
                            raise ValueError(msg)
                        logging.warning(msg)
                        fpaths.append('')
                        rep_nums.append(rep_nums[-1] if len(rep_nums) > 0 else 0)
                    else:
                        fpaths.append(list_names[k])
                        rep_nums.append(int_list[k].proc_rep)
                matched = [k for k in file_idx if k >= 0]
                if len(matched) > 0:
                    skipped = sorted(set(range(matched[-1])) - set(matched))
                    if len(skipped) > 0:
                        logging.warning('{0} data files of the protocol have no row in the expLog file, e.g. {1}'.format(len(skipped), os.path.basename(list_names[skipped[0]])))
                res['FilePath'] = fpaths
                res['FilePath_exists'] = [os.path.isfile(p) if p else False for p in fpaths]
                res['RepNum'] = rep_nums
                logging.info('expLog rows matched to {0} of {1} output file paths'.format(len(matched), len(list_names)))
            self.explogdata = res
            logging.info('RheoProtocol has ' + str(len(self.intervals)) + ' intervals and ' + str(len(self.explogdata)) + ' rows in expLog file')
            if 'RepNum' in self.explogdata and len(self.explogdata) > 0:
                logging.info('RheoProtocol was to be repeated ' + str(self.procRepTimes) + ' times. Repeat times extracted from expLog file: ' + str(np.max(self.explogdata['RepNum'])+1))
        return self.explogdata
    
    def PrintExpLogData(self, HTML=False, div_size=(800, 400)):
        if self.explogdata is None:
            self.LoadExpLog()
        if self.explogdata is not None:
            if HTML:
                return "<div style='height: " + str(div_size[1]) + "px; width: " + str(div_size[0]) + "px; overflow: auto'>" + self.explogdata.to_html(index=False) + "</div>"
            else:
                return str(self.explogdata)
        else:
            logging.error('No explog DataFrame loaded')

    def GetAxis(self, row_index):
        if self.explogdata is None:
            self.LoadExpLog()
        if self.explogdata is None:
            logging.error('No explog DataFrame loaded')
            return -1
        else:
            if row_index < len(self.explogdata):
                return int(self.explogdata['Axis'][row_index])
            else:
                logging.error('Row index {0} out of bounds for explog DataFrame with {1} intervals'.format(row_index, len(self.explogdata)))
                return -1

    def ReadRheoData(self, row_index, usecols='auto', unpack=True, loadtxt_kwargs={}, decimate=1):
        """Read the data file of one expLog row.

        usecols : see IOfuncs.ResolveColumns. The default, 'auto', reads the axis of the row:
                  time, position and force (both positions and forces for circles, axis 2)
        """
        if self.explogdata is None:
            self.LoadExpLog()
        if self.explogdata is None:
            logging.error('No explog DataFrame loaded')
        else:
            if row_index < len(self.explogdata):
                if bool(self.explogdata['FilePath_exists'][row_index]):
                    return iof.ReadRheoData(self.explogdata['FilePath'][row_index], usecols=usecols, unpack=unpack, decimate=decimate,
                                            axis=self.GetAxis(row_index), **loadtxt_kwargs)
                else:
                    logging.error('Row index {0} of explog DataFrame has no valid FilePath associated ({1})'.format(row_index, self.explogdata['FilePath'][row_index]))
            else:
                logging.error('Row index {0} out of bounds for explog DataFrame with {1} intervals'.format(row_index, len(self.explogdata)))

    def ReadRheoData_Multi(self, row_list=None, name_contains=None, append=True, usecols='auto', unpack=True, reset_time=True, loadtxt_kwargs={}, decimate=1):
        if row_list is None:
            row_list = list(range(len(self.explogdata)))
        if isinstance(usecols, str) and usecols == 'auto':
            axes = set(self.GetAxis(ridx) for ridx in row_list)
            if append and len(axes) > 1:
                raise ValueError('Rows {0} are on different axes {1}: pass usecols explicitly to append them'.format(row_list, sorted(axes)))
        read_res = []
        for ridx in row_list:
            read_res.append(self.ReadRheoData(row_index=ridx, usecols=usecols, unpack=True, loadtxt_kwargs=loadtxt_kwargs, decimate=decimate))
        if len(read_res) > 0:
            if append:
                res = read_res[0]
                logging.debug('ReadRheoData_Multi: read result has shape ({0}, {1}, {2})'.format(len(read_res), len(read_res[0]), [len(x[0]) for x in read_res]))
                logging.debug('                    appended result will have shape ({0}, {1})'.format(len(res), np.sum([len(x[0]) for x in read_res])))
                for i in range(1, len(read_res)):
                    res = [np.concatenate([res[j], read_res[i][j]]) for j in range(len(res))]
                if reset_time:
                    res[0] = res[0]-res[0][0]
                if unpack:
                    return res
                else:
                    return np.vstack(res)
            else:
                return read_res

    def LoadFromConfigFile(self, fname, fext='.txt', comment_prefix=";"):
        """Reads the configuration file for rheology

        Parameters
        ----------
        - fname : full path of the *.ini configuration file used by rheology program
        - fext :  extension of output files

        Returns
        -------
        list of RheoInterval steps
        """
        
        self.intervals = []
        self.fext = fext
        
        config = configparser.ConfigParser(inline_comment_prefixes=comment_prefix)
        config.read(fname)

        self.gap = config.getfloat('EXPERIMENT', 'Gap', fallback=1.0)
        self.axID = config.getint('EXPERIMENT', 'AxisID', fallback=0)
        self.outfolder = config.get('EXPERIMENT', 'OutFolder', fallback='')
        self.procRepTimes = config.getint('EXPERIMENT', 'ProcRepeatTimes', fallback=1)
        def_reptimes = config.getint('EXPERIMENT', 'RepeatTimes', fallback=1)
        # format = 2: one protocol for the motion and the images (RheoSALS). NumCycles is the old ProcRepeatTimes,
        # Rheo_RepeatTimes repeats the motion inside each repeat of the interval, an interval without Type has images only
        one_file = config.getint('EXPERIMENT', 'format', fallback=1) == 2
        if one_file:
            self.procRepTimes = config.getint('EXPERIMENT', 'NumCycles', fallback=self.procRepTimes)
        int_indices = sorted(int(s[len(RC_INTERVAL_PREFIX):]) for s in config.sections()
                             if re.fullmatch(RC_INTERVAL_PREFIX + r'\d+', s))

        for repidx in range(self.procRepTimes):
            first_new = len(self.intervals)
            for i in int_indices:
                strsec = RC_INTERVAL_PREFIX + str(i)
                if strsec in config.sections():
                    cur_type = config.get(strsec, 'Type', fallback='').strip().upper()
                    if one_file and cur_type == '':
                        continue
                    cur_name = str(i).zfill(2) + '_' + config[strsec]['Name']
                    cur_active = config.getboolean(strsec, 'Active', fallback=1)
                    cur_ax = config.getint(strsec, 'AxisID', fallback=self.axID)
                    cur_endaction = config.get(strsec, 'EndAction', fallback='NONE')
                    cur_reptimes = config.getint(strsec, 'RepeatTimes', fallback=1 if one_file else def_reptimes)
                    if one_file:
                        cur_reptimes *= config.getint(strsec, 'Rheo_RepeatTimes', fallback=1)
                    cur_offset = config.getfloat(strsec, 'Offset', fallback=-1.0)
                    cur_osrtype = config.get(strsec, 'OSR_Type', fallback='')
                    if cur_osrtype == 'OSCILL_POS':
                        cur_osramp = config.getfloat(strsec, 'OSR_Amplitude', fallback=0.0)
                        cur_osrperiod = config.getfloat(strsec, 'OSR_Period', fallback=0.0)
                        cur_osr = {'Type' : cur_osrtype, 'Amp' : cur_osramp, 'Period' : cur_osrperiod}
                    else:
                        cur_osr = None
                    if repidx > 0:
                        cur_namesuff = '_' + str(repidx)
                    else:
                        cur_namesuff = ''
                    if cur_active:
                        if cur_type == 'OSCILL_POS':
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=-1.0)
                            cur_period = config.getfloat(strsec, 'Period', fallback=-1.0)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, filename=cur_name, namesuffix=cur_namesuff, amplitude=cur_amp,
                                                               period=cur_period, offset=cur_offset, reptimes=cur_reptimes))
                        elif cur_type == 'OSCILL_FORCE':
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=-1.0)
                            cur_period = config.getfloat(strsec, 'Period', fallback=-1.0)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, filename=cur_name, namesuffix=cur_namesuff, amplitude=cur_amp,
                                                               period=cur_period, reptimes=cur_reptimes))
                        elif cur_type == 'CIRCLE_POS':
                            # circle in the XY plane: Amplitude is the radius, both axes move (axis ID 2 in expLog.txt)
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=-1.0)
                            cur_period = config.getfloat(strsec, 'Period', fallback=-1.0)
                            cur_phase = config.getfloat(strsec, 'Phase', fallback=0.0)
                            cur_cw = config.getboolean(strsec, 'Clockwise', fallback=False)
                            self.intervals.append(RheoInterval(cur_type, AxID=RC_AXIS_BOTH, Active=cur_active, OSR=cur_osr, filename=cur_name, namesuffix=cur_namesuff, amplitude=cur_amp,
                                                               period=cur_period, offset=cur_offset, reptimes=cur_reptimes, phase=cur_phase, clockwise=cur_cw))
                        elif cur_type == 'SWEEP_FREQ':
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=-1.0)
                            cur_ppd = int(config.getfloat(strsec, 'PointsPerDecade', fallback=1))
                            min_freq = config.getfloat(strsec, 'MinFreq', fallback=-1.0)
                            max_freq = config.getfloat(strsec, 'MaxFreq', fallback=-1.0)
                            cur_sort = config.get(strsec, 'FreqSort', fallback='DESC')
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, namebase=cur_name, amplitude=cur_amp, 
                                                                minfreq=min_freq, maxfreq=max_freq, ppd=cur_ppd, sort=cur_sort, 
                                                                offset=cur_offset, reptimes=cur_reptimes, namesuffix=cur_namesuff))

                        elif cur_type == 'SWEEP_STRAIN':
                            cur_freq = config.getfloat(strsec, 'AngularFrequency', fallback=-1.0)
                            cur_period = 2*np.pi/cur_freq
                            cur_ppd = int(config.getfloat(strsec, 'PointsPerDecade', fallback=1))
                            min_amp = config.getfloat(strsec, 'MinAmplitude', fallback=-1.0)
                            max_amp = config.getfloat(strsec, 'MaxAmplitude', fallback=-1.0)
                            cur_sort = config.get(strsec, 'AmpSort', fallback='ASC')
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, namebase=cur_name, freq=cur_freq, 
                                                                minamp=min_amp, maxamp=max_amp, ppd=cur_ppd, sort=cur_sort, 
                                                                offset=cur_offset, reptimes=cur_reptimes, namesuffix=cur_namesuff))
                        elif cur_type == 'SWEEP_STRESS':
                            cur_freq = config.getfloat(strsec, 'AngularFrequency', fallback=-1.0)
                            cur_period = 2*np.pi/cur_freq
                            cur_ppd = int(config.getfloat(strsec, 'PointsPerDecade', fallback=1))
                            min_amp = config.getfloat(strsec, 'MinAmplitude', fallback=-1.0)
                            max_amp = config.getfloat(strsec, 'MaxAmplitude', fallback=-1.0)
                            cur_sort = config.get(strsec, 'AmpSort', fallback='ASC')
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, namebase=cur_name, freq=cur_freq, 
                                                                minamp=min_amp, maxamp=max_amp, ppd=cur_ppd, sort=cur_sort, reptimes=cur_reptimes, namesuffix=cur_namesuff))
                        elif cur_type == 'STEP_RATE':
                            cur_rate = config.getfloat(strsec, 'ShearRate', fallback=-1.0)
                            cur_totstrain = config.getfloat(strsec, 'TotalStrain', fallback=-1.0)
                            cur_revafter = config.getboolean(strsec, 'ReverseAfter', fallback=0)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, namebase=cur_name, rate=cur_rate, 
                                                               strain=cur_totstrain, twoways=cur_revafter, offset=cur_offset, reptimes=cur_reptimes, namesuffix=cur_namesuff))

                        elif cur_type == 'SWEEP_RATE':
                            cur_minrate = config.getfloat(strsec, 'MinShearRate', fallback=-1.0)
                            cur_maxrate = config.getfloat(strsec, 'MaxShearRate', fallback=-1.0)
                            cur_ppd = int(config.getfloat(strsec, 'PointsPerDecade', fallback=1))
                            cur_sort = config.get(strsec, 'RateSort', fallback='DESC')
                            cur_runsperrate = int(config.getfloat(strsec, 'RunsPerShearRate', fallback=1))
                            cur_totstrain = config.getfloat(strsec, 'TotalStrain', fallback=-1.0)
                            cur_revafter = config.getboolean(strsec, 'ReverseAfter', fallback=1)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, Active=cur_active, OSR=cur_osr, namebase=cur_name, minrate=cur_minrate, 
                                                               maxrate=cur_maxrate, ppd=cur_ppd, sort=cur_sort, strain=cur_totstrain, runsperrate=cur_runsperrate, 
                                                               twoways=cur_revafter, offset=cur_offset, reptimes=cur_reptimes, namesuffix=cur_namesuff))
                        elif cur_type == 'STEP_POS':
                            cur_rate = config.getfloat(strsec, 'ShearRate', fallback=-1.0)
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=0.0)
                            cur_dur = config.getfloat(strsec, 'Duration', fallback=0.0)
                            cur_stept = config.getfloat(strsec, 'StepTime', fallback=0.0)
                            cur_rect = config.getfloat(strsec, 'RecoveryTime', fallback=0.0)
                            cur_revafter = config.getboolean(strsec, 'ReverseAfter', fallback=0)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, OSR=cur_osr, namebase=cur_name, amplitude=cur_amp, 
                                                               duration=cur_dur, twoways=cur_revafter, offset=cur_offset, reptimes=cur_reptimes, namesuffix=cur_namesuff))
                        elif cur_type == 'STEP_FORCE':
                            cur_amp = config.getfloat(strsec, 'Amplitude', fallback=0.0)
                            cur_dur = config.getfloat(strsec, 'Duration', fallback=0.0)
                            cur_stept = config.getfloat(strsec, 'StepTime', fallback=0.0)
                            cur_maxx = config.getfloat(strsec, 'MaxStrain', fallback=0.0)
                            cur_rampt = config.getfloat(strsec, 'RampTime', fallback=-1.0)
                            cur_rect = config.getfloat(strsec, 'RecoveryTime', fallback=0.0)
                            cur_revafter = config.getboolean(strsec, 'ReverseAfter', fallback=0)
                            self.intervals.append(RheoInterval(cur_type, AxID=cur_ax, OSR=cur_osr, namebase=cur_name, amplitude=cur_amp, 
                                                               duration=cur_dur, steptime=cur_stept, rectime=cur_rect, twoways=cur_revafter, reptimes=cur_reptimes, namesuffix=cur_namesuff))

                        else:
                            logging.error('unknown measure type ' + str(cur_type) + ' in section ' + str(strsec) +
                                          ': interval skipped, its expLog rows will have no data file')
            for cur_int in self.intervals[first_new:]:
                cur_int.proc_rep = repidx

class RheoInterval():
    """ Bundles rheo interval properties """

    def __init__(self, IntervalType=None, AxID=0, Active=1, OSR=None, naming_version=202606, **kwdict):
        self.type = IntervalType
        self.axID = AxID
        self.active = Active
        self.OSR = OSR
        self.naming_version = naming_version
        if (IntervalType == 'OSCILL_POS'):
            self._init_oscillPos(**kwdict)
        elif (IntervalType == 'OSCILL_FORCE'):
            self._init_oscillStress(**kwdict)
        elif (IntervalType == 'SWEEP_FREQ'):
            self._init_DFS(**kwdict)
        elif (IntervalType == 'SWEEP_STRAIN'):
            self._init_DSS(**kwdict)
        elif (IntervalType == 'SWEEP_STRESS'):
            self._init_StressSweep(**kwdict)
        elif (IntervalType == 'STEP_RATE'):
            self._init_stepRate(**kwdict)
        elif (IntervalType == 'SWEEP_RATE'):
            self._init_rateSweep(**kwdict)
        elif (IntervalType == 'STEP_POS'):
            self._init_stepPos(**kwdict)
        elif (IntervalType == 'STEP_FORCE'):
            self._init_stepForce(**kwdict)
        elif (IntervalType == 'CIRCLE_POS'):
            self._init_circlePos(**kwdict)
        else:
            raise ValueError('RheoInterval type ' + str(self.type) + ' not recognized')


    def _init_oscillPos(self, amplitude, period, offset, reptimes, namebase=None, filename=None, namesuffix=''):
        self.filename = filename
        if self.filename is not None:
            self.filename += namesuffix
        if filename is not None:
            self.namebase = filename
            self.name = filename
        else:
            self.namebase = namebase
            self.name = namebase
        if self.name is not None:
            self.name += namesuffix
        self.amplitude = amplitude
        self.period = period
        self.offset = offset
        self.reptimes = reptimes
        self.suffix = namesuffix
    def _init_circlePos(self, amplitude, period, offset, reptimes, phase=0.0, clockwise=False, namebase=None, filename=None, namesuffix=''):
        # amplitude: circle radius; phase: starting phase, as in Config_Rheo.ini
        self._init_oscillPos(amplitude, period, offset, reptimes, namebase=namebase, filename=filename, namesuffix=namesuffix)
        self.phase = phase
        self.clockwise = clockwise
    def _init_oscillStress(self, amplitude, period, reptimes, namebase=None, filename=None, namesuffix=''):
        self.filename = filename
        if self.filename is not None:
            self.filename += namesuffix
        if filename is not None:
            self.namebase = filename
            self.name = filename
        else:
            self.namebase = namebase
            self.name = namebase
        if self.name is not None:
            self.name += namesuffix
        self.amplitude = amplitude
        self.period = period
        self.reptimes = reptimes
        self.suffix = namesuffix
    def _init_DFS(self, namebase, amplitude, minfreq, maxfreq, ppd, sort, offset, reptimes, namesuffix=''):
        self.namebase = namebase
        self.amplitude = amplitude
        self.minfreq = minfreq
        self.maxfreq = maxfreq
        self.ppd = ppd
        self.numfreq = SweepPointCount(minfreq, maxfreq, ppd)
        self.sort = sort
        self.offset = offset
        self.reptimes = reptimes
        self.name = self.namebase
        self.suffix = namesuffix

    def _init_DSS(self, namebase, freq, minamp, maxamp, ppd, sort, offset, reptimes, namesuffix=''):
        self.namebase = namebase
        self.freq = freq
        self.minamp = minamp
        self.maxamp = maxamp
        self.ppd = ppd
        self.numamps = SweepPointCount(minamp, maxamp, ppd)
        self.sort = sort
        self.offset = offset
        self.reptimes = reptimes
        self.name = self.namebase
        self.suffix = namesuffix
        
    def _init_StressSweep(self, namebase, freq, minamp, maxamp, ppd, sort, reptimes, namesuffix=''):
        self.namebase = namebase
        self.freq = freq
        self.minamp = minamp
        self.maxamp = maxamp
        self.ppd = ppd
        self.numamps = SweepPointCount(minamp, maxamp, ppd)
        self.sort = sort
        self.reptimes = reptimes
        self.name = self.namebase
        self.suffix = namesuffix

    def _init_stepRate(self, rate, strain, twoways, offset, reptimes, namebase=None, filename=None, namesuffix=''):
        self.filename = filename
        if filename is not None:
            self.namebase = filename
            self.name = filename
        else:
            self.namebase = namebase
            self.name = namebase
        self.rate = rate
        self.strain = strain
        self.offset = offset
        self.twoways = twoways
        self.reptimes = reptimes
        self.suffix = namesuffix

    def _init_rateSweep(self, namebase, minrate, maxrate, ppd, sort, strain, runsperrate, twoways, offset, reptimes, namesuffix=''):
        self.namebase = namebase
        self.minrate = minrate
        self.maxrate = maxrate
        self.ppd = ppd
        self.numrates = SweepPointCount(minrate, maxrate, ppd)
        self.sort = sort
        self.runsperrate = runsperrate
        self.strain = strain
        self.offset = offset
        self.twoways = twoways
        self.reptimes = reptimes
        self.name = self.namebase
        self.suffix = namesuffix
        
    def _init_stepPos(self, amplitude, duration, twoways, offset, reptimes, namebase=None, filename=None, namesuffix=''):
        self.filename = filename
        if filename is not None:
            self.namebase = filename
            self.name = filename
        else:
            self.namebase = namebase
            self.name = namebase
        if self.name is not None:
            self.name += namesuffix
        self.amplitude = amplitude
        self.duration = duration
        self.offset = offset
        self.reptimes = reptimes
        self.twoways = twoways
        self.suffix = namesuffix
        
    def _init_stepForce(self, amplitude, duration, twoways, reptimes, steptime, rectime, namebase=None, filename=None, namesuffix=''):
        self.filename = filename
        if self.filename is not None:
            self.filename += namesuffix
        if filename is not None:
            self.namebase = filename
            self.name = filename
        else:
            self.namebase = namebase
            self.name = namebase
        if self.name is not None:
            self.name += namesuffix
        self.amplitude = amplitude
        self.duration = duration
        self.reptimes = reptimes
        self.twoways = twoways
        self.steptime = steptime
        self.recoverytime = rectime
        self.suffix = namesuffix
        
    def HasOSR(self):
        return self.OSR is not None

    def Copy(self):
        return copy.deepcopy(self)

    def __repr__(self):
        str_res = '<RheoInterval: ' + str(self.type) + ' (' + self.name + ')'
        return str_res + '>'
    
    def __str__(self):
        return '<RheoInterval: ' + self.ToString() + '>'
    
    def ToString(self):
        str_res = str(self.type) + ' (' + self.name + ') - '
        if (self.type == 'OSCILL_POS'):
            str_res += 'A=' + str(self.amplitude) + '; T=' + str(self.period)
        elif (self.type == 'OSCILL_FORCE'):
            str_res += 'A=' + str(self.amplitude) + '; T=' + str(self.period)
        elif (self.type == 'SWEEP_FREQ'):
            str_res += 'A=' + str(self.amplitude) + '; w=[' + str(self.minfreq) + ',' + str(self.maxfreq) + ']; ' + str(self.numfreq) + ' pts ' + str(self.sort)
        elif (self.type == 'SWEEP_STRAIN'):
            str_res += 'w=' + str(self.freq) + '; A=[' + str(self.minamp) + ',' + str(self.maxamp) + ']; ' + str(self.numamps) + ' pts ' + str(self.sort)
        elif (self.type == 'SWEEP_STRESS'):
            str_res += 'w=' + str(self.freq) + '; A=[' + str(self.minamp) + ',' + str(self.maxamp) + ']; ' + str(self.numamps) + ' pts ' + str(self.sort)
        elif (self.type == 'STEP_RATE'):
            str_res += 'v=' + str(self.rate) + '; totx=' + str(self.strain)
            if self.twoways:
                str_res += ' (a/r)'
        elif (self.type == 'SWEEP_RATE'):
            str_res += 'v=[' + str(self.minrate) + ',' + str(self.maxrate) + ']; ' + str(self.numrates) + ' pts ' + str(self.sort) + '; ' + str(self.runsperrate) + ' runs'
        elif (self.type == 'STEP_POS'):
            str_res += 'step=' + str(self.amplitude) + '; dur=' + str(self.duration)
        elif (self.type == 'STEP_FORCE'):
            str_res += 'F=' + str(self.amplitude) + '; dur=' + str(self.duration)
        elif (self.type == 'CIRCLE_POS'):
            str_res += 'R=' + str(self.amplitude) + '; T=' + str(self.period) + ('; CW' if self.clockwise else '; CCW')
        str_res += '; off=' + str(getattr(self, 'offset', None)) + '; rep ' + str(self.reptimes) + 'x'
        if not self.active:
            str_res += '; DISABLED'
        return str_res

    def unpackIntervals(self, fext='.txt'):
        """Splits the interval into the single motions, in the order in which RheoDLS runs them, each with its data file.

        The names are those of the program:
        - sweeps run the maximum twice with ASCDESC, and the minimum once with DESCASC
        - self.suffix (_1, _2...: repeat of the whole protocol) is the last part of the name
        """
        res = []
        if (self.type == 'OSCILL_POS'):
            for j in range(self.reptimes):
                if self.reptimes > 1:
                    cur_name = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN) + self.suffix + fext
                else:
                    cur_name = self.namebase + self.suffix + fext
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_name, 
                                                amplitude=self.amplitude, period=self.period, offset=self.offset, reptimes=1))
        elif (self.type == 'CIRCLE_POS'):
            for j in range(self.reptimes):
                if self.reptimes > 1:
                    cur_name = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN) + self.suffix + fext
                else:
                    cur_name = self.namebase + self.suffix + fext
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_name,
                                                amplitude=self.amplitude, period=self.period, offset=self.offset, reptimes=1,
                                                phase=self.phase, clockwise=self.clockwise))
        elif (self.type == 'OSCILL_FORCE'):
            for j in range(self.reptimes):
                if self.reptimes > 1:
                    cur_name = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN) + self.suffix + fext
                else:
                    cur_name = self.namebase + self.suffix + fext
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_name,
                                                amplitude=self.amplitude, period=self.period, reptimes=1))
        elif (self.type == 'SWEEP_FREQ'):
            all_freq = BuildSweep(self.minfreq, self.maxfreq, self.ppd, self.sort, duplicate_return=(self.sort=='ASCDESC'))
            for j in range(self.reptimes):
                for i in range(len(all_freq)):
                    cur_freq = all_freq[i]
                    cur_period = 2*np.pi/cur_freq
                    res.append(RheoInterval('OSCILL_POS', self.axID, self.active, self.OSR, namebase=self.namebase, filename=self.namebase + '_' + str(i).zfill(RC_INTERVAL_IDLEN) + chr(j+97) + self.suffix + fext, amplitude=self.amplitude, period=cur_period, offset=self.offset, reptimes=1))
        elif (self.type == 'SWEEP_STRAIN'):
            cur_period = 2*np.pi/self.freq
            if self.sort=='DESCASC':
                duplicate_return=False
            else:
                duplicate_return=True
            all_amp = BuildSweep(self.minamp, self.maxamp, self.ppd, self.sort, duplicate_return=duplicate_return)
            logging.info('Unpacking strain sweep interval {0}: {1} amplitudes ({2} to {3}, {4} PPD, sorted {5}), repeated {6} times, duplicate_return={7}'.format(self.namebase, len(all_amp), self.minamp, self.maxamp, self.ppd, self.sort, self.reptimes, duplicate_return))
            for j in range(self.reptimes):
                for i in range(len(all_amp)):
                    cur_amp = all_amp[i]
                    res.append(RheoInterval('OSCILL_POS', self.axID, self.active, self.OSR, namebase=self.namebase, filename=self.namebase + '_' + str(i).zfill(RC_INTERVAL_IDLEN) + chr(j+97) + self.suffix + fext, amplitude=cur_amp, period=cur_period, offset=self.offset, reptimes=1))
        elif (self.type == 'SWEEP_STRESS'):
            cur_period = 2*np.pi/self.freq
            all_amp = BuildSweep(self.minamp, self.maxamp, self.ppd, self.sort, duplicate_return=(self.sort=='ASCDESC'))
            for j in range(self.reptimes):
                for i in range(len(all_amp)):
                    cur_amp = all_amp[i]
                    res.append(RheoInterval('OSCILL_FORCE', self.axID, self.active, self.OSR, namebase=self.namebase, filename=self.namebase + '_' + str(i).zfill(RC_INTERVAL_IDLEN) + chr(j+97) + self.suffix + fext, amplitude=cur_amp, period=cur_period, reptimes=1))
        elif (self.type == 'STEP_RATE'):
            for j in range(self.reptimes):
                if (self.reptimes > 1):
                    cur_fname = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN)
                else:
                    cur_fname = self.namebase
                cur_fname_asc = cur_fname
                if self.twoways:
                    logging.debug('Splitting two ways STEP_RATE interval {0} in _{1} and _{2} ones'.format(self.namebase, RC_INTSUFFIX_POS, RC_INTSUFFIX_NEG))
                if self.twoways or self.naming_version >= 202606:
                    cur_fname_asc += '_'+RC_INTSUFFIX_POS
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=cur_fname, filename=cur_fname_asc+self.suffix+fext, rate=self.rate, strain=self.strain, 
                                        twoways=False, offset=self.offset, reptimes=1))
                if self.twoways:
                    res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=cur_fname, filename=cur_fname+'_'+RC_INTSUFFIX_NEG+self.suffix+fext, rate=self.rate, 
                                            strain=self.strain, twoways=False, offset=self.offset, reptimes=1))
        elif (self.type == 'STEP_POS'):
            for j in range(self.reptimes):
                if (self.reptimes > 1):
                    cur_fname = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN)
                else:
                    cur_fname = self.namebase
                cur_fname_asc = cur_fname
                if self.twoways or self.naming_version >= 202606:
                    cur_fname_asc += '_'+RC_INTSUFFIX_POS
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname_asc+self.suffix+fext, amplitude=self.amplitude, duration=self.duration, 
                                        twoways=False, offset=self.offset, reptimes=1))
                if self.twoways:
                    res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname+'_'+RC_INTSUFFIX_NEG+self.suffix+fext, amplitude=self.amplitude, 
                                            duration=self.duration, twoways=False, offset=self.offset, reptimes=1))
        elif (self.type == 'STEP_FORCE'):
            for j in range(self.reptimes):
                if (self.reptimes > 1):
                    cur_fname = self.namebase + '_' + str(j).zfill(RC_INTERVAL_REPLEN)
                else:
                    cur_fname = self.namebase
                cur_fname_asc = cur_fname
                if self.twoways or self.naming_version >= 202606:
                    cur_fname_asc += '_'+RC_INTSUFFIX_POS
                res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname_asc+self.suffix+fext, amplitude=self.amplitude, duration=self.duration, 
                                        steptime=self.steptime, rectime=self.recoverytime, twoways=False, reptimes=1))
                if self.twoways:
                    res.append(RheoInterval(self.type, self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname+'_'+RC_INTSUFFIX_NEG+self.suffix+fext, amplitude=self.amplitude, 
                                            duration=self.duration, steptime=self.steptime, rectime=self.recoverytime, twoways=False, reptimes=1))

        elif (self.type == 'SWEEP_RATE'):
            all_rates = BuildSweep(self.minrate, self.maxrate, self.ppd, self.sort, duplicate_return=(self.sort=='ASCDESC'))
            for j in range(self.reptimes):
                for i in range(len(all_rates)):
                    for k in range(self.runsperrate):
                        cur_fname = self.namebase + '_' + str(i).zfill(RC_INTERVAL_IDLEN) + chr(j+97)
                        if self.runsperrate > 1:
                             cur_fname += '_' + str(k).zfill(RC_INTERVAL_REPLEN)
                        if self.twoways:
                            res.append(RheoInterval('STEP_RATE', self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname+'_'+RC_INTSUFFIX_POS+self.suffix+fext, rate=all_rates[i], strain=self.strain, 
                                                    twoways=False, offset=self.offset, reptimes=1))
                            res.append(RheoInterval('STEP_RATE', self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname+'_'+RC_INTSUFFIX_NEG+self.suffix+fext, rate=all_rates[i], 
                                                    strain=self.strain, twoways=False, offset=self.offset, reptimes=1))
                        else:
                            if self.naming_version >= 202606:
                                cur_fname += '_'+RC_INTSUFFIX_POS
                            res.append(RheoInterval('STEP_RATE', self.axID, self.active, self.OSR, namebase=self.namebase, filename=cur_fname+self.suffix+fext, rate=all_rates[i], strain=self.strain, 
                                                    twoways=False, offset=self.offset, reptimes=1))
        else:
            raise ValueError('RheoInterval type ' + str(self.type) + ' not recognized')
        return res