import os
import bisect
import logging
import numpy as np
import matplotlib.pyplot as plt

from RSCpp import FTrheo as ft
from RSCpp import IOfuncs as iof
from RSCpp import SharedFunctions as sf

# Columns of axis 0 and 1 (position, force) in the current file format:
#   #  TIME  FPOS(0)  SF(0)  FPOS(1)  SF(1)  AIN(0)
# proc_file looks them up by name in the file header (see IOfuncs.ResolveColumns)
COLS_AX0 = (2, 3)
COLS_AX1 = (4, 5)

# Columns of the array returned by proc_files for anal_type 'FT' and 'OSR'
FT_RESULT_COLUMNS = ['StartedOn', 'Amplitude', 'Period', 'Offset', 'F_amp', 'F_phase', 'x_amp', 'x_phase',
                     'G_abs', 'G_phase', 'G_real', 'G_imag', 'F0', 'OSR_Period', 'OSR_Amp']

def add_default_params(params):
    """Fill missing analysis parameters with their defaults (in place) and return the dict.

    F_scale :  signed factor converting force readings into stress (or force) units:
               stress = (reading - F_offset) * F_scale.
               None (default) leaves readings in raw units. FT and OSR results then follow the
               legacy convention G = -F/x, because the force reading is opposite to the stress.
               When F_scale is given, G = stress/strain with no extra sign: use a negative
               F_scale if the reading is opposite to the stress.
    x_scale :  factor converting positions into strain units: strain = (position - x_offset) * x_scale
    F_offset, x_offset, F_units, x_units : see above (units are used for labels only)
    Window :   window for the FT and OSR analyses (see FTrheo.FTrheo): None (default, no window),
               'auto' (chosen from a drift check), or a window name such as 'blackmanharris'
    """
    if params is None:
        params = {}
    params.setdefault('Window', ft.WINDOW_DEFAULT)
    params.setdefault('F_scale', None)
    params.setdefault('x_scale', 1.0)
    params.setdefault('F_offset', 0.0)
    params.setdefault('x_offset', 0.0)
    params.setdefault('F_units', 'N')
    params.setdefault('x_units', 'mm')
    return params

def _force_scale(anal_params):
    return 1.0 if anal_params['F_scale'] is None else anal_params['F_scale']

def proc_file(fpath, explog_data, rep_len=None, anal_type='read', anal_params=None, usecols=None, decimate=0):
    """Analyze one data file, using its row in the expLog table.

    usecols : columns to read (see IOfuncs.ResolveColumns). If None, time, position and force
              of the axis of the step (for OSR: of the orthogonal axis).
              Circles (axis 2): only axis 0 is read, pass usecols to choose.
    anal_params : dict of parameters (see add_default_params), completed in place with defaults.
              When called by proc_files the same dict is shared by all files of one call.
    """
    logging.debug('Now processing file ' + fpath)
    find_params = iof.find_file_params(fpath, explog_data, rep_len=rep_len)
    if find_params is not None:
        if anal_type=='count':
            return 1
        anal_params = add_default_params(anal_params)
        if usecols is None:
            cur_axis = int(find_params['Axis'])
            if cur_axis not in (0, 1):
                logging.warning('File {0} is a step on axis {1}: only axis 0 is read. Pass usecols to choose the columns'.format(fpath, cur_axis))
                cur_axis = 0
            usecols = iof.ResolveColumns(fpath, 'auto', axis=cur_axis)
            osr_usecols = iof.ResolveColumns(fpath, 'auto', axis=1-cur_axis)
            logging.debug('Using file columns for AX{0}: {1} (OSR: {2})'.format(cur_axis, usecols, osr_usecols))
        else:
            osr_usecols = usecols
            logging.debug('Using user-defined file columns: {0}'.format(usecols))
        if anal_type in ['read', 'plot', 'flowcurve', 'avgperiod']:
            t, strain, stress = iof.ReadRheoData(fpath, usecols=usecols, unpack=True, decimate=decimate)
            if t is None:
                return None
            strain = (strain - anal_params['x_offset']) * anal_params['x_scale']
            stress = (stress - anal_params['F_offset']) * _force_scale(anal_params)
            if 'print_fnames' in anal_params:
                if anal_params['print_fnames']:
                    print(os.path.basename(fpath))
        if anal_type=='read':
            return t, strain, stress
        elif anal_type=='plot':
            ax = anal_params['ax']
            t_plot, strain_plot, stress_plot = t, strain, stress
            if 'plot_slice' in anal_params:
                if anal_params['plot_slice'] is not None:
                    slc = slice(*anal_params['plot_slice'])
                    t_plot, strain_plot, stress_plot = t[slc], strain[slc], stress[slc]
            if anal_params['plot_type'] == 'time':
                if 'global_time' in anal_params:
                    if anal_params['global_time'] == 'auto':
                        anal_params['global_time'] = t[0]
                    t_off = anal_params['global_time']
                else:
                    t_off = t[0]
                if t_plot is not None and strain_plot is not None and stress_plot is not None:
                    plot_data = [(t_plot-t_off)/1000-anal_params['t0'], strain_plot, stress_plot]
                    ax[0].plot(plot_data[0], plot_data[1], anal_params['fmt'])
                    ax[1].plot(plot_data[0], plot_data[2], anal_params['fmt'])
                else:
                    logging.warning('Error plotting content of file ' + fpath)
                    plot_data = None
                return plot_data
            elif anal_params['plot_type'] == 'stressstrain':
                if 'stress_corr_spl' in anal_params:
                    stress_plot = stress_plot - anal_params['stress_corr_spl'](strain_plot)
                if 'strain_off' in anal_params:
                    if anal_params['strain_off'] == 'first':
                        strain_plot = strain_plot - strain[0]
                    else:
                        strain_plot = strain_plot - anal_params['strain_off']
                if 'strain_abs' in anal_params:
                    if anal_params['strain_abs']:
                        strain_plot = np.abs(strain_plot)
                if 'stress_abs' in anal_params:
                    if anal_params['stress_abs']:
                        stress_plot = np.abs(stress_plot)
                ax.plot(strain_plot, stress_plot, anal_params['fmt'])
                return [strain_plot, stress_plot]
            elif anal_params['plot_type'] == 'stressrelax':
                ax.plot((t_plot-t[0])/1000-anal_params['t0'], stress_plot, anal_params['fmt'])
                return [(t_plot-t[0])/1000-anal_params['t0'], stress_plot]
        elif anal_type == 'avgperiod':
            start_idx = anal_params.get('StartIdx', 0)
            end_idx = anal_params.get('EndIdx', 0)
            period_idx = anal_params['PeriodIdx']
            avg_res = np.empty((period_idx, 3), dtype=float)
            avg_res[:,0] = (t[start_idx:start_idx+period_idx]-t[0])/1000
            for i in range(avg_res.shape[0]):
                avg_res[i,1] = np.mean(strain[start_idx+i:len(t)-end_idx:period_idx])
                avg_res[i,2] = np.mean(stress[start_idx+i:len(t)-end_idx:period_idx])
            return avg_res
        elif anal_type in ['FT', 'OSR']:
            # nperiods and Tres_Nint are computed per file and never written back into anal_params
            nperiods = anal_params.get('nperiods')
            tres_nint = anal_params.get('Tres_Nint', 1)
            scale_kw = {'F_scale': _force_scale(anal_params), 'x_scale': anal_params['x_scale'],
                        'F_units': anal_params['F_units'], 'x_units': anal_params['x_units'],
                        'Window': anal_params['Window']}
            OSR_period, ORS_amp = None, None
            if 'OSRparams' in anal_params:
                if anal_params['OSRparams'] is not None:
                    OSR_period = anal_params['OSRparams']['Period']
                    ORS_amp = anal_params['OSRparams']['Amp']
                    logging.debug('OSR period ({0:.2f}) and amplitude ({1:.3f}) read from analysis parameters'.format(OSR_period, ORS_amp))
            tres_res = None
            if anal_type=='FT':
                logging.debug('FT analysis')
                OSR_period, ORS_amp = np.nan, np.nan
                int_duration = float(find_params['Duration'])
                int_period = float(find_params['Period'])
                if nperiods is None:
                    nperiods = int(int_duration/int_period - 2)
                G, opt = ft.FTanalysisRheology(fpath, Period=int_period, AnalyzePeriods=nperiods,
                                             FreqRecord=None, usecols=usecols, **scale_kw)
                if 'Tres_Step' in anal_params:
                    tres_res = ft.CalcTimeDependentModuli(fpath, Period=int_period, StepTime=anal_params['Tres_Step'],
                                                      AnalyzePeriods=tres_nint, Duration=int_duration, usecols=usecols, **scale_kw)

            else:
                logging.debug('OSR analysis on columns {0}'.format(osr_usecols))
                t = iof.ReadRheoData(fpath, usecols=osr_usecols[0], unpack=True)
                int_duration = (t[-1]-t[0])/1000
                if OSR_period is not None:
                    if nperiods is None:
                        nperiods = int(int_duration/OSR_period - 2)
                        logging.debug('Number of periods automatically set to {0}'.format(nperiods))
                    else:
                        logging.debug('Number of periods manually set to {0} (OSR period: {1:.1f}ms)'.format(nperiods, OSR_period))
                    G, opt = ft.FTanalysisRheology(fpath, Period=OSR_period, AnalyzePeriods=nperiods,
                                                 FreqRecord=None, usecols=osr_usecols, **scale_kw)
                    if 'Tres_Step' in anal_params:
                        tres_res = ft.CalcTimeDependentModuli(fpath, Period=OSR_period, StepTime=anal_params['Tres_Step'],
                                                           AnalyzePeriods=tres_nint, Duration=int_duration, usecols=osr_usecols, **scale_kw)
                else:
                    logging.warning('OSR_period needed for analysis of file ' + fpath)
                    opt = None
            if tres_res is not None:
                tres_fpath = sf.AddSuffixToPath(fpath, '_tres' + anal_type)
                G_units = anal_params['F_units'] + '/' + anal_params['x_units']
                np.savetxt(tres_fpath, tres_res, delimiter='\t', header='t[s]\tGp[{0}]\tGs[{0}]'.format(G_units))
            if opt is not None:
                opt['OSR_Amp'] = ORS_amp
                opt['OSR_Period'] = OSR_period
                opt['Type'] = int(find_params['Type'])
                opt['StrainControlled'] = (int(find_params['StrainControlled']) == 1)
                if opt['StrainControlled']:
                    opt['Amplitude'] = float(find_params['Displacement'])
                else:
                    opt['Amplitude'] = float(find_params['Force'])
                opt['Period'] = float(find_params['Period'])
                opt['Offset'] = float(find_params['Offset'])
                opt['StartedOn'] = float(find_params['StartedOn'])
            return opt
        elif anal_type=='flowcurve':
            d_range = anal_params['displ_range']
            min_idx = bisect.bisect(np.abs(strain-strain[0]), d_range[0])
            max_idx = bisect.bisect(np.abs(strain-strain[0]), d_range[1])
            if max_idx <= min_idx:
                raise ValueError('Error bisecting strain list (start: {0}, end: {1}) with displacement range {2}'.format(strain[0], strain[-1], d_range))
            else:
                return float(find_params['Speed']), np.mean(stress[min_idx:max_idx])
    else:
        logging.warning('proc_file procedure failed on file {0}: no parameters found'.format(fpath))
        if anal_type=='count':
            return 0
        else:
            return None

def proc_files(fpath_list, explog_data, filter_type=None, exclude_type=None, filter_axis=None, filter_name=None, rep_len=None, max_num=None, usecols=None, decimate=0, anal_type='count', anal_params=None):
    """Run proc_file on each file of fpath_list that passes the filters.

    anal_params is copied: the caller's dict is not modified.
    For anal_type 'FT' and 'OSR', returns an array with one row per file and the columns
    listed in FT_RESULT_COLUMNS (G = complex modulus, sign convention in add_default_params).
    """
    res = []
    anal_params = add_default_params(dict(anal_params or {}))
    if anal_type=='plot':
        cycle_num = int(proc_files(fpath_list, explog_data, filter_type=filter_type, exclude_type=exclude_type, filter_axis=filter_axis, filter_name=filter_name,
                                   rep_len=rep_len, anal_type='count', max_num=max_num, usecols=usecols))
        if cycle_num<=0:
            cycle_num=1
        if 'plot_type' not in anal_params:
            anal_params['plot_type'] = 'time'
        if 't0' not in anal_params:
            anal_params['t0'] = 0.0
        if 'fmt' not in anal_params:
            anal_params['fmt'] = '-'
        fig, ax = plt.subplots()
        ax.set_prop_cycle(color=plt.cm.cool(np.linspace(0,1,cycle_num)))
        if anal_params['plot_type'] == 'time':
            ax2 = ax.twinx()
            ax2.set_prop_cycle(color=plt.cm.summer(np.linspace(0,1,cycle_num)))
            ax.set_xlabel('time [s]')
            ax.set_ylabel('strain [{0}]'.format(anal_params['x_units']))
            ax2.set_ylabel('stress [{0}]'.format(anal_params['F_units']))
            anal_params['ax'] = [ax, ax2]
        elif anal_params['plot_type'] == 'stressstrain':
            ax.set_xlabel('strain [{0}]'.format(anal_params['x_units']))
            ax.set_ylabel('stress [{0}]'.format(anal_params['F_units']))
            anal_params['ax'] = ax
        elif anal_params['plot_type'] == 'stressrelax':
            ax.set_xlabel('time [s]')
            ax.set_ylabel('stress [{0}]'.format(anal_params['F_units']))
            ax.set_xscale('log')
            anal_params['ax'] = ax
    for i in range(len(fpath_list)):
        cur_fname = fpath_list[i]
        if not cur_fname:
            logging.debug('Skipping row {0}/{1}: no data file associated'.format(i, len(fpath_list)))
            continue
        find_params = iof.find_file_params(cur_fname, explog_data, rep_len=rep_len)
        if find_params is None:
            logging.debug('Skipping file {0}/{1}: no match found in parameter table for filename "{2}" (namebase: {3})'.format(i, len(fpath_list), cur_fname, iof.find_namebase(cur_fname, rep_len=rep_len)))
        else:
            do_process = True
            if filter_type is not None:
                do_process = (int(find_params['Type']) == filter_type)
            if do_process and exclude_type is not None:
                do_process = (int(find_params['Type']) != exclude_type)
            if do_process and filter_axis is not None:
                do_process = (int(find_params['Axis']) == filter_axis)
            if do_process and filter_name is not None:
                do_process = (filter_name in find_params['Name'])
            if do_process:
                logging.debug('Processing file {0}/{1}, of type {2} (Name: {3}; fname: {4}). Analysis type: {5}'.format(i, len(fpath_list), find_params['Type'], find_params['Name'], cur_fname, anal_type))
                if anal_type=='OSR':
                    if 'OSRparam_list' in anal_params:
                        anal_params['OSRparams'] = anal_params['OSRparam_list'][i]
                        logging.debug('OSRparams extracted from list: {0}'.format(anal_params['OSRparams']))
                res.append(proc_file(fpath_list[i], explog_data, anal_type=anal_type, anal_params=anal_params, usecols=usecols, decimate=decimate, rep_len=rep_len))
                if max_num is not None:
                    if len(res) >= max_num:
                        logging.warning('[{0}/{1}] : reached limit ({2}) of files to be processed'.format(i, len(fpath_list), max_num))
                        break
            else:
                logging.debug('[{0}/{1}] : Skipping file {2} due to imposed filter (Type: {3}, Axis: {4}, Name: {5})'.format(i, len(fpath_list), cur_fname, find_params['Type'], find_params['Axis'], find_params['Name']))
    if anal_type=='plot':
        if 'return_data' in anal_params:
            if anal_params['return_data']:
                return res
        return fig
    elif anal_type=='count':
        return np.sum(res)
    elif anal_type=='avgperiod':
        if len(res) > 0:
            res_comb = np.empty((res[0].shape[0], 1+2*len(res)), dtype=float)
            res_comb[:,0] = res[0][:,0]
            for i in range(len(res)):
                res_comb[:,1+2*i] = res[i][:,1]
                res_comb[:,1+2*i+1] = res[i][:,2]
            return res_comb
        else:
            return None
    elif anal_type in ['FT', 'OSR']:
        G_sign = -1.0 if anal_params['F_scale'] is None else 1.0
        res_list = []
        for x in res:
            if x is None:
                res_list.append([np.nan]*len(FT_RESULT_COLUMNS))
            else:
                G = G_sign * x['F'] / x['x']
                res_list.append([x['StartedOn'],
                            x['Amplitude'],
                            x['Period'],
                            x['Offset'],
                            np.abs(x['F']),
                            np.angle(x['F']),
                            np.abs(x['x']),
                            np.angle(x['x']),
                            np.abs(G),
                            np.angle(G),
                            np.real(G),
                            np.imag(G),
                            x['F0'],
                            x['OSR_Period'],
                            x['OSR_Amp']])
        res_arr = np.asarray(res_list)
        return res_arr
    elif anal_type=='flowcurve':
        res_arr = np.asarray(res)
        return res_arr[:,0], res_arr[:,1]
    else:
        return res


def BatchProcess(explog, filter_type=None, exclude_type=None, filter_axis=None, filter_name=None, rep_len=None, max_num=None, usecols=None, decimate=0, anal_type='read', anal_params=None):
    fpath_list = list(explog['FilePath'])
    if len(fpath_list) > 0:
        return proc_files(fpath_list, explog, filter_type=filter_type, exclude_type=exclude_type, filter_axis=filter_axis, filter_name=filter_name, rep_len=rep_len, max_num=max_num, usecols=usecols, decimate=decimate, anal_type=anal_type, anal_params=anal_params)
