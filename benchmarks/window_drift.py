"""Synthetic benchmark: windowing before the Fourier analysis (FTrheo.Window) against drift and noise.

Signal (strain controlled, P points per period, N periods analyzed):
    x(t) = A sin(w t + phi)
    F(t) = Re(G x1 e^{iwt}) + I3 |F1| sin(3wt + phi3) + F_offset + drift(t) + noise
with |G| = 1, tan(delta) = 0.15, I3 = 0.1, phi and phi3 random in each realization.
Drift (in units of the stress amplitude |F1|), with r the drift per period:
    linear:      r * t / T
    exponential: total change r * N over the analyzed window, relaxing with time constant 0.3 N T
Noise: white, standard deviation sigma per sample (units of |F1|).
Methods: FTrheo with Window=None (rectangular, as before), 'blackmanharris', 'hann', 'auto'
(choice from the drift check of each realization), and, for reference, Window=None after
subtracting a linear fit from x and F ('detrend').

Output (in benchmarks/results): window_drift.csv with the RMS errors over the realizations,
window_drift_*.png figures, run_info.json.
Usage: python benchmarks/window_drift.py   (from the repository root)
"""
import json
import os
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import RSCpp  # noqa: E402
from RSCpp import FTrheo as ft  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
P = 50                       # points per period
T = 2.0                      # period [s]
G = np.exp(0.15j)            # |G| = 1, tan(delta) ~ 0.15
I3 = 0.1
OFFSET = 2.0                 # constant stress offset, in units of |F1|
REPS = 40
N_LIST = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64, 128]
R_LIST = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]      # drift per period / |F1|
SIGMA_LIST = [0, 0.01, 0.1, 0.3, 1.0]                       # noise per sample / |F1|
METHODS = ['none', 'blackmanharris', 'hann', 'auto', 'detrend']
FIXED = ['none', 'hann', 'blackmanharris']   # strategies among which 'auto' chooses
DRIFTS = ['linear', 'exponential']


def signals(N, r, sigma, drift, rng):
    n = np.arange(N * P + 1)              # FTrheo with StartTime=0 analyzes samples 1 ... N*P
    t_ms = n * (1000.0 * T / P)           # exact multiples of the sampling interval
    t = t_ms / 1000
    phi, phi3 = rng.uniform(0, 2 * np.pi, 2)
    x1 = np.exp(1j * phi)                 # |x1| = 1
    x = np.real(x1 * np.exp(2j * np.pi * t / T))
    F1 = G * x1
    F = np.real(F1 * np.exp(2j * np.pi * t / T)) + I3 * np.real(abs(F1) * np.exp(1j * phi3) * np.exp(6j * np.pi * t / T))
    F = F + OFFSET
    if drift == 'linear':
        F = F + r * t / T
    else:
        tau = 0.3 * N * T
        F = F + r * N * (1 - np.exp(-t / tau)) / (1 - np.exp(-N * T / tau))
    if sigma > 0:
        F = F + sigma * rng.standard_normal(len(t))
    return t_ms, x, F


def analyze(t_ms, x, F, N, method):
    if method == 'detrend':
        n = np.arange(len(x))
        x = x - np.polyval(np.polyfit(n, x, 1), n)
        F = F - np.polyval(np.polyfit(n, F, 1), n)
        window = None
    else:
        window = None if method == 'none' else method
    Gest, opt = ft.FTrheo(t_ms, x, F, Period=T, StartTime=0, AnalyzePeriods=N, HigherHarmonics=4,
                          t_scale=1000.0, FreqRecord=P / T, Window=window)
    return Gest, abs(opt['Fn'][3]), opt['Window']


def run():
    rng = np.random.default_rng(12345)
    rows = []
    for drift in DRIFTS:
        for sigma in SIGMA_LIST:
            for r in R_LIST:
                if drift == 'exponential' and r == 0:
                    continue
                for N in N_LIST:
                    err = {m: [] for m in METHODS}
                    used = {m: [] for m in METHODS}
                    for _ in range(REPS):
                        t_ms, x, F = signals(N, r, sigma, drift, rng)
                        for m in METHODS:
                            Gest, i3, w = analyze(t_ms, x, F, N, m)
                            d = Gest / G - 1
                            err[m].append((abs(d), d.real, d.imag, i3 - I3))
                            used[m].append('none' if w is None else w)
                    for m in METHODS:
                        e = np.array(err[m])
                        row = {'drift': drift, 'sigma': sigma, 'r': r, 'N': N, 'method': m,
                               'window_applied': np.mean([u != 'none' for u in used[m]]),
                               'err_G': np.sqrt(np.mean(e[:, 0]**2)),
                               'err_Gp': np.sqrt(np.mean(e[:, 1]**2)),
                               'err_Gpp': np.sqrt(np.mean(e[:, 2]**2)),
                               'err_I3': np.sqrt(np.mean(e[:, 3]**2))}
                        for s in FIXED:    # fraction of realizations in which each strategy was used
                            row['used_' + s] = np.mean([u == s for u in used[m]])
                        rows.append(row)
    return pd.DataFrame(rows)


STYLE = {'none': dict(ls='-', marker='o', label='no window'),
         'blackmanharris': dict(ls='-', marker='s', label='Blackman-Harris'),
         'hann': dict(ls=':', marker='^', label='Hann'),
         'auto': dict(ls='', marker='x', label="'auto'"),
         'detrend': dict(ls='--', marker='', label='linear detrend (ref.)')}


def fig_auto(df, drift='linear', name='window_auto_map.png'):
    """Error of 'auto' relative to the best fixed strategy (none, Hann, Blackman-Harris), and its choice."""
    Ns = [2, 4, 8, 32, 128]
    rs = R_LIST
    fig, axes = plt.subplots(1, len(Ns), figsize=(18, 3.9), sharey=True)
    letters = {'none': 'n', 'hann': 'H', 'blackmanharris': 'B'}
    for ax, N in zip(axes, Ns):
        ratio = np.full((len(SIGMA_LIST), len(rs)), np.nan)
        for i, sigma in enumerate(SIGMA_LIST):
            for j, r in enumerate(rs):
                a = df[(df.drift == drift) & (df.sigma == sigma) & (df.r == r) & (df.N == N)].set_index('method')
                if len(a) == 0:
                    continue
                best = min(a.loc[s, 'err_G'] for s in FIXED if s == 'none' or a.loc[s, 'window_applied'] > 0)
                ratio[i, j] = (a.loc['auto', 'err_G'] + 1e-9) / (best + 1e-9)
                choice = ''.join('{0}{1:.0f}'.format(letters[s], 10 * a.loc['auto', 'used_' + s]) if a.loc['auto', 'used_' + s] >= 0.05 else ''
                                 for s in FIXED)
                ax.text(j, i, '{0:.2f}\n{1}'.format(ratio[i, j], choice), ha='center', va='center', fontsize=5.5)
        im = ax.imshow(ratio, origin='lower', cmap='Reds', vmin=1, vmax=2, aspect='auto')
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels(['{0:g}'.format(r) for r in rs], rotation=45, fontsize=7)
        ax.set_yticks(range(len(SIGMA_LIST)))
        ax.set_yticklabels(['{0:g}'.format(s) for s in SIGMA_LIST])
        ax.set_xlabel('drift per period / stress amplitude')
        ax.set_title('N = {0} periods'.format(N))
    axes[0].set_ylabel('noise per sample / stress amplitude')
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label("error of 'auto' / error of the best fixed choice")
    fig.suptitle("Window='auto' ({0} drift): error relative to the best of no window, Hann, Blackman-Harris for that case. "
                 'Second line: choices in tenths of the realizations (n: no window, H: Hann, B: Blackman-Harris)'.format(drift), fontsize=8.5)
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches='tight')
    plt.close(fig)


def fig_drift_only(df):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
    colors = {1e-3: 'C0', 1e-2: 'C1', 1e-1: 'C3'}
    for j, drift in enumerate(DRIFTS):
        for i, (metric, label) in enumerate([('err_G', r'RMS $|\Delta G^*|/|G^*|$'), ('err_I3', r'RMS error on $|\sigma_3/\sigma_1|$')]):
            ax = axes[i, j]
            for r, c in colors.items():
                for m in METHODS:
                    s = df[(df.drift == drift) & (df.sigma == 0) & (df.r == r) & (df.method == m)]
                    st = dict(STYLE[m])
                    st['label'] = '{0}, r={1:g}'.format(st['label'], r) if i == 0 and j == 0 else None
                    ax.loglog(s.N, np.maximum(s[metric], 1e-12), color=c, ms=4, **st)
            if i == 0:
                ax.set_title('{0} drift, no noise'.format(drift))
                for r, c in colors.items():
                    ax.axhline(r / np.pi, color=c, lw=0.6, alpha=0.5)
            ax.set_ylabel(label)
            ax.set_ylim(1e-12, 1)
            ax.axvspan(0.8, 3.5, color='0.9', zorder=0)
        axes[1, j].set_xlabel('periods analyzed N')
    axes[0, 0].legend(fontsize=6.5, ncol=1, loc='lower left')
    fig.suptitle('Drift only. r = drift per period / stress amplitude. Thin lines: r/pi. '
                 'Grey: N <= 3, Blackman-Harris not applied', fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'window_drift_vs_N.png'), dpi=130)
    plt.close(fig)


def fig_noise_only(df):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, sigma in enumerate([0.01, 0.1, 1.0]):
        c = 'C{0}'.format(k)
        for m in ['none', 'blackmanharris', 'hann']:
            s = df[(df.drift == 'linear') & (df.sigma == sigma) & (df.r == 0) & (df.method == m)]
            st = dict(STYLE[m])
            st['label'] = '{0}, sigma={1:g}'.format(st['label'], sigma)
            ax[0].loglog(s.N, s.err_G, color=c, ms=4, **st)
        a = df[(df.drift == 'linear') & (df.sigma == sigma) & (df.r == 0)]
        ratio = a[a.method == 'blackmanharris'].err_G.values / a[a.method == 'none'].err_G.values
        ax[1].semilogx(a[a.method == 'none'].N, ratio, 'o-', color=c, label='sigma={0:g}'.format(sigma))
    ax[1].axhline(np.sqrt(2.0), color='k', lw=0.7, ls='--')
    ax[1].text(1.2, 1.44, r'$\sqrt{ENBW}$ = 1.42', fontsize=8)
    ax[0].set_xlabel('periods analyzed N')
    ax[0].set_ylabel(r'RMS $|\Delta G^*|/|G^*|$')
    ax[0].legend(fontsize=6.5)
    ax[0].set_title('Noise only (P = {0} points per period)'.format(P))
    ax[1].set_xlabel('periods analyzed N')
    ax[1].set_ylabel('error with Blackman-Harris / error without window')
    ax[1].legend(fontsize=7)
    ax[1].set_title('Noise penalty of the window')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'window_noise_vs_N.png'), dpi=130)
    plt.close(fig)


def fig_maps(df, metric='err_G', drift='linear', name='window_gain_map.png'):
    Ns = [4, 8, 32, 128]
    rs = [r for r in R_LIST if r > 0]
    fig, axes = plt.subplots(1, len(Ns), figsize=(15, 3.8), sharey=True)
    for ax, N in zip(axes, Ns):
        gain = np.full((len(SIGMA_LIST), len(rs)), np.nan)
        for i, sigma in enumerate(SIGMA_LIST):
            for j, r in enumerate(rs):
                a = df[(df.drift == drift) & (df.sigma == sigma) & (df.r == r) & (df.N == N)].set_index('method')[metric]
                gain[i, j] = a['none'] / max(a['blackmanharris'], 1e-15)
        im = ax.imshow(np.log10(gain), origin='lower', cmap='RdBu', vmin=-3, vmax=3, aspect='auto')
        for i in range(len(SIGMA_LIST)):
            for j in range(len(rs)):
                g = gain[i, j]
                ax.text(j, i, '{0:.2g}'.format(g) if g < 100 else '{0:.0e}'.format(g).replace('e+0', 'e'),
                        ha='center', va='center', fontsize=6.5)
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels(['{0:g}'.format(r) for r in rs], rotation=45, fontsize=7)
        ax.set_yticks(range(len(SIGMA_LIST)))
        ax.set_yticklabels(['{0:g}'.format(s) for s in SIGMA_LIST])
        ax.set_xlabel('drift per period / stress amplitude')
        ax.set_title('N = {0} periods'.format(N))
    axes[0].set_ylabel('noise per sample / stress amplitude')
    cb = fig.colorbar(im, ax=axes, shrink=0.8)
    cb.set_label('log10(error without window / error with Blackman-Harris)')
    fig.suptitle('Gain of the Blackman-Harris window on {0} ({1} drift, P={2} points per period). '
                 'Blue: window better; red: worse'.format('G*' if metric == 'err_G' else '|sigma3/sigma1|', drift, P), fontsize=9)
    fig.savefig(os.path.join(OUT, name), dpi=130, bbox_inches='tight')
    plt.close(fig)


def git_commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.run(['git', '-C', root, 'log', '-1', '--format=%h %ad %s', '--date=short'],
                              capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return str(e)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', default=OUT, help='output folder (default: benchmarks/results)')
    OUT = parser.parse_args().out
    os.makedirs(OUT, exist_ok=True)
    warnings.simplefilter('ignore', ft.WindowWarning)
    t0 = time.time()
    df = run()
    df.to_csv(os.path.join(OUT, 'window_drift.csv'), index=False, float_format='%.4g')
    fig_drift_only(df)
    fig_noise_only(df)
    fig_maps(df)
    fig_maps(df, drift='exponential', name='window_gain_map_exponential.png')
    fig_maps(df, metric='err_I3', name='window_gain_map_I3.png')
    fig_auto(df)
    fig_auto(df, drift='exponential', name='window_auto_map_exponential.png')
    info = {'date': time.strftime('%Y-%m-%dT%H:%M:%S'), 'host': platform.node(), 'python': sys.version,
            'RSCpp': RSCpp.__version__, 'commit': git_commit(), 'numpy': np.__version__,
            'parameters': {'P': P, 'T': T, 'G': [G.real, G.imag], 'I3': I3, 'offset': OFFSET, 'reps': REPS,
                           'N': N_LIST, 'r': R_LIST, 'sigma': SIGMA_LIST, 'methods': METHODS},
            'runtime_s': round(time.time() - t0, 1)}
    with open(os.path.join(OUT, 'run_info.json'), 'w') as f:
        json.dump(info, f, indent=2)
    print('done in {0:.0f} s'.format(time.time() - t0))
