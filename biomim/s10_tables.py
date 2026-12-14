"""LaTeX table bodies and in-text number macros, generated from the result files (no hand transcription).

usage: python -I biomim/s10_tables.py   -> paper/numbers.tex, paper/tab_*.tex
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

P = Path('F:/icu-ppg/biomim/paper')
A0 = 0.25
R = pd.read_csv(bm.O / 'all_runs.csv')
R['tag'] = R.tag.fillna('')
T1 = pd.read_csv(bm.O / 'table_main.csv')
T2 = pd.read_csv(bm.O / 'table_frontend.csv')
T4 = pd.read_csv(bm.O / 'table_ensemble.csv')
C = pd.read_csv(bm.O / 'table_cohort.csv').set_index('split')
M = {}   # macros
NAME = {'snn': 'Spiking network', 'twin': 'Non-spiking twin', 'cnn': '1-D ResNet', 'classical': 'Beat-interval GBM'}
MODS = {'both': 'ECG + PPG', 'ecg': 'ECG', 'ppg': 'PPG'}
WORD = {'snn': 'snn', 'twin': 'twin', 'cnn': 'cnn', 'classical': 'gbm', 'both': 'Both', 'ecg': 'Ecg', 'ppg': 'Ppg'}


def ms(m, s, d=3):
    return f'{m:.{d}f} $\\pm$ {s:.{d}f}'


def en(v):
    return '--' if not np.isfinite(v) else (f'{v:.2f}' if v < 10 else f'{v:.1f}')


def intc(v):
    return f'{int(round(v)):,}'.replace(',', '{,}')


# ---- cohort
rows = []
for lab, key, f in [('Patients', 'subjects', intc), ('Patients contributing AF windows', 'subjects_with_AF_windows', intc),
                    ('Windows', 'windows', intc), ('AF windows', 'AF_windows', intc), ('SR windows', 'SR_windows', intc)]:
    rows.append(lab + ' & ' + ' & '.join(f(C.loc[s, key]) for s in ('train', 'val', 'test', 'all')) + r' \\')
rows.append('Age, median (IQR), years & ' + ' & '.join(f'{C.loc[s, "age_median"]:.0f} ({C.loc[s, "age_q1"]:.0f}--{C.loc[s, "age_q3"]:.0f})' for s in ('train', 'val', 'test', 'all')) + r' \\')
rows.append('Male, \\% & ' + ' & '.join(f'{C.loc[s, "male_pct"]:.1f}' for s in ('train', 'val', 'test', 'all')) + r' \\')
rows.append('Heart rate in AF windows, median, min$^{-1}$ & ' + ' & '.join(f'{C.loc[s, "hr_AF_median"]:.0f}' for s in ('train', 'val', 'test', 'all')) + r' \\')
rows.append('Heart rate in SR windows, median, min$^{-1}$ & ' + ' & '.join(f'{C.loc[s, "hr_SR_median"]:.0f}' for s in ('train', 'val', 'test', 'all')) + r' \\')
(P / 'tab_cohort.tex').write_text('\n'.join(rows))
M['nwin'], M['nsubj'] = intc(C.loc['all', 'windows']), intc(C.loc['all', 'subjects'])
M['nafwin'], M['nsrwin'] = intc(C.loc['all', 'AF_windows']), intc(C.loc['all', 'SR_windows'])
M['nafsubj'] = intc(C.loc['all', 'subjects_with_AF_windows'])
M['ntest'], M['ntestwin'] = intc(C.loc['test', 'subjects']), intc(C.loc['test', 'windows'])
M['ntrain'], M['nval'] = intc(C.loc['train', 'subjects']), intc(C.loc['val', 'subjects'])
M['afpct'] = f'{100 * C.loc["all", "AF_windows"] / C.loc["all", "windows"]:.1f}'

# ---- main table
rows = []
for mods in ('both', 'ecg', 'ppg'):
    rows.append(f'\\multicolumn{{8}}{{l}}{{\\emph{{{MODS[mods]}}}}} \\\\')
    for model in ('snn', 'twin', 'cnn', 'classical'):
        r = T1[(T1.mods == mods) & (T1.model == model)]
        if not len(r):
            continue
        r = r.iloc[0]
        e = T4[(T4.mods == mods) & (T4.model == model)].iloc[0]
        par = '22 features' if model == 'classical' and mods == 'both' else ('11 features' if model == 'classical' else intc(r.params))
        rows.append(f'{NAME[model]} & {ms(r.auroc, r.auroc_sd)} & {e.ens_auroc:.3f} ({e.lo:.3f}--{e.hi:.3f}) & {ms(r.auprc, r.auprc_sd)} & '
                    f'{ms(r.sens, r.sens_sd)} & {ms(r.spec, r.spec_sd)} & {ms(r.f1, r.f1_sd)} & {en(r.energy_uJ)} \\\\')
        w = WORD[model] + WORD[mods]
        M[w + 'Auroc'], M[w + 'AurocSd'] = f'{r.auroc:.3f}', f'{r.auroc_sd:.3f}'
        M[w + 'Ens'] = f'{e.ens_auroc:.3f}'
        M[w + 'EnsCi'] = f'{e.lo:.3f}--{e.hi:.3f}'
        M[w + 'Sens'], M[w + 'Spec'], M[w + 'Fone'], M[w + 'Auprc'] = f'{r.sens:.3f}', f'{r.spec:.3f}', f'{r.f1:.3f}', f'{r.auprc:.3f}'
        if np.isfinite(r.energy_uJ):
            M[w + 'Energy'] = en(r.energy_uJ)
        if 'd_snn_minus' in e and np.isfinite(e.d_snn_minus):
            M[w + 'Diff'] = f'{e.d_snn_minus:+.3f}'.replace('-', '$-$')
            M[w + 'DiffCi'] = f'{e.d_lo:+.3f} to {e.d_hi:+.3f}'.replace('-', '$-$')
        if model != 'classical':
            M[w + 'Params'] = intc(r.params)
    if mods != 'ppg':
        rows.append('\\midrule')
(P / 'tab_main.tex').write_text('\n'.join(rows))
for mods in ('ecg', 'ppg'):
    e = T4[T4.mods == f'both-minus-{mods}']
    if len(e):
        e = e.iloc[0]
        M['fusionMinus' + WORD[mods]] = f'{e.d_snn_minus:+.3f}'.replace('-', '$-$')
        M['fusionMinus' + WORD[mods] + 'Ci'] = f'{e.d_lo:+.3f} to {e.d_hi:+.3f}'.replace('-', '$-$')

g = lambda model, mods, col: float(T1[(T1.model == model) & (T1.mods == mods)][col].iloc[0])   # noqa: E731
for mods in ('both', 'ecg', 'ppg'):
    M['ratioCnn' + WORD[mods]] = f'{g("cnn", mods, "energy_uJ") / g("snn", mods, "energy_uJ"):.0f}'
    M['ratioTwin' + WORD[mods]] = f'{g("twin", mods, "energy_uJ") / g("snn", mods, "energy_uJ"):.0f}'
    M['events' + WORD[mods]] = intc(g('snn', mods, 'in_events'))
    M['spikes' + WORD[mods]] = intc(g('snn', mods, 'spikes'))
    M['synops' + WORD[mods]] = f'{g("snn", mods, "synops") / 1e6:.2f}'
M['eventsPerSec'] = f'{g("snn", "both", "in_events") / 30:.0f}'
M['eventFrac'] = f'{100 * g("snn", "both", "in_events") / 7500:.0f}'
M['cnnMacs'] = f'{g("cnn", "both", "macs") / 1e6:.1f}'
M['twinMacs'] = f'{g("twin", "both", "macs") / 1e6:.1f}'
M['deltamain'] = f'{A0:g}'

# ---- energy breakdown of the main spiking network (ECG + PPG), mean over seeds
mm = R[(R.model == 'snn') & (R.mods == 'both') & (R.front == 'raw_lc') & (R.alpha == A0) & (R.bin == 8) & (R.tag == '')]
W, K, T = (64, 64, 128, 128), 5, 468
ev = mm.in_events.mean()
sp = [mm[f'spikes_l{i}'].mean() for i in range(1, 5)]
Ts = [T // 2 ** i for i in range(4)]
fan = [K * W[1], K * W[2], K * W[3], 1]
rows = [f'Input events & {intc(ev)} & -- & {K * W[0]} & {ev * K * W[0] / 1e6:.3f} & {ev * K * W[0] * bm.E_AC * 1e6:.3f} \\\\']
tot_syn = ev * K * W[0]
for i in range(4):
    rate = sp[i] / (W[i] * Ts[i])
    rows.append(f'Layer {i + 1} spikes & {intc(sp[i])} & {100 * rate:.1f} & {fan[i]} & {sp[i] * fan[i] / 1e6:.3f} & {sp[i] * fan[i] * bm.E_AC * 1e6:.3f} \\\\')
    tot_syn += sp[i] * fan[i]
    M[f'rateL{"ABCD"[i]}'] = f'{100 * rate:.1f}'
leak = sum(c * t for c, t in zip(W, Ts))
rows.append(f'Leak updates (multiply--accumulate) & {intc(leak)} & -- & -- & -- & {leak * bm.E_MAC * 1e6:.3f} \\\\')
rows.append('\\midrule')
rows.append(f'Total & & & & {tot_syn / 1e6:.3f} & {(tot_syn * bm.E_AC + leak * bm.E_MAC) * 1e6:.3f} \\\\')
(P / 'tab_energy.tex').write_text('\n'.join(rows))
M['inputShare'] = f'{100 * ev * K * W[0] * bm.E_AC / (tot_syn * bm.E_AC + leak * bm.E_MAC):.0f}'
M['totalSpikes'] = intc(sum(sp))
M['meanRate'] = f'{100 * sum(sp) / sum(c * t for c, t in zip(W, Ts)):.1f}'

# ---- front ends
FN = {'raw_lc': 'Broadband ON/OFF events (proposed)', 'fb_env': 'Filterbank, envelope events', 'fb_lc': 'Filterbank, band events',
      'fb_rate': 'Filterbank, analogue band drive'}
rows = []
for f in ('raw_lc', 'fb_env', 'fb_lc', 'fb_rate'):
    r = T2[T2.front == f]
    if not len(r):
        continue
    r = r.iloc[0]
    lines = 4 if f == 'raw_lc' else (16 if f == 'fb_rate' else 32)
    evs = '--' if f == 'fb_rate' else intc(r.in_events)
    dl = '--' if f == 'fb_rate' else f'{r.alpha:g}'
    rows.append(f'{FN[f]} & {lines} & {dl} & {evs} & {intc(r.spikes)} & {ms(r.auroc, r.auroc_sd)} & {ms(r.auprc, r.auprc_sd)} & {ms(r.f1, r.f1_sd)} & {en(r.energy_uJ)} \\\\')
    k = {'raw_lc': 'frRaw', 'fb_env': 'frEnv', 'fb_lc': 'frBand', 'fb_rate': 'frDrive'}[f]
    M[k + 'Auroc'], M[k + 'Energy'] = f'{r.auroc:.3f}', en(r.energy_uJ)
    if f != 'fb_rate':
        M[k + 'Events'] = intc(r.in_events)
(P / 'tab_front.tex').write_text('\n'.join(rows))

# ---- sweeps / ablations (seed 0, ECG + PPG)
S = R[(R.model == 'snn') & (R.mods == 'both') & (R.front == 'raw_lc') & (R.seed == 0)]
rows = []


def srow(label, r, key=None):
    rows.append(f'{label} & {intc(r.in_events)} & {intc(r.spikes)} & {r.auroc:.3f} ({r.auroc_lo:.3f}--{r.auroc_hi:.3f}) & {r.f1:.3f} & {en(r.energy_uJ)} \\\\')
    if key:
        M[key + 'Auroc'], M[key + 'Energy'], M[key + 'Events'] = f'{r.auroc:.3f}', en(r.energy_uJ), intc(r.in_events)


base = S[(S.alpha == A0) & (S.bin == 8) & (S.tag == '')]
if len(base):
    srow(f'Reference: $\\delta = {A0:g}$, $\\Delta t = 64$ ms, $K = 5$', base.iloc[0], 'ref')
rows.append('\\midrule')
for al in (0.1, 0.5, 1.0, 2.0):
    r = S[(S.alpha == al) & (S.bin == 8) & (S.tag == '')]
    if len(r):
        srow(f'Threshold $\\delta = {al:g}$', r.iloc[0], 'delta' + {0.1: 'A', 0.5: 'B', 1.0: 'C', 2.0: 'D'}[al])
rows.append('\\midrule')
for b in (4, 16):
    r = S[(S.alpha == A0) & (S.bin == b) & (S.tag == '')]
    if len(r):
        srow(f'Bin width $\\Delta t = {b * 8}$ ms', r.iloc[0], 'bin' + {4: 'A', 16: 'B'}[b])
for tag, lab, key in (('_k3', 'Delays per connection $K = 3$', 'kThree'), ('_k1', 'No delay lines ($K = 1$)', 'kOne'),
                      ('_lam0', 'No sparsity term', 'noSparse'), ('_nomd', 'No modality dropout', 'noMd')):
    r = S[(S.alpha == A0) & (S.bin == 8) & (S.tag == tag)]
    if len(r):
        srow(lab, r.iloc[0], key)
(P / 'tab_sweep.tex').write_text('\n'.join(rows))

# ---- robustness
lev = ['20', '10', '0', '-10', 'lost']
base = (R.alpha == A0) & (R.bin == 8) & R.front.isin(['raw_lc', 'raw'])
rows = []
for model, mods, tag, lab in (('snn', 'both', '', 'Spiking, ECG + PPG'), ('snn', 'both', '_nomd', 'Spiking, ECG + PPG, no modality dropout'),
                              ('twin', 'both', '', 'Twin, ECG + PPG'), ('cnn', 'both', '', '1-D ResNet, ECG + PPG'),
                              ('cnn', 'both', '_nomd', '1-D ResNet, ECG + PPG, no modality dropout'),
                              ('snn', 'ecg', '', 'Spiking, ECG only'), ('snn', 'ppg', '', 'Spiking, PPG only')):
    m = R[base & (R.model == model) & (R.mods == mods) & (R.tag == tag)]
    if not len(m) or 'rob_ppg_20' not in m.columns:
        continue
    cells = [f'{m.auroc.mean():.3f}']
    for mod in ('ppg', 'ecg'):
        for l in lev:
            c = f'rob_{mod}_{l}'
            v = m[c].mean() if c in m else np.nan
            cells.append('--' if not np.isfinite(v) else f'{v:.3f}')
            if np.isfinite(v):
                key = 'rob' + {'snn': 'Snn', 'twin': 'Twin', 'cnn': 'Cnn'}[model] + WORD[mods] + ('Nomd' if tag else '') + WORD[mod] + \
                      {'20': 'Twenty', '10': 'Ten', '0': 'Zero', '-10': 'MinusTen', 'lost': 'Lost'}[l]
                M[key] = f'{v:.3f}'
    rows.append(f'{lab} & ' + ' & '.join(cells) + ' \\\\')
(P / 'tab_robust.tex').write_text('\n'.join(rows))

# sensitivity / specificity of the fused spiking network when one sensor is lost
m = R[base & (R.model == 'snn') & (R.mods == 'both') & (R.tag == '')]
for mod in ('ppg', 'ecg'):
    for q in ('sens', 'spec'):
        c = f'rob{q}_{mod}_lost'
        if c in m and m[c].notna().any():
            M[f'lost{WORD[mod]}{q.capitalize()}'] = f'{m[c].mean():.3f}'

# input events per window of the fused spiking network under noise
for mod in ('ppg', 'ecg'):
    for l, w in (('20', 'Twenty'), ('10', 'Ten'), ('0', 'Zero'), ('-10', 'MinusTen')):
        c = f'robev_{mod}_{l}'
        if c in m and m[c].notna().any():
            M[f'noiseEvents{WORD[mod]}{w}'] = intc(m[c].mean())

ex = json.load(open(bm.O / 'runs' / f'snn_raw_lc_both_a{A0}_b8_s0' / 'metrics.json'))
M['nepochs'] = str(ex['args']['epochs'])
M['paramsnn'] = M.get('snnBothParams', '')
M['paramcnn'] = M.get('cnnBothParams', '')
(P / 'numbers.tex').write_text('\n'.join(f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in sorted(M.items())) + '\n')
print(len(M), 'macros')
for k, v in sorted(M.items()):
    print(f'  {k} = {v}')
