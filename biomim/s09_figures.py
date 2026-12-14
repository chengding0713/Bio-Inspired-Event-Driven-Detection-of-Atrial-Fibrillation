"""Manuscript figures -> biomim/paper/figures/*.pdf|png.

usage: python -I biomim/s09_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.metrics import roc_curve

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

A0 = 0.25
FIG = Path('F:/icu-ppg/biomim/paper/figures')
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'font.family': 'DejaVu Sans',
                     'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'legend.frameon': False, 'savefig.dpi': 300})
COL = {'snn': '#c0392b', 'twin': '#2471a3', 'cnn': '#566573', 'classical': '#b7950b'}
LAB = {'snn': 'Spiking network (proposed)', 'twin': 'Non-spiking twin', 'cnn': '1-D ResNet (raw waveform)', 'classical': 'Beat-interval features + GBM'}
MODS = {'both': 'ECG + PPG', 'ecg': 'ECG', 'ppg': 'PPG'}


def save(fig, name):
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight')
    plt.close(fig)


x, meta = bm.load_raw()
R = pd.read_csv(bm.O / 'all_runs.csv')
R['tag'] = R.tag.fillna('')
te = np.flatnonzero(meta.split.to_numpy() == 'test')
y = meta.y.to_numpy()[te]
main = f'snn_raw_lc_both_a{A0}_b8_s0'
is_main = (R.tag == '') & (((R.front.isin(['raw_lc', 'raw'])) & (R.alpha == A0) & (R.bin == 8)) | (R.model == 'classical'))


def fig_pipeline():
    """One SR and one AF window through the pipeline: signals, ON/OFF events, spikes of the four layers."""
    dev = 'cuda'
    c = torch.load(bm.O / 'cache' / f'raw_lc_a{A0}_b8_k8.pt')
    fe = bm.FrontEnd('raw_lc', ('ecg', 'ppg'), 8, A0, 8, dev)
    fe.sigma = c['sigma'].to(dev)
    net = bm.SpikingTCN(4).to(dev)
    net.load_state_dict(torch.load(bm.O / 'runs' / main / 'model.pt'))
    net.eval()
    p = np.load(bm.O / 'runs' / main / 'pred_test.npy')
    ex = []
    for cl in (0, 1):     # a typical window of each class: median predicted probability
        idx = np.flatnonzero(y == cl)
        ex.append(idx[np.argsort(p[idx])[len(idx) // 2]])
    fig, ax = plt.subplots(6, 2, figsize=(7.2, 7.6), gridspec_kw={'height_ratios': [1, 0.45, 1, 0.45, 2.0, 1.6]})
    t = np.arange(bm.N) / bm.FS
    a0, a1 = 8, 20
    sl = slice(a0 * bm.FS, a1 * bm.FS)
    for j, k in enumerate(ex):
        i = te[k]
        xb = torch.from_numpy(x[i:i + 1]).to(dev)
        an = fe.analog(xb) / fe.sigma[None, :, None]
        on, off = bm.level_crossing(an, A0)
        on, off = on[0].cpu().numpy(), off[0].cpu().numpy()
        with torch.no_grad():
            lg, acts = net(fe.encode(x[i:i + 1]).to(dev).float())
        for r, ch in ((0, 0), (2, 1)):
            ax[r, j].plot(t[sl], x[i, ch, sl], color='k', lw=0.6)
            tt = t[sl]
            ax[r + 1, j].vlines(tt[on[ch, sl] > 0], 0.55, 1.0, color='#c0392b', lw=0.4)
            ax[r + 1, j].vlines(tt[off[ch, sl] > 0], 0.0, 0.45, color='#2471a3', lw=0.4)
            ax[r + 1, j].set_ylim(-0.1, 1.1)
            ax[r + 1, j].set_yticks([0.22, 0.78], ['OFF', 'ON'] if j == 0 else ['', ''])
        # layer rasters: layers 1-3 (most active neurons), offsets stacked
        base, ticks = 0, []
        for li, h in enumerate(acts[:3]):
            s = h[0].cpu().numpy()
            dt = 8 * 2 ** li / bm.FS
            tb = (np.arange(s.shape[1]) + 0.5) * dt
            m = (tb >= a0) & (tb < a1)
            act = np.argsort(-s.sum(1))[:20]
            for r, n in enumerate(act):
                kk = m & (s[n] > 0)
                ax[4, j].scatter(tb[kk], np.full(kk.sum(), base + r), s=1.5, color='k', marker='|', lw=0.5)
            ticks.append(base + 10)
            base += 23
            if li < 2:
                ax[4, j].axhline(base - 1.5, color='0.7', lw=0.4)
        ax[4, j].set_ylim(-1, base - 2)
        ax[4, j].set_yticks(ticks, ['L1', 'L2', 'L3'] if j == 0 else ['', '', ''])
        s4 = acts[3][0].cpu().numpy()
        tb = (np.arange(s4.shape[1]) + 0.5) * 64 / bm.FS
        w = net.out.weight[0].detach().cpu().numpy()
        order = np.argsort(w)
        sel = np.concatenate([order[:12], order[-12:]])
        m = (tb >= a0) & (tb < a1)
        for r, n in enumerate(sel):
            kk = m & (s4[n] > 0)
            ax[5, j].scatter(tb[kk], np.full(kk.sum(), r), s=3, color='#2471a3' if r < 12 else '#c0392b', marker='|', lw=0.7)
        ax[5, j].axhline(11.5, color='0.7', lw=0.4)
        ax[5, j].set_ylim(-1, 24)
        ax[5, j].set_yticks([5.5, 17.5], ['SR', 'AF'] if j == 0 else ['', ''])
        ax[0, j].set_title(('Sinus rhythm' if j == 0 else 'Atrial fibrillation') + f'   p(AF) = {p[k]:.2f}', fontsize=8)
        ax[5, j].set_xlabel('Time (s)')
        for r in range(6):
            ax[r, j].set_xlim(a0, a1)
            if r < 5:
                ax[r, j].set_xticklabels([])
    for r, l in enumerate(['ECG (a.u.)', 'ECG\nevents', 'PPG (a.u.)', 'PPG\nevents', 'Spikes,\nlayers 1-3', 'Spikes, layer 4\n(read-out sign)']):
        ax[r, 0].set_ylabel(l)
    for r, l in zip((0, 1, 2, 3, 4, 5), 'abcdef'):
        ax[r, 0].text(-0.27, 1.0, f'({l})', transform=ax[r, 0].transAxes, fontweight='bold', va='top')
    fig.align_ylabels(ax[:, 0])
    fig.subplots_adjust(hspace=0.25, wspace=0.16)
    save(fig, 'fig_pipeline')


def fig_roc():
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for j, mods in enumerate(('both', 'ecg', 'ppg')):
        for model in ('classical', 'cnn', 'twin', 'snn'):
            m = R[is_main & (R.model == model) & (R.mods == mods)]
            if not len(m):
                continue
            pp = np.mean([np.load(bm.O / 'runs' / n / 'pred_test.npy') for n in m.name], axis=0)
            fpr, tpr, _ = roc_curve(y, pp)
            ax[j].plot(fpr, tpr, color=COL[model], label=LAB[model], lw=1.3 if model == 'snn' else 0.9)
        ax[j].set_title(MODS[mods], fontsize=8)
        ax[j].set_xlabel('1 - specificity')
        ax[j].set_xlim(0, 0.4)
        ax[j].set_ylim(0.6, 1.0)
    ax[0].set_ylabel('Sensitivity')
    ax[2].legend(loc='lower right', fontsize=6.5)
    save(fig, 'fig_roc')


def fig_energy():
    fig, ax = plt.subplots(1, 1, figsize=(3.6, 2.9))
    m = R[is_main & R.model.isin(['snn', 'twin', 'cnn'])]
    mk = {'both': 'o', 'ecg': 's', 'ppg': '^'}
    for (model, mods), g in m.groupby(['model', 'mods']):
        ax.scatter(g.energy_uJ, g.auroc, color=COL[model], marker=mk[mods], s=18, alpha=0.85, lw=0)
    ax.set_xscale('log')
    ax.set_xlabel(r'Estimated energy per 30-s window ($\mu$J)')
    ax.set_ylabel('AUROC (test)')
    h = [Line2D([], [], color=COL[k], marker='o', ls='', ms=4, label=LAB[k]) for k in ('snn', 'twin', 'cnn')]
    h += [Line2D([], [], color='0.3', marker=mk[k], ls='', ms=4, label=MODS[k]) for k in mk]
    ax.legend(handles=h, fontsize=6, loc='center left', bbox_to_anchor=(1.02, 0.5))
    save(fig, 'fig_energy')


def fig_robust():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    lev = ['20', '10', '0', '-10', 'lost']
    sets = [('snn', 'both', '', COL['snn'], '-', 'Spiking, ECG + PPG'),
            ('snn', 'both', '_nomd', COL['snn'], ':', 'Spiking, ECG + PPG, no modality dropout'),
            ('twin', 'both', '', COL['twin'], '-', 'Non-spiking twin, ECG + PPG'),
            ('cnn', 'both', '', COL['cnn'], '-', '1-D ResNet, ECG + PPG')]
    base = (R.alpha == A0) & (R.bin == 8) & R.front.isin(['raw_lc', 'raw'])
    for j, mod in enumerate(('ppg', 'ecg')):
        for model, mods, tag, c, ls, lab in sets + [('snn', mod, '', '0.55', '--', f'Spiking, {mod.upper()} only')]:
            m = R[base & (R.model == model) & (R.mods == mods) & (R.tag == tag)]
            if not len(m) or f'rob_{mod}_20' not in m or m[f'rob_{mod}_20'].isna().all():
                continue
            v = [m['auroc'].mean()] + [m[f'rob_{mod}_{l}'].mean() for l in lev]
            ax[j].plot(range(6), v, color=c, ls=ls, marker='o', ms=2.5, label=lab)
        other = 'ecg' if mod == 'ppg' else 'ppg'
        m = R[base & (R.model == 'snn') & (R.mods == other) & (R.tag == '')]
        if len(m):
            ax[j].axhline(m.auroc.mean(), color='0.75', lw=0.6)
            ax[j].text(5.08, m.auroc.mean(), f'{other.upper()}-only\nspiking net', fontsize=6, va='center', color='0.4')
        ax[j].set_xticks(range(6), ['clean'] + [f'{l} dB' for l in lev[:-1]] + ['lost'])
        ax[j].set_xlabel(f'{mod.upper()} signal-to-noise ratio at test time')
        ax[j].set_title(f'{"Motion-like" if mod == "ppg" else "EMG-like"} noise added to the {mod.upper()}', fontsize=8)
    ax[0].set_ylabel('AUROC (test)')
    ax[0].legend(fontsize=6, loc='lower left')
    save(fig, 'fig_robust')


def fig_sweep():
    m = R[(R.model == 'snn') & (R.mods == 'both') & (R.front == 'raw_lc') & (R.seed == 0) & (R.tag == '') & (R.bin == 8)].sort_values('alpha')
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
    ax[0].plot(m.alpha, m.in_events / 30, 'o-', color='k', ms=3)
    ax[0].axhline(250, color='0.6', ls='--', lw=0.6)
    ax[0].text(m.alpha.max(), 270, 'uniform sampling, 2 x 125 Hz', fontsize=6, ha='right')
    ax[0].set_ylabel('Input events per second')
    ax[0].set_yscale('log')
    ax[1].plot(m.alpha, m.auroc, 'o-', color=COL['snn'], ms=3)
    ax[1].set_ylabel('AUROC (test)')
    ax[2].plot(m.alpha, m.energy_uJ, 'o-', color=COL['snn'], ms=3)
    ax[2].set_ylabel(r'Energy per window ($\mu$J)')
    ax[2].set_ylim(0, None)
    for a_ in ax:
        a_.set_xscale('log', base=2)
        a_.set_xlabel(r'Event threshold $\delta$ (signal s.d.)')
        a_.set_xticks(m.alpha, [f'{v:g}' for v in m.alpha])
        a_.minorticks_off()
    fig.tight_layout()
    save(fig, 'fig_sweep')


for f in (fig_roc, fig_energy, fig_robust, fig_sweep, fig_pipeline):
    try:
        f()
        print('ok', f.__name__)
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print('FAILED', f.__name__, e)
