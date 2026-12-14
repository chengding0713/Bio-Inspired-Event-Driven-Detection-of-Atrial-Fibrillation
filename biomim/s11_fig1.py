"""Figure 1: study overview in the style of a main-journal first figure (180 mm wide, 5-7 pt sans-serif).

a  biological principles and their engineering counterparts
b  cohort
c  pipeline on two real test windows
d  accuracy against estimated energy
e  ablations
f  loss of one sensor
usage: python -I biomim/s11_fig1.py  -> paper/figures/fig1_overview.pdf|png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

A0 = 0.25
FIG = Path('F:/icu-ppg/biomim/paper/figures')
plt.rcParams.update({'font.family': 'Arial', 'font.size': 6, 'axes.linewidth': 0.5, 'lines.linewidth': 0.7,
                     'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'xtick.major.size': 2, 'ytick.major.size': 2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                     'pdf.fonttype': 42, 'savefig.dpi': 400})
ON, OFF, INK, GREY, PALE = '#C8443F', '#2B6C99', '#222222', '#8A8F98', '#F3F1EC'
COL = {'snn': '#C8443F', 'twin': '#2B6C99', 'cnn': '#5B626B', 'classical': '#B58A00'}

# ------------------------------------------------------------------ data
x, meta = bm.load_raw()
R = pd.read_csv(bm.O / 'all_runs.csv')
R['tag'] = R.tag.fillna('')
T1 = pd.read_csv(bm.O / 'table_main.csv')
C = pd.read_csv(bm.O / 'table_cohort.csv').set_index('split')
te = np.flatnonzero(meta.split.to_numpy() == 'test')
y = meta.y.to_numpy()[te]
p = np.load(bm.O / 'runs' / f'snn_raw_lc_both_a{A0}_b8_s0' / 'pred_test.npy')
ex = [te[np.flatnonzero(y == c)[np.argsort(p[y == c])[(y == c).sum() // 2]]] for c in (0, 1)]
pex = [float(p[np.flatnonzero(te == i)[0]]) for i in ex]
fe = bm.FrontEnd('raw_lc', ('ecg', 'ppg'), 8, A0, 8, 'cuda')
fe.sigma = torch.load(bm.O / 'cache' / f'raw_lc_a{A0}_b8_k8.pt')['sigma'].cuda()
EV = []
for i in ex:
    an = fe.analog(torch.from_numpy(x[i:i + 1]).cuda()) / fe.sigma[None, :, None]
    on, off = bm.level_crossing(an, A0)
    EV.append((an[0].cpu().numpy(), on[0].cpu().numpy(), off[0].cpu().numpy()))
t = np.arange(bm.N) / bm.FS


def g(model, mods, col):
    return float(T1[(T1.model == model) & (T1.mods == mods)][col].iloc[0])


def sweep(tag='', alpha=A0, b=8, front='raw_lc'):
    r = R[(R.model == 'snn') & (R.mods == 'both') & (R.front == front) & (R.seed == 0) & (R.tag == tag) & (R.alpha == alpha) & (R.bin == b)]
    return float(r.auroc.iloc[0])


# ------------------------------------------------------------------ helpers
def blank(ax, xl=(0, 1), yl=(0, 1)):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.axis('off')


def box(ax, x0, y0, w, h, fc=PALE, ec='none', lw=0.5, r=0.02, z=0):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, a, b, c=INK, lw=0.7, ms=5, z=3, style='-|>', ls='-'):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=c, lw=lw, zorder=z, shrinkA=0, shrinkB=0, linestyle=ls))


def letter(ax, s, dx=-0.01, dy=1.02):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom', ha='right')


def ticks(ax, tt, y0, y1, c, lw=0.45):
    ax.vlines(tt, y0, y1, color=c, lw=lw)


def inset(ax, rect):
    a = ax.inset_axes(rect, transform=ax.transData)
    a.axis('off')
    return a


fig = plt.figure(figsize=(7.09, 6.7))
gs = fig.add_gridspec(2, 12, height_ratios=[1.15, 1.5], hspace=0.16, wspace=0.9,
                      left=0.035, right=0.985, top=0.965, bottom=0.355)


def circ(ax, cx, cy, r, **kw):
    """Circle of radius r (in x data units) that stays round on a non-square axes."""
    from matplotlib.patches import Ellipse
    bb = ax.get_window_extent()
    xr = ax.get_xlim()[1] - ax.get_xlim()[0]
    yr = ax.get_ylim()[1] - ax.get_ylim()[0]
    ax.add_patch(Ellipse((cx, cy), 2 * r, 2 * r * (bb.width / xr) / (bb.height / yr), **kw))

# ================================================================== a  principles
ax = fig.add_subplot(gs[0, :])
blank(ax, (0, 3), (0, 1))
letter(ax, 'a', dx=0.0)
titles = ['Change-driven ON/OFF signalling', 'Delay lines and coincidence detection', 'Multisensory convergence']
for k in range(3):
    box(ax, k + 0.015, 0.0, 0.97, 1.0, r=0.03)
    ax.text(k + 0.5, 0.93, titles[k], ha='center', va='center', fontsize=7, fontweight='bold')
    ax.text(k + 0.26, 0.82, 'Biology', ha='center', va='center', fontsize=6, color=GREY, style='italic')
    ax.text(k + 0.75, 0.82, 'This work', ha='center', va='center', fontsize=6, color=GREY, style='italic')
    arrow(ax, (k + 0.485, 0.45), (k + 0.535, 0.45), c=GREY, ms=7, lw=1.0)

# --- a1: baroreceptor-like burst on the upstroke  ->  level-crossing encoder
i0 = ex[0]
seg = slice(int(10.35 * bm.FS), int(12.6 * bm.FS))
w = EV[0][0][1, seg]                         # normalised PPG
ts = np.arange(len(w)) / bm.FS
a1 = inset(ax, [0.05, 0.36, 0.41, 0.40])
a1.plot(ts, w, color=INK, lw=0.8)
a1.set_xlim(ts[0], ts[-1])
d = np.gradient(w)
rng = np.random.default_rng(3)
sp = ts[(d > 0.25 * d.max()) & (rng.random(len(d)) < 0.8)]
a1b = inset(ax, [0.05, 0.205, 0.41, 0.09])
ticks(a1b, sp, 0, 1, INK, 0.5)
a1b.set_xlim(ts[0], ts[-1])
ax.text(0.255, 0.095, 'Afferent fires on\nthe upstroke (baroreceptor;\nretinal ON and OFF cells)', ha='center', va='center', fontsize=5.5, color=INK)
ax.text(0.05, 0.33, 'afferent spikes', fontsize=5.5, color=INK, va='center', ha='left')
a2 = inset(ax, [0.545, 0.36, 0.41, 0.40])
a2.plot(ts, w, color=INK, lw=0.8)
lv = np.arange(np.floor(w.min() / 0.5) * 0.5, w.max() + 0.5, 0.5)
a2.hlines(lv, ts[0], ts[-1], color=GREY, lw=0.25, linestyles=(0, (2, 2)))
a2.set_xlim(ts[0], ts[-1])
a2.annotate('', xy=(ts[-1] * 0.985, lv[2]), xytext=(ts[-1] * 0.985, lv[3]), arrowprops=dict(arrowstyle='<->', lw=0.4, color=INK, shrinkA=0, shrinkB=0, mutation_scale=4))
a2.text(ts[-1] * 0.95, (lv[2] + lv[3]) / 2, r'$\delta$', fontsize=6, ha='right', va='center')
a2b = inset(ax, [0.60, 0.205, 0.355, 0.12])
on, off = EV[0][1][1, seg], EV[0][2][1, seg]
ticks(a2b, ts[on > 0], 0.55, 1.0, ON)
ticks(a2b, ts[off > 0], 0.0, 0.45, OFF)
a2b.set_xlim(ts[0] + (ts[-1] - ts[0]) * 0.055 / 0.41, ts[-1])
a2b.set_ylim(0, 1)
ax.text(0.59, 0.295, 'ON', fontsize=5.5, color=ON, ha='right', va='center', fontweight='bold')
ax.text(0.59, 0.232, 'OFF', fontsize=5.5, color=OFF, ha='right', va='center', fontweight='bold')
ax.text(0.75, 0.095, 'Level-crossing encoder:\nevents only when\nthe signal changes', ha='center', va='center', fontsize=5.5)

# --- a2: Jeffress / Licklider delay lines  ->  interval-tuned LIF neurons
xo = 1.0
ax.plot([xo + 0.05, xo + 0.11], [0.49, 0.49], color=INK, lw=0.8)
for q in (0.058, 0.076, 0.094):
    ax.plot([xo + q, xo + q], [0.49, 0.56], color=INK, lw=0.8)
ax.text(xo + 0.08, 0.40, 'spike\ntrain', ha='center', va='top', fontsize=5.5)
ys = np.linspace(0.71, 0.27, 5)
for j, yy in enumerate(ys):
    hit = j == 2
    ax.plot([xo + 0.11, xo + 0.16, xo + 0.40], [0.49, yy + 0.022, yy + 0.022], color=GREY, lw=0.5)            # direct
    L = 0.045 + 0.035 * j                                                                              # delay element
    ax.plot([xo + 0.11, xo + 0.16, xo + 0.19], [0.49, yy - 0.022, yy - 0.022], color=ON if hit else INK, lw=0.6)
    ax.add_patch(Rectangle((xo + 0.19, yy - 0.047), L, 0.05, fc=ON if hit else 'white', ec=ON if hit else INK, lw=0.5, zorder=3))
    ax.plot([xo + 0.19 + L, xo + 0.40], [yy - 0.022, yy - 0.022], color=ON if hit else INK, lw=0.6)
    circ(ax, xo + 0.425, yy, 0.02, fc=ON if hit else 'white', ec=ON if hit else INK, lw=0.6, zorder=4)
ax.text(xo + 0.215, 0.765, 'delay', fontsize=5.5, ha='center', va='center')
ax.text(xo + 0.255, 0.095, 'A neuron fires when a\ndelayed spike meets a later\none: it is tuned to an interval', ha='center', va='center', fontsize=5.5)
rng = np.random.default_rng(1)
for q, (lab, reg) in enumerate((('Sinus rhythm', True), ('AF', False))):
    ar = inset(ax, [xo + 0.60 + 0.185 * q, 0.29, 0.165, 0.39])
    nb = 9
    rows = np.full(nb, 2) if reg else rng.integers(0, 5, nb)
    for b_, r_ in enumerate(rows):
        ar.plot([b_ + 0.5] * 2, [4 - r_ - 0.32, 4 - r_ + 0.32], color=ON if reg else INK, lw=0.9)
    for r_ in range(5):
        ar.axhline(r_, color=GREY, lw=0.2, zorder=0)
    ar.set_xlim(-0.2, nb + 0.2)
    ar.set_ylim(-0.6, 4.6)
    ax.text(xo + 0.60 + 0.185 * q + 0.0825, 0.715, lab, ha='center', va='center', fontsize=5.5, fontweight='bold')
ax.text(xo + 0.585, 0.485, 'detector', rotation=90, ha='center', va='center', fontsize=5.5)
ax.text(xo + 0.775, 0.245, 'beat number', ha='center', va='center', fontsize=5.5)
ax.text(xo + 0.76, 0.095, 'K = 5 delayed synapses:\na repeating interval\ndrives one detector', ha='center', va='center', fontsize=5.5)

# --- a3: convergence of two senses  ->  ECG + PPG with modality dropout
xo = 2.0
s6 = slice(int(10.3 * bm.FS), int(12.3 * bm.FS))
for q, (xx, drop) in enumerate(((0.05, False), (0.545, True))):
    for r_, (ch, lab, yy) in enumerate(((0, 'ECG', 0.56), (1, 'PPG', 0.27))):
        dead = drop and ch == 1
        ai = inset(ax, [xo + xx, yy, 0.19, 0.17])
        ai.plot(x[i0, ch, s6], color=GREY if dead else INK, lw=0.6, alpha=0.45 if dead else 1)
        ax.text(xo + xx + 0.095, yy + 0.195, lab if q else ('Vision' if ch == 0 else 'Touch'), ha='center', va='center', fontsize=5.5,
                color=GREY if dead else INK)
        arrow(ax, (xo + xx + 0.20, yy + 0.085), (xo + xx + 0.305, 0.455 + (0.03 if ch == 0 else -0.03)), c=GREY if dead else INK, lw=0.6, ms=4,
              ls=(0, (2, 2)) if dead else '-')
        if dead:
            ax.text(xo + xx + 0.095, yy + 0.085, r'$\times$', color=ON, fontsize=14, ha='center', va='center', zorder=6)
    circ(ax, xo + xx + 0.335, 0.455, 0.022, fc='white' if not q else ON, ec=INK if not q else ON, lw=0.6, zorder=4)
    arrow(ax, (xo + xx + 0.37, 0.455), (xo + xx + 0.415, 0.455), lw=0.6, ms=4)
ax.text(xo + 0.255, 0.095, 'Two cues converge;\nthe percept survives\nthe loss of one', ha='center', va='center', fontsize=5.5)
ax.text(xo + 0.75, 0.095, 'Modality dropout in training:\ndetection survives\na lost sensor', ha='center', va='center', fontsize=5.5)
# the left pair of a3 shows generic cues: replace the traces by neutral glyph labels
# (kept as signals for visual continuity)

# ================================================================== b  cohort
ax = fig.add_subplot(gs[1, :3])
blank(ax)
letter(ax, 'b', dx=0.02)
n = lambda v: f'{int(v):,}'   # noqa: E731
rows = [('MIMIC-III matched waveforms', 'ECG lead II + fingertip PPG, 125 Hz', 0.90),
        ('Nurse-charted rhythm', 'AF or sinus rhythm, stable for $\\pm$4 h', 0.69),
        (f'{n(C.loc["all", "subjects"])} patients', f'{n(C.loc["all", "windows"])} windows of 30 s', 0.48)]
for (h, s, yy) in rows:
    box(ax, 0.04, yy - 0.075, 0.92, 0.15, r=0.03)
    ax.text(0.5, yy + 0.028, h, ha='center', va='center', fontsize=6.5, fontweight='bold')
    ax.text(0.5, yy - 0.034, s, ha='center', va='center', fontsize=5.5)
for yy in (0.815, 0.605):
    arrow(ax, (0.5, yy), (0.5, yy - 0.05), ms=5)
af, sr = C.loc['all', 'AF_windows'], C.loc['all', 'SR_windows']
fa = af / (af + sr)
ax.add_patch(Rectangle((0.04, 0.30), 0.92 * fa, 0.045, fc=ON, ec='none'))
ax.add_patch(Rectangle((0.04 + 0.92 * fa, 0.30), 0.92 * (1 - fa), 0.045, fc=OFF, ec='none'))
ax.text(0.04, 0.37, f'AF {n(af)}', ha='left', va='center', fontsize=5.5, color=ON, fontweight='bold')
ax.text(0.96, 0.37, f'Sinus rhythm {n(sr)}', ha='right', va='center', fontsize=5.5, color=OFF, fontweight='bold')
arrow(ax, (0.5, 0.28), (0.5, 0.235), ms=5)
ax.text(0.5, 0.258, '  split by patient', ha='left', va='center', fontsize=5.5, color=GREY, style='italic')
x0 = 0.04
for lab, key, fc in (('Training', 'train', '#D9D4C7'), ('Val.', 'val', '#BFB9A8'), ('Test', 'test', '#8E8774')):
    wd = 0.92 * C.loc[key, 'subjects'] / C.loc['all', 'subjects']
    ax.add_patch(Rectangle((x0, 0.10), wd - 0.006, 0.12, fc=fc, ec='none'))
    if key == 'val':
        ax.text(x0 + wd / 2, 0.065, f'Validation {n(C.loc[key, "subjects"])}', ha='center', va='center', fontsize=5.5)
    else:
        ax.text(x0 + wd / 2, 0.185, lab, ha='center', va='center', fontsize=5.5, fontweight='bold', color='white' if key == 'test' else INK)
        ax.text(x0 + wd / 2, 0.132, n(C.loc[key, 'subjects']), ha='center', va='center', fontsize=5.5, color='white' if key == 'test' else INK)
    x0 += wd


# ================================================================== c  pipeline
ax = fig.add_subplot(gs[1, 3:])
blank(ax)
letter(ax, 'c', dx=0.0)
heads = [(0.115, 'Synchronous signals'), (0.385, f'ON/OFF events\n({g("snn", "both", "in_events") / 30:.0f} per second)'),
         (0.69, 'Spiking network with delay-line synapses'), (0.945, 'Read-out')]
for xx, s in heads:
    ax.text(xx, 0.975, s, ha='center', va='top', fontsize=6.5, fontweight='bold', linespacing=1.1)
T0, T1_ = 10.0, 16.0
sl = slice(int(T0 * bm.FS), int(T1_ * bm.FS))
for r_, (i, lab, yb) in enumerate(((ex[0], 'Sinus rhythm', 0.50), (ex[1], 'Atrial fibrillation', 0.05))):
    ax.text(0.0, yb + 0.33, lab, fontsize=6, fontweight='bold', va='center', color=OFF if r_ == 0 else ON)
    for q, (ch, nm) in enumerate(((0, 'ECG'), (1, 'PPG'))):
        ai = inset(ax, [0.035, yb + 0.155 - 0.155 * q, 0.19, 0.14])
        ai.plot(t[sl], x[i, ch, sl], color=INK, lw=0.5)
        ai.set_xlim(T0, T1_)
        ax.text(0.03, yb + 0.225 - 0.155 * q, nm, fontsize=5.5, ha='right', va='center')
    ar = inset(ax, [0.29, yb + 0.02, 0.19, 0.27])
    an, on, off = EV[r_]
    for q, (ch, arr, c) in enumerate(((0, on, ON), (0, off, OFF), (1, on, ON), (1, off, OFF))):
        yy = 3.4 - q - (0.25 if q >= 2 else 0)
        ticks(ar, t[sl][arr[ch, sl] > 0], yy - 0.38, yy + 0.38, c, 0.35)
    ar.set_xlim(T0, T1_)
    ar.set_ylim(-0.3, 3.9)
    ax.text(0.285, yb + 0.225, 'ECG', fontsize=5.5, ha='right', va='center')
    ax.text(0.285, yb + 0.085, 'PPG', fontsize=5.5, ha='right', va='center')
    arrow(ax, (0.232, yb + 0.155), (0.262, yb + 0.155), c=GREY, ms=6, lw=0.9)
    arrow(ax, (0.487, yb + 0.155), (0.535, 0.47 + (0.05 if r_ == 0 else -0.05)), c=GREY, ms=6, lw=0.9)
    # read-out gauge
    arrow(ax, (0.855, 0.47 + (0.05 if r_ == 0 else -0.05)), (0.895, yb + 0.155), c=GREY, ms=6, lw=0.9)
    ax.add_patch(Rectangle((0.90, yb + 0.125), 0.09, 0.06, fc='white', ec=INK, lw=0.5))
    ax.add_patch(Rectangle((0.90, yb + 0.125), 0.09 * pex[r_], 0.06, fc=ON, ec='none'))
    ax.text(0.945, yb + 0.225, f'p(AF) = {pex[r_]:.2f}', ha='center', va='center', fontsize=6)
ax.plot([0.035, 0.035 + 0.19 / 6], [0.045, 0.045], color=INK, lw=0.8)
ax.text(0.035 + 0.19 / 12, 0.02, '1 s', ha='center', va='center', fontsize=5.5)
# network
box(ax, 0.535, 0.16, 0.32, 0.62, fc=PALE, r=0.02)
W = (64, 64, 128, 128)
nc = (5, 5, 7, 7)
xs = np.linspace(0.575, 0.815, 4)
rngn = np.random.default_rng(5)
pos = []
for l, (xx, k) in enumerate(zip(xs, nc)):
    yy = np.linspace(0.49 - 0.03 * (k - 1), 0.49 + 0.03 * (k - 1), k)
    pos.append(yy)
for l in range(3):
    for ya in pos[l]:
        for yb_ in pos[l + 1]:
            ax.plot([xs[l] + 0.012, xs[l + 1] - 0.012], [ya, yb_], color=GREY, lw=0.15, alpha=0.6, zorder=1)
for l, (xx, yy) in enumerate(zip(xs, pos)):
    act = rngn.random(len(yy)) < (0.25, 0.3, 0.35, 0.4)[l]
    for a_, yv in zip(act, yy):
        circ(ax, xx, yv, 0.009, fc=ON if a_ else 'white', ec=INK, lw=0.4, zorder=4)
    ax.text(xx, 0.735, f'L{l + 1}', ha='center', va='center', fontsize=6, fontweight='bold')
    ax.text(xx, 0.215, f'{W[l]} LIF\n{64 * 2 ** l} ms', ha='center', va='center', fontsize=5.5, linespacing=1.15)
ax.text(0.695, 0.105, 'K = 5 delays per connection;\nthe clock rate halves at each layer',
        ha='center', va='center', fontsize=5.5)
ax.text(0.695, 0.035, 'computation only when a spike arrives', ha='center', va='center', fontsize=5.5, color=ON, style='italic')

# ================================================================== d  accuracy vs energy
ax = fig.add_axes([0.075, 0.06, 0.245, 0.215])
fig.text(0.012, 0.295, 'd', fontsize=8, fontweight='bold')
lab = {'snn': 'Spiking network', 'twin': 'Non-spiking twin', 'cnn': '1-D ResNet\n(raw waveform)'}
for m in ('snn', 'twin', 'cnn'):
    rr = R[(R.model == m) & (R.mods == 'both') & (R.tag == '') & (R.alpha == A0) & (R.bin == 8) & R.front.isin(['raw_lc', 'raw'])]
    ax.scatter(rr.energy_uJ, rr.auroc, s=14, color=COL[m], lw=0, alpha=0.9, zorder=3)
    ax.annotate(lab[m], (rr.energy_uJ.mean(), rr.auroc.mean()), xytext={'cnn': (0, 7), 'twin': (0, -8), 'snn': (7, 0)}[m], textcoords='offset points',
                ha='left' if m == 'snn' else 'center', va={'cnn': 'bottom', 'twin': 'top', 'snn': 'center'}[m], fontsize=5.5, color=COL[m], fontweight='bold', linespacing=1.0)
gb = g('classical', 'both', 'auroc')
ax.axhline(gb, color=COL['classical'], lw=0.6, ls=(0, (3, 2)))
ax.text(560, gb + 0.0004, 'Beat-interval features + GBM', fontsize=5.5, color=COL['classical'], va='bottom', ha='right')
es, ec_ = g('snn', 'both', 'energy_uJ'), g('cnn', 'both', 'energy_uJ')
ax.annotate('', xy=(es * 1.3, 0.9565), xytext=(ec_ * 0.8, 0.9565), arrowprops=dict(arrowstyle='<->', lw=0.5, color=INK, mutation_scale=5))
ax.text(np.sqrt(es * ec_) * 1.3, 0.9570, f'{ec_ / es:.0f}-fold less energy', ha='center', va='bottom', fontsize=6)
ax.set_xscale('log')
ax.set_xlim(0.8, 600)
ax.set_ylim(0.9545, 0.9835)
ax.set_xlabel(r'Estimated energy per 30-s window ($\mu$J)', labelpad=1)
ax.set_ylabel('AUROC, test set', labelpad=2)
ax.tick_params(pad=1.5)

# ================================================================== e  ablations
ax = fig.add_axes([0.505, 0.06, 0.185, 0.215])
fig.text(0.355, 0.295, 'e', fontsize=8, fontweight='bold')
ref = g('snn', 'both', 'auroc')
fr = pd.read_csv(bm.O / 'table_frontend.csv').set_index('front')
items = [('Proposed', ref, COL['snn']),
         ('No delay lines (K = 1)', sweep('_k1'), GREY),
         ('3 delays (K = 3)', sweep('_k3'), GREY),
         ('128-ms time step', sweep(b=16), GREY),
         ('7 events per second', sweep(alpha=2.0), GREY),
         ('+ cochlear filterbank,\nenvelope events', float(fr.loc['fb_env', 'auroc']), GREY),
         ('+ cochlear filterbank,\nband events', float(fr.loc['fb_lc', 'auroc']), GREY)]
yy = np.arange(len(items))[::-1]
ax.barh(yy, [v - 0.90 for _, v, _ in items], left=0.90, color=[c for *_, c in items], height=0.62)
for yv, (_, v, _) in zip(yy, items):
    ax.text(v + 0.0012, yv, f'{v:.3f}', va='center', ha='left', fontsize=5.5, bbox=dict(fc='white', ec='none', pad=0.3))
ax.axvline(ref, color=COL['snn'], lw=0.5, ls=(0, (3, 2)), zorder=0)
ax.set_yticks(yy, [s for s, *_ in items], fontsize=5.5, linespacing=0.95)
ax.set_xlim(0.90, 0.982)
ax.set_xticks([0.90, 0.92, 0.94, 0.96])
ax.set_xlabel('AUROC, test set', labelpad=1)
ax.tick_params(pad=1.5)
ax.tick_params(axis='y', length=0)

# ================================================================== f  loss of one sensor
ax = fig.add_axes([0.775, 0.06, 0.21, 0.185])
fig.text(0.725, 0.295, 'f', fontsize=8, fontweight='bold')
base = (R.alpha == A0) & (R.bin == 8) & (R.front == 'raw_lc') & (R.model == 'snn') & (R.mods == 'both')
conds = [('auroc', 'Both\nsensors'), ('rob_ppg_lost', 'PPG\nlost'), ('rob_ecg_lost', 'ECG\nlost')]
for q, (tag, lab_, c, hatch) in enumerate((('', 'With modality dropout', COL['snn'], None), ('_nomd', 'Without', '#E7B7B4', None))):
    m = R[base & (R.tag == tag)]
    v = [m[k].mean() for k, _ in conds]
    xx = np.arange(3) + (q - 0.5) * 0.36
    ax.bar(xx, [u - 0.5 for u in v], bottom=0.5, width=0.34, color=c, label=lab_)
    for xv, u in zip(xx, v):
        ax.text(xv, u + 0.006, f'{u:.2f}', ha='center', va='bottom', fontsize=5.5)
for q, mod in enumerate(('ecg', 'ppg')):
    v = g('snn', mod, 'auroc')
    ax.plot([q + 1 - 0.42, q + 1 + 0.42], [v, v], color=INK, lw=0.6, ls=(0, (3, 2)))
ax.plot([], [], color=INK, lw=0.6, ls=(0, (3, 2)), label='Network trained on the\nremaining sensor alone')
ax.set_xticks(range(3), [s for _, s in conds])
ax.set_ylim(0.5, 1.02)
ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_ylabel('AUROC, test set', labelpad=2)
ax.legend(fontsize=5.5, loc='upper center', ncol=1, handlelength=1.4, bbox_to_anchor=(0.5, 1.36), labelspacing=0.25, borderaxespad=0)
ax.tick_params(pad=1.5)
ax.tick_params(axis='x', length=0)

fig.savefig(FIG / 'fig1_overview.pdf')
fig.savefig(FIG / 'fig1_overview.png')
print('saved', FIG / 'fig1_overview.png')
