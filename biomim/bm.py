"""Shared code: data, cochlea-inspired front-end, event encoding, models, metrics, energy."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import average_precision_score, roc_auc_score

D = Path('F:/icu-ppg/biomim/data')
O = Path('F:/icu-ppg/biomim/out')
FS, N = 125, 3750
BAND = {'ecg': (0.5, 40.0), 'ppg': (0.5, 8.0)}
FB_RANGE = {'ecg': (1.0, 40.0), 'ppg': (0.5, 8.0)}   # centre-frequency range of the filterbank
E_MAC, E_AC = 4.6e-12, 0.9e-12   # J per 32-bit multiply-accumulate / accumulate, 45 nm CMOS (Horowitz 2014)


# ---------------------------------------------------------------- data
def load_raw():
    """Band-passed, per-window normalised signals. Returns x [n,2,N] float32 (ecg, ppg) and meta."""
    f = D / 'dataset.npz'
    meta = pd.read_parquet(D / 'dataset_meta.parquet')
    return np.load(f)['x'], meta


def preprocess(x):
    """x [n,2,N] raw -> zero-phase band-pass + robust per-window scaling."""
    out = np.empty_like(x, dtype=np.float32)
    for c, m in enumerate(('ecg', 'ppg')):
        sos = butter(2, BAND[m], btype='band', fs=FS, output='sos')
        y = sosfiltfilt(sos, x[:, c].astype(np.float64), axis=-1)
        y -= np.median(y, axis=-1, keepdims=True)
        s = np.percentile(y, 97.5, axis=-1, keepdims=True) - np.percentile(y, 2.5, axis=-1, keepdims=True)
        out[:, c] = (y / np.maximum(s, 1e-9)).astype(np.float32)
    return out


# ---------------------------------------------------------------- front-end
def centre_freqs(lo, hi, k, spacing='log'):
    return np.geomspace(lo, hi, k) if spacing == 'log' else np.linspace(lo, hi, k)


def gammatone_bank(fcs, q=2.0, order=4, fs=FS, spacing='log'):
    """Causal gammatone impulse responses g(t)=t^(n-1) exp(-2*pi*b*t) cos(2*pi*fc*t), b=fc/q.

    For the linearly spaced control bank every filter has the same bandwidth (that of the
    geometric-mean frequency), i.e. the constant-Q property of the cochlea is removed.
    Returns FIR kernels [K, L] with unit peak gain at fc.
    """
    fcs = np.asarray(fcs, float)
    bw = fcs / q if spacing == 'log' else np.full_like(fcs, math.sqrt(fcs[0] * fcs[-1]) / q)
    L = int(min(8.0, 1.6 / bw.min()) * fs)
    t = np.arange(L) / fs
    ks = []
    for fc, b in zip(fcs, bw):
        g = t ** (order - 1) * np.exp(-2 * np.pi * b * t) * np.cos(2 * np.pi * fc * t)
        gain = np.abs(np.sum(g * np.exp(-2j * np.pi * fc * t)))
        ks.append(g / gain)
    return np.stack(ks).astype(np.float32)


class FrontEnd:
    """signal -> (cochlear filterbank) -> (level-crossing ON/OFF events | rectified rate) -> time bins.

    front: 'fb_lc'  log-spaced gammatone bank + level-crossing events on the band signals
           'fb_env' log-spaced gammatone bank + rectified envelope (hair cell) + level-crossing events
           'lin_lc' linearly spaced, constant-bandwidth bank + events      (control: no cochleotopy)
           'raw_lc' no filterbank, events on the broadband signal          (control: no filterbank)
           'fb_rate' gammatone bank, half-wave rectified analogue drive    (control: no event coding)
    """

    def __init__(self, front='fb_lc', mods=('ecg', 'ppg'), k=8, alpha=0.5, bin_n=8, device='cuda'):
        self.front, self.mods, self.k, self.alpha, self.bin_n, self.dev = front, tuple(mods), k, alpha, bin_n, device
        self.kern, self.box = {}, {}
        if front != 'raw_lc':
            sp = 'lin' if front == 'lin_lc' else 'log'
            for m in self.mods:
                fc = centre_freqs(*FB_RANGE[m], k, sp)
                self.kern[m] = torch.from_numpy(gammatone_bank(fc, spacing=sp)).to(device)
                # inner-hair-cell stage of 'fb_env': rectify, then average over one period of fc
                self.box[m] = [max(2, int(round(FS / f))) for f in fc]
        self.sigma = None   # per-channel RMS on the training set -> thresholds

    @property
    def n_analog(self):
        return len(self.mods) * (1 if self.front == 'raw_lc' else self.k)

    @property
    def n_in(self):
        return self.n_analog * (1 if self.front == 'fb_rate' else 2)

    def analog(self, x):
        """x [b,2,N] (ecg, ppg) on device -> channel signals [b,C,N]."""
        outs = []
        for m in self.mods:
            s = x[:, 0 if m == 'ecg' else 1].unsqueeze(1)
            if self.front == 'raw_lc':
                outs.append(s)
            else:
                kk = self.kern[m]
                u = F.conv1d(F.pad(s, (kk.shape[1] - 1, 0)), kk.flip(1).unsqueeze(1))
                if self.front == 'fb_env':
                    # half-wave rectification + causal running mean (envelope), as in the inner hair cell
                    cs = F.pad(torch.cumsum(F.relu(u), -1), (1, 0))
                    n = u.shape[-1]
                    idx = torch.arange(n, device=u.device)
                    u = torch.stack([(cs[:, j, 1:] - cs[:, j][:, (idx + 1 - L).clamp(min=0)]) / L for j, L in enumerate(self.box[m])], 1)
                outs.append(u)
        return torch.cat(outs, 1)

    def fit(self, x, bs=2048):
        ss, n = 0.0, 0
        for i in range(0, len(x), bs):
            a = self.analog(torch.from_numpy(x[i:i + bs]).to(self.dev))
            ss = ss + (a ** 2).mean(-1).sum(0)
            n += a.shape[0]
        self.sigma = torch.sqrt(ss / n)
        return self

    def channels(self, mod):
        """Input-channel indices of one modality in the encoded tensor (grouped per modality)."""
        per = self.n_in // len(self.mods)
        i = self.mods.index(mod)
        return list(range(i * per, (i + 1) * per))

    @torch.no_grad()
    def encode(self, x, bs=1024):
        """x [n,2,N] numpy -> binned input [n, n_in, T]: int8 event counts (lc) or float16 drive (rate).

        Channel order: per modality, ON channels then OFF channels (lc) / filter channels (rate).
        """
        outs = []
        T = N // self.bin_n
        c, per = self.n_analog, self.n_analog // len(self.mods)
        order = [j for i in range(len(self.mods)) for j in (list(range(i * per, (i + 1) * per)) + list(range(c + i * per, c + (i + 1) * per)))]
        for i in range(0, len(x), bs):
            a = self.analog(torch.from_numpy(x[i:i + bs]).to(self.dev)) / self.sigma[None, :, None]
            if self.front == 'fb_rate':
                r = F.relu(a)[..., :T * self.bin_n].reshape(a.shape[0], a.shape[1], T, self.bin_n).mean(-1)
                outs.append(r.to(torch.float16).cpu())
                continue
            on, off = level_crossing(a, self.alpha)
            ev = torch.cat([on, off], 1)[..., :T * self.bin_n].reshape(a.shape[0], -1, T, self.bin_n).sum(-1, dtype=torch.int16)
            outs.append(ev[:, order].clamp(max=127).to(torch.int8).cpu())
        return torch.cat(outs)


def level_crossing(a, delta):
    """Send-on-delta encoder. a [b,C,N] -> ON, OFF event counts per sample [b,C,N] (uint8).

    A channel emits an ON (OFF) event each time the signal has risen (fallen) by `delta` since the
    last event; the reference then moves by one level, as in asynchronous level-crossing ADCs
    and silicon cochlea / retina pixels.
    """
    b, c, n = a.shape
    ref = a[..., 0].clone()
    on = torch.zeros(b, c, n, dtype=torch.uint8, device=a.device)
    off = torch.zeros_like(on)
    for t in range(1, n):
        d = torch.trunc((a[..., t] - ref) / delta)
        on[..., t] = d.clamp(min=0, max=255).to(torch.uint8)
        off[..., t] = (-d).clamp(min=0, max=255).to(torch.uint8)
        ref += d * delta
    return on, off


# ---------------------------------------------------------------- models
SG_GAMMA, SG_SLOPE = 1.0, 5.0     # surrogate-gradient height and steepness (set by the training script)


class _Spike(torch.autograd.Function):
    """Heaviside forward; SuperSpike surrogate gradient gamma / (1 + slope*|v|)^2 backward.

    gamma = 1 for the feed-forward network; recurrent networks need damping (gamma = 0.3, as in
    Bellec et al. 2018) to keep back-propagation through ~470 steps of recurrence from exploding.
    """

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g * SG_GAMMA / (1.0 + SG_SLOPE * v.abs()) ** 2


spike_fn = _Spike.apply


class RecLayer(nn.Module):
    """Recurrent layer of leaky integrate-and-fire neurons with learnable (heterogeneous) time constants.

    spiking=False gives the non-spiking twin: identical weights and leak, tanh rate output.
    """

    def __init__(self, n_in, n_h, spiking=True, rec=True, adapt=False):
        super().__init__()
        # spike-frequency adaptation: each spike raises the neuron's threshold, which decays slowly
        self.adapt = adapt and spiking
        rho = torch.empty(n_h).uniform_(3.0, 5.0)                      # logit of the adaptation decay (~1.3-9.5 s)
        if self.adapt:
            self.rho = nn.Parameter(rho)
        else:
            self.register_buffer('rho', rho, persistent=False)
        self.kappa = 1.8
        self.ff = nn.Linear(n_in, n_h)
        self.rec = nn.Linear(n_h, n_h, bias=False) if rec else nn.Identity()
        if rec:
            nn.init.orthogonal_(self.rec.weight, gain=0.5)
        self.tau = nn.Parameter(torch.empty(n_h).uniform_(1.0, 3.5))   # logit of beta: beta in ~[0.73, 0.97]
        self.spiking, self.n_h, self.use_rec = spiking, n_h, rec

    def forward(self, x):
        """x [b,T,n_in] -> out [b,T,n_h]."""
        b, T = x.shape[0], x.shape[1]
        cur = self.ff(x).unbind(1)      # unbind: one backward node instead of T full-size select gradients
        beta = torch.sigmoid(self.tau)
        v = torch.zeros(b, self.n_h, device=x.device, dtype=x.dtype)
        s = torch.zeros(b, self.n_h, device=x.device, dtype=x.dtype)
        ad = torch.zeros(b, self.n_h, device=x.device, dtype=x.dtype)
        rho = torch.sigmoid(self.rho)
        outs = []
        for t in range(T):
            i = cur[t]
            if self.use_rec:
                i = i + self.rec(s)
            if self.spiking:
                # v <- beta*v + i - s : soft reset by the threshold (=1); no gradient through the reset
                v = torch.addcmul(i - s.detach(), beta, v)
                if self.adapt:
                    ad = torch.addcmul((1 - rho) * s, rho, ad)        # low-pass filtered own spikes
                    s = spike_fn(v - 1.0 - self.kappa * ad)
                else:
                    s = spike_fn(v - 1.0)
            else:
                v = beta * v + (1 - beta) * i
                s = torch.tanh(v)
            outs.append(s)
        return torch.stack(outs, 1)


class SeqNet(nn.Module):
    """input events -> 2 recurrent layers (LIF or twin) -> leaky-integrator readout -> logit."""

    def __init__(self, n_in, n_h=128, spiking=True, rec=True, adapt=False, delays=(0,)):
        super().__init__()
        # axonal delay lines: every input line reaches layer 1 through len(delays) synapses with fixed
        # delays (in time steps), so that a neuron can detect the coincidence of two events d steps apart
        self.delays = tuple(int(d) for d in delays)
        self.l1 = RecLayer(n_in * len(self.delays), n_h, spiking, rec, adapt)
        self.l2 = RecLayer(n_h, n_h, spiking, rec, adapt)
        self.out = nn.Linear(n_h, 1)
        self.tau_o = nn.Parameter(torch.tensor(3.0))
        self.spiking = spiking

    def forward(self, x):
        """x [b,C,T] -> (logit [b], layer-1 output [b,T,H], layer-2 output [b,T,H]).

        The logit is the time-average (last 3/4 of the window) of the readout membrane potential.
        """
        if len(self.delays) > 1:
            T = x.shape[-1]
            x = torch.cat([F.pad(x, (d, 0))[..., :T] for d in self.delays], 1)
        x = x.transpose(1, 2)
        h1 = self.l1(x)
        h2 = self.l2(h1)
        o = self.out(h2).squeeze(-1)                       # [b,T]
        beta = torch.sigmoid(self.tau_o)
        v = torch.zeros(o.shape[0], device=o.device, dtype=o.dtype)
        acc = torch.zeros(o.shape[0], device=o.device, dtype=o.dtype)
        T = o.shape[1]
        ot = o.unbind(1)
        for t in range(T):
            v = beta * v + (1 - beta) * ot[t]
            if t >= T // 4:
                acc = acc + v
        return acc / (T - T // 4), [h1.transpose(1, 2), h2.transpose(1, 2)]


class LIFConv(nn.Module):
    """Layer of leaky integrate-and-fire neurons driven through delay-line synapses.

    Each presynaptic line reaches each neuron through `k` synapses with delays 0..k-1 time steps
    (a causal temporal convolution).  Neurons have no lateral connections; the leak factor is learned
    per neuron.  spiking=False gives the non-spiking twin (same weights, leaky ReLU-rate unit).
    """

    def __init__(self, c_in, c_out, k=5, spiking=True):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k)
        self.k, self.c_out, self.spiking = k, c_out, spiking
        self.tau = nn.Parameter(torch.empty(c_out).uniform_(0.0, 3.0))    # logit of beta: beta in [0.5, 0.95]

    def forward(self, x):
        """x [b,c_in,T] -> spikes [b,c_out,T]."""
        cur = self.conv(F.pad(x, (self.k - 1, 0))).unbind(-1)
        beta = torch.sigmoid(self.tau)
        v = torch.zeros(x.shape[0], self.c_out, device=x.device, dtype=x.dtype)
        s = torch.zeros_like(v)
        outs = []
        for i in cur:
            if self.spiking:
                v = torch.addcmul(i - s.detach(), beta, v)     # soft reset by the threshold (=1)
                s = spike_fn(v - 1.0)
            else:
                v = torch.addcmul((1 - beta) * i, beta, v)
                s = torch.relu(v)
            outs.append(s)
        return torch.stack(outs, -1)


class SpikingTCN(nn.Module):
    """Feed-forward hierarchy of LIFConv layers with temporal sum-pooling (x2) between layers.

    Pooling halves the clock of the next layer, so deeper layers integrate over longer time spans
    (delays of 0-0.26 s in layer 1, up to ~2.6 s in layer 4 for 64-ms input bins).
    The AF logit is a linear read-out of the last layer's firing rates over the window.
    """

    def __init__(self, n_in, widths=(64, 64, 128, 128), k=5, spiking=True):
        super().__init__()
        cs = [n_in, *widths]
        self.layers = nn.ModuleList([LIFConv(cs[i], cs[i + 1], k, spiking) for i in range(len(widths))])
        self.out = nn.Linear(widths[-1], 1)
        self.widths, self.k, self.spiking, self.n_in = tuple(widths), k, spiking, n_in

    @staticmethod
    def pool(x):
        T = x.shape[-1] // 2 * 2
        return x[..., :T].reshape(x.shape[0], x.shape[1], T // 2, 2).sum(-1)

    @torch.no_grad()
    def calibrate(self, x, target=0.05, iters=20):
        """Data-driven initialisation: rescale each layer's weights until its mean firing
        probability per neuron and step on batch x is close to `target` (avoids silent layers)."""
        if not self.spiking:
            return
        for i, layer in enumerate(self.layers):
            for _ in range(iters):
                r = layer(x).mean().item()
                if abs(r - target) < 0.1 * target:
                    break
                layer.conv.weight.mul_(min(2.0, max(0.5, (target / max(r, 1e-4)) ** 0.5)))
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.pool(x)

    def forward(self, x):
        """x [b,C,T] -> (logit [b], list of per-layer outputs [b,C_l,T_l])."""
        acts = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            acts.append(x)
            if i < len(self.layers) - 1:
                x = self.pool(x)
        return self.out(x.mean(-1)).squeeze(-1), acts


def tcn_energy(net, T, in_events, spikes):
    """Operation counts / energy (J) per window for SpikingTCN.

    Spiking: an input event or spike triggers one accumulate per outgoing synapse (k delays x
    neurons of the next layer); each neuron does one multiply-accumulate per step for its leak.
    Twin: dense multiply-accumulates at every step of every layer.
    in_events: mean input events per window; spikes: mean spikes per window of each layer.
    """
    w, k = net.widths, net.k
    Ts = [T // (2 ** i) for i in range(len(w))]
    leak = sum(c * t for c, t in zip(w, Ts))
    if net.spiking:
        fan = [k * c for c in w[1:]] + [1]
        synops = in_events * k * w[0] + sum(s * f for s, f in zip(spikes, fan))
        return {'synops': synops, 'macs': leak, 'energy_J': synops * E_AC + leak * E_MAC}
    cs = [net.n_in, *w]
    macs = sum(Ts[i] * cs[i] * k * cs[i + 1] for i in range(len(w))) + w[-1] + leak
    return {'synops': 0.0, 'macs': macs, 'energy_J': macs * E_MAC}


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, k, stride):
        super().__init__()
        self.c1 = nn.Conv1d(c_in, c_out, k, stride, k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(c_out)
        self.c2 = nn.Conv1d(c_out, c_out, k, 1, k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(c_out)
        self.sk = None if (stride == 1 and c_in == c_out) else nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm1d(c_out))

    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.sk is None else self.sk(x)))


class CNN(nn.Module):
    """Conventional 1-D ResNet on the raw 125-Hz waveform(s)."""

    def __init__(self, c_in, w=(16, 32, 64, 64)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, w[0], 15, 2, 7, bias=False), nn.BatchNorm1d(w[0]), nn.ReLU(), nn.MaxPool1d(2))
        blocks, c = [], w[0]
        for cw in w:
            blocks += [ResBlock(c, cw, 7, 2), ResBlock(cw, cw, 7, 1)]
            c = cw
        self.body = nn.Sequential(*blocks)
        self.fc = nn.Linear(c, 1)

    def forward(self, x):
        return self.fc(self.body(self.stem(x)).mean(-1)).squeeze(-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def cnn_macs(model, c_in, n=N):
    """Multiply-accumulates of one forward pass (conv + linear), counted with hooks."""
    macs = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv1d):
            macs[0] += out.shape[1] * out.shape[2] * mod.in_channels * mod.kernel_size[0] // mod.groups
        elif isinstance(mod, nn.Linear):
            macs[0] += mod.in_features * mod.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, c_in, n, device=next(model.parameters()).device))
    model.train(was)
    for h in hs:
        h.remove()
    return macs[0]


def seq_energy(n_in, n_h, T, in_events, s1, s2, spiking, rec=True):
    """Operation counts and energy (J) per window for SeqNet.

    Spiking: every input event / spike triggers one accumulate per outgoing synapse (event-driven),
    plus one multiply-accumulate per neuron and time step for the leak.
    Twin: dense multiply-accumulates at every time step.
    in_events, s1, s2: mean number of input events / layer-1 / layer-2 spikes per window.
    """
    fan1 = n_h + (n_h if rec else 0)          # layer-1 spike -> own recurrence + layer 2
    fan2 = 1 + (n_h if rec else 0)
    leak = (2 * n_h + 1) * T
    if spiking:
        synops = in_events * n_h + s1 * fan1 + s2 * fan2
        return {'synops': synops, 'macs': leak, 'energy_J': synops * E_AC + leak * E_MAC}
    macs = T * (n_in * n_h + n_h * n_h + (2 * n_h * n_h if rec else 0) + n_h) + leak
    return {'synops': 0.0, 'macs': macs, 'energy_J': macs * E_MAC}


# ---------------------------------------------------------------- metrics
def youden(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(y, p)
    return th[np.argmax(tpr - fpr)]


def metrics(y, p, thr):
    y, p = np.asarray(y), np.asarray(p)
    yh = p >= thr
    tp, fp, fn, tn = (yh & (y == 1)).sum(), (yh & (y == 0)).sum(), (~yh & (y == 1)).sum(), (~yh & (y == 0)).sum()
    return {'auroc': roc_auc_score(y, p), 'auprc': average_precision_score(y, p),
            'sens': tp / max(tp + fn, 1), 'spec': tn / max(tn + fp, 1), 'ppv': tp / max(tp + fp, 1),
            'f1': 2 * tp / max(2 * tp + fp + fn, 1), 'acc': (tp + tn) / len(y)}


def cluster_boot(y, p, groups, thr, B=1000, seed=0):
    """Patient-level (cluster) bootstrap 95% CIs for all metrics."""
    rng = np.random.default_rng(seed)
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(ug))]
    rows = []
    for _ in range(B):
        ii = np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))])
        if y[ii].min() == y[ii].max():
            continue
        rows.append(metrics(y[ii], p[ii], thr))
    r = pd.DataFrame(rows)
    return {k: (float(r[k].quantile(.025)), float(r[k].quantile(.975))) for k in r.columns}
