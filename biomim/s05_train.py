"""Train / evaluate one model configuration.

usage: python -I biomim/s05_train.py --model snn|twin|cnn --front raw_lc|fb_lc|fb_env|lin_lc|fb_rate
           --mods ecg|ppg|both [--alpha 0.25] [--bin 8] [--seed 0] [--arch tcn|rec] ...
Writes out/runs/<name>/{metrics.json, pred_val.npy, pred_test.npy, model.pt}.
  --skip_robust : train + test only;  --robust_only : load the trained model, run the corruption tests.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402


def corrupt(x, mod, snr_db, rng):
    """Add band-limited noise to one modality of preprocessed windows (no re-normalisation).

    ppg: 0.5-5 Hz 'motion-like' noise; ecg: 5-40 Hz 'EMG-like' noise.  snr_db=None -> channel lost (zeros).
    """
    x = x.copy()
    c = 0 if mod == 'ecg' else 1
    if snr_db is None:
        x[:, c] = 0
        return x
    sos = butter(2, (0.5, 5.0) if mod == 'ppg' else (5.0, 40.0), btype='band', fs=bm.FS, output='sos')
    nz = sosfiltfilt(sos, rng.standard_normal(x[:, c].shape), axis=-1)
    nz /= nz.std(-1, keepdims=True)
    amp = x[:, c].std(-1, keepdims=True) / (10 ** (snr_db / 20))
    x[:, c] = (x[:, c] + amp * nz).astype(np.float32)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='snn')
    ap.add_argument('--arch', default='tcn')
    ap.add_argument('--front', default='raw_lc')
    ap.add_argument('--mods', default='both')
    ap.add_argument('--alpha', type=float, default=0.25)
    ap.add_argument('--bin', type=int, default=8)
    ap.add_argument('--k', type=int, default=8, help='filterbank channels per signal')
    ap.add_argument('--widths', default='64,64,128,128')
    ap.add_argument('--ksyn', type=int, default=5, help='delay-line synapses per connection (tcn)')
    ap.add_argument('--hid', type=int, default=128, help='hidden size (rec)')
    ap.add_argument('--norec', action='store_true')
    ap.add_argument('--adapt', action='store_true')
    ap.add_argument('--delays', default='0')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--moddrop', type=float, default=0.15)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--rmax', type=float, default=0.05)
    ap.add_argument('--rate0', type=float, default=0.05, help='initial firing probability per neuron and step (calibration)')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--tag', default='')
    ap.add_argument('--encode_only', action='store_true')
    ap.add_argument('--skip_robust', action='store_true')
    ap.add_argument('--robust_only', action='store_true')
    ap.add_argument('--dev', default='cuda')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--gamma', type=float, default=-1, help='surrogate-gradient height (default 1 for tcn, 0.3 for rec)')
    ap.add_argument('--slope', type=float, default=5.0)
    a = ap.parse_args()
    bm.SG_GAMMA = a.gamma if a.gamma > 0 else (1.0 if a.arch == 'tcn' else 0.3)
    bm.SG_SLOPE = a.slope
    dev ='cuda' if (a.model == 'cnn' or a.robust_only) else a.dev
    fdev = 'cuda' if (a.robust_only or a.encode_only or not a.skip_robust or dev == 'cuda') else 'cpu'
    torch.set_num_threads(a.threads)
    mods = ('ecg', 'ppg') if a.mods == 'both' else (a.mods,)
    name = f'{a.model}_{a.front if a.model != "cnn" else "raw"}_{a.mods}_a{a.alpha}_b{a.bin}_s{a.seed}{a.tag}'
    out = bm.O / 'runs' / name
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    x, meta = bm.load_raw()
    y = meta.y.to_numpy()
    ix = {s: np.flatnonzero(meta.split.to_numpy() == s) for s in ('train', 'val', 'test')}
    yt = torch.from_numpy(y).float().to(dev)
    pos_w = torch.tensor((y[ix['train']] == 0).sum() / max((y[ix['train']] == 1).sum(), 1), device=dev)
    seq = a.model in ('snn', 'twin')
    T = bm.N // a.bin

    if seq:
        # the front end always processes both signals; single-modality models read a channel subset
        fe = bm.FrontEnd(a.front, ('ecg', 'ppg'), a.k, a.alpha, a.bin, fdev)
        cf = bm.O / 'cache' / f'{a.front}_a{a.alpha}_b{a.bin}_k{a.k}.pt'
        t0 = time.time()
        if cf.exists():
            c = torch.load(cf)
            fe.sigma, enc = c['sigma'].to(fdev), c['enc']
        else:
            fe.fit(x[ix['train']])
            enc = fe.encode(x)
            cf.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'sigma': fe.sigma.cpu(), 'enc': enc}, cf)
        print('encoded', tuple(enc.shape), enc.dtype, f'{time.time() - t0:.0f}s',
              'events/window', enc.float().sum().item() / len(enc) if a.front != 'fb_rate' else '-', flush=True)
        if a.encode_only:
            return
        sel = torch.tensor(sum((fe.channels(m) for m in mods), []), device=dev)
        enc = enc.to(dev)[:, sel].contiguous()
        x = {'test': x[ix['test']].copy()}      # only the test waveforms are needed again (robustness)
        n_in = enc.shape[1]
        per_mod = n_in // len(mods)
        if a.arch == 'tcn':
            net = bm.SpikingTCN(n_in, [int(w) for w in a.widths.split(',')], a.ksyn, spiking=a.model == 'snn').to(dev)
        else:
            delays = [int(d) for d in a.delays.split(',')]
            net = bm.SeqNet(n_in, a.hid, spiking=a.model == 'snn', rec=not a.norec, adapt=a.adapt, delays=delays).to(dev)

        def batch(idx, train=False):
            xb = enc[idx].float()
            if train and len(mods) == 2 and a.moddrop > 0:
                u = torch.rand(len(idx), device=dev)
                xb[u < a.moddrop, :per_mod] = 0
                xb[u > 1 - a.moddrop, per_mod:] = 0
            return xb
    else:
        ch = [0 if m == 'ecg' else 1 for m in mods]
        xr = torch.from_numpy(x[:, ch]).to(dev)
        n_in = len(ch)
        net = bm.CNN(n_in).to(dev)

        def batch(idx, train=False):
            xb = xr[idx]
            if train and len(mods) == 2 and a.moddrop > 0:
                xb = xb.clone()
                u = torch.rand(len(idx), device=dev)
                xb[u < a.moddrop, 0] = 0
                xb[u > 1 - a.moddrop, 1] = 0
            return xb

    out.mkdir(parents=True, exist_ok=True)
    if seq and a.arch == 'tcn' and not a.robust_only:
        net.calibrate(batch(torch.from_numpy(ix['train'][:512]).to(dev)), a.rate0)
    print(name, 'params', bm.n_params(net), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = max(1, a.epochs * (len(ix['train']) // a.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)

    @torch.no_grad()
    def predict(idx, xin=None):
        """Probabilities and (sequence models) mean activity per window of every layer."""
        net.eval()
        ps, sp = [], None
        for i in range(0, len(idx), 1024):
            xb = batch(idx[i:i + 1024]) if xin is None else xin[i:i + 1024].float()
            if seq:
                lg, acts = net(xb)
                s = [h.abs().sum().item() for h in acts]
                sp = s if sp is None else [p + q for p, q in zip(sp, s)]
            else:
                lg = net(xb)
            ps.append(torch.sigmoid(lg).cpu().numpy())
        return np.concatenate(ps), [s / len(idx) for s in sp] if sp else []

    best, best_state, hist, n_skip = -1, None, [], 0
    g = torch.Generator(device='cpu').manual_seed(a.seed)
    tr = torch.from_numpy(ix['train'])
    t0 = time.time()
    for ep in range(0 if a.robust_only else a.epochs):
        net.train()
        perm = tr[torch.randperm(len(tr), generator=g)]
        tot = 0.0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            j = perm[i:i + a.bs].to(dev)
            xb = batch(j, True)
            if seq:
                lg, acts = net(xb)
                # sparsity: penalise a layer only when its mean firing probability exceeds rmax
                reg = a.lam * sum(F.relu(h.mean() - a.rmax) for h in acts) if a.model == 'snn' else 0.0
            else:
                lg, reg = net(xb), 0.0
            loss = F.binary_cross_entropy_with_logits(lg, yt[j], pos_weight=pos_w) + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
            else:
                n_skip += 1
            sched.step()
            tot += loss.item()
        pv, sp = predict(ix['val'])
        auc = roc_auc_score(y[ix['val']], pv)
        hist.append({'epoch': ep, 'loss': tot / (len(perm) // a.bs), 'val_auroc': auc, 'spikes': sp})
        print(f'ep {ep} loss {hist[-1]["loss"]:.4f} val {auc:.4f} spikes {"/".join(f"{s:.0f}" for s in sp)} {time.time() - t0:.0f}s', flush=True)
        if auc > best:
            best, best_state = auc, {k: v.detach().clone() for k, v in net.state_dict().items()}
    if a.robust_only:
        net.load_state_dict(torch.load(out / 'model.pt', map_location=dev))
    else:
        net.load_state_dict(best_state)
        torch.save(best_state, out / 'model.pt')
        pv, _ = predict(ix['val'])
        pt, sp = predict(ix['test'])
        thr = float(bm.youden(y[ix['val']], pv))
        res = {'name': name, 'args': vars(a), 'params': bm.n_params(net), 'thr': thr, 'best_val_auroc': best,
               'val': bm.metrics(y[ix['val']], pv, thr),
               'test': bm.metrics(y[ix['test']], pt, thr), 'hist': hist, 'train_s': time.time() - t0, 'skipped_steps': n_skip,
               'ci': bm.cluster_boot(y[ix['test']], pt, meta.subject_id.to_numpy()[ix['test']], thr)}
        if seq:
            ev = enc[ix['test']].float().abs().sum().item() / len(ix['test']) if a.front != 'fb_rate' else float('nan')
            res.update(in_events=ev, n_in=n_in, T=T, spikes=sp)
            if a.arch == 'tcn':
                if a.front == 'fb_rate' and a.model == 'snn':
                    # analogue drive: the first layer is a dense multiply-accumulate at every step
                    e = bm.tcn_energy(net, T, 0.0, sp)
                    d = T * n_in * net.k * net.widths[0]
                    e['macs'] += d
                    e['energy_J'] += d * bm.E_MAC
                else:
                    e = bm.tcn_energy(net, T, ev, sp)
            else:
                nd = len(delays)
                e = bm.seq_energy(n_in * nd, a.hid, T, ev * nd, sp[0], sp[1], a.model == 'snn', not a.norec)
                if a.adapt and a.model == 'snn':
                    e['macs'] += 2 * a.hid * T
                    e['energy_J'] += 2 * a.hid * T * bm.E_MAC
            res.update(e)
        else:
            macs = bm.cnn_macs(net, n_in)
            res.update({'macs': macs, 'synops': 0.0, 'energy_J': macs * bm.E_MAC})
        np.save(out / 'pred_val.npy', pv)
        np.save(out / 'pred_test.npy', pt)
        json.dump(res, open(out / 'metrics.json', 'w'), indent=1, default=float)
        print('TEST', json.dumps(res['test'], default=float), 'energy_uJ', res['energy_J'] * 1e6, flush=True)
    if a.skip_robust:
        return

    # robustness: corrupt / drop one modality at test time (models and threshold unchanged)
    res = json.load(open(out / 'metrics.json'))
    thr = res['thr']
    rob = {}
    xt = x['test'] if seq else x[ix['test']]
    for mi, mod in enumerate(('ecg', 'ppg')):
        if mod not in mods:
            continue
        for si, snr in enumerate((20, 10, 0, -10, None)):
            # the same noise realisation for every model; encoded corrupted test sets are cached
            rng = np.random.default_rng(1234 + 10 * mi + si)
            rf = bm.O / 'cache' / f'rob_{a.front}_a{a.alpha}_b{a.bin}_k{a.k}_{mod}_{snr}.pt'
            if seq and rf.exists():
                xin = torch.load(rf).to(dev)[:, sel]
            elif seq:
                e = fe.encode(corrupt(xt, mod, snr, rng))
                torch.save(e, rf)
                xin = e.to(dev)[:, sel]
            else:
                xin = torch.from_numpy(corrupt(xt, mod, snr, rng)[:, ch]).to(dev)
            p, sp = predict(ix['test'], xin)
            m = bm.metrics(y[ix['test']], p, thr)
            if seq and a.model == 'snn' and a.front != 'fb_rate':
                m['in_events'] = xin.float().sum().item() / len(p)
                m['spikes'] = sum(sp)
            rob[f'{mod}_{"lost" if snr is None else snr}'] = m
    res['robust'] = rob
    json.dump(res, open(out / 'metrics.json', 'w'), indent=1, default=float)
    print('ROBUST', {k: round(v['auroc'], 4) for k, v in rob.items()}, flush=True)


if __name__ == '__main__':
    main()
