"""Run the experiment sets (resumable: skips finished runs).

Sequence models train on the GPU, `--par` at a time; the CNN runs take a GPU slot as well.
Corruption tests run afterwards, serially.
usage: python -I biomim/s07_queue.py --set main|front|sweep [--par 3]
"""
import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = sys.executable
RUNS = Path('F:/icu-ppg/biomim/out/runs')
LOG = Path('F:/icu-ppg/biomim/out/logs')
A0 = 0.25          # main event threshold (channel s.d.)
COMMON = {}        # filled from the command line (--widths, --epochs)


def cfg(model='snn', front='raw_lc', mods='both', alpha=A0, bin=8, seed=0, tag='', **kw):
    name = f'{model}_{front if model != "cnn" else "raw"}_{mods}_a{alpha}_b{bin}_s{seed}{tag}'
    args = ['--model', model, '--front', front, '--mods', mods, '--alpha', str(alpha), '--bin', str(bin), '--seed', str(seed)]
    if tag:
        args += ['--tag', tag]
    for k, v in {**COMMON, **kw}.items():
        args += [f'--{k}'] if v is True else [f'--{k}', str(v)]
    return name, args


def sets():
    S = {}
    S['main'] = [cfg(m, mods=mods, seed=seed) for seed in (0, 1, 2) for mods in ('both', 'ecg', 'ppg') for m in ('snn', 'twin', 'cnn')]
    # front-end comparison (spiking network, ECG + PPG): cochlear variants vs broadband events
    S['front'] = [cfg(front=f, alpha=al, seed=seed) for seed in (0, 1, 2)
                  for f, al in (('fb_env', 0.5), ('fb_lc', 1.0), ('fb_rate', A0))]
    sw = [cfg(alpha=al) for al in (0.1, 0.5, 1.0, 2.0)]
    sw += [cfg(bin=b) for b in (4, 16)]
    sw += [cfg(ksyn=1, tag='_k1'), cfg(ksyn=3, tag='_k3'), cfg(moddrop=0.0, tag='_nomd'), cfg(lam=0.0, tag='_lam0'),
           cfg('twin', moddrop=0.0, tag='_nomd'), cfg('cnn', moddrop=0.0, tag='_nomd')]
    S['sweep'] = sw
    return S


SLOTS = None       # queue of free device slots ('cuda' or 'cpu')


def run(job):
    name, args = job
    if (RUNS / name / 'metrics.json').exists():
        return
    is_cnn = args[1] == 'cnn'
    slot = 'cuda' if is_cnn else SLOTS.get()      # the CNN is small and fast: it shares the GPU
    try:
        t0 = time.time()
        with open(LOG / f'{name}.log', 'w') as f:
            r = subprocess.run([PY, '-I', 'F:/icu-ppg/biomim/s05_train.py', *args, '--skip_robust', '--dev', slot, '--threads', '1'],
                               stdout=f, stderr=subprocess.STDOUT)
        print(f'{name} [{slot}] rc={r.returncode} {time.time() - t0:.0f}s', flush=True)
    finally:
        if not is_cnn:
            SLOTS.put(slot)


def robust(job):
    name, args = job
    f = RUNS / name / 'metrics.json'
    if not f.exists() or 'robust' in json.load(open(f)):
        return
    with open(LOG / f'{name}.log', 'a') as lf:
        r = subprocess.run([PY, '-I', 'F:/icu-ppg/biomim/s05_train.py', *args, '--robust_only'], stdout=lf, stderr=subprocess.STDOUT)
    print(f'{name} robust rc={r.returncode}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--gpu', type=int, default=2, help='sequence-model jobs sharing the GPU')
    ap.add_argument('--cpu', type=int, default=10, help='sequence-model jobs on single CPU threads')
    ap.add_argument('--widths', default='')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--norobust', action='store_true')
    a = ap.parse_args()
    LOG.mkdir(parents=True, exist_ok=True)
    COMMON['epochs'] = a.epochs
    if a.widths:
        COMMON['widths'] = a.widths
    jobs = [j for s in a.set.split(',') for j in sets()[s]]
    print(len(jobs), 'jobs', flush=True)
    # encode every distinct front-end configuration once, serially (cached on disk)
    seen = set()
    for name, args in jobs:
        d = dict(zip(args[:12:2], args[1:12:2]))
        key = (d['--front'], d['--alpha'], d['--bin'])
        if d['--model'] == 'cnn' or key in seen or (RUNS / name / 'metrics.json').exists():
            continue
        seen.add(key)
        t0 = time.time()
        subprocess.run([PY, '-I', 'F:/icu-ppg/biomim/s05_train.py', '--front', key[0], '--alpha', key[1], '--bin', key[2], '--encode_only'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        print('encoded', key, f'{time.time() - t0:.0f}s', flush=True)
    import queue
    SLOTS = queue.Queue()
    for s in ['cuda'] * a.gpu + ['cpu'] * a.cpu:
        SLOTS.put(s)
    # CNN jobs first in their own thread; sequence jobs fill the device slots
    with ThreadPoolExecutor(a.gpu + a.cpu) as ex, ThreadPoolExecutor(1) as cx:
        fc = [cx.submit(run, j) for j in jobs if j[1][1] == 'cnn']
        list(ex.map(run, [j for j in jobs if j[1][1] != 'cnn']))
        [f.result() for f in fc]
    if not a.norobust:
        for j in jobs:
            robust(j)
