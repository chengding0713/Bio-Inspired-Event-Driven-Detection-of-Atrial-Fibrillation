"""Corruption tests (GPU, serial) for finished runs that do not have them yet.

usage: python -I biomim/s07b_robust.py [--only main]   (main: main models + no-modality-dropout variants)
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

RUNS = Path('F:/icu-ppg/biomim/out/runs')
ap = argparse.ArgumentParser()
ap.add_argument('--only', default='main')
a = ap.parse_args()
for f in sorted(RUNS.glob('*/metrics.json')):
    r = json.load(open(f))
    g = r['args']
    if g['model'] == 'classical' or 'robust' in r:
        continue
    is_main = g.get('front', 'raw_lc') == 'raw_lc' and g['alpha'] == 0.25 and g['bin'] == 8 and g.get('tag', '') in ('', '_nomd')
    if a.only == 'main' and not is_main:
        continue
    args = ['--model', g['model'], '--front', g['front'], '--mods', g['mods'], '--alpha', str(g['alpha']), '--bin', str(g['bin']),
            '--seed', str(g['seed']), '--widths', g['widths'], '--ksyn', str(g['ksyn']), '--robust_only']
    if g.get('tag'):
        args += ['--tag', g['tag']]
    p = subprocess.run([sys.executable, '-I', 'F:/icu-ppg/biomim/s05_train.py', *args], capture_output=True, text=True)
    print(r['name'], 'rc', p.returncode, (p.stdout.strip().splitlines() or [''])[-1][:230], flush=True)
    if p.returncode:
        print(p.stderr[-600:], flush=True)
