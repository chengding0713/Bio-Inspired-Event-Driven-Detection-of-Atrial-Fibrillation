"""Aggregate runs -> tables (CSV) used in the manuscript.

usage: python -I biomim/s08_results.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

A0 = 0.25
pd.set_option('display.width', 250)

rows = []
for f in sorted((bm.O / 'runs').glob('*/metrics.json')):
    r = json.load(open(f))
    g = r['args']
    row = {'name': r['name'], 'model': g['model'], 'front': g.get('front', ''), 'mods': g['mods'], 'seed': g['seed'],
           'alpha': g.get('alpha', np.nan), 'bin': g.get('bin', np.nan), 'tag': g.get('tag', ''), 'params': r['params'],
           **r['test'], 'energy_uJ': r.get('energy_J', np.nan) * 1e6, 'synops': r.get('synops', np.nan),
           'macs': r.get('macs', np.nan), 'in_events': r.get('in_events', np.nan),
           'spikes': float(np.sum(r['spikes'])) if 'spikes' in r else np.nan, 'T': r.get('T', np.nan),
           'auroc_lo': r['ci']['auroc'][0], 'auroc_hi': r['ci']['auroc'][1], 'val_auroc': r.get('best_val_auroc', np.nan)}
    for i, s in enumerate(r.get('spikes', [])):
        row[f'spikes_l{i + 1}'] = s
    for k, v in r.get('robust', {}).items():
        row[f'rob_{k}'] = v['auroc']
        row[f'robsens_{k}'] = v['sens']
        row[f'robspec_{k}'] = v['spec']
        row[f'robev_{k}'] = v.get('in_events', np.nan)
    rows.append(row)
R = pd.DataFrame(rows)
R.loc[R.model == 'cnn', 'front'] = 'raw'
R.to_csv(bm.O / 'all_runs.csv', index=False)

met = ['auroc', 'auprc', 'sens', 'spec', 'f1', 'acc']


def agg(df, by):
    g = df.groupby(by, sort=False)
    out = g[met + ['energy_uJ', 'in_events', 'spikes', 'synops', 'macs']].mean()
    out = pd.concat([out, g[met + ['energy_uJ']].std().add_suffix('_sd')], axis=1)
    out['n_seeds'] = g.size()
    out['params'] = g.params.first()
    return out.reset_index()


is_main = (R.tag == '') & (((R.front.isin(['raw_lc', 'raw'])) & (R.alpha == A0) & (R.bin == 8)) | (R.model == 'classical'))
main = R[is_main]
T1 = agg(main, ['mods', 'model'])
T1.to_csv(bm.O / 'table_main.csv', index=False)
print('=== main'); print(T1.round(4).to_string())

fr = R[(R.model == 'snn') & (R.mods == 'both') & (R.bin == 8) & (R.tag == '') &
       (((R.front == 'raw_lc') & (R.alpha == A0)) | R.front.isin(['fb_env', 'fb_lc', 'fb_rate']))]
T2 = agg(fr, ['front', 'alpha'])
T2.to_csv(bm.O / 'table_frontend.csv', index=False)
print('=== front-end'); print(T2.round(4).to_string())

sw = R[(R.mods == 'both') & (R.seed == 0) & (R.front.isin(['raw_lc', 'raw']))]
cols = ['name', 'model', 'alpha', 'bin', 'tag', 'params', 'auroc', 'auprc', 'f1', 'in_events', 'spikes', 'synops', 'macs', 'energy_uJ']
sw[cols].to_csv(bm.O / 'table_sweeps.csv', index=False)
print('=== sweeps (seed 0)'); print(sw[cols].round(4).to_string())

rc = [c for c in R.columns if c.startswith('rob_')]
rob = R[(R.tag.isin(['', '_nomd'])) & (R.alpha == A0) & (R.bin == 8) & R.front.isin(['raw_lc', 'raw'])]
if rc:
    T3 = rob.groupby(['model', 'mods', 'tag'])[['auroc'] + rc].mean().reset_index()
    T3.to_csv(bm.O / 'table_robust.csv', index=False)
    print('=== robustness (AUROC)'); print(T3.round(3).T.to_string())

# seed-ensemble predictions, patient-clustered bootstrap for paired AUROC differences
meta = pd.read_parquet(bm.D / 'dataset_meta.parquet')
te = meta[meta.split == 'test']
y, grp = te.y.to_numpy(), te.subject_id.to_numpy()


def ens(model, mods):
    m = main[(main.model == model) & (main.mods == mods)]
    return np.mean([np.load(bm.O / 'runs' / n / 'pred_test.npy') for n in m.name], axis=0) if len(m) else None


ug, inv = np.unique(grp, return_inverse=True)
idx = [np.flatnonzero(inv == i) for i in range(len(ug))]
rng = np.random.default_rng(0)
boots = [np.concatenate([idx[j] for j in rng.integers(0, len(ug), len(ug))]) for _ in range(1000)]
rows = []
P = {(m, mods): ens(m, mods) for mods in ('both', 'ecg', 'ppg') for m in ('snn', 'twin', 'cnn', 'classical')}
for (m, mods), p in P.items():
    if p is None:
        continue
    b = [roc_auc_score(y[i], p[i]) for i in boots]
    row = {'mods': mods, 'model': m, 'ens_auroc': roc_auc_score(y, p), 'lo': np.percentile(b, 2.5), 'hi': np.percentile(b, 97.5)}
    ps = P[('snn', mods)]
    if m != 'snn' and ps is not None:
        d = [roc_auc_score(y[i], ps[i]) - roc_auc_score(y[i], p[i]) for i in boots]
        row.update(d_snn_minus=np.mean(d), d_lo=np.percentile(d, 2.5), d_hi=np.percentile(d, 97.5))
    rows.append(row)
# fusion vs single signal for the spiking network
for mods in ('ecg', 'ppg'):
    if P[('snn', 'both')] is not None and P[('snn', mods)] is not None:
        d = [roc_auc_score(y[i], P[('snn', 'both')][i]) - roc_auc_score(y[i], P[('snn', mods)][i]) for i in boots]
        rows.append({'mods': f'both-minus-{mods}', 'model': 'snn', 'd_snn_minus': np.mean(d), 'd_lo': np.percentile(d, 2.5), 'd_hi': np.percentile(d, 97.5)})
T4 = pd.DataFrame(rows)
T4.to_csv(bm.O / 'table_ensemble.csv', index=False)
print('=== seed-ensemble AUROC and paired differences (SNN - other)'); print(T4.round(4).to_string())
