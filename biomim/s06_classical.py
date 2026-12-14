"""Classical baseline: beat-interval irregularity features -> gradient boosting.

usage: python -I biomim/s06_classical.py
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

meta = pd.read_parquet(bm.D / 'dataset_meta.parquet')
y = meta.y.to_numpy()
ix = {s: np.flatnonzero(meta.split.to_numpy() == s) for s in ('train', 'val', 'test')}
for mods in ('ecg', 'ppg', 'both'):
    cols = [c for c in meta.columns if c.startswith(('ecg_', 'ppg_') if mods == 'both' else f'{mods}_')]
    X = meta[cols].to_numpy(float)
    for seed in range(3):
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight='balanced', random_state=seed)
        clf.fit(X[ix['train']], y[ix['train']])
        pv, pt = clf.predict_proba(X[ix['val']])[:, 1], clf.predict_proba(X[ix['test']])[:, 1]
        thr = float(bm.youden(y[ix['val']], pv))
        name = f'classical_rr_{mods}_s{seed}'
        out = bm.O / 'runs' / name
        out.mkdir(parents=True, exist_ok=True)
        res = {'name': name, 'args': {'model': 'classical', 'front': 'rr', 'mods': mods, 'seed': seed, 'tag': ''},
               'params': len(cols), 'thr': thr, 'test': bm.metrics(y[ix['test']], pt, thr),
               'ci': bm.cluster_boot(y[ix['test']], pt, meta.subject_id.to_numpy()[ix['test']], thr)}
        np.save(out / 'pred_val.npy', pv)
        np.save(out / 'pred_test.npy', pt)
        json.dump(res, open(out / 'metrics.json', 'w'), indent=1, default=float)
        print(name, {k: round(float(v), 4) for k, v in res['test'].items()}, flush=True)
