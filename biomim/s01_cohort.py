"""AF vs sinus-rhythm cohort: stable nurse-charted rhythm events covered by an II+PLETH segment.

Label rules
  AF : charted 'Atrial Fib' / 'AF (Atrial Fibrillation)'           (flutter excluded)
  SR : charted normal sinus / sinus tachycardia / sinus bradycardia (AV block, BBB, sinus arrhythmia excluded)
  stable: previous AND next rhythm chart of the subject carry the same class, each within 4 h.
Output: biomim/data/events.parquet (candidate events, <= CAND per subject and class) + subject split.
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path('F:/icu-ppg/biomim/data')
OUT.mkdir(parents=True, exist_ok=True)
CAND, N_CTRL, SEED = 40, 2000, 2026
AF = {'Atrial Fib', 'AF (Atrial Fibrillation)'}
SR = {'Normal Sinus', 'SR (Sinus Rhythm)', 'Sinus Tachy', 'ST (Sinus Tachycardia)', 'Sinus Brady', 'SB (Sinus Bradycardia)'}

r = pd.read_parquet('F:/icu-ppg/biomim/_rhythm_raw.parquet')
r['cls'] = np.where(r.v.isin(AF), 'AF', np.where(r.v.isin(SR), 'SR', 'other'))
r = r.sort_values(['SUBJECT_ID', 'CHARTTIME']).drop_duplicates(['SUBJECT_ID', 'CHARTTIME'], keep=False)
g = r.groupby('SUBJECT_ID')
lim = pd.Timedelta(hours=4)
ok = (
    (g.cls.shift(1) == r.cls) & (g.cls.shift(-1) == r.cls)
    & (r.CHARTTIME - g.CHARTTIME.shift(1) <= lim) & (g.CHARTTIME.shift(-1) - r.CHARTTIME <= lim)
)
e = r[ok & r.cls.isin(['AF', 'SR'])].copy()
print('stable events', e.cls.value_counts().to_dict(), 'subjects', e.groupby('cls').SUBJECT_ID.nunique().to_dict())

w = pd.read_parquet('F:/icu-ppg/data/derived/waveform_index.parquet')
w = w[w.in_subset & w.has_pleth & (w.fs == 125) & (w.duration_s >= 60)]
w = w[w.signals.str.split('|').apply(lambda s: 'II' in s)]
w = w[['subject_id', 'subject_dir', 'segment', 'start_time', 'end_time', 'n_samples']].sort_values('start_time')
e = e.rename(columns={'SUBJECT_ID': 'subject_id', 'CHARTTIME': 't'}).sort_values('t')
e['t'] = e.t.astype('datetime64[ms]')
e['subject_id'] = e.subject_id.astype('int64')
m = pd.merge_asof(e, w, left_on='t', right_on='start_time', by='subject_id', direction='backward')
m = m[m.end_time.notna() & (m.end_time > m.t)]
print('covered events', m.cls.value_counts().to_dict(), 'subjects', m.groupby('cls').subject_id.nunique().to_dict())

rng = np.random.default_rng(SEED)
af_subj = np.sort(m[m.cls == 'AF'].subject_id.unique())
ctrl_pool = np.setdiff1d(m.subject_id.unique(), r[r.cls == 'AF'].SUBJECT_ID.unique())
# controls: never charted AF, and no flutter either
flut = r[r.v.str.contains('flut', case=False)].SUBJECT_ID.unique()
ctrl_pool = np.setdiff1d(ctrl_pool, flut)
ctrl = np.sort(rng.choice(ctrl_pool, N_CTRL, replace=False))
m = m[m.subject_id.isin(np.concatenate([af_subj, ctrl]))]
m['u'] = rng.random(len(m))
m = m.sort_values('u').groupby(['subject_id', 'cls']).head(CAND).sort_values(['subject_id', 't'])
m['group'] = np.where(m.subject_id.isin(af_subj), 'af_patient', 'control')

subj = m.groupby('subject_id').group.first().reset_index()
subj['u'] = rng.random(len(subj))
subj['split'] = 'train'
for gname, s in subj.groupby('group'):
    q = s.u.rank(pct=True)
    subj.loc[s.index[q > 0.70], 'split'] = 'val'
    subj.loc[s.index[q > 0.80], 'split'] = 'test'
m = m.merge(subj[['subject_id', 'split']], on='subject_id')
m['y'] = (m.cls == 'AF').astype(int)
m = m[['subject_id', 'group', 'split', 't', 'v', 'cls', 'y', 'ITEMID', 'subject_dir', 'segment', 'start_time', 'end_time', 'n_samples']]
m.to_parquet(OUT / 'events.parquet', index=False)
print('candidates', len(m), m.groupby(['split', 'cls']).size().to_dict())
print(subj.groupby(['split', 'group']).size().to_dict())
