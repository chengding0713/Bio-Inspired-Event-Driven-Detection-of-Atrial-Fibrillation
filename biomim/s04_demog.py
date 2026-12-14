"""Cohort table: subjects, windows, age, sex, heart rate by split and class.

usage: python -I biomim/s04_demog.py   -> out/table_cohort.csv
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

M = 'G:/mimic-iii-clinical-database-1.4/'
meta = pd.read_parquet(bm.D / 'dataset_meta.parquet')
pat = pd.read_csv(M + 'PATIENTS.csv', usecols=['SUBJECT_ID', 'GENDER', 'DOB'], parse_dates=['DOB'])
meta = meta.merge(pat, left_on='subject_id', right_on='SUBJECT_ID', how='left')
# age at the window (shifted dates; >89 y are recorded as ~300 y -> set to 90)
age = (meta.t.dt.year - meta.DOB.dt.year) - ((meta.t.dt.month < meta.DOB.dt.month)).astype(int)
meta['age'] = np.where(age > 120, 90, age)
rows = []
for split in ('train', 'val', 'test', 'all'):
    m = meta if split == 'all' else meta[meta.split == split]
    s = m.groupby('subject_id').agg(age=('age', 'median'), male=('GENDER', lambda g: g.iloc[0] == 'M'), af=('y', 'max'))
    rows.append({
        'split': split, 'subjects': len(s), 'subjects_with_AF_windows': int(s.af.sum()),
        'windows': len(m), 'AF_windows': int(m.y.sum()), 'SR_windows': int((m.y == 0).sum()),
        'age_median': s.age.median(), 'age_q1': s.age.quantile(.25), 'age_q3': s.age.quantile(.75),
        'male_pct': 100 * s.male.mean(),
        'hr_AF_median': 60 / m[m.y == 1].ecg_mean.median(), 'hr_SR_median': 60 / m[m.y == 0].ecg_mean.median(),
        'metavision_pct': 100 * (m.v.str.contains(r'\(')).mean(),
    })
t = pd.DataFrame(rows)
bm.O.mkdir(parents=True, exist_ok=True)
t.to_csv(bm.O / 'table_cohort.csv', index=False)
print(t.T.to_string())
print(meta.v.value_counts().to_string())
