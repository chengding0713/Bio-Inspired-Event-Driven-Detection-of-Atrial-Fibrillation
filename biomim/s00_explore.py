"""Explore charted rhythm values and II+PLETH waveform coverage."""
import sys

import duckdb
import pandas as pd
import yaml

sys.path.insert(0, 'F:/icu-ppg')
from src.confounders.rhythm import categorize  # noqa: E402

con = duckdb.connect()
p = 'F:/icu-ppg/data/derived/CHARTEVENTS.parquet'
print(con.sql(f"describe select * from '{p}'").df()[['column_name', 'column_type']].to_string())
r = con.sql(
    f"select SUBJECT_ID, ITEMID, CHARTTIME, trim(VALUE) v from '{p}' "
    "where ITEMID in (212,220048) and VALUE is not null and coalesce(ERROR,0)=0"
).df()
print(len(r), r.SUBJECT_ID.nunique())
cats = yaml.safe_load(open('F:/icu-ppg/config/labels.yaml', encoding='utf-8'))['mimic']['rhythm_categories']
print(cats)
r['rhythm'] = categorize(r.v, cats)
print(r.groupby('rhythm').v.value_counts().groupby(level=0).head(12).to_string())
w = pd.read_parquet('F:/icu-ppg/data/derived/waveform_index.parquet')
w = w[w.in_subset & w.has_pleth & (w.fs == 125)]
w = w[w.signals.str.split('|').apply(lambda s: 'II' in s)]
print('segments with II+PLETH', len(w), 'subjects', w.subject_id.nunique(), 'hours', w.duration_s.sum() / 3600)
r = r[r.SUBJECT_ID.isin(set(w.subject_id))]
print('rhythm charts in wave subjects', len(r))
print(r.rhythm.value_counts())
print(r.groupby('rhythm').SUBJECT_ID.nunique())
r.to_parquet('F:/icu-ppg/biomim/_rhythm_raw.parquet', index=False)
