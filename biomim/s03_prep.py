"""Assemble extracted windows -> dataset.npz (preprocessed) + meta, and classical beat-interval features.

usage: python -I biomim/s03_prep.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

FS = bm.FS
SOS_QRS = butter(2, [8, 20], btype='band', fs=FS, output='sos')


def interval_feats(t, pre):
    """Irregularity features of a beat-time series (s)."""
    ibi = np.diff(t)
    ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
    k = ['n', 'mean', 'cv', 'nrmssd', 'pnn50', 'pnn10pct', 'sd1sd2', 'tpr', 'shen', 'mad', 'range']
    if len(ibi) < 8:
        return {f'{pre}_{i}': np.nan for i in k}
    d = np.diff(ibi)
    m = ibi.mean()
    sd1 = np.std(d) / np.sqrt(2)
    sd2 = np.sqrt(max(2 * np.var(ibi) - sd1 ** 2, 1e-12))
    mid = ibi[1:-1]
    tp = ((mid > ibi[:-2]) & (mid > ibi[2:])) | ((mid < ibi[:-2]) & (mid < ibi[2:]))
    h, _ = np.histogram(ibi / m, bins=16, range=(0.4, 1.6))
    ph = h[h > 0] / max(h.sum(), 1)
    v = [len(ibi), m, ibi.std() / m, np.sqrt(np.mean(d ** 2)) / m, np.mean(np.abs(d) > 0.05),
         np.mean(np.abs(d) > 0.1 * m), sd1 / sd2, tp.mean(), -(ph * np.log(ph)).sum(),
         np.median(np.abs(ibi - np.median(ibi))) / m, (ibi.max() - ibi.min()) / m]
    return {f'{pre}_{i}': float(x) for i, x in zip(k, v)}


def feats_chunk(x):
    rows = []
    for ecg, ppg in x:
        q = sosfiltfilt(SOS_QRS, ecg.astype(float)) ** 2
        q = np.convolve(q, np.ones(15) / 15, mode='same')
        pk, _ = find_peaks(q, distance=int(0.25 * FS), height=0.25 * np.percentile(q, 99))
        pp, _ = find_peaks(ppg, distance=int(0.3 * FS), prominence=0.25)
        rows.append({**interval_feats(pk / FS, 'ecg'), **interval_feats(pp / FS, 'ppg')})
    return rows


def main():
    wd = bm.D / 'win'
    metas, xs = [], []
    for f in sorted(wd.glob('meta_*.parquet')):
        m = pd.read_parquet(f)
        err = m[m.y < 0]
        if len(err):
            print(f.name, 'errors', len(err), err.cls.iloc[0])
        m = m[m.y >= 0]
        if len(m):
            x = np.load(wd / f.name.replace('meta', 'part').replace('parquet', 'npz'))['x']
            assert len(x) == len(m) and (m.row.to_numpy() == np.arange(len(m))).all()
            xs.append(x)
            metas.append(m)
    meta = pd.concat(metas, ignore_index=True)
    x = np.concatenate(xs)
    print('windows', x.shape, meta.groupby(['split', 'cls']).size().to_dict())
    print('subjects', meta.groupby('split').subject_id.nunique().to_dict())
    x = bm.preprocess(x)
    np.savez(bm.D / 'dataset.npz', x=x)
    chunks = np.array_split(x, 200)
    with ProcessPoolExecutor(20) as ex:
        rows = [r for c in ex.map(feats_chunk, chunks) for r in c]
    meta = pd.concat([meta, pd.DataFrame(rows)], axis=1)
    meta['subject_id'] = meta.subject_id.astype('int64')
    meta['y'] = meta.y.astype(int)
    meta.to_parquet(bm.D / 'dataset_meta.parquet', index=False)
    print(meta.groupby('cls')[['ecg_mean', 'ecg_nrmssd', 'ppg_nrmssd']].median())


if __name__ == '__main__':
    main()
