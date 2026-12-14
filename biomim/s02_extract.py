"""Extract one synchronous 30-s ECG(II)+PPG window (125 Hz) per charted rhythm event.

For every candidate event the part of [t-60 s, t+60 s) inside the covering segment is read and the
first 30-s sub-window (10-s steps) passing rhythm-agnostic quality checks is kept.  The checks
(finite, not flat, not clipped, plausible QRS count) deliberately avoid periodicity / template
criteria, which would preferentially reject AF.
usage: python -I biomim/s02_extract.py [--workers 6]
Output: biomim/data/win/part_<k>.npz (x: [n,2,3750] float32, ecg then ppg) + meta parquet.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

ROOT = Path('G:/mimic3wdb-matched/ppg_ecg')
OUT = Path('F:/icu-ppg/biomim/data')
FS, N, KEEP = 125, 3750, 20
SOS_QRS = butter(2, [8, 20], btype='band', fs=FS, output='sos')


def quality(ecg, ppg):
    """Rhythm-agnostic checks. Returns (ok, n_qrs)."""
    for x in (ecg, ppg):
        if not np.isfinite(x).all():
            return False, 0
        d = np.diff(x)
        if (d == 0).mean() > 0.35 or np.ptp(x) < 1e-6:
            return False, 0
        lo, hi = x.min(), x.max()
        if ((x == lo) | (x == hi)).mean() > 0.05:
            return False, 0
    # every 5-s block must carry signal (lead-off / probe-off inside the window)
    for x in (ecg, ppg):
        b = x.reshape(6, -1)
        sd = b.std(1)
        if sd.min() < 0.1 * np.median(sd):
            return False, 0
    q = sosfiltfilt(SOS_QRS, ecg) ** 2
    q = np.convolve(q, np.ones(15) / 15, mode='same')
    pk, _ = find_peaks(q, distance=int(0.25 * FS), height=0.25 * np.percentile(q, 99))
    return 15 <= len(pk) <= 100, len(pk)   # 30-200 bpm


def run_subject(sid, ev):
    import wfdb

    out, meta = [], []
    count = {0: 0, 1: 0}
    for r in ev.itertuples():
        if count[r.y] >= KEEP:
            continue
        try:
            seg0 = pd.Timestamp(r.start_time)
            a = max(0, int(round((pd.Timestamp(r.t) - seg0).total_seconds() * FS)) - 60 * FS)
            b = min(int(r.n_samples), a + 120 * FS)
            if b - a < N:
                continue
            rec = wfdb.rdrecord(str(ROOT / r.subject_dir / r.segment), sampfrom=a, sampto=b)
            names = [s.upper() for s in rec.sig_name]
            if 'II' not in names:
                continue
            ip = next((i for i, s in enumerate(names) if s.startswith('PLETH')), None)
            if ip is None:
                continue
            ecg, ppg = rec.p_signal[:, names.index('II')], rec.p_signal[:, ip]
            for s in range(0, len(ecg) - N + 1, 10 * FS):
                ok, nq = quality(ecg[s:s + N], ppg[s:s + N])
                if ok:
                    out.append(np.stack([ecg[s:s + N], ppg[s:s + N]]).astype(np.float32))
                    meta.append({'subject_id': sid, 't': r.t, 'y': r.y, 'cls': r.cls, 'v': r.v, 'group': r.group,
                                 'split': r.split, 'segment': r.segment, 'samp0': a + s, 'n_qrs': nq})
                    count[r.y] += 1
                    break
        except Exception as ex:  # noqa: BLE001
            meta.append({'subject_id': sid, 't': r.t, 'y': -1, 'cls': f'ERR {type(ex).__name__}: {ex}'[:120]})
    return sid, out, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    ev = pd.read_parquet(OUT / 'events.parquet')
    wd = OUT / 'win'
    wd.mkdir(exist_ok=True)
    done = set()
    for f in wd.glob('done_*.txt'):
        done |= {int(s) for s in f.read_text().split()}
    part = len(list(wd.glob('part_*.npz')))
    todo = [(sid, g) for sid, g in ev.groupby('subject_id') if sid not in done]
    print('subjects todo', len(todo), 'done', len(done), flush=True)
    X, M, sids, t0, nw = [], [], [], time.time(), 0

    def flush():
        nonlocal X, M, sids, part
        if sids:
            if X:
                np.savez(wd / f'part_{part:04d}.npz', x=np.stack(X))
            pd.DataFrame(M).to_parquet(wd / f'meta_{part:04d}.parquet', index=False)
            (wd / f'done_{part:04d}.txt').write_text(' '.join(map(str, sids)))
            part += 1
            X, M, sids = [], [], []

    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_subject, sid, g) for sid, g in todo]
        for i, f in enumerate(as_completed(futs)):
            sid, out, meta = f.result()
            ok = [m for m in meta if m['y'] >= 0]
            for j, m in enumerate(ok):
                m['part'], m['row'] = part, len(X) + j
            X += out
            M += meta
            sids.append(sid)
            nw += len(out)
            if len(X) >= 5000:
                flush()
            if (i + 1) % 100 == 0:
                print(f'  {i + 1}/{len(todo)} subjects, windows {nw}, {time.time() - t0:.0f}s', flush=True)
        flush()
    print('done', nw, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
