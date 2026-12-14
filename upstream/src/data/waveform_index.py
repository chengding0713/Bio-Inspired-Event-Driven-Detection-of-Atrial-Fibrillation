"""Segment-level index of the MIMIC-III Waveform Database Matched Subset.

Source: the header index built by tools/scan_index.py (all .hea text of every
zip, keyed by zip member name), so the 1.6 TB of zips never have to be read
again. Output: data/derived/waveform_index.parquet, one row per segment.

Segment timing: the master header gives base_time/base_date; each segment
starts at base + (samples of all earlier segments and "~" gaps) / fs.
The record name date/hh-mm is used only as a fallback.
"""

import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ECG_LEADS = {"I", "II", "III", "V", "AVR", "AVL", "AVF", "MCL", "MCL1"}
ECG_LEADS |= {"V1", "V2", "V3", "V4", "V5", "V6", "ECG"}
MASTER_RE = re.compile(r"p(\d{6})-(\d{4})-(\d\d)-(\d\d)-(\d\d)-(\d\d)$")


def is_pleth(name: str) -> bool:
    """PLETH, PLETH L, PLETH R, PLETHr, PLETHl."""
    return name.upper().startswith("PLETH")


def is_ecg(name: str) -> bool:
    return name.upper() in ECG_LEADS


def _lines(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]


def parse_base_datetime(fields: list[str], record: str) -> datetime:
    """Base date/time from a master record line, falling back to the record name."""
    # fields: name/nseg nsig fs nsamp [base_time [base_date]]
    if len(fields) >= 6:
        t = fields[4]
        fmt = "%H:%M:%S.%f" if "." in t else "%H:%M:%S"
        tt = datetime.strptime(t, fmt)
        d = datetime.strptime(fields[5], "%d/%m/%Y")
        return d.replace(
            hour=tt.hour, minute=tt.minute, second=tt.second, microsecond=tt.microsecond
        )
    m = MASTER_RE.match(record)
    _, y, mo, dd, hh, mi = m.groups()
    return datetime(int(y), int(mo), int(dd), int(hh), int(mi))


@dataclass
class SegmentHeader:
    fs: float
    n_samples: int
    signals: list[str]


def parse_segment_header(text: str) -> SegmentHeader:
    lines = _lines(text)
    first = lines[0].split()
    fs = float(first[2].split("/")[0].split("(")[0])
    n = int(first[3]) if len(first) > 3 else 0
    sigs = []
    for ln in lines[1:]:
        parts = ln.split()
        sigs.append(" ".join(parts[8:]) if len(parts) > 8 else "")
    return SegmentHeader(fs, n, sigs)


def parse_master(name: str, text: str, headers: dict[str, str]) -> list[dict]:
    """Rows for all segments of one multi-segment master record."""
    d, base = name.rsplit("/", 1)
    record = base[:-4]
    lines = _lines(text)
    first = lines[0].split()
    fs = float(first[2].split("/")[0])
    t0 = parse_base_datetime(first, record)
    location = None
    for ln in text.splitlines():
        if ln.startswith("# Location:"):
            location = ln.split(":", 1)[1].strip()
    rows, offset, idx = [], 0, 0
    for ln in lines[1:]:
        seg, n = ln.split()[:2]
        n = int(n)
        if seg != "~" and not seg.endswith("_layout"):
            h = headers.get(f"{d}/{seg}.hea")
            if h is not None:
                sh = parse_segment_header(h)
                start = t0 + timedelta(seconds=offset / fs)
                rows.append(
                    {
                        "subject_id": int(record[1:7]),
                        "subject_dir": d,
                        "record": record,
                        "segment": seg,
                        "seg_idx": idx,
                        "fs": sh.fs,
                        "n_samples": n,
                        "start_time": start,
                        "end_time": start + timedelta(seconds=n / sh.fs),
                        "signals": "|".join(sh.signals),
                        "has_pleth": any(is_pleth(s) for s in sh.signals),
                        "has_ecg": any(is_ecg(s) for s in sh.signals),
                        "location": location,
                    }
                )
                idx += 1
        offset += n
    return rows


def build_index(index_dir: Path, limit_groups: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for path in sorted(Path(index_dir).glob("p*.json")):
        group = path.stem
        if limit_groups and group not in limit_groups:
            continue
        with open(path, encoding="utf-8") as f:
            headers = json.load(f)["headers"]
        for name, text in headers.items():
            base = name.rsplit("/", 1)[-1]
            if base.endswith(".hea") and MASTER_RE.match(base[:-4]):
                for r in parse_master(name, text, headers):
                    r["zip"] = group
                    rows.append(r)
    df = pd.DataFrame(rows)
    for c in ("start_time", "end_time"):
        df[c] = df[c].astype("datetime64[ms]")
    df["duration_s"] = df["n_samples"] / df["fs"]
    # segments whose .dat is in the PPG+ECG extraction manifest (tools/selection.json)
    sel = Path(index_dir).parent / "selection.json"
    if sel.exists():
        with open(sel, encoding="utf-8") as f:
            files = {x for g in json.load(f).values() for x in g["files"]}
        df["in_subset"] = [f"{d}/{s}.dat" in files for d, s in zip(df.subject_dir, df.segment, strict=True)]
    return df


def segments_for_window(
    idx: pd.DataFrame, subject_id: int, start: datetime, end: datetime
) -> pd.DataFrame:
    """PLETH segments of a subject overlapping [start, end)."""
    s = idx[(idx.subject_id == subject_id) & idx.has_pleth]
    s = s[(s.start_time < np.datetime64(end)) & (s.end_time > np.datetime64(start))]
    return s.sort_values("start_time")


def load_pleth(
    idx: pd.DataFrame, wave_root: Path, subject_id: int, start: datetime, end: datetime
) -> tuple[np.ndarray, float]:
    """PLETH samples on a regular grid covering [start, end); NaN where no signal."""
    return load_channel(idx, wave_root, subject_id, start, end, is_pleth, "has_pleth")


def load_channel(
    idx: pd.DataFrame,
    wave_root: Path,
    subject_id: int,
    start: datetime,
    end: datetime,
    match=is_pleth,
    flag: str = "has_pleth",
) -> tuple[np.ndarray, float]:
    """Samples of the first channel whose name satisfies `match`, on a regular grid.

    Reads single segments with wfdb (no need for the whole multi-segment record);
    segments without a matching channel are left as NaN.
    """
    import wfdb

    segs = idx[(idx.subject_id == subject_id) & idx[flag]]
    segs = segs[(segs.start_time < np.datetime64(end)) & (segs.end_time > np.datetime64(start))]
    segs = segs.sort_values("start_time")
    if segs.empty:
        return np.array([]), float("nan")
    fs = float(segs.fs.iloc[0])
    n_total = int(round((end - start).total_seconds() * fs))
    out = np.full(n_total, np.nan, dtype=np.float32)
    for s in segs.itertuples():
        seg_start = pd.Timestamp(s.start_time).to_pydatetime()
        a = max(0, int(round((start - seg_start).total_seconds() * fs)))
        b = min(s.n_samples, int(round((end - seg_start).total_seconds() * fs)))
        if b <= a:
            continue
        rec = wfdb.rdrecord(str(Path(wave_root) / s.subject_dir / s.segment), sampfrom=a, sampto=b)
        ch = next((i for i, n in enumerate(rec.sig_name) if match(n)), None)
        if ch is None:
            continue
        dst = int(round((seg_start - start).total_seconds() * fs)) + a
        x = rec.p_signal[:, ch]
        lo, hi = max(dst, 0), min(dst + len(x), n_total)
        out[lo:hi] = x[lo - dst : hi - dst]
    return out, fs


def main() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.utils.config import load_config, resolve

    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", help="e.g. p03 (default: all)")
    args = ap.parse_args()
    cfg = load_config()
    df = build_index(resolve(cfg.paths.waveform_header_index), args.groups)
    out = resolve(cfg.paths.derived) / "waveform_index.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    p = df[df.has_pleth]
    print(f"segments {len(df)}, with PLETH {len(p)}, PLETH hours {p.duration_s.sum() / 3600:.0f}")
    print(f"subjects with PLETH {p.subject_id.nunique()}, records {p.record.nunique()}")
    print("PLETH fs:", p.fs.value_counts().to_dict())
    print("wrote", out)


if __name__ == "__main__":
    main()
