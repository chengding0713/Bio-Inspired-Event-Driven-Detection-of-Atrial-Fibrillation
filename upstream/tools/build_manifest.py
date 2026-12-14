"""Build a manifest of records/segments containing both PPG (PLETH) and ECG.

Reads tools/index/*.json (from scan_index.py) and writes:
  tools/signal_vocab.csv       - every waveform signal name and its count
  tools/segments.csv           - one row per waveform segment
  tools/selection.json         - files to extract, grouped by zip
"""
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ECG = {"I", "II", "III", "V", "AVR", "AVL", "AVF", "MCL", "MCL1",
       "V1", "V2", "V3", "V4", "V5", "V6", "ECG"}


def sig_names(text):
    """Signal names from a single-segment (or layout) header."""
    lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
    names = []
    for l in lines[1:]:
        parts = l.split()
        # description is everything after the 8th field
        names.append(" ".join(parts[8:]) if len(parts) > 8 else "")
    return names, lines[0].split()


def main():
    vocab = Counter()
    seg_rows = []
    selection = {}
    for path in sorted(glob.glob(os.path.join(HERE, "index", "p*.json"))):
        idx = json.load(open(path, encoding="utf-8"))
        sizes, headers = idx["sizes"], idx["headers"]
        group = os.path.basename(path)[:-5]
        chosen = set()
        # master headers: pXXXXXX-YYYY-MM-DD-hh-mm.hea
        for name, text in headers.items():
            base = name.rsplit("/", 1)[-1]
            if not re.match(r"p\d{6}-\d{4}-\d\d-\d\d-\d\d-\d\d\.hea$", base):
                continue
            d = name.rsplit("/", 1)[0]
            lines = [l for l in text.splitlines() if l.strip() and not l.startswith("#")]
            segs = [l.split()[0] for l in lines[1:]]
            segs = [s for s in segs if s != "~" and not s.endswith("_layout")]
            layout = [l.split()[0] for l in lines[1:] if l.split()[0].endswith("_layout")]
            rec_both = False
            rec_rows = []
            for s in segs:
                h = headers.get(f"{d}/{s}.hea")
                if h is None:
                    continue
                names, first = sig_names(h)
                vocab.update(names)
                has_ppg = any(n.upper().startswith("PLETH") for n in names)  # PLETH, PLETH L/R, PLETHr
                has_ecg = any(n.upper() in ECG for n in names)
                both = has_ppg and has_ecg
                rec_both |= both
                fs = float(first[2].split("/")[0])
                nsamp = int(first[3])
                dat = f"{d}/{s}.dat"
                rec_rows.append({
                    "zip": group, "subject_dir": d, "record": base[:-4],
                    "segment": s, "fs": fs, "n_samples": nsamp,
                    "duration_s": nsamp / fs, "signals": "|".join(names),
                    "has_ppg": int(has_ppg), "has_ecg": int(has_ecg),
                    "both": int(both), "dat_bytes": sizes.get(dat, 0),
                })
            seg_rows.extend(rec_rows)
            if not rec_both:
                continue
            # keep the full record so multi-segment reading stays intact,
            # plus layout header, numerics, and subject RECORDS file
            chosen.add(name)
            for l in layout:
                chosen.add(f"{d}/{l}.hea")
            for r in rec_rows:
                chosen.add(f"{d}/{r['segment']}.hea")
                if r["dat_bytes"]:
                    chosen.add(f"{d}/{r['segment']}.dat")
            num_hea = name[:-4] + "n.hea"
            if num_hea in headers:
                chosen.add(num_hea)
                for l in headers[num_hea].splitlines()[1:]:
                    if l.strip() and not l.startswith("#"):
                        chosen.add(f"{d}/{l.split()[0]}")
            if f"{d}/RECORDS" in sizes:
                chosen.add(f"{d}/RECORDS")
        chosen = sorted(c for c in chosen if c in sizes)
        selection[group] = {"zip": idx["zip"], "files": chosen,
                            "bytes": sum(sizes[c] for c in chosen)}

    with open(os.path.join(HERE, "signal_vocab.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["signal", "n_segments"])
        w.writerows(vocab.most_common())
    with open(os.path.join(HERE, "segments.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seg_rows[0]))
        w.writeheader()
        w.writerows(seg_rows)
    json.dump(selection, open(os.path.join(HERE, "selection.json"), "w"))

    both = [r for r in seg_rows if r["both"]]
    recs = {(r["subject_dir"], r["record"]) for r in both}
    subj = {r["subject_dir"] for r in both}
    tot = sum(s["bytes"] for s in selection.values())
    both_bytes = sum(r["dat_bytes"] for r in both)
    print(f"segments total {len(seg_rows)}, with PPG+ECG {len(both)} "
          f"({sum(r['duration_s'] for r in both)/3600:.0f} h, {both_bytes/1e9:.1f} GB .dat)")
    print(f"records with PPG+ECG {len(recs)}, subjects {len(subj)}")
    print(f"full-record extraction size {tot/1e9:.1f} GB")
    for g, s in selection.items():
        print(g, len(s["files"]), f"{s['bytes']/1e9:.1f} GB")


if __name__ == "__main__":
    main()
