"""Extract the files listed in tools/selection.json into the output folder.

Keeps the original pXX/pXXXXXX/ layout. Resumable: a file already present
with the right size is skipped. Each extracted file is checked against the
official SHA256SUMS.txt.

usage: python extract.py [pXX ...]      (default: all groups)
"""
import hashlib
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r"G:\mimic3wdb-matched\1.0"
DST = r"G:\mimic3wdb-matched\ppg_ecg"
BATCH_BYTES = 1 << 30


def load_sums():
    sums = {}
    with open(os.path.join(SRC, "SHA256SUMS.txt"), encoding="utf-8") as f:
        for line in f:
            h, name = line.rstrip("\n").split(" ", 1)
            sums[name] = h
    return sums


def extract_group(group, sel, sums, log):
    z = zipfile.ZipFile(sel["zip"])
    infos = {i.filename: i for i in z.infolist()}
    todo = sorted((infos[f] for f in sel["files"]), key=lambda i: i.header_offset)
    done = bad = 0
    made_dirs = set()

    def check(info, digest):
        nonlocal bad
        expect = sums.get(info.filename)
        if expect and expect != digest:
            bad += 1
            log.write(f"SHA256 MISMATCH {info.filename}\n")
            log.flush()

    def target(info):
        out = os.path.join(DST, *info.filename.split("/"))
        d = os.path.dirname(out)
        if d not in made_dirs:
            os.makedirs(d, exist_ok=True)
            made_dirs.add(d)
        return out

    # Source and destination share one USB HDD, so alternating per-file
    # read/write thrashes the head. Read ~1 GB of members sequentially into
    # RAM, then write them out together. A file killed mid-write is left
    # short and gets redone on resume (size check).
    batch, batch_bytes = [], 0

    def flush():
        nonlocal batch, batch_bytes, done
        for info, data in batch:
            with open(target(info), "wb") as f:
                f.write(data)
            done += 1
        batch, batch_bytes = [], 0

    for i, info in enumerate(todo):
        out = os.path.join(DST, *info.filename.split("/"))
        if os.path.exists(out) and os.path.getsize(out) == info.file_size:
            done += 1
            continue
        if info.file_size > BATCH_BYTES:
            flush()
            h = hashlib.sha256()
            with z.open(info) as src, open(target(info), "wb") as dst:
                while chunk := src.read(1 << 28):
                    h.update(chunk)
                    dst.write(chunk)
            check(info, h.hexdigest())
            done += 1
        else:
            data = z.read(info)
            check(info, hashlib.sha256(data).hexdigest())
            batch.append((info, data))
            batch_bytes += len(data)
            if batch_bytes >= BATCH_BYTES:
                flush()
        if i % 2000 == 0:
            print(f"{group}: {i}/{len(todo)}", flush=True)
    flush()
    print(f"{group}: done {done}/{len(todo)}, sha mismatches {bad}", flush=True)


def main():
    selection = json.load(open(os.path.join(HERE, "selection.json")))
    groups = sys.argv[1:] or sorted(selection)
    sums = load_sums()
    os.makedirs(DST, exist_ok=True)
    shutil.copy2(os.path.join(SRC, "LICENSE.txt"), DST)
    for name in ("segments.csv", "signal_vocab.csv"):
        shutil.copy2(os.path.join(HERE, name), DST)
    # dataset-level RECORDS lists, filtered to what is extracted
    kept = {f for s in selection.values() for f in s["files"]}
    subj = {f.rsplit("/", 1)[0] + "/" for f in kept}
    for name, keep in (("RECORDS", lambda r: r in subj),
                       ("RECORDS-waveforms", lambda r: r + ".hea" in kept),
                       ("RECORDS-numerics", lambda r: r + ".hea" in kept)):
        with open(os.path.join(SRC, name)) as f:
            rows = [r for r in f.read().split() if keep(r)]
        with open(os.path.join(DST, name), "w", newline="\n") as f:
            f.write("".join(r + "\n" for r in rows))
    # SHA256SUMS restricted to the extracted files
    with open(os.path.join(DST, "SHA256SUMS.txt"), "w", newline="\n") as f:
        f.writelines(f"{sums[k]} {k}\n" for k in sorted(kept) if k in sums)
    with open(os.path.join(DST, "extract_errors.log"), "a") as log:
        for g in groups:
            extract_group(g, selection[g], sums, log)


if __name__ == "__main__":
    main()
