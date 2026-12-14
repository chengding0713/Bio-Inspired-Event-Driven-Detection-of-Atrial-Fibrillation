"""Scan one MIMIC-III matched zip and index every header file (no extraction).

Output: tools/index/<pXX>.json with, per zip member:
  size, and for .hea files the parsed header text.
"""
import json
import os
import sys
import zipfile

ROOT = r"G:\mimic3wdb-matched\1.0"
OUT = r"G:\mimic3wdb-matched\tools\index"


def main(group):
    os.makedirs(OUT, exist_ok=True)
    zpath = os.path.join(ROOT, f"{group}.zip")
    z = zipfile.ZipFile(zpath)
    sizes = {}
    headers = {}
    for info in z.infolist():
        if info.is_dir():
            continue
        sizes[info.filename] = info.file_size
        if info.filename.endswith(".hea") or info.filename.endswith("/RECORDS"):
            headers[info.filename] = z.read(info).decode("utf-8", "replace")
    with open(os.path.join(OUT, f"{group}.json"), "w", encoding="utf-8") as f:
        json.dump({"zip": zpath, "sizes": sizes, "headers": headers}, f)
    print(group, len(sizes), "files", len(headers), "headers")


if __name__ == "__main__":
    main(sys.argv[1])
