"""Convert CHARTEVENTS.csv.gz (4.3 GB gz, ~330M rows) to one parquet file, sorted by ITEMID.

DuckDB streams the conversion, so the table is never held in memory. Afterwards
ClinicalDB serves CHARTEVENTS from the parquet and ITEMID filters are fast.
"""

import sys
import time
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.config import load_config, resolve  # noqa: E402

TYPES = {
    "ROW_ID": "BIGINT",
    "SUBJECT_ID": "INTEGER",
    "HADM_ID": "INTEGER",
    "ICUSTAY_ID": "INTEGER",
    "ITEMID": "INTEGER",
    "CHARTTIME": "TIMESTAMP",
    "STORETIME": "TIMESTAMP",
    "CGID": "INTEGER",
    "VALUE": "VARCHAR",
    "VALUENUM": "DOUBLE",
    "VALUEUOM": "VARCHAR",
    "WARNING": "INTEGER",
    "ERROR": "INTEGER",
    "RESULTSTATUS": "VARCHAR",
    "STOPPED": "VARCHAR",
}


def main() -> None:
    cfg = load_config()
    src = resolve(cfg.paths.clinical_full) / "CHARTEVENTS.csv.gz"
    out = resolve(cfg.paths.derived) / "CHARTEVENTS.parquet"
    tmp = out.with_suffix(".parquet.tmp")
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{(resolve(cfg.paths.derived) / 'duckdb_tmp').as_posix()}'")
    con.execute("SET memory_limit='24GB'")
    t = time.time()
    con.execute(
        f"""COPY (SELECT * FROM read_csv('{src.as_posix()}', header=true, quote='"', escape='"',
                                   columns={TYPES})
                 ORDER BY ITEMID, SUBJECT_ID, CHARTTIME)
            TO '{tmp.as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 1000000)"""
    )
    tmp.replace(out)
    n = con.execute(f"SELECT count(*) FROM read_parquet('{out.as_posix()}')").fetchone()[0]
    print(f"rows {n:,}  {out.stat().st_size / 1e9:.2f} GB  {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
