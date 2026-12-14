"""Clinical database access: DuckDB views over MIMIC-III CSVs and MC-MED tables, or Postgres.

Table names use the upper-case MIMIC-III names (CHARTEVENTS, ICUSTAYS, ...).
MC-MED tables are prefixed MCMED_ (MCMED_VISITS, MCMED_NUMERICS, ...), plus
MCMED_SPLIT (CSN, split, scheme) built from the official split files.

If data/derived/CHARTEVENTS.parquet exists (see scripts/materialize_chartevents.py),
CHARTEVENTS is served from it instead of the 4 GB csv.gz.
"""

from pathlib import Path

import duckdb
import pandas as pd

from src.utils.config import resolve

# MIMIC-III columns that read_csv_auto may mis-type on sampling
_MIMIC_TYPES = {
    "CHARTEVENTS": {
        "VALUE": "VARCHAR",
        "VALUEUOM": "VARCHAR",
        "RESULTSTATUS": "VARCHAR",
        "STOPPED": "VARCHAR",
        "WARNING": "INTEGER",
        "ERROR": "INTEGER",
    },
    # the sniffer only samples rows; sparse numeric columns can come out as VARCHAR
    "INPUTEVENTS_CV": {"RATE": "DOUBLE", "AMOUNT": "DOUBLE", "ORIGINALAMOUNT": "VARCHAR",
                       "ORIGINALRATE": "VARCHAR"},
    "INPUTEVENTS_MV": {"RATE": "DOUBLE", "AMOUNT": "DOUBLE", "PATIENTWEIGHT": "DOUBLE",
                       "TOTALAMOUNT": "DOUBLE", "ORIGINALAMOUNT": "DOUBLE", "ORIGINALRATE": "DOUBLE"},
    "OUTPUTEVENTS": {"VALUE": "DOUBLE"},
    "LABEVENTS": {"VALUE": "VARCHAR", "VALUENUM": "DOUBLE", "FLAG": "VARCHAR"},
    "PROCEDUREEVENTS_MV": {"VALUE": "DOUBLE"},
}


class ClinicalDB:
    def __init__(self, cfg, mimic: bool = True, mcmed: bool = True):
        self.cfg = cfg
        self.con = duckdb.connect()
        # MC-MED times are ISO strings with "Z" and are read as TIMESTAMPTZ; without this
        # they would be rendered in the machine's local zone (UTC+8 here) and misalign
        # with the waveform header times.
        self.con.execute("SET TimeZone = 'UTC'")
        if cfg.postgres_dsn:
            self.con.execute("INSTALL postgres; LOAD postgres;")
            self.con.execute(f"ATTACH '{cfg.postgres_dsn}' AS pg (TYPE postgres, READ_ONLY)")
            self.con.execute("SET search_path = 'pg.mimiciii'")
        else:
            if mimic:
                self._mimic_views()
        if mcmed:
            self._mcmed_views()

    def _mimic_views(self) -> None:
        root = resolve(
            self.cfg.paths.clinical_demo
            if self.cfg.data_mode == "demo"
            else self.cfg.paths.clinical_full
        )
        tables: dict[str, Path] = {}
        for f in sorted(root.glob("*.csv.gz")):
            tables[f.name.split(".")[0].upper()] = f
        for f in sorted(root.glob("*.csv")):  # plain csv preferred: faster to scan
            tables[f.name.split(".")[0].upper()] = f
        parquet = resolve(self.cfg.paths.derived) / "CHARTEVENTS.parquet"
        for t, f in tables.items():
            if t == "CHARTEVENTS" and parquet.exists():
                src = f"read_parquet('{parquet.as_posix()}')"
            else:
                types = _MIMIC_TYPES.get(t)
                opt = f", types={types}" if types else ""
                # MIMIC-III CSVs escape quotes by doubling them ("15""")
                src = f"read_csv_auto('{f.as_posix()}', header=true, quote='\"', escape='\"'{opt})"
            self.con.execute(f"CREATE VIEW {t} AS SELECT * FROM {src}")

    def _mcmed_views(self) -> None:
        root = resolve(self.cfg.paths.mcmed_tables)
        if not root.exists():
            return
        for f in sorted(root.glob("*.csv")):
            stem = f.stem
            if stem.startswith("split_"):
                continue
            self.con.execute(
                f"CREATE VIEW MCMED_{stem.upper()} AS "
                f"SELECT * FROM read_csv_auto('{f.as_posix()}', header=true)"
            )
        parts = []
        for f in sorted(root.glob("split_*_*.csv")):
            _, scheme, split = f.stem.split("_")
            parts.append(
                f"SELECT column0::BIGINT AS CSN, '{split}' AS split, '{scheme}' AS scheme "
                f"FROM read_csv('{f.as_posix()}', header=false, columns={{'column0': 'BIGINT'}})"
            )
        if parts:
            self.con.execute("CREATE VIEW MCMED_SPLIT AS " + " UNION ALL ".join(parts))

    def query(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def tables(self) -> list[str]:
        return self.query("SELECT table_name FROM information_schema.tables")["table_name"].tolist()
