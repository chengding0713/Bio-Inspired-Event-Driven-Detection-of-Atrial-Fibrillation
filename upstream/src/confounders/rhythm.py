"""Charted heart rhythm (MIMIC 212 / 220048) -> category, attached to label events.

Each event gets the most recent rhythm charted at or before its time, within
`lookback_h` hours; otherwise 'unknown'. PRV features are only interpretable for 'sinus'.
"""

import re

import pandas as pd


def categorize(values: pd.Series, cats: dict[str, str]) -> pd.Series:
    out = pd.Series("unknown", index=values.index, dtype=object)
    done = pd.Series(False, index=values.index)
    v = values.fillna("").str.strip()
    for name, rx in cats.items():
        m = v.str.contains(rx, flags=re.IGNORECASE, regex=True) & ~done
        out[m] = name
        done |= m
    return out


def rhythm_events(db, lcfg: dict, subjects=None) -> pd.DataFrame:
    m = lcfg["mimic"]
    items = sum(m["rhythm_itemids"].values(), [])
    where = f"AND SUBJECT_ID IN ({','.join(map(str, subjects))})" if subjects is not None else ""
    r = db.query(
        f"""SELECT SUBJECT_ID, CHARTTIME, trim(VALUE) AS VALUE FROM CHARTEVENTS
            WHERE ITEMID IN ({",".join(map(str, items))}) AND VALUE IS NOT NULL
              AND coalesce(ERROR, 0) = 0 {where}"""
    )
    r["rhythm"] = categorize(r.VALUE, m["rhythm_categories"])
    return r


def attach_rhythm(events: pd.DataFrame, rhythm: pd.DataFrame, lookback_h: float) -> pd.Series:
    """events: [SUBJECT_ID, CHARTTIME] (any index). Returns rhythm category per event."""
    e = events[["SUBJECT_ID", "CHARTTIME"]].reset_index()
    r = rhythm[["SUBJECT_ID", "CHARTTIME", "rhythm"]].rename(columns={"CHARTTIME": "rt"})
    m = pd.merge_asof(
        e.sort_values("CHARTTIME"),
        r.sort_values("rt"),
        left_on="CHARTTIME",
        right_on="rt",
        by="SUBJECT_ID",
        direction="backward",
        tolerance=pd.Timedelta(hours=lookback_h),
    )
    return m.set_index("index").rhythm.reindex(events.index).fillna("unknown")
