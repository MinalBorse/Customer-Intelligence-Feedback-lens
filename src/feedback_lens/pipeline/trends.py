"""Step 5: trends. Weekly negative mentions per topic, and alerts when a topic spikes.

Robust z-score against the previous 8 weeks (median and MAD, like project 1's anomaly tool):
the median ignores the very outliers we are trying to detect.
An alert also says WHERE it comes from (the country with the largest share that week),
which turns "payment complaints spiked" into something a team can act on.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from feedback_lens import store

Z_THRESHOLD, MIN_COUNT, BASELINE_WEEKS = 4.0, 8, 8


def weekly_negative_counts() -> pd.DataFrame:
    with store.connect() as conn:
        df = pd.read_sql("""SELECT f.created_at, f.country, l.topics FROM labels l
                            JOIN feedback f ON f.id = l.feedback_id WHERE l.sentiment = 'negative'""", conn)
    if df.empty:
        return df
    df["topic"] = df["topics"].map(json.loads)
    df = df.explode("topic")
    dates = pd.to_datetime(df["created_at"])
    df["week"] = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    return df[["week", "country", "topic"]]


def run_trends() -> dict:
    started = time.perf_counter()
    df = weekly_negative_counts()
    alerts = []
    if not df.empty:
        weeks = sorted(df["week"].unique())
        counts = df.groupby(["topic", "week"]).size().unstack(fill_value=0).reindex(columns=weeks, fill_value=0)
        for topic, series in counts.iterrows():
            values = series.to_numpy(dtype=float)
            for i in range(BASELINE_WEEKS, len(values)):
                base = values[i - BASELINE_WEEKS:i]
                median = np.median(base)
                mad = max(np.median(np.abs(base - median)), 1.0)
                z = 0.6745 * (values[i] - median) / mad
                if z >= Z_THRESHOLD and values[i] >= MIN_COUNT:
                    week = weeks[i]
                    by_country = df[(df["topic"] == topic) & (df["week"] == week)]["country"].value_counts()
                    alerts.append((week, topic, int(values[i]), float(median), round(float(z), 1),
                                   by_country.index[0], round(float(by_country.iloc[0] / by_country.sum()), 2)))
    with store.connect() as conn:
        conn.execute("DELETE FROM alerts")
        conn.executemany("INSERT INTO alerts (week, topic, negative_count, expected, robust_z, top_country, "
                         "top_country_share) VALUES (?,?,?,?,?,?,?)", alerts)
    store.log_run("trends", len(df), time.perf_counter() - started, note=f"{len(alerts)} alerts")
    return {"alerts": len(alerts)}
