"""Anomaly / leak detection.

Two complementary layers:
1. A *robust baseline* (median + MAD per hour-of-day and weekday/weekend) turns every
   reading into a z-score that says "how unusual is this hour?".
2. An *Isolation Forest* learns the joint shape of normal behaviour (z-score, short-term
   trend, time of day) and catches odd combinations the simple rules miss.

Flagged hours are then classified: overflow/burst, possible leak, or abnormal usage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


class AnomalyDetector:
    def __init__(
        self,
        contamination: float = 0.01,
        z_spike: float = 6.0,
        spike_ratio: float = 8.0,
        z_sustained: float = 2.5,
        z_night: float = 3.0,
        night_hours: tuple[int, int] = (0, 5),
        leak_min_hours: int = 6,
        random_state: int = 42,
    ):
        self.contamination = contamination
        self.z_spike = z_spike
        self.spike_ratio = spike_ratio
        self.z_sustained = z_sustained
        self.z_night = z_night
        self.night_hours = night_hours
        self.leak_min_hours = leak_min_hours
        self.random_state = random_state
        self.baseline_: pd.DataFrame | None = None
        self.model_: IsolationForest | None = None

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _keys(df: pd.DataFrame):
        ts = pd.DatetimeIndex(df["timestamp"])
        return ts.hour.to_numpy(), (ts.dayofweek >= 5).astype(int)

    def _expected_scale(self, df: pd.DataFrame):
        hours, wk = self._keys(df)
        base = self.baseline_
        idx = pd.MultiIndex.from_arrays([wk, hours])
        med = base["median"].reindex(idx).to_numpy()
        mad = base["mad"].reindex(idx).to_numpy()
        # fall back to weekday baseline if a weekend slot was never seen in training
        fb = pd.MultiIndex.from_arrays([np.zeros_like(wk), hours])
        med = np.where(np.isnan(med), base["median"].reindex(fb).to_numpy(), med)
        mad = np.where(np.isnan(mad), base["mad"].reindex(fb).to_numpy(), mad)
        scale = np.maximum(1.4826 * mad, 0.1 * med + 1.0)  # floor avoids divide-by-~0
        return med, scale

    def _features(self, z: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        hours, wk = self._keys(df)
        roll = pd.Series(z).rolling(3, min_periods=1).mean().to_numpy()
        return np.column_stack([
            np.clip(z, -10, 50), np.clip(roll, -10, 50),
            np.sin(2 * np.pi * hours / 24), np.cos(2 * np.pi * hours / 24), wk,
        ])

    def _relabel_runs(self, kind: np.ndarray, m: np.ndarray) -> np.ndarray:
        """Label each run of consecutive big-excess hours as a whole: long runs are leaks,
        short runs that contain a sharp spike are overflows/bursts."""
        kind = kind.astype(object)
        run_id = pd.Series((~m).cumsum())
        for _, idx in run_id[m].groupby(run_id[m]).groups.items():
            idx = list(idx)
            if len(idx) >= self.leak_min_hours:
                kind[idx] = "Possible leak"
            elif any(kind[i] == "Overflow / burst" for i in idx):
                kind[idx] = "Overflow / burst"
        return kind

    # -- API -------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "AnomalyDetector":
        """Learn normal behaviour from a (mostly) clean history of >= ~2 weeks."""
        hours, wk = self._keys(df)
        tmp = pd.DataFrame({"hour": hours, "weekend": wk, "liters": df["liters"].to_numpy()})
        g = tmp.groupby(["weekend", "hour"])["liters"]
        self.baseline_ = pd.DataFrame({
            "median": g.median(),
            "mad": g.apply(lambda s: (s - s.median()).abs().median()),
        })
        med, scale = self._expected_scale(df)
        z = (df["liters"].to_numpy() - med) / scale
        self.model_ = IsolationForest(
            n_estimators=200, contamination=self.contamination, random_state=self.random_state
        ).fit(self._features(z, df))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return df + expected, z, anomaly, kind, severity, excess_liters."""
        if self.baseline_ is None:
            raise RuntimeError("call fit() first")
        df = df.reset_index(drop=True)
        liters = df["liters"].to_numpy(dtype=float)
        hours, _ = self._keys(df)
        med, scale = self._expected_scale(df)
        z = (liters - med) / scale

        if_flag = self.model_.predict(self._features(z, df)) == -1
        sus = pd.Series(pd.Series(z).rolling(3).min() > self.z_sustained).fillna(False).astype(bool)
        sustained = (sus | sus.shift(-1, fill_value=False) | sus.shift(-2, fill_value=False)).to_numpy()
        night = (hours >= self.night_hours[0]) & (hours <= self.night_hours[1])
        ratio = liters / np.maximum(med, 1.0)

        spike = (z > self.z_spike) & (ratio >= self.spike_ratio)
        leak = ((night & (z > self.z_night)) | sustained) & ~spike
        odd = if_flag & (z > 2.5) & ~spike & ~leak  # only *excess* use counts as waste

        anomaly = spike | leak | odd
        kind = np.select([spike, leak, odd], ["Overflow / burst", "Possible leak", "Abnormal usage"], "")
        kind = self._relabel_runs(kind, spike | leak)
        severity = np.select([anomaly & (z > 10), anomaly & (z > 5), anomaly], ["high", "medium", "low"], "")

        out = df.copy()
        out["expected"] = med.round(1)
        out["z"] = z.round(2)
        out["anomaly"] = anomaly
        out["kind"] = kind
        out["severity"] = severity
        out["excess_liters"] = np.where(anomaly, np.maximum(liters - med, 0), 0).round(1)
        return out


def group_incidents(res: pd.DataFrame, max_gap_hours: int = 2) -> pd.DataFrame:
    """Merge consecutive flagged hours into incidents for a readable alert list."""
    a = res[res["anomaly"]].copy()
    if a.empty:
        return pd.DataFrame(columns=["start", "end", "hours", "kind", "excess_liters", "peak_z"])
    new = (a["kind"] != a["kind"].shift()) | (a["timestamp"].diff() > pd.Timedelta(hours=max_gap_hours))
    a["run"] = new.cumsum()
    return (
        a.groupby("run")
        .agg(start=("timestamp", "min"), end=("timestamp", "max"), hours=("timestamp", "count"),
             kind=("kind", "first"), excess_liters=("excess_liters", "sum"), peak_z=("z", "max"))
        .reset_index(drop=True)
        .round({"excess_liters": 1, "peak_z": 1})
    )


def evaluate_detection(res: pd.DataFrame) -> dict:
    """Score against the simulator's ground truth (needs 'is_anomaly' and 'event')."""
    truth = res["is_anomaly"].to_numpy()
    pred = res["anomaly"].to_numpy()
    events = res[res["event"] != ""].groupby("event")["anomaly"].any()
    normal_hours = (~truth).sum()
    return {
        "events_detected": int(events.sum()),
        "events_total": int(len(events)),
        "per_event": events.to_dict(),
        "false_alarm_hours": int((pred & ~truth).sum()),
        "false_alarm_rate": float((pred & ~truth).sum() / max(normal_hours, 1)),
        "hour_recall": float((pred & truth).sum() / max(truth.sum(), 1)),
    }
