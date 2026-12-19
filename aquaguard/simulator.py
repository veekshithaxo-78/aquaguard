"""Synthetic smart-meter data generator and CSV loader.

Real sensors are not required to try AquaGuard: ``simulate_usage`` produces hourly
consumption for a home, school or building and injects labelled water-waste events
(slow leak, tank overflow, tap left running) so detection quality can be measured.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS = np.arange(24)


def _profile(floor: float, peaks: list[tuple[float, float, float]]) -> np.ndarray:
    """Build a normalised 24h usage profile from gaussian peaks (hour, height, width)."""
    p = np.full(24, floor, dtype=float)
    for mu, height, sd in peaks:
        p += height * np.exp(-0.5 * ((HOURS - mu) / sd) ** 2)
    return p / p.sum()


# daily litres are rough, illustrative figures -- edit to match your site
BUILDING_TYPES: dict[str, dict] = {
    "home": dict(
        daily=1800, irrigation=250, weekend_factor=1.15,
        weekday=_profile(0.02, [(7, 1.0, 1.2), (13, 0.4, 1.5), (20, 1.0, 1.8)]),
        weekend=_profile(0.02, [(9, 1.0, 2.0), (14, 0.5, 2.0), (20, 1.0, 2.0)]),
    ),
    "school": dict(
        daily=12000, irrigation=1500, weekend_factor=0.06,
        weekday=_profile(0.004, [(8, 0.7, 1.0), (10.5, 1.0, 1.5), (13, 1.0, 1.5)]),
        weekend=_profile(0.04, [(12, 0.2, 4.0)]),
    ),
    "building": dict(
        daily=25000, irrigation=2000, weekend_factor=0.8,
        weekday=_profile(0.03, [(7.5, 1.0, 1.5), (19, 1.0, 2.5)]),
        weekend=None,
    ),
}


def simulate_usage(
    building: str = "school",
    days: int = 45,
    train_days: int = 21,
    start: str = "2026-11-02",
    irrigation_hour: int = 13,
    seed: int = 7,
    inject_events: bool = True,
) -> pd.DataFrame:
    """Return hourly data: timestamp, liters, irrigation_liters, is_anomaly, event.

    Events are only injected *after* ``train_days`` so the first weeks stay "normal".
    ``irrigation_hour`` defaults to midday on purpose: irrigation in peak UAE heat is
    a classic inefficiency that the recommender should notice.
    """
    if building not in BUILDING_TYPES:
        raise ValueError(f"building must be one of {list(BUILDING_TYPES)}")
    if inject_events and days < train_days + 8:
        raise ValueError("days must be at least train_days + 8 to inject events")

    cfg = BUILDING_TYPES[building]
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h")
    liters = np.zeros(len(ts))
    irrigation = np.zeros(len(ts))

    for d in range(days):
        day = ts[d * 24]
        weekend = day.dayofweek >= 5
        prof = cfg["weekend"] if (weekend and cfg["weekend"] is not None) else cfg["weekday"]
        factor = cfg["weekend_factor"] if weekend else 1.0
        total = cfg["daily"] * factor * rng.normal(1.0, 0.05)
        sl = slice(d * 24, d * 24 + 24)
        liters[sl] = total * prof * rng.lognormal(0, 0.10, 24)
        for h in (irrigation_hour, (irrigation_hour + 1) % 24):
            irrigation[d * 24 + h] = cfg["irrigation"] / 2 * rng.normal(1.0, 0.03)

    liters += irrigation
    is_anom = np.zeros(len(ts), dtype=bool)
    event = np.array([""] * len(ts), dtype=object)

    if inject_events:
        scale = cfg["daily"] / 24  # mean hourly use
        d_leak, d_over, d_tap = sorted(rng.choice(np.arange(train_days + 2, days - 3), 3, replace=False))
        plan = [
            (d_leak * 24 + 20, 40, 0.35 * scale, "leak"),      # slow leak, 40 h
            (d_over * 24 + 2, 2, 4.0 * scale, "overflow"),     # tank overflow at night
            (d_tap * 24 + 10, 5, 1.5 * scale, "tap_left_on"),  # tap left running
        ]
        for i0, n, extra, name in plan:
            idx = np.arange(i0, min(i0 + n, len(ts)))
            liters[idx] += extra * rng.normal(1.0, 0.05, len(idx))
            is_anom[idx] = True
            event[idx] = name

    return pd.DataFrame({
        "timestamp": ts, "liters": liters.round(1), "irrigation_liters": irrigation.round(1),
        "is_anomaly": is_anom, "event": event,
    })


def load_csv(file) -> pd.DataFrame:
    """Load real sensor data. Needs ``timestamp`` and ``liters`` (litres used in each
    interval); optional ``irrigation_liters``. Data is resampled to hourly sums."""
    df = pd.read_csv(file)
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"timestamp", "liters"}.issubset(df.columns):
        raise ValueError("CSV must contain 'timestamp' and 'liters' columns")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    cols = [c for c in ("liters", "irrigation_liters") if c in df.columns]
    hourly = df.set_index("timestamp")[cols].sort_index().resample("h").sum().reset_index()
    return hourly
