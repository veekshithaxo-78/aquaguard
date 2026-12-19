"""Turns detections + usage patterns into plain-language, prioritised advice."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIDDAY = (10, 16)          # hours considered "peak heat" for irrigation
EVAP_LOSS_MIDDAY = 0.25    # ASSUMPTION: share of midday irrigation lost to evaporation/runoff
DEFAULT_PRICE_PER_M3 = 7.0 # ASSUMPTION (AED per cubic metre) -- set to your real tariff


@dataclass
class Recommendation:
    priority: str  # high | medium | low
    title: str
    detail: str
    est_saving_liters_per_day: float = 0.0


def summarize_waste(res: pd.DataFrame, price_per_m3: float = DEFAULT_PRICE_PER_M3) -> dict:
    total = float(res["liters"].sum())
    waste = float(res["excess_liters"].sum())
    return {
        "total_liters": total,
        "wasted_liters": waste,
        "waste_pct": 100 * waste / total if total else 0.0,
        "cost_wasted": waste / 1000 * price_per_m3,
    }


def weekly_progress(res: pd.DataFrame) -> pd.DataFrame:
    w = res.set_index("timestamp").resample("W").agg({"liters": "sum", "excess_liters": "sum"})
    w["waste_pct"] = (100 * w["excess_liters"] / w["liters"]).round(2)
    return w.rename(columns={"liters": "total_liters", "excess_liters": "wasted_liters"}).reset_index()


def early_warning(res: pd.DataFrame, lookback_hours: int = 6, horizon_hours: int = 24) -> dict | None:
    """If waste is happening *right now*, project how much more will be lost if ignored."""
    recent = res.tail(lookback_hours)
    active = recent[recent["anomaly"]]
    if active.empty:
        return None
    rate = float(active["excess_liters"].mean())
    return {
        "kind": active["kind"].iloc[-1],
        "since": active["timestamp"].min(),
        "excess_rate_lph": rate,
        "projected_loss_liters": rate * horizon_hours,
    }


def build_recommendations(res: pd.DataFrame, building: str = "school") -> list[Recommendation]:
    recs: list[Recommendation] = []
    days = max(len(res) / 24, 1)

    warn = early_warning(res)
    if warn:
        recs.append(Recommendation(
            "high", f"Active issue: {warn['kind'].lower()}",
            f"Excess flow of ~{warn['excess_rate_lph']:.0f} L/h since {warn['since']:%d %b %H:%M}. "
            f"If unresolved, about {warn['projected_loss_liters']:,.0f} L more will be lost in 24 h. "
            "Run a night shut-off test: close the main valve and check whether the meter still moves.",
            warn["excess_rate_lph"] * 24))

    over = res[res["kind"] == "Overflow / burst"]
    if len(over):
        n_events = int(((over["timestamp"].diff() > pd.Timedelta(hours=2)) | over["timestamp"].diff().isna()).sum())
        recs.append(Recommendation(
            "high", "Tank overflow or burst detected",
            f"{n_events} overflow/burst event(s) totalling {over['excess_liters'].sum():,.0f} L. "
            "Inspect float valves and tank-level controls, and consider an automatic shut-off valve.",
            over["excess_liters"].sum() / days))

    leaks = res[res["kind"] == "Possible leak"]
    if len(leaks):
        recs.append(Recommendation(
            "medium", "Recurring leak-like night flow",
            f"{leaks['excess_liters'].sum():,.0f} L of excess flow flagged as a possible leak. "
            "Check toilets, taps, irrigation lines and underground pipes.",
            leaks["excess_liters"].sum() / days))

    night = res[res["timestamp"].dt.hour.between(1, 4) & ~res["anomaly"]]
    daily_mean_hourly = res["liters"].mean()
    if len(night) and night["liters"].median() > 0.3 * daily_mean_hourly:
        recs.append(Recommendation(
            "medium", "High baseline night flow",
            "Water use at 01:00-04:00 is unusually high compared with the daily average, "
            "which can indicate a hidden constant leak or equipment running overnight.",
            0.0))

    if "irrigation_liters" in res.columns and res["irrigation_liters"].sum() > 0:
        irr = res["irrigation_liters"]
        mid = irr[res["timestamp"].dt.hour.between(MIDDAY[0], MIDDAY[1] - 1)].sum()
        share = mid / irr.sum()
        if share > 0.2:
            saving = mid / days * EVAP_LOSS_MIDDAY
            recs.append(Recommendation(
                "medium", "Move irrigation out of the midday heat",
                f"{share:.0%} of irrigation runs between {MIDDAY[0]}:00 and {MIDDAY[1]}:00, when evaporation "
                f"is highest. Shift it to before 06:00 or after 19:00 (est. saving ~{saving:,.0f} L/day "
                f"assuming {EVAP_LOSS_MIDDAY:.0%} loss). Also consider drip irrigation and soil-moisture sensors.",
                saving))
        indoor = res["liters"] - irr
    else:
        indoor = res["liters"]

    if building in ("school", "building"):
        wk = res["timestamp"].dt.dayofweek >= 5
        if wk.any() and (~wk).any():
            wk_avg = indoor[wk].sum() / max(wk.sum() / 24, 1)
            wd_avg = indoor[~wk].sum() / max((~wk).sum() / 24, 1)
            if wd_avg > 0 and wk_avg / wd_avg > 0.25 and building == "school":
                recs.append(Recommendation(
                    "low", "Weekend/holiday usage is high",
                    f"Indoor use on weekends is {wk_avg / wd_avg:.0%} of a school day. Check for fixtures "
                    "left running and consider automatic shut-off valves outside school hours.",
                    (wk_avg - 0.1 * wd_avg)))

    recs.append(Recommendation(
        "low", "Install low-flow fixtures",
        "Aerators, dual-flush toilets and low-flow taps typically cut indoor use at little cost.", 0.0))

    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda r: order[r.priority])
