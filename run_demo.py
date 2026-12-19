"""Command-line demo: simulate data, train, detect, forecast and print a report.

    python run_demo.py --building school
"""
import argparse

import pandas as pd

from aquaguard import (AnomalyDetector, UsageForecaster, build_recommendations, evaluate_detection,
                       group_incidents, simulate_usage, summarize_waste)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", default="school", choices=["home", "school", "building"])
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--train-days", type=int, default=21)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    df = simulate_usage(a.building, a.days, a.train_days, seed=a.seed)
    train = df[df.timestamp < df.timestamp.min() + pd.Timedelta(days=a.train_days)]
    det = AnomalyDetector().fit(train)
    res = det.predict(df)

    print("\n=== Detection quality (vs. simulated ground truth) ===")
    m = evaluate_detection(res)
    print(f"events detected : {m['events_detected']}/{m['events_total']}  {m['per_event']}")
    print(f"false-alarm rate: {m['false_alarm_rate']:.2%} of normal hours")

    print("\n=== Incidents ===")
    print(group_incidents(res).to_string(index=False))

    s = summarize_waste(res)
    print(f"\nTotal {s['total_liters']:,.0f} L | wasted {s['wasted_liters']:,.0f} L "
          f"({s['waste_pct']:.1f}%) | ~AED {s['cost_wasted']:,.0f}")

    clean = res["liters"].where(~res["anomaly"], res["expected"])
    clean.index = res["timestamp"]
    bt = UsageForecaster().backtest(clean, test_hours=48)
    print(f"\nForecast backtest (48h): MAE {bt['mae_liters_per_hour']:.0f} L/h, "
          f"total-volume error {bt['mape_daily']:.1%}")
    fc = UsageForecaster().fit(clean).predict(24)
    print(f"Next 24h forecast: {fc.sum():,.0f} L")

    print("\n=== Recommendations ===")
    for r in build_recommendations(res, a.building):
        print(f"[{r.priority.upper():6}] {r.title}\n         {r.detail}")


if __name__ == "__main__":
    main()
