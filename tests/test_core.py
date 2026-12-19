import pandas as pd
import pytest

from aquaguard import (AnomalyDetector, UsageForecaster, build_recommendations,
                       evaluate_detection, simulate_usage, summarize_waste)
from aquaguard.vision import detect_wet_area
from PIL import Image


@pytest.mark.parametrize("building", ["home", "school", "building"])
def test_detects_injected_events(building):
    df = simulate_usage(building, days=45, train_days=21, seed=3)
    train = df[df.timestamp < df.timestamp.min() + pd.Timedelta(days=21)]
    res = AnomalyDetector().fit(train).predict(df)
    m = evaluate_detection(res)
    assert m["events_detected"] >= 2, m          # at least 2 of 3 event types caught
    assert m["per_event"]["overflow"], m         # big events must never be missed
    assert m["false_alarm_rate"] < 0.03, m


def test_clean_data_has_few_alerts():
    df = simulate_usage("home", days=40, train_days=21, inject_events=False)
    train = df.iloc[: 21 * 24]
    res = AnomalyDetector().fit(train).predict(df.iloc[21 * 24:])
    assert res["anomaly"].mean() < 0.03


def test_forecaster_reasonable():
    df = simulate_usage("home", days=30, train_days=21, inject_events=False)
    s = df.set_index("timestamp")["liters"]
    bt = UsageForecaster().backtest(s, test_hours=48)
    assert bt["mape_daily"] < 0.15
    fc = UsageForecaster().fit(s).predict(24)
    assert len(fc) == 24 and (fc >= 0).all()


def test_recommendations_and_summary():
    df = simulate_usage("school", seed=7)
    res = AnomalyDetector().fit(df.iloc[: 21 * 24]).predict(df)
    assert summarize_waste(res)["wasted_liters"] > 0
    titles = [r.title for r in build_recommendations(res, "school")]
    assert any("irrigation" in t.lower() for t in titles)


def test_vision_detects_dark_patch():
    ref = Image.new("RGB", (100, 100), (200, 200, 200))
    cur = ref.copy()
    cur.paste((90, 90, 90), (10, 10, 60, 60))
    assert detect_wet_area(ref, cur)["leak_suspected"]
    assert not detect_wet_area(ref, ref)["leak_suspected"]
