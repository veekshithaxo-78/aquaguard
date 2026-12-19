"""Hourly water-usage forecasting with gradient boosting on calendar + lag features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

LAGS = (24, 48, 168)  # same hour yesterday, 2 days ago, last week


def _calendar(ts: pd.DatetimeIndex) -> np.ndarray:
    h = ts.hour.to_numpy()
    return np.column_stack([np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24),
                            ts.dayofweek.to_numpy(), (ts.dayofweek >= 5).astype(int)])


class UsageForecaster:
    """Train on a *clean* hourly series (anomalies replaced by expected values)."""

    def __init__(self, random_state: int = 42):
        self.model = HistGradientBoostingRegressor(
            max_iter=250, learning_rate=0.06, max_depth=5, random_state=random_state)
        self.history_: pd.Series | None = None

    def _lag_matrix(self, s: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({f"lag{l}": s.shift(l) for l in LAGS})

    def fit(self, series: pd.Series) -> "UsageForecaster":
        s = series.astype(float).asfreq("h").interpolate()
        if len(s) < max(LAGS) + 24:
            raise ValueError("need at least 8 days of hourly data to train the forecaster")
        X = pd.concat([pd.DataFrame(_calendar(s.index), index=s.index,
                                    columns=["hs", "hc", "dow", "wk"]), self._lag_matrix(s)], axis=1)
        mask = X.notna().all(axis=1)
        self.model.fit(X[mask].to_numpy(), s[mask].to_numpy())
        self.history_ = s
        return self

    def predict(self, horizon: int = 48) -> pd.Series:
        """Recursive multi-step forecast for the next ``horizon`` hours."""
        if self.history_ is None:
            raise RuntimeError("call fit() first")
        hist = self.history_.to_dict()
        last = self.history_.index[-1]
        out = {}
        for step in range(1, horizon + 1):
            t = last + pd.Timedelta(hours=step)
            cal = _calendar(pd.DatetimeIndex([t]))[0]
            lags = [hist[t - pd.Timedelta(hours=l)] for l in LAGS]
            x = np.array([[*cal, *lags]])
            y = max(float(self.model.predict(x)[0]), 0.0)
            hist[t] = y
            out[t] = y
        return pd.Series(out, name="forecast_liters")

    def backtest(self, series: pd.Series, test_hours: int = 48) -> dict:
        """Train on all but the last ``test_hours`` and report MAE / MAPE on those hours."""
        s = series.astype(float).asfreq("h").interpolate()
        train, test = s.iloc[:-test_hours], s.iloc[-test_hours:]
        pred = UsageForecaster().fit(train).predict(test_hours)
        mae = float(np.mean(np.abs(pred.to_numpy() - test.to_numpy())))
        return {"mae_liters_per_hour": mae, "mape_daily": float(abs(pred.sum() - test.sum()) / test.sum())}
