# 💧 AquaGuard

**AI-powered water monitoring that detects leaks, flags unusual usage and predicts wastage before it happens.**

Built with water-scarce regions like the UAE in mind: schools, buildings and homes lose a surprising
amount of water to unnoticed leaks, overflowing tanks, midday irrigation and fixtures left running.
AquaGuard learns what "normal" looks like for a site and alerts you when something drifts.

## How it works

```mermaid
flowchart LR
    A[Flow sensors / smart meter] --> B[Hourly data]
    B --> C[Robust baseline + Isolation Forest]
    B --> D[Gradient-boosting forecaster]
    C --> E[Leak / overflow / abnormal-use alerts]
    D --> F[Expected usage next 48 h]
    E --> G[Recommendation engine]
    F --> G
    G --> H[Streamlit dashboard]
    I[Optional: camera photos] --> J[Wet-area detector] --> H
```

| Step | Module | AI technique |
|------|--------|--------------|
| 1. Data collection | `aquaguard/simulator.py` | Simulated meter data, or your own CSV |
| 2. Learn normal patterns | `aquaguard/detector.py` | Robust per-hour baseline (median/MAD) + **Isolation Forest** |
| 3. Leak prediction | `aquaguard/detector.py` | Night-flow rule, sustained-excess rule, spike rule, incident grouping |
| 4. Forecasting | `aquaguard/forecast.py` | **HistGradientBoosting** on calendar + lag features (24 h / 48 h / 7 d) |
| 5. Smart recommendations | `aquaguard/recommender.py` | Rules driven by detected patterns (irrigation timing, night flow, etc.) |
| 6. Dashboard | `app.py` | Streamlit + Altair |
| Optional vision | `aquaguard/vision.py` | Wet-surface heuristic (swap in a CNN for production) |

**Early warning:** when excess flow is happening *now*, AquaGuard projects how many litres will be lost in the
next 24 hours if nothing is done, so you can act before the loss grows.

## Quick start

```bash
git clone https://github.com/<your-username>/aquaguard.git
cd aquaguard
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_demo.py --building school     # terminal report
streamlit run app.py                     # interactive dashboard
pytest                                   # run tests
```

## Using your own sensor data

Upload a CSV in the dashboard (or call `load_csv`) with:

```csv
timestamp,liters,irrigation_liters
2026-11-02 00:00,48.2,0
2026-11-02 01:00,51.0,0
```

* `liters` = litres used **in that interval** (convert cumulative meter readings with `diff()` first).
* `irrigation_liters` is optional (a separate irrigation sub-meter); it enables irrigation advice.
* Data is resampled to hourly. The first ~3 weeks should be mostly "normal" operation: that is what the model learns from.

## Real hardware (suggested)

* ESP32 + YF-S201 / YF-B1 flow sensor on the main line (and one on irrigation), or an existing smart meter with pulse output.
* Publish hourly litres over MQTT/HTTP to a small server, append to a CSV or database, point AquaGuard at it.

## Project layout

```
aquaguard/
├── app.py                  # Streamlit dashboard
├── run_demo.py             # CLI demo with accuracy report
├── aquaguard/
│   ├── simulator.py        # synthetic data + CSV loader
│   ├── detector.py         # anomaly / leak detection
│   ├── forecast.py         # usage forecasting
│   ├── recommender.py      # advice, waste & cost estimates
│   └── vision.py           # optional leak-photo check
└── tests/test_core.py
```

## Results on simulated data

On the demo school (3 injected events: a 40 h leak, a night tank overflow, a tap left on), all three events are
detected with roughly 1% false-alarm hours, and the 48 h forecast volume is within about 3-4% of actual.
Run `python run_demo.py` to reproduce. These are simulated numbers: validate on real data before trusting them.

## Limitations & assumptions

* Water price (AED 7/m³) and the 25% midday-irrigation loss are **assumptions**: edit them in `recommender.py` / the sidebar.
* Detection only flags *excess* use; low-flow faults (e.g. dead sensor) are not covered.
* A leak already present during the training weeks becomes part of "normal": train on a known-good period.
* The vision module is a simple darkening heuristic, sensitive to lighting and camera angle. Use a trained CNN for real deployments.

## Roadmap

- [ ] Live MQTT ingestion and SMS/WhatsApp/email alerts
- [ ] Multi-zone metering (per-building, per-floor)
- [ ] CNN leak classifier for camera feeds
- [ ] Weather-aware irrigation scheduling

## License

MIT
