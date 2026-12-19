"""AquaGuard dashboard.   Run with:  streamlit run app.py"""
import altair as alt
import pandas as pd
import streamlit as st

from aquaguard import (AnomalyDetector, UsageForecaster, build_recommendations, early_warning,
                       group_incidents, load_csv, simulate_usage, summarize_waste, weekly_progress)
from aquaguard.vision import detect_wet_area

st.set_page_config(page_title="AquaGuard", page_icon="💧", layout="wide")
st.title("💧 AquaGuard")
st.caption("AI-powered water monitoring, leak detection and wastage prediction")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    source = st.radio("Data source", ["Simulated demo data", "Upload CSV"])
    price = st.number_input("Water price (AED per m³)", 0.0, 100.0, 7.0, 0.5,
                            help="Assumed default - enter your real tariff.")
    train_days = st.slider("Days used to learn 'normal' usage", 14, 30, 21)
    contamination = st.slider("Sensitivity (expected anomaly share)", 0.005, 0.05, 0.01, 0.005)
    if source == "Simulated demo data":
        building = st.selectbox("Building type", ["school", "home", "building"])
        seed = st.number_input("Random seed", 0, 9999, 7)
    else:
        building = st.selectbox("Building type", ["school", "home", "building"])
        st.caption("CSV columns: timestamp, liters (per interval), optional irrigation_liters")
        up = st.file_uploader("Sensor CSV", type="csv")


@st.cache_data(show_spinner="Training models…")
def run_pipeline(df: pd.DataFrame, train_days: int, contamination: float):
    train = df[df["timestamp"] < df["timestamp"].min() + pd.Timedelta(days=train_days)]
    res = AnomalyDetector(contamination=contamination).fit(train).predict(df)
    clean = res["liters"].where(~res["anomaly"], res["expected"])
    clean.index = res["timestamp"]
    forecast = UsageForecaster().fit(clean).predict(48)
    return res, forecast


if source == "Simulated demo data":
    df = simulate_usage(building, days=45, train_days=train_days, seed=int(seed))
elif up is not None:
    df = load_csv(up)
else:
    st.info("Upload a CSV in the sidebar, or switch to simulated demo data.")
    st.stop()

try:
    res, forecast = run_pipeline(df, train_days, contamination)
except ValueError as e:
    st.error(f"Not enough data: {e}")
    st.stop()

# ---------------------------------------------------------------- headline numbers
last_day = res["timestamp"].dt.normalize().iloc[-1]
today = res[res["timestamp"] >= last_day]
w7, p7 = res.tail(24 * 7), res.iloc[-24 * 14:-24 * 7]
s7, sp7 = summarize_waste(w7, price), summarize_waste(p7, price) if len(p7) else None

warn = early_warning(res)
if warn:
    st.error(f"🚨 **Active {warn['kind'].lower()}** since {warn['since']:%d %b %H:%M} - about "
             f"{warn['projected_loss_liters']:,.0f} L will be lost in the next 24 h if unresolved.")
else:
    st.success("✅ No active water-waste alerts right now.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Used today (so far)", f"{today['liters'].sum():,.0f} L")
c2.metric("Used last 7 days", f"{s7['total_liters']:,.0f} L")
c3.metric("Estimated waste (7 d)", f"{s7['wasted_liters']:,.0f} L", f"{s7['waste_pct']:.1f}% of use", delta_color="off")
if sp7:
    c4.metric("Waste vs previous week", f"{s7['wasted_liters']:,.0f} L",
              f"{s7['wasted_liters'] - sp7['wasted_liters']:+,.0f} L", delta_color="inverse")
else:
    c4.metric("Cost of waste (7 d)", f"AED {s7['cost_wasted']:,.0f}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📈 Usage & alerts", "🔮 Forecast", "💡 Recommendations", "🏆 Progress", "📷 Leak photo check"])

# ---------------------------------------------------------------- tab 1
with tab1:
    n_days = st.slider("Days to show", 3, 21, 10)
    view = res.tail(24 * n_days)
    base = alt.Chart(view).encode(x=alt.X("timestamp:T", title=None))
    actual = base.mark_line(color="#1f77b4").encode(y=alt.Y("liters:Q", title="Litres / hour"))
    expected = base.mark_line(color="gray", strokeDash=[4, 4]).encode(y="expected:Q")
    pts = alt.Chart(view[view["anomaly"]]).mark_circle(size=90, color="#d62728").encode(
        x="timestamp:T", y="liters:Q",
        tooltip=["timestamp:T", "kind", "severity", "liters", "expected", "excess_liters"])
    st.altair_chart((actual + expected + pts).properties(height=340), width="stretch")
    st.caption("Blue = actual use, dashed grey = what AquaGuard expects, red = flagged hours.")
    inc = group_incidents(res)
    st.subheader("Detected incidents")
    st.dataframe(inc.sort_values("start", ascending=False) if len(inc) else inc, width="stretch")

# ---------------------------------------------------------------- tab 2
with tab2:
    hist = res.tail(48)[["timestamp", "liters"]].rename(columns={"liters": "value"}).assign(series="Actual")
    fc = forecast.reset_index()
    fc.columns = ["timestamp", "value"]
    fc["series"] = "Forecast"
    ch = alt.Chart(pd.concat([hist, fc])).mark_line().encode(
        x=alt.X("timestamp:T", title=None), y=alt.Y("value:Q", title="Litres / hour"), color="series:N")
    st.altair_chart(ch.properties(height=320), width="stretch")
    f24 = forecast.iloc[:24].sum()
    st.metric("Forecast: next 24 hours", f"{f24:,.0f} L", f"~AED {f24 / 1000 * price:,.0f}", delta_color="off")
    st.caption("Forecast assumes normal behaviour (trained with anomalies removed). If actual use "
               "runs well above it, something is wrong.")

# ---------------------------------------------------------------- tab 3
with tab3:
    for r in build_recommendations(res, building):
        icon = {"high": "🔴", "medium": "🟠", "low": "🟢"}[r.priority]
        with st.expander(f"{icon} {r.title}", expanded=r.priority == "high"):
            st.write(r.detail)
            if r.est_saving_liters_per_day:
                st.write(f"**Potential saving:** ~{r.est_saving_liters_per_day:,.0f} L/day "
                         f"(~AED {r.est_saving_liters_per_day * 365 / 1000 * price:,.0f}/year)")

# ---------------------------------------------------------------- tab 4
with tab4:
    wp = weekly_progress(res)
    st.subheader("Weekly wastage")
    st.altair_chart(alt.Chart(wp).mark_bar(color="#2ca02c").encode(
        x=alt.X("timestamp:T", title="Week ending"),
        y=alt.Y("waste_pct:Q", title="Wasted share of use (%)"),
        tooltip=["wasted_liters", "total_liters", "waste_pct"]).properties(height=280),
        width="stretch")
    total = summarize_waste(res, price)
    st.write(f"Over the full period: **{total['wasted_liters']:,.0f} L** wasted "
             f"({total['waste_pct']:.1f}%), roughly **AED {total['cost_wasted']:,.0f}**.")

# ---------------------------------------------------------------- tab 5
with tab5:
    st.write("Upload a photo of a dry reference area and a current photo of the same spot "
             "(same camera angle). AquaGuard flags areas that darkened, a hint of leaking water.")
    a, b = st.columns(2)
    ref = a.file_uploader("Reference (dry)", type=["jpg", "jpeg", "png"])
    cur = b.file_uploader("Current", type=["jpg", "jpeg", "png"])
    if ref and cur:
        out = detect_wet_area(ref, cur)
        st.metric("Darkened area", f"{out['wet_ratio']:.1%}")
        (st.warning if out["leak_suspected"] else st.success)(
            "Possible wet area / leak detected" if out["leak_suspected"] else "No visible wet area")
        st.image((out["mask"] * 255).astype("uint8"), caption="Darkened pixels (white)", width=300)
