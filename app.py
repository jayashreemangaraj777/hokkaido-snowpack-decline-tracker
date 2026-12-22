import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Hokkaido Snowpack Tracker", page_icon="❄️", layout="centered")

st.title("❄️ Hokkaido Snowpack & Climate Warming Tracker")
st.markdown(
    "Interactive dashboard powered by 21 years (**2005–2025**) of daily ERA5 reanalysis data "
    "from Open-Meteo. Models are trained chronologically on **2005–2020** and tested on unseen "
    "future years **2021–2025** against a naive seasonal baseline."
)

SITES = {
    "Ishikari Basin (Interior)": (43.50, 142.30),
    "Sapporo (Coastal/Urban)": (43.06, 141.35),
}

COLD_MONTHS = [11, 12, 1, 2, 3, 4]
MONTH_LABELS = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr"]

@st.cache_data(show_spinner="Fetching 21 years of daily ERA5 climate data...")
def load_daily_data(lat: float, lon: float) -> pd.DataFrame:
    resp = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude": lat,
            "longitude": lon,
            "start_date": "2005-01-01",
            "end_date": "2025-12-31",
            "daily": ["temperature_2m_mean", "precipitation_sum", "snowfall_sum"],
            "timezone": "Asia/Tokyo",
        },
        timeout=30,
    )
    resp.raise_for_status()
    d = resp.json()["daily"]
    df = pd.DataFrame({
        "Date": pd.to_datetime(d["time"]),
        "Temp_C": d["temperature_2m_mean"],
        "Precip_mm": d["precipitation_sum"],
        "Snow_cm": d["snowfall_sum"],
    })
    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    return df[df["Month"].isin(COLD_MONTHS)].copy()

def aggregate_monthly(df_daily: pd.DataFrame, warming_c: float = 0.0) -> pd.DataFrame:
    shifted = df_daily.copy()
    shifted["Temp_C"] = shifted["Temp_C"] + warming_c
    shifted["Is_Freezing"] = (shifted["Temp_C"] <= 0).astype(int)
    return (
        shifted.groupby(["Year", "Month"])
        .agg(
            Avg_Temp_C=("Temp_C", "mean"),
            Total_Precip_mm=("Precip_mm", "sum"),
            Freezing_Days=("Is_Freezing", "sum"),
            Total_Snow_cm=("Snow_cm", "sum"),
        )
        .reset_index()
    )

# --- Sidebar Controls ---
st.sidebar.header("Simulation Controls")
selected_site = st.sidebar.selectbox("Choose Hokkaido Site", list(SITES.keys()))
warming_c = st.sidebar.slider("Warming Scenario (+°C)", min_value=0.0, max_value=4.0, value=3.0, step=0.5)

lat, lon = SITES[selected_site]
try:
    df_daily = load_daily_data(lat, lon)
except Exception as exc:
    st.error(f"Could not fetch live ERA5 data from Open-Meteo right now: {exc}")
    st.stop()

# --- Chronological Train/Test Split (v3: with Naive Seasonal Baseline) ---
monthly = aggregate_monthly(df_daily, warming_c=0.0)
features = ["Avg_Temp_C", "Total_Precip_mm", "Freezing_Days", "Month"]
train = monthly[monthly["Year"] <= 2020]
test = monthly[monthly["Year"] >= 2021]

# Naive baseline: predict each month's 2005–2020 historical mean
seasonal_means = train.groupby("Month")["Total_Snow_cm"].mean()
baseline_preds = test["Month"].map(seasonal_means)
base_mae = mean_absolute_error(test["Total_Snow_cm"], baseline_preds)
base_r2 = r2_score(test["Total_Snow_cm"], baseline_preds)

# Gradient Boosting model
model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(train[features], train["Total_Snow_cm"])
ml_preds = model.predict(test[features])
ml_mae = mean_absolute_error(test["Total_Snow_cm"], ml_preds)
ml_r2 = r2_score(test["Total_Snow_cm"], ml_preds)

# --- Warming Simulation (Recomputed Directly from Daily Temperatures) ---
baseline_climo = monthly.groupby("Month")[features].mean().reindex(COLD_MONTHS)
baseline_snow = model.predict(baseline_climo)

warmed_monthly = aggregate_monthly(df_daily, warming_c=warming_c)
warmed_climo = warmed_monthly.groupby("Month")[features].mean().reindex(COLD_MONTHS)
warmed_snow = model.predict(warmed_climo)

# Check if any warmed month exceeds the historical training temperature range
train_max_temp = train["Avg_Temp_C"].max()
if warmed_climo["Avg_Temp_C"].max() > train_max_temp:
    st.warning(
        f"**Extrapolation note:** At **+{warming_c:.1f}°C**, at least one month is warmer than "
        f"the warmest month seen in 2005–2020 training data ({train_max_temp:.1f}°C). "
        "Tree-based models cannot extrapolate beyond training bounds, so treat extreme drops as lower-bound estimates."
    )

# April comparison metrics
apr_base = float(baseline_snow[-1])
apr_warm = float(warmed_snow[-1])
apr_drop_pct = ((apr_base - apr_warm) / apr_base * 100) if apr_base > 0 else 0.0

# --- KPI Row ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("ML Test R² (vs Base)", f"{ml_r2:.2f}", f"{ml_r2 - base_r2:+.2f} vs base")
c2.metric("ML Test MAE", f"{ml_mae:.2f} cm", f"{ml_mae - base_mae:+.2f} vs base", delta_color="inverse")
c3.metric("Baseline Apr Snow", f"{apr_base:.1f} cm", f"± {ml_mae:.1f} cm")
c4.metric(f"+{warming_c:.1f}°C Apr Snow", f"{apr_warm:.1f} cm", f"{-apr_drop_pct:.1f}%")

# --- Plot with ±MAE Error Bars ---
fig, ax = plt.subplots(figsize=(8, 4.2))
x = range(len(MONTH_LABELS))
width = 0.36
ax.bar(
    [i - width / 2 for i in x],
    baseline_snow,
    width=width,
    yerr=ml_mae,
    capsize=3,
    label="Baseline (+0.0°C)",
    color="#2b6cb0",
)
ax.bar(
    [i + width / 2 for i in x],
    warmed_snow,
    width=width,
    yerr=ml_mae,
    capsize=3,
    label=f"Warming (+{warming_c:.1f}°C)",
    color="#dd6b20",
)
ax.set_xticks(list(x))
ax.set_xticklabels(MONTH_LABELS)
ax.set_ylabel("Predicted Monthly Snowfall (cm)")
ax.set_title(f"{selected_site}: Baseline vs. +{warming_c:.1f}°C Warming (error bars = ±MAE)")
ax.legend()
ax.grid(axis="y", alpha=0.25)
st.pyplot(fig)

st.caption(
    f"Coordinates: {lat:.2f}°N, {lon:.2f}°E · Naive seasonal baseline (2021–2025): "
    f"R² = {base_r2:.2f}, MAE = {base_mae:.2f} cm. "
    "Freezing days are recomputed directly from shifted daily mean temperatures (≤ 0°C)."
)