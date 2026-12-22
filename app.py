import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Hokkaido Snowpack Tracker", page_icon="❄️", layout="centered")

st.title("❄️ Hokkaido Snowpack & Climate Warming Tracker")
st.markdown(
    "Interactive **v2** dashboard powered by 21 years (**2005–2025**) of daily ERA5 climate data "
    "from Open-Meteo. Models are trained chronologically on **2005–2020** and tested on unseen "
    "future years **2021–2025**."
)

SITES = {
    "Ishikari Basin (Interior)": (43.50, 142.30),
    "Sapporo (Coastal/Urban)": (43.06, 141.35),
}

@st.cache_data(show_spinner="Fetching 21 years of ERA5 climate data...")
def load_site_data(lat: float, lon: float) -> pd.DataFrame:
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
    df_daily = pd.DataFrame({
        "Date": pd.to_datetime(d["time"]),
        "Temp_C": d["temperature_2m_mean"],
        "Precip_mm": d["precipitation_sum"],
        "Snow_cm": d["snowfall_sum"],
    })
    df_daily["Year"] = df_daily["Date"].dt.year
    df_daily["Month"] = df_daily["Date"].dt.month
    df_daily["Is_Freezing"] = (df_daily["Temp_C"] <= 0).astype(int)

    monthly = (
        df_daily[df_daily["Month"].isin([11, 12, 1, 2, 3, 4])]
        .groupby(["Year", "Month"])
        .agg(
            Avg_Temp_C=("Temp_C", "mean"),
            Total_Precip_mm=("Precip_mm", "sum"),
            Freezing_Days=("Is_Freezing", "sum"),
            Total_Snow_cm=("Snow_cm", "sum"),
        )
        .reset_index()
    )
    return monthly

# --- Sidebar Controls ---
st.sidebar.header("Simulation Controls")
selected_site = st.sidebar.selectbox("Choose Hokkaido Site", list(SITES.keys()))
warming_c = st.sidebar.slider("Warming Scenario (+°C)", min_value=0.0, max_value=4.0, value=3.0, step=0.5)

lat, lon = SITES[selected_site]
monthly = load_site_data(lat, lon)

# --- Train Chronological v2 Model ---
features = ["Avg_Temp_C", "Total_Precip_mm", "Freezing_Days", "Month"]
train = monthly[monthly["Year"] <= 2020]
test = monthly[monthly["Year"] >= 2021]

model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(train[features], train["Total_Snow_cm"])
preds = model.predict(test[features])

mae = mean_absolute_error(test["Total_Snow_cm"], preds)
r2 = r2_score(test["Total_Snow_cm"], preds)

# --- Warming Simulation across Cold-Season Months (Nov–Apr) ---
month_order = [11, 12, 1, 2, 3, 4]
month_labels = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr"]

baseline = monthly.groupby("Month")[features].mean().reindex(month_order)
baseline_snow = model.predict(baseline)

warmed = baseline.copy()
warmed["Avg_Temp_C"] += warming_c
# Approximate shift in freezing days as temperature rises
warmed["Freezing_Days"] = (warmed["Freezing_Days"] - warming_c * 3.0).clip(lower=0)
warmed_snow = model.predict(warmed)

# April comparison metrics
apr_base = float(baseline_snow[-1])
apr_warm = float(warmed_snow[-1])
apr_drop_pct = ((apr_base - apr_warm) / apr_base * 100) if apr_base > 0 else 0.0

# --- KPI Row ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Test R² (2021–2025)", f"{r2:.2f}")
c2.metric("Test MAE", f"{mae:.2f} cm")
c3.metric("Baseline April Snow", f"{apr_base:.1f} cm")
c4.metric(f"+{warming_c:.1f}°C April Snow", f"{apr_warm:.1f} cm", f"{-apr_drop_pct:.1f}%")

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 4.2))
x = range(len(month_labels))
width = 0.36
ax.bar([i - width / 2 for i in x], baseline_snow, width=width, label="Baseline (+0.0°C)", color="#2b6cb0")
ax.bar([i + width / 2 for i in x], warmed_snow, width=width, label=f"Warming (+{warming_c:.1f}°C)", color="#dd6b20")
ax.set_xticks(list(x))
ax.set_xticklabels(month_labels)
ax.set_ylabel("Predicted Monthly Snowfall (cm)")
ax.set_title(f"{selected_site}: Baseline vs. +{warming_c:.1f}°C Warming")
ax.legend()
ax.grid(axis="y", alpha=0.25)
st.pyplot(fig)

st.caption(
    f"Coordinates: {lat:.2f}°N, {lon:.2f}°E · Model: Gradient Boosting Regressor "
    "(chronological split: 2005–2020 train / 2021–2025 test)."
)