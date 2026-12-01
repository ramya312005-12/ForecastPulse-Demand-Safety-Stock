import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

st.set_page_config(
    page_title="ForecastPulse — Demand & Safety-Stock Engine",
    layout="wide",
)


@st.cache_data
def generate_demand_series(
    n_periods: int = 90,
    horizon: int = 14,
    base_demand: float = 120.0,
    trend_slope: float = 0.45,
    season_amp: float = 25.0,
    noise_std: float = 12.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Simulate daily SKU demand with trend, weekly/monthly seasonality, and promo spikes."""
    rng = np.random.default_rng(seed)
    total_days = n_periods + horizon
    t = np.arange(1, total_days + 1)

    weekly_cycle = season_amp * np.sin(2 * np.pi * t / 7.0)
    monthly_cycle = 0.6 * season_amp * np.cos(2 * np.pi * t / 30.0)
    promo_flag = ((t % 21) < 3).astype(int)
    promo_lift = np.where(promo_flag == 1, 22.0, 0.0)

    noise = rng.normal(0.0, noise_std, size=total_days)
    demand = np.maximum(
        base_demand + trend_slope * t + weekly_cycle + monthly_cycle + promo_lift + noise,
        5.0,
    )

    return pd.DataFrame(
        {
            "day": t,
            "dow": t % 7,
            "promo_flag": promo_flag,
            "demand": np.round(demand, 2),
        }
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create lag, rolling-mean, and calendar features without leaking future targets."""
    feat = df.copy()
    feat["lag_1"] = feat["demand"].shift(1)
    feat["lag_7"] = feat["demand"].shift(7)
    feat["lag_14"] = feat["demand"].shift(14)
    feat["roll_mean_7"] = feat["demand"].shift(1).rolling(7).mean()
    feat["roll_std_7"] = feat["demand"].shift(1).rolling(7).std()
    return feat


def run_forecast(
    df: pd.DataFrame,
    horizon: int,
    lead_time_days: int,
    service_level: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train a gradient-boosted forecaster on historical days and roll forward over horizon."""
    feat = build_features(df)
    history_end = len(df) - horizon
    train_df = feat.iloc[:history_end].dropna().copy()

    feature_cols = ["day", "dow", "promo_flag", "lag_1", "lag_7", "lag_14", "roll_mean_7", "roll_std_7"]

    model = GradientBoostingRegressor(
        random_state=42,
        max_depth=3,
        n_estimators=100,
        learning_rate=0.06,
    )
    model.fit(train_df[feature_cols], train_df["demand"])

    # Backtest on last 14 days of training window to measure error and residual std
    val_df = train_df.tail(min(14, len(train_df)))
    val_preds = model.predict(val_df[feature_cols])
    mae = float(mean_absolute_error(val_df["demand"], val_preds))
    rmse = float(root_mean_squared_error(val_df["demand"], val_preds))
    sigma_d = float(np.std(val_df["demand"] - val_preds, ddof=1)) if len(val_df) > 1 else 10.0

    # Iterative multi-step forecast across the future horizon
    working = feat.copy()
    for idx in range(history_end, len(working)):
        row_slice = working.iloc[:idx]
        working.loc[working.index[idx], "lag_1"] = row_slice["demand"].iloc[-1]
        working.loc[working.index[idx], "lag_7"] = (
            row_slice["demand"].iloc[-7] if len(row_slice) >= 7 else row_slice["demand"].mean()
        )
        working.loc[working.index[idx], "lag_14"] = (
            row_slice["demand"].iloc[-14] if len(row_slice) >= 14 else row_slice["demand"].mean()
        )
        working.loc[working.index[idx], "roll_mean_7"] = row_slice["demand"].tail(7).mean()
        working.loc[working.index[idx], "roll_std_7"] = (
            row_slice["demand"].tail(7).std() if len(row_slice) >= 2 else sigma_d
        )

        x_next = working.loc[[working.index[idx]], feature_cols]
        pred_val = float(model.predict(x_next)[0])
        working.loc[working.index[idx], "demand"] = max(pred_val, 5.0)

    z_score = float(norm.ppf(service_level))
    safety_stock = z_score * sigma_d * np.sqrt(lead_time_days)

    forecast_slice = working.iloc[history_end:].copy()
    forecast_slice["forecast_demand"] = np.round(forecast_slice["demand"], 2)
    forecast_slice["lower_80"] = np.round(np.maximum(forecast_slice["forecast_demand"] - 1.28 * sigma_d, 0.0), 2)
    forecast_slice["upper_80"] = np.round(forecast_slice["forecast_demand"] + 1.28 * sigma_d, 2)
    forecast_slice["safety_stock"] = round(float(safety_stock), 1)
    forecast_slice["reorder_point"] = np.round(
        forecast_slice["forecast_demand"] * lead_time_days + safety_stock, 1
    )

    metrics = {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "avg_forecast": round(float(forecast_slice["forecast_demand"].mean()), 1),
        "safety_stock": round(float(safety_stock), 1),
        "avg_rop": round(float(forecast_slice["reorder_point"].mean()), 1),
    }
    return forecast_slice, metrics


st.title("ForecastPulse: Multi-Horizon Demand & Safety-Stock Engine")
st.caption(
    "Forecasts SKU demand across a configurable horizon and translates forecast uncertainty and lead time into safety stock and reorder points."
)

st.sidebar.header("Simulation & Inventory Settings")
seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42)
horizon = st.sidebar.slider("Forecast Horizon (Days)", min_value=7, max_value=30, value=14)
base_demand = st.sidebar.slider("Base Daily Demand", min_value=40.0, max_value=300.0, value=120.0, step=10.0)
trend_slope = st.sidebar.slider("Daily Trend Slope", min_value=-1.0, max_value=2.0, value=0.45, step=0.05)
season_amp = st.sidebar.slider("Seasonality Amplitude", min_value=0.0, max_value=60.0, value=25.0, step=5.0)
noise_std = st.sidebar.slider("Demand Noise (Std Dev)", min_value=2.0, max_value=30.0, value=12.0, step=2.0)
lead_time_days = st.sidebar.slider("Supplier Lead Time (Days)", min_value=1, max_value=21, value=5)
service_level = st.sidebar.slider("Target Service Level", min_value=0.80, max_value=0.99, value=0.95, step=0.01)

full_df = generate_demand_series(
    n_periods=90,
    horizon=horizon,
    base_demand=base_demand,
    trend_slope=trend_slope,
    season_amp=season_amp,
    noise_std=noise_std,
    seed=int(seed),
)
hist_df = full_df.iloc[:-horizon].copy()
forecast_df, metrics = run_forecast(
    df=full_df,
    horizon=horizon,
    lead_time_days=lead_time_days,
    service_level=service_level,
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg Forecast Demand", f"{metrics['avg_forecast']} units/day")
c2.metric("Recommended Safety Stock", f"{metrics['safety_stock']} units")
c3.metric("Mean Reorder Point (ROP)", f"{metrics['avg_rop']} units")
c4.metric("Validation MAE / RMSE", f"{metrics['mae']} / {metrics['rmse']}")

fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=hist_df["day"],
        y=hist_df["demand"],
        mode="lines",
        name="Historical Demand",
        line=dict(color="#334155", width=2.5),
    )
)
fig.add_trace(
    go.Scatter(
        x=forecast_df["day"],
        y=forecast_df["forecast_demand"],
        mode="lines+markers",
        name="Forecast Demand",
        line=dict(color="#2563EB", width=3),
    )
)
fig.add_trace(
    go.Scatter(
        x=list(forecast_df["day"]) + list(forecast_df["day"])[::-1],
        y=list(forecast_df["upper_80"]) + list(forecast_df["lower_80"])[::-1],
        fill="toself",
        fillcolor="rgba(37, 99, 235, 0.16)",
        line=dict(color="rgba(255,255,255,0)"),
        name="80% Forecast Band",
    )
)
fig.update_layout(
    title="Historical Demand & Multi-Horizon Forecast with Uncertainty Band",
    xaxis_title="Day",
    yaxis_title="Units",
    height=400,
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Horizon Forecast & Inventory Policy Schedule")
st.dataframe(
    forecast_df[["day", "promo_flag", "forecast_demand", "lower_80", "upper_80", "safety_stock", "reorder_point"]],
    use_container_width=True,
)