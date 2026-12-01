# ForecastPulse: Multi-Horizon Demand & Safety-Stock Engine

ForecastPulse is an interactive time-series forecasting and inventory decision application that projects multi-horizon SKU demand and translates forecast error dispersion and supplier lead time into safety stock and reorder points.

## Problem Statement
Point demand forecasts alone do not tell operations teams when to reorder or how much buffer inventory to hold against demand volatility and supplier lead times. ForecastPulse pairs **leakage-safe lag and rolling-feature forecasting** with **service-level inventory policy modeling** so planners can balance stockout protection against holding costs.

## Methodology
* **Demand Time-Series Simulation:** Generates daily SKU demand incorporating linear trend, weekly and monthly seasonality, recurring promotional spikes, and configurable random noise.
* **Leakage-Safe Feature Engineering & Forecasting:** Constructs lagged (`lag_1`, `lag_7`, `lag_14`) and rolling (`roll_mean_7`, `roll_std_7`) features strictly from past observations and rolls a `GradientBoostingRegressor` iteratively across the forecast horizon, validated with MAE and RMSE.
* **Safety Stock & Reorder Point (ROP) Optimization:** Uses validation residual dispersion ($\sigma_d$), supplier lead time ($L$), and target service-level $z$-scores ($z = \Phi^{-1}(\text{service level})$) to compute safety stock ($\text{SS} = z \cdot \sigma_d \sqrt{L}$) and daily reorder points ($\text{ROP}_t = \hat{D}_t \cdot L + \text{SS}$).

## Key Features
* **Operational KPIs:** Displays average daily forecast demand, recommended safety stock, mean reorder point (ROP), and out-of-sample validation MAE/RMSE.
* **Uncertainty-Band Forecast Chart:** Plots historical demand alongside the multi-horizon forecast trajectory and an 80% prediction interval band in Plotly.
* **Live Sensitivity Controls:** Adjust forecast horizon, supplier lead time, target service level, seasonality amplitude, trend slope, and demand noise in real time via the Streamlit sidebar.

## Tech Stack
* **Forecasting & Statistical Modeling:** `scikit-learn` (`GradientBoostingRegressor`), `SciPy` (`scipy.stats.norm`), `NumPy`, `pandas`
* **Dashboard & Visualization:** `Streamlit`, `Plotly`

## Project Structure
```text
ForecastPulse/
├── app.py              # Main Streamlit + Plotly forecasting and safety-stock application
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
