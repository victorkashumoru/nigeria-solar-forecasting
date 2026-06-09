import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# ------------------------------------------------------------
# Load data for Abuja
# ------------------------------------------------------------
df = pd.read_csv("all_stations_complete_72.csv")
station_id = "ABJ"
station_df = df[df["station_id"] == station_id].sort_values(["year", "month"])
ts = station_df["solar_radiation_kWh_m2_day"].values
exog = station_df[["surface_pressure_kPa", "temperature_2m_C", 
                   "relative_humidity_2m_pct", "wind_speed_10m_m_s"]].values
years = station_df["year"].unique()
horizon = 12

# Historical data up to 2021 (train) and 2022 (test)
train_mask = station_df["year"] <= 2021
test_mask = station_df["year"] == 2022
train_ts = ts[train_mask]
test_ts = ts[test_mask]
train_exog = exog[train_mask]
test_exog = exog[test_mask]

# Historical standard deviation (for grey band)
historical_std = train_ts.std()
historical_mean = train_ts.mean()
lower_bound = historical_mean - historical_std
upper_bound = historical_mean + historical_std

# Define model forecasting functions (same as before)
def forecast_hw(train, horizon=12):
    model = ExponentialSmoothing(train, seasonal_periods=12, trend=None, seasonal="add")
    fitted = model.fit()
    return fitted.forecast(horizon)

def forecast_sarimax(train, exog_train, exog_test, horizon=12):
    model = SARIMAX(train, exog=exog_train, order=(1,1,3), seasonal_order=(1,1,1,12))
    fitted = model.fit(disp=False)
    return fitted.forecast(steps=horizon, exog=exog_test)

def forecast_catboost(train, exog_train, exog_test, horizon=12):
    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, verbose=0)
    model.fit(exog_train, train)
    return model.predict(exog_test)

# For Fixed Start: train on all years up to 2021 (same as above)
# For Rolling Window: we need a 5-year window that ends just before 2022.
# We'll use 2017-2021 as the rolling window training set.
train_mask_roll = (station_df["year"] >= 2017) & (station_df["year"] <= 2021)
train_ts_roll = ts[train_mask_roll]
train_exog_roll = exog[train_mask_roll]

# ------------------------------------------------------------
# Make predictions
# ------------------------------------------------------------
# Fixed Start (train = all years up to 2021)
pred_hw_fixed = forecast_hw(train_ts, horizon)
pred_sar_fixed = forecast_sarimax(train_ts, train_exog, test_exog, horizon)
pred_cat_fixed = forecast_catboost(train_ts, train_exog, test_exog, horizon)
pred_ens_fixed = (pred_hw_fixed + pred_sar_fixed + pred_cat_fixed) / 3.0

# Rolling Window (train = 2017-2021)
pred_hw_roll = forecast_hw(train_ts_roll, horizon)
pred_sar_roll = forecast_sarimax(train_ts_roll, train_exog_roll, test_exog, horizon)
pred_cat_roll = forecast_catboost(train_ts_roll, train_exog_roll, test_exog, horizon)
pred_ens_roll = (pred_hw_roll + pred_sar_roll + pred_cat_roll) / 3.0

# Collect predictions
predictions_fixed = {
    'Holt-Winters': pred_hw_fixed,
    'SARIMAX': pred_sar_fixed,
    'CatBoost': pred_cat_fixed,
    'Ensemble': pred_ens_fixed
}
predictions_roll = {
    'Holt-Winters': pred_hw_roll,
    'SARIMAX': pred_sar_roll,
    'CatBoost': pred_cat_roll,
    'Ensemble': pred_ens_roll
}

# Compute metrics for each (for annotation)
metrics_fixed = {}
metrics_roll = {}
for name, pred in predictions_fixed.items():
    metrics_fixed[name] = (mean_absolute_error(test_ts, pred),
                           np.sqrt(mean_squared_error(test_ts, pred)),
                           mape(test_ts, pred))
for name, pred in predictions_roll.items():
    metrics_roll[name] = (mean_absolute_error(test_ts, pred),
                          np.sqrt(mean_squared_error(test_ts, pred)),
                          mape(test_ts, pred))

# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
months = np.arange(1, 13)
model_names = list(predictions_fixed.keys())
n_models = len(model_names)

fig, axes = plt.subplots(n_models, 2, figsize=(14, 12), sharex=True, sharey=True)

for i, model in enumerate(model_names):
    # Fixed Start (left column)
    ax = axes[i, 0]
    ax.fill_between(months, lower_bound, upper_bound, color='grey', alpha=0.3, label='±1 std dev')
    ax.plot(months, test_ts, 'k--', linewidth=2, label='Actual')
    ax.plot(months, predictions_fixed[model], color='blue', linewidth=2, label='Predicted')
    mae, rmse, mape_val = metrics_fixed[model]
    ax.text(0.05, 0.95, f'MAE={mae:.3f}\nRMSE={rmse:.3f}\nMAPE={mape_val:.1f}%',
            transform=ax.transAxes, verticalalignment='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    if i == 0:
        ax.set_title('Fixed Start CV')
    ax.set_ylabel(f'{model}\n(kWh/m²/day)', rotation=0, ha='right', va='center')
    ax.grid(alpha=0.3)

    # Rolling Window (right column)
    ax = axes[i, 1]
    ax.fill_between(months, lower_bound, upper_bound, color='grey', alpha=0.3, label='±1 std dev')
    ax.plot(months, test_ts, 'k--', linewidth=2, label='Actual')
    ax.plot(months, predictions_roll[model], color='green', linewidth=2, label='Predicted')
    mae, rmse, mape_val = metrics_roll[model]
    ax.text(0.05, 0.95, f'MAE={mae:.3f}\nRMSE={rmse:.3f}\nMAPE={mape_val:.1f}%',
            transform=ax.transAxes, verticalalignment='top', fontsize=9,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    if i == 0:
        ax.set_title('Rolling Window CV')
    ax.grid(alpha=0.3)

# Common x-axis label and overall title
for ax in axes[-1, :]:
    ax.set_xlabel('Month (2022)')
plt.suptitle('Solar Radiation Predictions for Abuja (2022)', fontsize=14)
plt.tight_layout()
plt.savefig('Fig7_abuja_predictions.png', dpi=300)
plt.show()
