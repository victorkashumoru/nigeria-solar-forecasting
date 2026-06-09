
import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

# ------------------------------------------------------------
# Model forecast functions
# ------------------------------------------------------------
def forecast_hw(train, horizon=12):
    model = ExponentialSmoothing(train, seasonal_periods=12, trend=None, seasonal="add")
    fitted = model.fit()
    return fitted.forecast(horizon)

def forecast_sarimax(train, exog_train, exog_test, horizon=12):
    model = SARIMAX(train, exog=exog_train, order=(1,1,3), seasonal_order=(1,1,1,12))
    fitted = model.fit(disp=False)
    return fitted.forecast(steps=horizon, exog=exog_test)

def forecast_catboost(train, exog_train, exog_test, horizon=12):
    # Use all training data (fixed the earlier issue)
    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, verbose=0)
    model.fit(exog_train, train)
    return model.predict(exog_test)

# ------------------------------------------------------------
# Split functions
# ------------------------------------------------------------
def fixed_start_splits(years, min_train=5):
    for i in range(min_train, len(years)):
        yield years[:i], years[i:i+1]

def rolling_window_splits(years, window=5):
    for i in range(window, len(years)):
        yield years[i-window:i], years[i:i+1]

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
df = pd.read_csv("all_stations_complete_72.csv")
stations = df["station_id"].unique()
print(f"Processing {len(stations)} stations...")

results = []

for sid in stations:
    print(f"\nProcessing {sid}...")
    station_df = df[df["station_id"] == sid].sort_values(["year", "month"])
    ts = station_df["solar_radiation_kWh_m2_day"].values
    exog = station_df[["surface_pressure_kPa", "temperature_2m_C", 
                       "relative_humidity_2m_pct", "wind_speed_10m_m_s"]].values
    years = sorted(station_df["year"].unique())
    horizon = 12
    
    # Storage for this station's metrics (by CV method)
    metrics = {
        "station_id": sid,
        # Fixed Start
        "hw_fixed_mae": [], "hw_fixed_rmse": [], "hw_fixed_mape": [],
        "sar_fixed_mae": [], "sar_fixed_rmse": [], "sar_fixed_mape": [],
        "cat_fixed_mae": [], "cat_fixed_rmse": [], "cat_fixed_mape": [],
        "ens_fixed_mae": [], "ens_fixed_rmse": [], "ens_fixed_mape": [],
        # Rolling Window
        "hw_roll_mae": [], "hw_roll_rmse": [], "hw_roll_mape": [],
        "sar_roll_mae": [], "sar_roll_rmse": [], "sar_roll_mape": [],
        "cat_roll_mae": [], "cat_roll_rmse": [], "cat_roll_mape": [],
        "ens_roll_mae": [], "ens_roll_rmse": [], "ens_roll_mape": [],
    }
    
    # Process Fixed Start splits
    for train_years, test_years in fixed_start_splits(years):
        train_idx = station_df["year"].isin(train_years)
        test_idx = station_df["year"].isin(test_years)
        train_ts = ts[train_idx]
        test_ts = ts[test_idx]
        if len(test_ts) != horizon:
            continue
        train_exog = exog[train_idx]
        test_exog = exog[test_idx]
        
        try:
            # Holt-Winters
            pred_hw = forecast_hw(train_ts, horizon)
            # SARIMAX
            pred_sar = forecast_sarimax(train_ts, train_exog, test_exog, horizon)
            # CatBoost
            pred_cat = forecast_catboost(train_ts, train_exog, test_exog, horizon)
            # Ensemble (simple average)
            pred_ens = (pred_hw + pred_sar + pred_cat) / 3.0
            
            # Compute metrics for each model
            for model, pred in [("hw", pred_hw), ("sar", pred_sar), ("cat", pred_cat), ("ens", pred_ens)]:
                mae = mean_absolute_error(test_ts, pred)
                rmse = np.sqrt(mean_squared_error(test_ts, pred))
                mape_val = mape(test_ts, pred)
                metrics[f"{model}_fixed_mae"].append(mae)
                metrics[f"{model}_fixed_rmse"].append(rmse)
                metrics[f"{model}_fixed_mape"].append(mape_val)
        except Exception as e:
            print(f"  Fixed Start error for {sid}: {e}")
            continue
    
    # Process Rolling Window splits
    for train_years, test_years in rolling_window_splits(years):
        train_idx = station_df["year"].isin(train_years)
        test_idx = station_df["year"].isin(test_years)
        train_ts = ts[train_idx]
        test_ts = ts[test_idx]
        if len(test_ts) != horizon:
            continue
        train_exog = exog[train_idx]
        test_exog = exog[test_idx]
        
        try:
            pred_hw = forecast_hw(train_ts, horizon)
            pred_sar = forecast_sarimax(train_ts, train_exog, test_exog, horizon)
            pred_cat = forecast_catboost(train_ts, train_exog, test_exog, horizon)
            pred_ens = (pred_hw + pred_sar + pred_cat) / 3.0
            
            for model, pred in [("hw", pred_hw), ("sar", pred_sar), ("cat", pred_cat), ("ens", pred_ens)]:
                mae = mean_absolute_error(test_ts, pred)
                rmse = np.sqrt(mean_squared_error(test_ts, pred))
                mape_val = mape(test_ts, pred)
                metrics[f"{model}_roll_mae"].append(mae)
                metrics[f"{model}_roll_rmse"].append(rmse)
                metrics[f"{model}_roll_mape"].append(mape_val)
        except Exception as e:
            print(f"  Rolling Window error for {sid}: {e}")
            continue
    
    # Aggregate: store mean and std (we'll store mean for final table)
    row = {"station_id": sid}
    for key in metrics:
        if key == "station_id":
            continue
        if metrics[key]:
            row[key] = np.mean(metrics[key])
        else:
            row[key] = np.nan
    results.append(row)

# Save all results
final_df = pd.DataFrame(results)
final_df.to_csv("all_models_results.csv", index=False)
print("\n✅ Saved all_models_results.csv")

# Also compute overall averages
print("\n=== Overall Averages (Fixed Start) ===")
for model in ["hw", "sar", "cat", "ens"]:
    mae_col = f"{model}_fixed_mae"
    if mae_col in final_df.columns:
        print(f"{model.upper()}: MAE = {final_df[mae_col].mean():.4f} ± {final_df[mae_col].std():.4f}")
