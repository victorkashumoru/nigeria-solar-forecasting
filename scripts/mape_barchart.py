
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("all_models_results.csv")

# Baseline stations (capital + four cardinal extremes)
baseline = ['ABJ', 'PHC', 'MAI', 'SOK', 'CAL']
station_names = {
    'ABJ': 'Abuja', 'PHC': 'Port Harcourt', 'MAI': 'Maiduguri',
    'SOK': 'Sokoto', 'CAL': 'Calabar'
}
models = {
    'hw': 'Holt-Winters',
    'sar': 'SARIMAX',
    'cat': 'CatBoost',
    'ens': 'Ensemble'
}
# Use the correct suffixes from your CSV: 'fixed' and 'roll'
cv_types = [('fixed', 'Fixed Start'), ('roll', 'Rolling Window')]

# Prepare data
data = []
for sid in baseline:
    row = df[df['station_id'] == sid].iloc[0]
    for cv_suffix, cv_label in cv_types:
        for code, name in models.items():
            col = f"{code}_{cv_suffix}_mape"
            if col in row:
                val = row[col]
                data.append([station_names[sid], name, val, cv_label])
            else:
                print(f"Warning: column {col} not found for station {sid}")

plot_df = pd.DataFrame(data, columns=['Station', 'Model', 'MAPE', 'CV'])

# Create two subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
for ax, cv_label in zip(axes, ['Fixed Start', 'Rolling Window']):
    subset = plot_df[plot_df['CV'] == cv_label]
    pivot = subset.pivot(index='Station', columns='Model', values='MAPE')
    pivot.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='black')
    ax.set_title(cv_label)
    ax.set_ylabel('MAPE (%)')
    ax.set_xlabel('Station')
    ax.legend(loc='upper right')
    ax.grid(axis='y', linestyle='--', alpha=0.6)

plt.suptitle('Average MAPE for Baseline Stations (Nigeria)', fontsize=14)
plt.tight_layout()
plt.savefig('Fig6_mape_barchart.png', dpi=300)
plt.show()
