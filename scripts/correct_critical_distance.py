import pandas as pd
import numpy as np
from scipy.stats import friedmanchisquare
import matplotlib.pyplot as plt

# Load results
df = pd.read_csv("all_models_results.csv")

# Model columns for Fixed Start and Rolling Window
model_cols_fixed = ['hw_fixed_mae', 'sar_fixed_mae', 'cat_fixed_mae', 'ens_fixed_mae']
model_cols_roll = ['hw_roll_mae', 'sar_roll_mae', 'cat_roll_mae', 'ens_roll_mae']
model_names = ['Holt-Winters', 'SARIMAX', 'CatBoost', 'Ensemble']

def critical_distance_diagram(data_matrix, model_names, title, ax):
    # data_matrix: rows = stations, columns = models (numpy array)
    # Convert to DataFrame for easy ranking
    df_ranks = pd.DataFrame(data_matrix, columns=model_names)
    # Compute ranks per row (lower MAE gets lower rank)
    ranks = df_ranks.rank(axis=1, method='average').mean(axis=0).values
    # Sort models by rank (lower rank = better)
    sorted_idx = np.argsort(ranks)
    sorted_names = [model_names[i] for i in sorted_idx]
    sorted_ranks = ranks[sorted_idx]

    # Critical distance
    k = len(model_names)
    N = data_matrix.shape[0]
    q_alpha = 2.569  # for k=4, alpha=0.05 (from Nemenyi table)
    cd = q_alpha * np.sqrt((k * (k + 1)) / (6 * N))

    # Plot horizontal bar chart
    y_pos = np.arange(len(sorted_names))
    ax.barh(y_pos, sorted_ranks, color='lightblue', edgecolor='black')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names)
    ax.invert_yaxis()
    ax.set_xlabel('Average Rank (lower is better)')
    ax.set_title(title)

    # Add critical distance line from best model
    best_rank = sorted_ranks[0]
    ax.plot([best_rank + cd, best_rank + cd], [y_pos[0]-0.4, y_pos[0]+0.4], 'r-', linewidth=2)
    ax.text(best_rank + cd + 0.05, y_pos[0], f'CD = {cd:.2f}', va='center', color='red')
    
    # Also print Friedman test result
    stat, p = friedmanchisquare(*data_matrix.T)
    print(f"{title}: Friedman chi2 = {stat:.4f}, p = {p:.6f}")

# Prepare data matrices
fixed_data = df[model_cols_fixed].values
rolling_data = df[model_cols_roll].values

# Create side-by-side subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
critical_distance_diagram(fixed_data, model_names, 'Fixed Start CV', ax1)
critical_distance_diagram(rolling_data, model_names, 'Rolling Window CV', ax2)
plt.tight_layout()
plt.savefig('Fig10_critical_distance_both.png', dpi=300)
plt.show()
