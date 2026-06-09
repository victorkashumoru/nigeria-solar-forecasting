import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import geopandas as gpd
from shapely.geometry import Point, Polygon

# Load results and metadata
df = pd.read_csv("all_models_results.csv")
meta = pd.read_csv("station_metadata_final.csv")
merged = df.merge(meta, on="station_id")

# IDW function
def idw_interpolate(points, values, grid_points, power=2, k=12):
    tree = cKDTree(points)
    distances, indices = tree.query(grid_points, k=k)
    weights = 1.0 / (distances**power + 1e-10)
    weights = weights / weights.sum(axis=1, keepdims=True)
    interp = np.sum(values[indices] * weights, axis=1)
    return interp

# Load Nigeria shapefile
nigeria = gpd.read_file("gadm41_NGA_0.shp")
# Ensure same CRS
if nigeria.crs is None:
    nigeria = nigeria.set_crs("EPSG:4326")

# Create fine grid over bounding box
lat_min, lat_max = 4.0, 14.0
lon_min, lon_max = 2.5, 14.5
grid_lat = np.linspace(lat_min, lat_max, 200)
grid_lon = np.linspace(lon_min, lon_max, 200)
grid_lon_mesh, grid_lat_mesh = np.meshgrid(grid_lon, grid_lat)
grid_points = np.vstack([grid_lat_mesh.ravel(), grid_lon_mesh.ravel()]).T

# Create a mask for points inside Nigeria
from shapely.geometry import Point
mask = []
for point in grid_points:
    pt = Point(point[1], point[0])  # (lon, lat)
    mask.append(nigeria.contains(pt).any())  # check if inside any polygon
mask = np.array(mask)

# Station coordinates and MAE values
points = merged[["lat", "lon"]].values
models = {
    'hw_fixed_mae': 'Holt-Winters',
    'sar_fixed_mae': 'SARIMAX',
    'cat_fixed_mae': 'CatBoost',
    'ens_fixed_mae': 'Ensemble'
}

for col, name in models.items():
    values = merged[col].values
    interp = idw_interpolate(points, values, grid_points)
    # Mask values outside Nigeria
    interp_masked = interp.copy()
    interp_masked[~mask] = np.nan
    Z = interp_masked.reshape(grid_lat_mesh.shape)

    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    # Plot Nigeria boundary
    nigeria.boundary.plot(ax=ax, edgecolor='black', linewidth=1)
    # Plot filled contour only inside the country
    contour = ax.contourf(grid_lon_mesh, grid_lat_mesh, Z, levels=20, cmap='RdYlGn_r', extend='both')
    plt.colorbar(contour, ax=ax, label='MAE (kWh/m²/day)')
    ax.set_title(f'{name} – Spatial Distribution of MAE (Fixed Start)')
    ax.set_xlabel('Longitude')
    ax.set_ylabel('Latitude')
    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    plt.tight_layout()
    plt.savefig(f'Fig12_mae_map_{name}.png', dpi=300)
    plt.close()
    print(f"Saved map for {name}")
