import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib_scalebar.scalebar import ScaleBar
import numpy as np
from shapely.geometry import Point
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.colors import BoundaryNorm
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------------------------------------
# 1. Compute standard deviation per station
# ------------------------------------------------------------
df = pd.read_csv("all_stations_complete_72.csv")
meta = pd.read_csv("station_metadata_final.csv")
merged = df.merge(meta, on="station_id")
std_per_station = merged.groupby("station_id")["solar_radiation_kWh_m2_day"].std().reset_index()
std_per_station.columns = ["station_id", "std_rad"]
std_per_station = std_per_station.merge(meta[["station_id", "lat", "lon"]], on="station_id")

# ------------------------------------------------------------
# 2. Load state boundaries
# ------------------------------------------------------------
states = gpd.read_file("gadm41_NGA_1.shp")
if states.crs is None:
    states = states.set_crs("EPSG:4326")

# Spatial join stations to states
geometry = [Point(xy) for xy in zip(std_per_station["lon"], std_per_station["lat"])]
stations_gdf = gpd.GeoDataFrame(std_per_station, geometry=geometry, crs=states.crs)
stations_in_states = gpd.sjoin(stations_gdf, states, how="left", predicate="within")

# Average std per state
state_std = stations_in_states.groupby("NAME_1")["std_rad"].mean().reset_index()
state_std.columns = ["state", "std_rad"]

# ------------------------------------------------------------
# 3. Map states to geopolitical zones
# ------------------------------------------------------------
zone_mapping = {
    "North Central": ["Benue", "FCT", "Kogi", "Kwara", "Nasarawa", "Niger", "Plateau"],
    "North East": ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe"],
    "North West": ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"],
    "South East": ["Abia", "Anambra", "Ebonyi", "Enugu", "Imo"],
    "South South": ["Akwa Ibom", "Bayelsa", "Cross River", "Delta", "Edo", "Rivers"],
    "South West": ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"]
}
state_to_zone = {}
for zone, states_list in zone_mapping.items():
    for s in states_list:
        state_to_zone[s] = zone

states["zone"] = states["NAME_1"].map(state_to_zone)
states = states.merge(state_std, left_on="NAME_1", right_on="state", how="left")
zone_std = states.groupby("zone")["std_rad"].mean().reset_index()
zones = states.dissolve(by="zone", aggfunc="first").reset_index()
zones = zones.drop(columns=["std_rad"], errors="ignore")
zones = zones.merge(zone_std, on="zone", how="left")

# Order zones
zone_order = ["North West", "North Central", "North East", "South West", "South East", "South South"]
zones["zone"] = pd.Categorical(zones["zone"], categories=zone_order, ordered=True)
zones = zones.sort_values("zone")

# ------------------------------------------------------------
# 4. Plotting with inset above scale bar, both in lower right
# ------------------------------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(12, 12))

# Monkey-patch to avoid aspect error
original_set_aspect = ax.set_aspect
def dummy_set_aspect(*args, **kwargs):
    pass
ax.set_aspect = dummy_set_aspect

vmin, vmax = zones["std_rad"].min(), zones["std_rad"].max()
n_levels = 6
bins = np.linspace(vmin, vmax, n_levels+1)
cmap = plt.cm.RdYlBu_r
norm = BoundaryNorm(bins, cmap.N)

zones.plot(column="std_rad", ax=ax, cmap=cmap, norm=norm, edgecolor="black", linewidth=1)

ax.set_aspect = original_set_aspect
ax.set_aspect('auto')

# Boundaries
states.boundary.plot(ax=ax, linewidth=0.5, edgecolor="gray")
country = gpd.read_file("gadm41_NGA_0.shp")
country.boundary.plot(ax=ax, linewidth=1.5, edgecolor="black")

# State labels (ignore warning)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    states["centroid"] = states.geometry.centroid
    for idx, row in states.iterrows():
        if pd.notna(row["NAME_1"]):
            ax.annotate(row["NAME_1"], xy=(row.centroid.x, row.centroid.y),
                        ha="center", va="center", fontsize=5, alpha=0.7,
                        bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.5))

# Legend
legend_patches = []
for i in range(n_levels):
    mid = (bins[i] + bins[i+1]) / 2
    color = cmap(norm(mid))
    legend_patches.append(Patch(color=color, label=f"{mid:.3f}"))
ax.legend(handles=legend_patches, title="Standard Deviation (kWh/m²/day)",
          bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9, frameon=False)

# ------------------------------------------------------------
# 5. Inset map of Africa
# ------------------------------------------------------------

# Smaller inset like Figure 13
inset_left   = 8.6
inset_bottom = 1.0
inset_width  = 3.0
inset_height = 3.0

ax_inset = fig.add_axes([
    inset_left / 12,
    inset_bottom / 12,
    inset_width / 12,
    inset_height / 12
])

try:
    world = gpd.read_file(
        "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
    )
except:
    world = gpd.read_file("ne_110m_admin_0_countries.shp")

africa = world[world["CONTINENT"] == "Africa"]
nigeria_inset = africa[africa["SOVEREIGNT"] == "Nigeria"]

africa.plot(
    ax=ax_inset,
    color="lightgray",
    edgecolor="black",
    linewidth=0.3
)

nigeria_inset.plot(
    ax=ax_inset,
    color="red",
    edgecolor="black",
    linewidth=0.5
)

ax_inset.set_xlim(-20, 55)
ax_inset.set_ylim(-35, 40)
ax_inset.set_axis_off()
# ------------------------------------------------------------
# 6. Manual scale bar below inset (Figure 13 style)
# ------------------------------------------------------------

ax_scale = fig.add_axes([
    inset_left/12,      # align with inset
    0.04,               # below inset
    inset_width/12,     # same width as inset
    0.06
])

ax_scale.set_xlim(0, 1)
ax_scale.set_ylim(0, 1)
ax_scale.axis("off")

# Bar dimensions
bar_x = 0.15
bar_y = 0.25
bar_width = 0.50
bar_height = 0.18

# Black segment (0–111 km)
ax_scale.add_patch(
    plt.Rectangle(
        (bar_x, bar_y),
        bar_width/2,
        bar_height,
        facecolor="black",
        edgecolor="black"
    )
)

# White segment (111–222 km)
ax_scale.add_patch(
    plt.Rectangle(
        (bar_x + bar_width/2, bar_y),
        bar_width/2,
        bar_height,
        facecolor="white",
        edgecolor="black"
    )
)

# Labels above the bar
ax_scale.text(
    bar_x,
    bar_y + 0.28,
    "0",
    ha="center",
    va="bottom",
    fontsize=8
)

ax_scale.text(
    bar_x + bar_width/2,
    bar_y + 0.28,
    "111",
    ha="center",
    va="bottom",
    fontsize=8
)

ax_scale.text(
    bar_x + bar_width,
    bar_y + 0.28,
    "222 km",
    ha="center",
    va="bottom",
    fontsize=8
)


ax.set_xlim(2.5, 15)
ax.set_ylim(4, 14)
ax.set_axis_off()
plt.suptitle("Standard Deviation of Solar Radiation by Geopolitical Zone (Nigeria)", fontsize=14, y=0.98)

plt.tight_layout()
plt.savefig("Fig13_std_by_zone_final.png", dpi=300, bbox_inches="tight")
plt.show()
