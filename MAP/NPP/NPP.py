# -*- coding: utf-8 -*-
"""
Created on Thu Jun 18 09:34:05 2026

@author: hhuliuyin
"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
FIG_DIR = PROJECT_DIR / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.font_manager import FontProperties
from matplotlib.colors import TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# Read input data
df_maoc1 = pd.read_csv(DATA_DIR / "data.csv", sep=",")

# Create figure and projection
fig = plt.figure(figsize=(16, 12), dpi=500, constrained_layout=False)
gs0 = fig.add_gridspec(nrows=1, ncols=2, left=0, right=0.95, top=0.96, bottom=0, wspace=0.05, hspace=0.1)
ax0 = fig.add_subplot(gs0[0, :2], projection=ccrs.Robinson())

# Add geographic features
ax0.add_feature(cfeature.LAND, facecolor='#BFBFBF')
ax0.add_feature(cfeature.COASTLINE, edgecolor='grey', alpha=0)
ax0.set_extent([-180, 180, -60, 90], crs=ccrs.PlateCarree())

# Set grid lines with bold font
g0 = ax0.gridlines(draw_labels=True, dms=True, x_inline=False, y_inline=False, alpha=0)
g0.top_labels = True
g0.right_labels = True
g0.bottom_labels = True
g0.xlabel_style = {'size': 16, 'color': 'black', 'weight': 'bold'}
g0.ylabel_style = {'size': 16, 'color': 'black', 'weight': 'bold'}

# Define colormap for NPP values (using a diverging colormap is better for this)
# 'RdBu', 'RdYlBu', 'coolwarm', 'seismic' are good diverging colormaps
cmap = plt.cm.seismic  # The '_r' reverses the colormap if needed

# Get NPP min and max
npp_min = df_maoc1['NPP'].min()
npp_max = df_maoc1['NPP'].max()

# Set the midpoint to 0.5
# TwoSlopeNorm sets the normalization with a specified midpoint
norm = TwoSlopeNorm(vmin=npp_min, vcenter=0.5, vmax=npp_max)

# Plot points with color gradient based on NPP values
for idx, row in df_maoc1.iterrows():
    color = cmap(norm(row['NPP']))
    ax0.scatter(row['lon'], row['lat'], 
                transform=ccrs.PlateCarree(),
                marker='o',
                s=30,
                facecolors=color,
                edgecolors='black',
                linewidths=0.5,
                alpha=0.8)

# Alternative method (more efficient for large datasets):
# ax0.scatter(df_maoc1['lon'], df_maoc1['lat'], 
#             transform=ccrs.PlateCarree(),
#             marker='o',
#             s=30,
#             c=df_maoc1['NPP'],
#             cmap=cmap,
#             norm=norm,
#             edgecolors='black',
#             linewidths=0.5,
#             alpha=0.8)

# Add colorbar with midpoint indicator
cbar = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), 
                   ax=ax0, orientation='vertical', 
                   shrink=0.6, pad=0.05, aspect=30,
                   extend='both')  # Add extend arrows for values outside range

# Set colorbar label
cbar.set_label('NPP', fontsize=16, fontweight='bold')
cbar.ax.tick_params(labelsize=14)
cbar.ax.tick_params(which='major', labelsize=14, width=2, length=6)

# Add a marker on the colorbar at the midpoint value (0.5)
# This adds a small triangle or line to indicate the midpoint
midpoint_pos = norm(0.5)  # Get the normalized position of 0.5
cbar.ax.axhline(y=midpoint_pos, color='black', linestyle='--', linewidth=2, alpha=0.7)

# Add text label for the midpoint
cbar.ax.text(midpoint_pos, cbar.ax.get_ylim()[1] * 1.02, 
             'Midpoint (0.5)', 
             ha='center', va='bottom', 
             fontsize=12, fontweight='bold', color='black')

# Set title
plt.title('Spatial Distribution of NPP', fontsize=18, fontweight='bold', pad=20)

# Save the figure
fig.savefig(
    FIG_DIR / "NPP_distribution.pdf",
    format="pdf",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.1
)

plt.show()