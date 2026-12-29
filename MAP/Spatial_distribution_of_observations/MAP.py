# -*- coding: utf-8 -*-
"""
Created on Sun Jul 27 15:26:06 2025

@author: hhuliuyin
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.font_manager import FontProperties

# Define project directories
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Read data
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
g0.xlabel_style = {'size': 16, 'color': 'black', 'weight': 'bold'}  # Added 'weight': 'bold'
g0.ylabel_style = {'size': 16, 'color': 'black', 'weight': 'bold'}  # Added 'weight': 'bold'

# Create color mapping for lu variable (Land cover)
color_map = {1: '#1F77B4', 2: '#FF7F0E', 3: '#2CA02C'}
land_cover_labels = {1: 'Grassland', 2: 'Cropland', 3: 'Forest'}

# Create shape mapping for MAOCinput (SOC fraction)
shape_map = {1: 'o', 2: 's', 3: '^'}
soc_fraction_labels = {1: 'Only MAOC', 2: 'Only POC', 3: 'Both MAOC and POC'}

# Plot each combination of lu and MAOCinput
for lu_value, color in color_map.items():
    for maoc_value, marker in shape_map.items():
        subset = df_maoc1[(df_maoc1['land_cover'] == lu_value) & (df_maoc1['SOC_fraction'] == maoc_value)]
        if not subset.empty:
            ax0.scatter(subset['lon'], subset['lat'], 
                        transform=ccrs.PlateCarree(), 
                        marker=marker,
                        s=30,
                        facecolors='none',  # Hollow markers
                        edgecolors=color,   # Border color
                        linewidths=1.5,       # Border width
                        label=f'LU={lu_value}, MAOC={maoc_value}')

# Create proxy artists for the legends
from matplotlib.lines import Line2D

# Set legend font properties
legend_font = {'family': 'sans-serif',
               'weight': 'bold',
               'size': 14}

title_font = {'family': 'sans-serif',
              'weight': 'bold',
              'size': 16}

# Legend 1: SOC fraction (shapes)
legend1_proxies = [Line2D([0], [0], linestyle='none', marker=shape_map[1], 
                          markersize=10, markerfacecolor='none', markeredgecolor='black',
                          label=soc_fraction_labels[1]),
                   Line2D([0], [0], linestyle='none', marker=shape_map[2], 
                          markersize=10, markerfacecolor='none', markeredgecolor='black',
                          label=soc_fraction_labels[2]),
                   Line2D([0], [0], linestyle='none', marker=shape_map[3], 
                          markersize=10, markerfacecolor='none', markeredgecolor='black',
                          label=soc_fraction_labels[3])]

# Legend 2: Land cover (colors)
legend2_proxies = [Line2D([0], [0], linestyle='none', marker='o', 
                    markersize=10, markerfacecolor=color_map[1], markeredgecolor='none',
                    label=land_cover_labels[1]),
                   Line2D([0], [0], linestyle='none', marker='o', 
                    markersize=10, markerfacecolor=color_map[2], markeredgecolor='none',
                    label=land_cover_labels[2]),
                   Line2D([0], [0], linestyle='none', marker='o', 
                    markersize=10, markerfacecolor=color_map[3], markeredgecolor='none',
                    label=land_cover_labels[3])]

# Add legends to the plot with updated font properties
legend1 = ax0.legend(handles=legend1_proxies, title='SOC fraction', 
                    loc='lower left', bbox_to_anchor=(0.05, 0.05),
                    frameon=False, prop=legend_font, title_fontproperties=title_font)
legend2 = ax0.legend(handles=legend2_proxies, title='Land cover', 
                    loc='lower left', bbox_to_anchor=(0.05, 0.25),
                    frameon=False, prop=legend_font, title_fontproperties=title_font)

# Add both legends to the plot (the second one will remove the first unless we add it back)
ax0.add_artist(legend1)
ax0.add_artist(legend2)

plt.show()