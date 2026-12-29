library(ggplot2)
library(ggtern)

# Define project directories
DATA_DIR <- "data"
RESOURCE_DIR <- "resources"
FIG_DIR <- "figures"

# Create the output directory
dir.create(FIG_DIR, showWarnings = FALSE, recursive = TRUE)

# Read input data
data1 <- read.csv(
  file.path(DATA_DIR, "data1.csv"),
  header = TRUE,
  row.names = 1,
  sep = ","
)


# ============================================================
# Figure 1: Soil texture ternary plot
# ============================================================

p1 <- ggtern(
  data = data1,
  aes(x = clay, y = silt, z = sand)
) +
  geom_point(alpha = 0.6, color = "#3498DB") +
  theme_legend_position("topright") +
  theme_rgbw() +
  labs(
    x = "clay (%)",
    y = "silt (%)",
    z = "sand (%)"
  ) +
  theme(
    # Adjust the main axis lines
    tern.axis.line = element_line(
      linewidth = 1.2,
      color = "black"
    ),
    
    # Adjust the major grid lines
    tern.panel.grid.major = element_line(
      linewidth = 0.8,
      color = "gray50",
      linetype = "dashed"
    ),
    
    # Adjust the minor grid lines
    tern.panel.grid.minor = element_line(
      linewidth = 0.5,
      color = "gray70"
    )
  )

# Display the ternary plot
print(p1)

# Save the ternary plot
ggsave(
  filename = file.path(FIG_DIR, "soil_texture_ternary.png"),
  plot = p1,
  width = 8,
  height = 8,
  dpi = 300
)


# ============================================================
# Figure 2: MAT versus MAP
# ============================================================

# Load biome boundaries and colors
load(file.path(RESOURCE_DIR, "Whittaker_biomes.rda"))
load(file.path(RESOURCE_DIR, "Ricklefs_colors.rda"))

p2 <- ggplot() +
  
  # Draw Whittaker biome polygons
  geom_polygon(
    data = Whittaker_biomes,
    aes(
      x = temp_c,
      y = precp_cm * 10,
      fill = biome
    ),
    color = "grey95",
    linewidth = 1
  ) +
  
  # Set biome colors
  scale_fill_manual(
    name = "Whittaker biomes",
    breaks = names(Ricklefs_colors),
    labels = names(Ricklefs_colors),
    values = Ricklefs_colors
  ) +
  
  # Add study sites
  geom_point(
    data = data1,
    aes(x = MAT, y = MAP, color = DEM),
    shape = 16,
    size = 3,
    alpha = 0.5
  ) +
  
  # Set the elevation color scale
  scale_color_viridis_c(limits = c(0, 3000)) +
  
  # Set axis labels and limits
  labs(
    x = "MAT (°C)",
    y = "MAP (mm/yr)"
  ) +
  xlim(-15, 30) +
  ylim(0, 5000) +
  
  # Set plot theme
  theme_bw() +
  theme(
    plot.title = element_text(hjust = 0.5),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    legend.position = c(0.3, 0.75),
    legend.title = element_blank(),
    panel.border = element_rect(
      linewidth = 1.2,
      color = "black"
    ),
    text = element_text(size = 14, color = "black"),
    axis.text.x = element_text(size = 14, color = "black"),
    axis.text.y = element_text(size = 14, color = "black")
  )

# Display the climate plot
print(p2)

# Save the climate plot
ggsave(
  filename = file.path(FIG_DIR, "MAT_MAP_biomes.png"),
  plot = p2,
  width = 8,
  height = 6,
  dpi = 300
)

