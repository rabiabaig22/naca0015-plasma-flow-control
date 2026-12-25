import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load reconstructed cell centers from plasma_opt_a16_gpr (t = 0.25 s)
csv_path = "results/spatial_fields/plasma_opt_a16_gpr_t025_fields.csv"
df = pd.read_csv(csv_path)

# Auto-detect x, y columns (case-insensitive)
cols = {c.lower(): c for c in df.columns}
x = df[cols["x"]].to_numpy()
y = df[cols["y"]].to_numpy()

# NACA 0015 sharp trailing-edge coordinates (c = 0.10 m)
c = 0.10
xc_grid = np.linspace(0.0, 1.0, 400)
yt = 5 * 0.15 * (
    0.2969 * np.sqrt(xc_grid)
    - 0.1260 * xc_grid
    - 0.3516 * xc_grid**2
    + 0.2843 * xc_grid**3
    - 0.1036 * xc_grid**4
)

# Rotate airfoil by alpha = 16 deg if your CSV is in wind-tunnel coordinates,
# or keep alpha = 0 if already in airfoil-aligned coordinates.
# (Adjust alpha_deg = 16.0 if the airfoil gap in the plot looks tilted.)
alpha_deg = 16.0
theta = np.deg2rad(alpha_deg)

def rotate(x_arr, y_arr, angle):
    xr = x_arr * np.cos(angle) + y_arr * np.sin(angle)
    yr = -x_arr * np.sin(angle) + y_arr * np.cos(angle)
    return xr, yr

x_up, y_up = rotate(xc_grid * c, yt * c, theta)
x_lo, y_lo = rotate(xc_grid * c, -yt * c, theta)

# DBD plasma actuator position (x/c = 0.058 on upper suction surface)
xc_act = 0.058
yt_act = 5 * 0.15 * (
    0.2969 * np.sqrt(xc_act)
    - 0.1260 * xc_act
    - 0.3516 * xc_act**2
    + 0.2843 * xc_act**3
    - 0.1036 * xc_act**4
)
x_act, y_act = rotate(np.array([xc_act * c]), np.array([yt_act * c]), theta)

# Plot 2-panel zoomed figure
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=300)

# Panel 1: Full near-airfoil C-grid
ax = axes[0]
mask1 = (x >= -0.04) & (x <= 0.16) & (y >= -0.08) & (y <= 0.08)
ax.scatter(x[mask1] / c, y[mask1] / c, s=0.35, c="#3b6e8c", alpha=0.55, rasterized=True)
ax.fill(np.concatenate([x_up, x_lo[::-1]]) / c,
        np.concatenate([y_up, y_lo[::-1]]) / c,
        color="#222222", zorder=3, label="NACA 0015 (c = 0.10 m)")
ax.scatter(x_act / c, y_act / c, s=55, c="#e63946", edgecolors="white",
           linewidths=0.8, zorder=5, label=r"DBD Actuator ($x/c = 0.058$)")
ax.set_xlim(-0.4, 1.6)
ax.set_ylim(-0.8, 0.8)
ax.set_aspect("equal")
ax.set_xlabel(r"$x / c$")
ax.set_ylabel(r"$y / c$")
ax.set_title("Near-Airfoil C-Grid Mesh Distribution")
ax.legend(loc="lower right", fontsize=8, frameon=True)
ax.grid(True, linestyle="--", alpha=0.25)

# Panel 2: Leading-edge & actuator zoom
ax = axes[1]
mask2 = (x >= -0.015) & (x <= 0.035) & (y >= -0.025) & (y <= 0.025)
ax.scatter(x[mask2] / c, y[mask2] / c, s=2.2, c="#3b6e8c", alpha=0.65, rasterized=True)
ax.fill(np.concatenate([x_up, x_lo[::-1]]) / c,
        np.concatenate([y_up, y_lo[::-1]]) / c,
        color="#222222", zorder=3)
ax.scatter(x_act / c, y_act / c, s=90, c="#e63946", edgecolors="white",
           linewidths=1.0, zorder=5, label=r"DBD Actuator ($x/c = 0.058$)")
ax.annotate(
    r"DBD Actuator" + "\n" + r"$x/c = 0.058$",
    xy=(x_act[0] / c, y_act[0] / c),
    xytext=(x_act[0] / c + 0.08, y_act[0] / c + 0.09),
    arrowprops=dict(arrowstyle="->", color="#e63946", lw=1.2),
    fontsize=8.5, fontweight="bold", color="#e63946",
    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#e63946", alpha=0.9),
)
ax.set_xlim(-0.12, 0.35)
ax.set_ylim(-0.22, 0.25)
ax.set_aspect("equal")
ax.set_xlabel(r"$x / c$")
ax.set_ylabel(r"$y / c$")
ax.set_title(r"Leading-Edge Zoom & Actuator Location ($\alpha = 16^\circ$)")
ax.legend(loc="lower right", fontsize=8, frameon=True)
ax.grid(True, linestyle="--", alpha=0.25)

plt.tight_layout()
out_path = "results/spatial_fields/cgrid_mesh_and_actuator_zoom.png"
plt.savefig(out_path, dpi=300, bbox_inches="tight")
print(f"Saved 300 DPI mesh + actuator figure -> {out_path}")
