import os
import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

CHORD = 0.15

CASES = [
    {
        "label": "SST (a08_sst, t=1800)",
        "vtp": "naca0015_re1e5/a08_sst/VTK/a08_sst_1800/boundary/airfoil.vtp",
        "color": "#1f77b4",
        "linestyle": "--",
    },
    {
        "label": "SST-LM (sstlm_a08_relax, t=6000)",
        "vtp": "sstlm_4angle_nfwd48/sstlm_a08_relax/VTK/sstlm_a08_relax_6000/boundary/airfoil.vtp",
        "color": "#d62728",
        "linestyle": "-",
    },
]

def load_upper_profile(vtp_path):
    if not os.path.exists(vtp_path):
        raise FileNotFoundError(f"Missing VTP file: {vtp_path}")

    mesh = pv.read(vtp_path)
    centers = mesh.cell_centers().points
    xc = centers[:, 0] / CHORD
    y = centers[:, 1]

    mask = y >= 0.0
    xc_u = xc[mask]
    order = np.argsort(xc_u)
    xc_sorted = xc_u[order]

    wss = np.asarray(mesh.cell_data["wallShearStress"])[mask][order]
    wx = wss[:, 0]
    wy = wss[:, 1]

    gamma = None
    if "gammaInt" in mesh.cell_data:
        gamma = np.asarray(mesh.cell_data["gammaInt"])[mask][order]

    return {
        "xc": xc_sorted,
        "wx": wx,
        "wy": wy,
        "gamma": gamma,
    }

fig, (ax_wss, ax_gam) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, dpi=150)

for cfg in CASES:
    prof = load_upper_profile(cfg["vtp"])
    ax_wss.plot(
        prof["xc"],
        prof["wx"],
        label=f"{cfg['label']} — wx",
        color=cfg["color"],
        linestyle=cfg["linestyle"],
        linewidth=1.6,
    )
    if prof["gamma"] is not None:
        ax_gam.plot(
            prof["xc"],
            prof["gamma"],
            label=f"{cfg['label']} — gammaInt",
            color=cfg["color"],
            linestyle=cfg["linestyle"],
            linewidth=1.6,
        )

ax_wss.axhline(0.0, color="0.35", linewidth=0.9, linestyle=":")
ax_wss.axvspan(0.067, 0.22, color="#ff9896", alpha=0.18, label="SST-LM reversal / transition zone")
ax_wss.set_ylabel("Wall Shear Stress wx (m²/s²)")
ax_wss.set_title(r"NACA 0015 Upper Surface ($\alpha = 8^\circ$, $c = 0.15\text{ m}$, $\nu = 1.5\times 10^{-5}\text{ m}^2/\text{s}$)")
ax_wss.grid(True, alpha=0.3)
ax_wss.legend(loc="best", fontsize=8.5)

ax_gam.set_xlabel("Normalized Chord x/c")
ax_gam.set_ylabel("Intermittency gammaInt")
ax_gam.grid(True, alpha=0.3)
ax_gam.legend(loc="best", fontsize=8.5)

plt.tight_layout()
out_file = "a08_wss_gammaint.png"
plt.savefig(out_file, dpi=200)
print(f"Saved figure to {os.path.abspath(out_file)}")
