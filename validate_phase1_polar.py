import glob
import re
import numpy as np
import matplotlib.pyplot as plt


def read_case(case_dir: str, is_urans: bool):
    rows = []
    for path in sorted(glob.glob(f"{case_dir}/postProcessing/forceCoeffs/*/coefficient.dat")):
        with open(path) as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                parts = line.split(None, 1)
                vals = re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", parts[1])
                if len(vals) >= 4:
                    rows.append((float(parts[0]), float(vals[0]), float(vals[3])))
    arr = np.array(sorted(rows))
    t = arr[:, 0]
    window = 0.2 if is_urans else 500.0
    mask = t > (t.max() - window)
    cd = arr[mask, 1]
    cl = arr[mask, 2]
    return float(cl.mean()), float(cl.min()), float(cl.max()), float(cd.mean())


# Load reference polars
xf = np.loadtxt("xfoil_polar.csv", delimiter=",", skiprows=1)
nf = np.loadtxt("neuralfoil_polar.csv", delimiter=",", skiprows=1)

# Plain k-omega SST (steady)
sst_alphas = [0, 4, 8, 10, 12, 14, 16]
sst_cl, sst_cd = [], []
for al in sst_alphas:
    cl_m, _, _, cd_m = read_case(f"alpha_sweep_nfwd48/nfwd48_a{al:02d}", False)
    sst_cl.append(cl_m)
    sst_cd.append(cd_m)

# Transitional k-omega SST-LM (steady <= 10 deg, URANS >= 12 deg)
lm_cases = [
    (0, "sstlm_4angle_nfwd48/sstlm_a00_relax", False),
    (4, "sstlm_4angle_nfwd48/sstlm_a04_relax", False),
    (8, "sstlm_4angle_nfwd48/sstlm_a08_relax", False),
    (10, "sstlm_4angle_nfwd48/sstlm_a10_relax", False),
    (12, "sstlm_4angle_nfwd48/sstlm_a12_urans", True),
    (14, "sstlm_4angle_nfwd48/sstlm_a14_urans", True),
]
lm_alphas, lm_cl, lm_lo, lm_hi, lm_cd = [], [], [], [], []
for al, path, is_urans in lm_cases:
    cl_m, cl_min, cl_max, cd_m = read_case(path, is_urans)
    lm_alphas.append(al)
    lm_cl.append(cl_m)
    lm_lo.append(cl_min)
    lm_hi.append(cl_max)
    lm_cd.append(cd_m)

lm_alphas = np.array(lm_alphas)
lm_cl = np.array(lm_cl)
lm_yerr = np.vstack([lm_cl - np.array(lm_lo), np.array(lm_hi) - lm_cl])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)

# Lift polar
ax1.plot(xf[:, 0], xf[:, 1], "-k", linewidth=1.8, label=r"XFOIL ($\mathrm{Re}=1.5\times 10^5, N_{\mathrm{crit}}=9$)")
ax1.plot(nf[:, 0], nf[:, 1], "--", color="#2ca02c", linewidth=1.6, label="NeuralFoil")
ax1.plot(sst_alphas, sst_cl, "s:", color="#ff7f0e", markersize=6, linewidth=1.5, label=r"OpenFOAM $k\text{-}\omega$ SST (steady)")
ax1.errorbar(
    lm_alphas, lm_cl, yerr=lm_yerr, fmt="o-", color="#1f77b4",
    markersize=6.5, linewidth=1.8, capsize=4,
    label=r"OpenFOAM SST-LM (steady $\leq 10^\circ$, URANS $\geq 12^\circ$)",
)
ax1.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
ax1.set_ylabel(r"Lift Coefficient $C_L$")
ax1.set_title(r"NACA 0015 Lift Polar ($\mathrm{Re} = 1.5 \times 10^5$)")
ax1.grid(True, alpha=0.3)
ax1.legend(loc="upper left", fontsize=8)

# Drag polar
ax2.plot(xf[:, 0], xf[:, 2], "-k", linewidth=1.8, label="XFOIL")
ax2.plot(nf[:, 0], nf[:, 2], "--", color="#2ca02c", linewidth=1.6, label="NeuralFoil")
ax2.plot(sst_alphas, sst_cd, "s:", color="#ff7f0e", markersize=6, linewidth=1.5, label=r"OpenFOAM $k\text{-}\omega$ SST (steady)")
ax2.plot(lm_alphas, lm_cd, "o-", color="#1f77b4", markersize=6.5, linewidth=1.8, label="OpenFOAM SST-LM")
ax2.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
ax2.set_ylabel(r"Drag Coefficient $C_D$")
ax2.set_title(r"NACA 0015 Drag Polar ($\mathrm{Re} = 1.5 \times 10^5$)")
ax2.set_ylim(0, 0.18)
ax2.grid(True, alpha=0.3)
ax2.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("phase1_validation_polar.png", dpi=220)
print("Saved phase1_validation_polar.png")
