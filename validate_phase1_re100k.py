import glob
import re
import subprocess
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ALPHAS = [0, 4, 8, 10, 12, 14, 15, 16, 18, 20]
SWEEP_DIR = Path("phase1_re100k_sweep")


def read_steady_coeffs(case_dir: Path, window: int = 500):
    files = sorted(glob.glob(str(case_dir / "postProcessing" / "forceCoeffs" / "*" / "coefficient.dat")))
    if not files:
        return None
    rows = []
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    for fp in files:
        with open(fp) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                vals = [float(x) for x in num_re.findall(s)]
                # 0:Time, 1:Cd, 4:Cl, 7:CmPitch
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4], vals[7]))
    if not rows:
        return None
    dedup = {r[0]: r for r in rows}
    arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
    t = arr[:, 0]
    mask = t >= max(t[0], t[-1] - window)
    cd = float(np.mean(arr[mask, 1]))
    cl = float(np.mean(arr[mask, 2]))
    cm = float(np.mean(arr[mask, 3]))
    return int(t[-1]), cl, cd, cm, cl / max(cd, 1e-8)


def check_yplus(case_dir: Path):
    res = subprocess.run(
        ["simpleFoam", "-case", str(case_dir), "-postProcess", "-func", "yPlus", "-latestTime"],
        capture_output=True, text=True
    )
    m = re.search(r"patch airfoil y\+\s*:\s*min\s*=\s*([0-9.eE+-]+),\s*max\s*=\s*([0-9.eE+-]+),\s*average\s*=\s*([0-9.eE+-]+)", res.stdout)
    if m:
        return float(m.group(1)), float(m.group(2)), float(m.group(3))
    return None


def main():
    nf = np.loadtxt("results/neuralfoil_ref_re100k.csv", delimiter=",", skiprows=1)

    xf_alphas, xf_cl, xf_cd = [], [], []
    xf_path = Path("results/xfoil_ref_re100k.txt")
    if xf_path.exists():
        with open(xf_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        xf_alphas.append(float(parts[0]))
                        xf_cl.append(float(parts[1]))
                        xf_cd.append(float(parts[2]))
                    except ValueError:
                        continue

    print(f"{'Alpha':>6} | {'Iter':>6} | {'Cl':>8} | {'Cd':>8} | {'L/D':>7} | {'y+ avg':>7} | {'y+ max':>7}")
    print("-" * 66)

    cfd_a, cfd_cl, cfd_cd = [], [], []
    for a in ALPHAS:
        cdir = SWEEP_DIR / f"c010_a{a:02d}"
        if not cdir.exists():
            continue
        stats = read_steady_coeffs(cdir)
        if stats is None:
            continue
        it, cl, cd, cm, ld = stats
        yp = check_yplus(cdir)
        yp_avg = f"{yp[2]:.3f}" if yp else "N/A"
        yp_max = f"{yp[1]:.3f}" if yp else "N/A"
        print(f"{a:6.1f} | {it:6d} | {cl:8.4f} | {cd:8.5f} | {ld:7.2f} | {yp_avg:>7} | {yp_max:>7}")
        cfd_a.append(a)
        cfd_cl.append(cl)
        cfd_cd.append(cd)

    if not cfd_a:
        print("No completed cases found yet.")
        return

    peak_idx = int(np.argmax(cfd_cl))
    print(f"\nPeak OpenFOAM Cl = {cfd_cl[peak_idx]:.4f} at alpha = {cfd_a[peak_idx]:.1f} deg")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

    if xf_alphas:
        ax1.plot(xf_alphas, xf_cl, "-k", linewidth=1.8, label=r"XFOIL ($\mathrm{Re}=10^5, N_{\mathrm{crit}}=9$)")
        ax2.plot(xf_alphas, xf_cd, "-k", linewidth=1.8, label="XFOIL")

    ax1.plot(nf[:, 0], nf[:, 1], "--", color="#2ca02c", linewidth=1.6, label=r"NeuralFoil ($\mathrm{Re}=10^5, N_{\mathrm{crit}}=9$)")
    ax1.plot(nf[:, 0], nf[:, 3], ":", color="#9467bd", linewidth=1.5, label=r"NeuralFoil ($N_{\mathrm{crit}}=4.3$)")
    ax1.plot(cfd_a, cfd_cl, "o-", color="#1f77b4", markersize=6.5, linewidth=1.8, label=r"OpenFOAM $k\text{-}\omega$ SST ($c=0.10\text{ m}$)")

    ax2.plot(nf[:, 0], nf[:, 2], "--", color="#2ca02c", linewidth=1.6, label=r"NeuralFoil ($N_{\mathrm{crit}}=9$)")
    ax2.plot(nf[:, 0], nf[:, 4], ":", color="#9467bd", linewidth=1.5, label=r"NeuralFoil ($N_{\mathrm{crit}}=4.3$)")
    ax2.plot(cfd_a, cfd_cd, "o-", color="#1f77b4", markersize=6.5, linewidth=1.8, label=r"OpenFOAM $k\text{-}\omega$ SST")

    ax1.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    ax1.set_ylabel(r"Lift Coefficient $C_L$")
    ax1.set_title(r"Amended Phase 1 Lift Polar ($\mathrm{Re} = 100,000, c = 0.10\text{ m}$)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8)

    ax2.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
    ax2.set_ylabel(r"Drag Coefficient $C_D$")
    ax2.set_title(r"Amended Phase 1 Drag Polar ($\mathrm{Re} = 100,000, c = 0.10\text{ m}$)")
    ax2.set_ylim(0, 0.30)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig("phase1_re100k_validation_polar.png", dpi=220)
    print("Saved phase1_re100k_validation_polar.png")


if __name__ == "__main__":
    main()
