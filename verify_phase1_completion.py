import glob
import re
from pathlib import Path
import numpy as np

ALPHAS = [0, 4, 8, 10, 12, 14]


def read_of_case(case_dir: str, is_urans: bool):
    files = sorted(glob.glob(f"{case_dir}/postProcessing/forceCoeffs/*/coefficient.dat"))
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
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4]))
    dedup = {r[0]: r for r in rows}
    arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
    t = arr[:, 0]
    t_end = float(t[-1])
    window = 0.20 if is_urans else 500.0
    mask = t >= (t_end - window)
    cd = float(np.mean(arr[mask, 1]))
    cl = float(np.mean(arr[mask, 2]))
    cl_amp = float(0.5 * (np.max(arr[mask, 2]) - np.min(arr[mask, 2])))
    return {"t_end": t_end, "Cl": cl, "Cd": cd, "LD": cl / cd, "Cl_amp": cl_amp}


def load_ref_polar(csv_path: str):
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    out = {}
    for al in ALPHAS:
        idx = int(np.argmin(np.abs(data[:, 0] - al)))
        if abs(data[idx, 0] - al) < 0.15:
            cl, cd = float(data[idx, 1]), float(data[idx, 2])
            out[al] = {"Cl": cl, "Cd": cd, "LD": cl / cd}
    return out


def main():
    xf = load_ref_polar("xfoil_polar.csv")
    nf = load_ref_polar("neuralfoil_polar.csv")

    lm_map = {
        0: ("sstlm_4angle_nfwd48/sstlm_a00_relax", False),
        4: ("sstlm_4angle_nfwd48/sstlm_a04_relax", False),
        8: ("sstlm_4angle_nfwd48/sstlm_a08_relax", False),
        10: ("sstlm_4angle_nfwd48/sstlm_a10_relax", False),
        12: ("sstlm_4angle_nfwd48/sstlm_a12_urans", True),
        14: ("sstlm_4angle_nfwd48/sstlm_a14_urans", True),
    }

    print("=== 4-Way Phase 1 Aerodynamic Polar Comparison (NACA 0015, Re = 1.5e5) ===")
    header = (
        f"{'Alpha':>5} | {'OF SST Cl':>9} | {'OF SST-LM Cl':>12} | {'XFOIL Cl':>8} | {'NF Cl':>7} || "
        f"{'OF SST Cd':>9} | {'OF SST-LM Cd':>12} | {'XFOIL Cd':>8} | {'NF Cd':>7} | {'LM t_end':>8}"
    )
    print(header)
    print("-" * len(header))

    for al in ALPHAS:
        sst = read_of_case(f"alpha_sweep_nfwd48/nfwd48_a{al:02d}", False)
        lm_path, is_u = lm_map[al]
        lm = read_of_case(lm_path, is_u)

        xf_cl = f"{xf[al]['Cl']:.4f}" if al in xf else "N/A"
        xf_cd = f"{xf[al]['Cd']:.5f}" if al in xf else "N/A"
        nf_cl = f"{nf[al]['Cl']:.4f}" if al in nf else "N/A"
        nf_cd = f"{nf[al]['Cd']:.5f}" if al in nf else "N/A"

        status = ""
        if is_u and lm["t_end"] < 0.399:
            status = " [INCOMPLETE]"

        print(
            f"{al:>4}° | {sst['Cl']:>9.4f} | {lm['Cl']:>12.4f} | {xf_cl:>8} | {nf_cl:>7} || "
            f"{sst['Cd']:>9.5f} | {lm['Cd']:>12.5f} | {xf_cd:>8} | {nf_cd:>7} | {lm['t_end']:>8.3f}{status}"
        )


if __name__ == "__main__":
    main()
