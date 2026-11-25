import argparse
import glob
import os
import re
import numpy as np
import matplotlib.pyplot as plt


URANS_CASES = [
    {"case": "sstlm_a08_urans", "alpha": 8.0,  "color": "#1f77b4"},
    {"case": "sstlm_a12_urans", "alpha": 12.0, "color": "#2ca02c"},
    {"case": "sstlm_a14_urans", "alpha": 14.0, "color": "#d62728"},
]


def parse_drag_dir_from_header(lines):
    """Parse '# dragDir : (dx dy dz)' if present in coefficient.dat."""
    for line in lines:
        s = line.strip()
        if not s.startswith("#"):
            break
        m = re.search(
            r"dragDir\s*:\s*\(\s*([eE0-9.+-]+)\s+([eE0-9.+-]+)\s+([eE0-9.+-]+)\s*\)",
            s,
        )
        if m:
            vec = np.array([float(m.group(1)), float(m.group(2)), float(m.group(3))], dtype=float)
            norm = np.linalg.norm(vec)
            if norm > 1e-12:
                return vec / norm
    return np.array([1.0, 0.0, 0.0], dtype=float)


def to_wind_axes(cd_rep: np.ndarray, cl_rep: np.ndarray, drag_dir: np.ndarray, alpha_deg: float):
    """Ensure (Cd, Cl) are in wind axes for freestream direction (cos alpha, sin alpha, 0)."""
    rad = np.deg2rad(alpha_deg)
    wind_drag = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=float)
    wind_drag /= max(np.linalg.norm(wind_drag), 1e-12)

    if float(np.dot(drag_dir[:2], wind_drag[:2])) > 0.999:
        return cd_rep, cl_rep

    c, s = np.cos(rad), np.sin(rad)
    cd_wind = cd_rep * c + cl_rep * s
    cl_wind = -cd_rep * s + cl_rep * c
    return cd_wind, cl_wind


def load_urans_history(case_dir: str, alpha_deg: float):
    """Load, merge, deduplicate, and sort physical time history from coefficient.dat files."""
    files = glob.glob(os.path.join(case_dir, "postProcessing", "forceCoeffs*", "*", "coefficient.dat"))
    if not files:
        return None

    by_time = {}
    for path in sorted(files, key=lambda p: os.path.getmtime(p)):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
        drag_dir = parse_drag_dir_from_header(lines)
        t_list, cd_list, cl_list = [], [], []
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 5:
                try:
                    t_val = float(parts[0])
                    cd_val = float(parts[1])
                    cl_val = float(parts[4])
                    t_list.append(t_val)
                    cd_list.append(cd_val)
                    cl_list.append(cl_val)
                except ValueError:
                    continue
        if not t_list:
            continue
        cd_w, cl_w = to_wind_axes(
            np.asarray(cd_list, dtype=float),
            np.asarray(cl_list, dtype=float),
            drag_dir,
            alpha_deg,
        )
        for t_val, cd_val, cl_val in zip(t_list, cd_w, cl_w):
            by_time[t_val] = (cd_val, cl_val)

    if not by_time:
        return None

    t_sorted = np.array(sorted(by_time.keys()), dtype=float)
    cd_sorted = np.array([by_time[t][0] for t in t_sorted], dtype=float)
    cl_sorted = np.array([by_time[t][1] for t in t_sorted], dtype=float)
    return {"t": t_sorted, "cd": cd_sorted, "cl": cl_sorted}


def main():
    parser = argparse.ArgumentParser(description="Plot Cl and Cd vs physical time for URANS cases.")
    parser.add_argument("--out", type=str, default="urans_force_time_history.png", help="Output PNG path")
    args = parser.parse_args()

    root = os.getcwd()
    fig, (ax_cl, ax_cd) = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=False, dpi=150)

    loaded_any = False
    for item in URANS_CASES:
        case_name = item["case"]
        alpha = item["alpha"]
        color = item["color"]
        case_dir = os.path.join(root, case_name)
        if not os.path.isdir(case_dir):
            print(f"[SKIP] Missing directory: {case_name}")
            continue

        hist = load_urans_history(case_dir, alpha)
        if hist is None:
            print(f"[SKIP] No coefficient.dat samples found in: {case_name}")
            continue

        loaded_any = True
        t = hist["t"]
        cl = hist["cl"]
        cd = hist["cd"]
        print(
            f"{case_name:<16} | samples={len(t):5d} | t=[{t[0]:.6f}s, {t[-1]:.6f}s] "
            f"| latest Cl={cl[-1]:+.4f}, Cd={cd[-1]:+.5f}"
        )

        lbl = rf"$\alpha = {alpha:.0f}^\circ$ ({case_name})"
        ax_cl.plot(t, cl, label=lbl, color=color, linewidth=1.5)
        ax_cd.plot(t, cd, label=lbl, color=color, linewidth=1.5)

    if not loaded_any:
        print("No URANS force histories available to plot.")
        return

    ax_cl.set_title(
        r"URANS Force Time Histories ($\text{Re}=1.5\times 10^5$, $c=0.15\text{ m}$, $U_\infty=15\text{ m/s}$, $\nu=1.5\times 10^{-5}\text{ m}^2/\text{s}$)"
    )
    ax_cl.set_ylabel("Wind-Axis Lift Coefficient $C_L$")
    ax_cl.set_xlabel("Physical Time $t$ (s)")
    ax_cl.grid(True, alpha=0.3)
    ax_cl.legend(loc="best", fontsize=8.5)

    ax_cd.set_ylabel("Wind-Axis Drag Coefficient $C_D$")
    ax_cd.set_xlabel("Physical Time $t$ (s)")
    ax_cd.grid(True, alpha=0.3)
    ax_cd.legend(loc="best", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"\nSaved URANS time-history plot to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
