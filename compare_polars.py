import argparse
import glob
import os
import re
import numpy as np
import matplotlib.pyplot as plt


def parse_alpha_from_name(name: str):
    """Extract angle of attack in degrees from folder names like a00_sst, a08_sst, sstlm_a08_relax, alpha_12."""
    patterns = [
        r"(?:^|[_-])a([+-]?\d+(?:\.\d+)?)(?:[_-]|$)",
        r"(?:^|[_-])alpha[_-]?([+-]?\d+(?:\.\d+)?)(?:[_-]|$)",
    ]
    for pat in patterns:
        m = re.search(pat, name, flags=re.IGNORECASE)
        if m:
            return float(m.group(1))
    return None


def classify_series(family: str, case_name: str) -> str:
    """Group cases into distinct series so relax, urans, and baseline subcases are plotted separately."""
    low = case_name.lower()
    if family == "SST":
        return "SST"
    if "urans" in low:
        return "SST-LM (urans)"
    if "relax" in low:
        return "SST-LM (relax)"
    if "om56" in low:
        return "SST-LM (om56)"
    if "om187" in low:
        return "SST-LM (om187)"
    if "vr3" in low:
        return "SST-LM (vr3)"
    if low.startswith("pimple"):
        return "SST-LM (pimple)"
    return "SST-LM (base)"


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


def read_latest_force_coeffs(case_dir: str, tail_frac: float = 0.25):
    """
    Read OpenFOAM forceCoeffs coefficient.dat.
    Columns:
      0: Time | 1: Cd | 2: Cd(f) | 3: Cd(r) | 4: Cl | 5: Cl(f) | 6: Cl(r) | 7: CmPitch ...
    """
    files = glob.glob(os.path.join(case_dir, "postProcessing", "forceCoeffs*", "*", "coefficient.dat"))
    if not files:
        return None
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    path = files[0]

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        all_lines = f.readlines()

    drag_dir = parse_drag_dir_from_header(all_lines)

    rows = []
    for line in all_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 8:
            try:
                rows.append([float(x) for x in parts[:8]])
            except ValueError:
                continue

    if not rows:
        return None

    arr = np.asarray(rows, dtype=float)
    n = len(arr)
    start_idx = max(0, int(np.floor(n * (1.0 - tail_frac))))
    tail = arr[start_idx:]

    return {
        "path": os.path.relpath(path, os.getcwd()),
        "drag_dir": drag_dir,
        "n_rows": n,
        "t_start": float(arr[0, 0]),
        "t_end": float(arr[-1, 0]),
        "tail_t0": float(tail[0, 0]),
        "tail_t1": float(tail[-1, 0]),
        "cd_rep": float(np.mean(tail[:, 1])),
        "cl_rep": float(np.mean(tail[:, 4])),
        "cm_mean": float(np.mean(tail[:, 7])),
    }


def resolve_wind_axes(cd_rep: float, cl_rep: float, drag_dir: np.ndarray, alpha_deg: float):
    """
    If dragDir in coefficient.dat is already aligned with wind direction (cos alpha, sin alpha, 0),
    keep (cd_rep, cl_rep) directly. Otherwise rotate from body/coordinate dragDir=(1,0,0) into wind axes.
    """
    rad = np.deg2rad(alpha_deg)
    wind_drag = np.array([np.cos(rad), np.sin(rad), 0.0], dtype=float)
    wind_drag /= max(np.linalg.norm(wind_drag), 1e-12)

    alignment = float(np.dot(drag_dir[:2], wind_drag[:2]))
    if alignment > 0.999:
        return cd_rep, cl_rep, "wind"

    c, s = np.cos(rad), np.sin(rad)
    cd_wind = cd_rep * c + cl_rep * s
    cl_wind = -cd_rep * s + cl_rep * c
    return cd_wind, cl_wind, "rot(1,0,0)"


def discover_cases(root_dir: str, tail_frac: float):
    records = []
    search_groups = [
        ("SST", os.path.join(root_dir, "naca0015_re1e5")),
        ("SST-LM", os.path.join(root_dir, "sstlm_4angle_nfwd48")),
    ]
    for family, base_dir in search_groups:
        if not os.path.isdir(base_dir):
            continue
        for entry in sorted(os.listdir(base_dir)):
            case_dir = os.path.join(base_dir, entry)
            if not os.path.isdir(case_dir):
                continue
            alpha = parse_alpha_from_name(entry)
            if alpha is None:
                continue
            fc = read_latest_force_coeffs(case_dir, tail_frac=tail_frac)
            if fc is None:
                continue
            cd_w, cl_w, axis_mode = resolve_wind_axes(
                fc["cd_rep"], fc["cl_rep"], fc["drag_dir"], alpha
            )
            series = classify_series(family, entry)
            records.append({
                "family": family,
                "series": series,
                "case": entry,
                "alpha": alpha,
                "axis_mode": axis_mode,
                "cd_wind": cd_w,
                "cl_wind": cl_w,
                "ld_wind": (cl_w / cd_w) if abs(cd_w) > 1e-12 else np.nan,
                **fc,
            })
    records.sort(key=lambda r: (r["alpha"], r["series"], r["case"]))
    return records


def main():
    parser = argparse.ArgumentParser(description="Compare Cl and Cd across angles for SST and SST-LM series.")
    parser.add_argument("--tail-frac", type=float, default=0.25, help="Fraction of final samples averaged (default: 0.25)")
    parser.add_argument("--out", type=str, default="sst_vs_sstlm_polars.png", help="Output plot filename")
    args = parser.parse_args()

    records = discover_cases(os.getcwd(), tail_frac=args.tail_frac)
    if not records:
        print("No forceCoeffs data found in naca0015_re1e5 or sstlm_4angle_nfwd48.")
        return

    print(
        f"{'Series':<15} {'Case':<20} {'Alpha':>6} {'t_end':>10} {'Axes':<11} "
        f"{'Cl_wind':>9} {'Cd_wind':>10} {'L/D':>8} {'Cm':>9}"
    )
    print("-" * 100)
    for r in records:
        t_fmt = f"{r['t_end']:.0f}" if r["t_end"] >= 10.0 else f"{r['t_end']:.4f}s"
        print(
            f"{r['series']:<15} {r['case']:<20} {r['alpha']:>6.1f} {t_fmt:>10} {r['axis_mode']:<11} "
            f"{r['cl_wind']:>+9.4f} {r['cd_wind']:>+10.5f} {r['ld_wind']:>8.2f} {r['cm_mean']:>+9.4f}"
        )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=150)

    series_styles = {
        "SST":            {"marker": "o", "linestyle": "--", "color": "#1f77b4"},
        "SST-LM (base)":  {"marker": "s", "linestyle": "-",  "color": "#d62728"},
        "SST-LM (relax)": {"marker": "^", "linestyle": "-",  "color": "#2ca02c"},
        "SST-LM (urans)": {"marker": "D", "linestyle": "-.", "color": "#9467bd"},
        "SST-LM (om56)":  {"marker": "v", "linestyle": ":",  "color": "#ff7f0e"},
        "SST-LM (om187)": {"marker": "<", "linestyle": ":",  "color": "#8c564b"},
        "SST-LM (vr3)":   {"marker": ">", "linestyle": ":",  "color": "#e377c2"},
        "SST-LM (pimple)":{"marker": "P", "linestyle": "--", "color": "#17becf"},
    }

    present_series = []
    for s_name in series_styles:
        if any(r["series"] == s_name for r in records):
            present_series.append(s_name)
    for r in records:
        if r["series"] not in present_series:
            present_series.append(r["series"])

    for s_name in present_series:
        sub = sorted([r for r in records if r["series"] == s_name], key=lambda x: x["alpha"])
        alphas = [r["alpha"] for r in sub]
        cl_vals = [r["cl_wind"] for r in sub]
        cd_vals = [r["cd_wind"] for r in sub]
        ld_vals = [r["ld_wind"] for r in sub]

        st = series_styles.get(s_name, {"marker": "o", "linestyle": "-", "color": "#333333"})
        axes[0].plot(alphas, cl_vals, label=s_name, linewidth=1.7, **st)
        axes[1].plot(alphas, cd_vals, label=s_name, linewidth=1.7, **st)
        axes[2].plot(alphas, ld_vals, label=s_name, linewidth=1.7, **st)

    axes[0].set_title("Lift Curve (Wind-Axis $C_L$ vs. $\\alpha$)")
    axes[0].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[0].set_ylabel("$C_L$")

    axes[1].set_title("Drag Polar (Wind-Axis $C_D$ vs. $\\alpha$)")
    axes[1].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[1].set_ylabel("$C_D$")

    axes[2].set_title("Aerodynamic Efficiency ($L/D$ vs. $\\alpha$)")
    axes[2].set_xlabel("Angle of Attack $\\alpha$ (deg)")
    axes[2].set_ylabel("$C_L / C_D$")

    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(
        r"NACA 0015 Force Comparison by Series ($c = 0.15\text{ m}$, $U_\infty = 15\text{ m/s}$, $\nu = 1.5\times 10^{-5}\text{ m}^2/\text{s}$)",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"\nSaved series comparison figure to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
