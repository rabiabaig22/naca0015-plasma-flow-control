import csv
import glob
import math
import re
from pathlib import Path
import numpy as np

SWEEP_DIR = Path("phase2_re100k_sweep")
MANIFEST_PATH = SWEEP_DIR / "sweep_manifest.csv"
OUT_CSV = Path("results/phase2_re100k_ml_dataset.csv")

# Physical & Shyy/Jayaraman model constants matching system/fvOptions
RHO = 1.225            # kg/m^3
U_INF = 15.0           # m/s
CHORD = 0.10           # m
D_GAP = 0.002          # m (2 mm)
E_BREAK = 3.0e6        # V/m
B_LEN = 0.005          # m (5 mm streamwise extent)
A_HGT = 0.0015         # m (1.5 mm wall-normal height)
E_CHARGE = 1.602e-19   # C
N_CHARGE = 1.0e17      # 1/m^3
Q_DYN = 0.5 * RHO * (U_INF ** 2)


def compute_shyy_cmu(v_kv: float, freq_hz: float):
    """Return (body_force_per_span_N_per_m, C_mu) matching fvOptions codeAddSup."""
    if v_kv <= 0.0 or freq_hz <= 0.0:
        return 0.0, 0.0
    v_app = v_kv * 1000.0
    e0 = v_app / D_GAP
    if e0 <= E_BREAK:
        return 0.0, 0.0
    alpha_coll = freq_hz / 2000.0
    ratio = E_BREAK / e0
    # Exact integral of (E0 - k1*s - k2*n) over the active triangle E(s,n) > Eb
    integral_e_ds_dn = (1.0 / 6.0) * A_HGT * B_LEN * e0 * ((1.0 - ratio) ** 2) * (1.0 + 2.0 * ratio)
    f_per_span = alpha_coll * E_CHARGE * N_CHARGE * integral_e_ds_dn
    c_mu = f_per_span / (Q_DYN * CHORD)
    return float(f_per_span), float(c_mu)


def read_transient_coeffs(case_dir: Path, t_start: float = 0.12):
    """Extract time-averaged Cl, Cd, Cm and shedding std from postProcessing/forceCoeffs."""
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
    t_max = float(t[-1])

    # Use trailing half of simulation (or >= t_start if run reached >= 0.25 s)
    cutoff = t_start if t_max >= (t_start + 0.05) else 0.5 * t_max
    mask = t >= cutoff
    if np.sum(mask) < 5:
        mask = np.ones_like(t, dtype=bool)

    cd_arr = arr[mask, 1]
    cl_arr = arr[mask, 2]
    cm_arr = arr[mask, 3]

    cl_mean = float(np.mean(cl_arr))
    cd_mean = float(np.mean(cd_arr))
    cm_mean = float(np.mean(cm_arr))
    return {
        "t_end": t_max,
        "Cl": cl_mean,
        "Cd": cd_mean,
        "Cm": cm_mean,
        "LD": cl_mean / max(cd_mean, 1e-8),
        "Cl_std": float(np.std(cl_arr)),
        "Cd_std": float(np.std(cd_arr)),
    }


def main():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    with open(MANIFEST_PATH, newline="") as f:
        manifest = list(csv.DictReader(f))

    # First pass: collect transient stats for all completed cases
    case_stats = {}
    baselines_by_alpha = {}

    for row in manifest:
        cname = row["case_name"]
        cdir = SWEEP_DIR / cname
        if not cdir.exists():
            continue
        stats = read_transient_coeffs(cdir)
        if stats is None:
            continue
        is_done = (cdir / "DONE").exists()
        stats["completed"] = is_done
        case_stats[cname] = stats
        if float(row["V_app_kV"]) == 0.0 and is_done:
            baselines_by_alpha[float(row["alpha_deg"])] = stats

    # Second pass: build ML/PINN dataset with deltas against same-AoA baseline
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case_name", "completed", "Re", "chord_m",
        "alpha_deg", "V_app_kV", "V_eff_kV", "freq_Hz", "xc",
        "x_act_m", "y_surf_m", "tangent_angle_deg",
        "F_body_N_per_m", "C_mu",
        "t_end", "Cl", "Cd", "Cm", "LD", "Cl_std", "Cd_std",
        "Cl_base", "Cd_base", "dCl", "dCd", "dCl_pct", "dCd_pct", "dLD"
    ]

    output_rows = []
    for row in manifest:
        cname = row["case_name"]
        if cname not in case_stats:
            continue
        st = case_stats[cname]
        al = float(row["alpha_deg"])
        v_kv = float(row["V_app_kV"])
        freq = float(row["freq_Hz"])
        f_span, c_mu = compute_shyy_cmu(v_kv, freq)

        base = baselines_by_alpha.get(al)
        if base is not None:
            cl_b, cd_b, ld_b = base["Cl"], base["Cd"], base["LD"]
            d_cl = st["Cl"] - cl_b
            d_cd = st["Cd"] - cd_b
            d_cl_pct = 100.0 * d_cl / max(abs(cl_b), 1e-8)
            d_cd_pct = 100.0 * d_cd / max(abs(cd_b), 1e-8)
            d_ld = st["LD"] - ld_b
        else:
            cl_b = cd_b = d_cl = d_cd = d_cl_pct = d_cd_pct = d_ld = float("nan")

        output_rows.append({
            "case_name": cname,
            "completed": int(st["completed"]),
            "Re": int(float(row["Re"])),
            "chord_m": float(row["chord_m"]),
            "alpha_deg": al,
            "V_app_kV": v_kv,
            "V_eff_kV": float(row["V_eff_kV"]),
            "freq_Hz": freq,
            "xc": float(row["xc"]),
            "x_act_m": float(row["x_act_m"]),
            "y_surf_m": float(row["y_surf_m"]),
            "tangent_angle_deg": float(row["tangent_angle_deg"]),
            "F_body_N_per_m": round(f_span, 7),
            "C_mu": round(c_mu, 7),
            "t_end": round(st["t_end"], 5),
            "Cl": round(st["Cl"], 5),
            "Cd": round(st["Cd"], 6),
            "Cm": round(st["Cm"], 6),
            "LD": round(st["LD"], 3),
            "Cl_std": round(st["Cl_std"], 5),
            "Cd_std": round(st["Cd_std"], 6),
            "Cl_base": round(cl_b, 5) if not math.isnan(cl_b) else "",
            "Cd_base": round(cd_b, 6) if not math.isnan(cd_b) else "",
            "dCl": round(d_cl, 5) if not math.isnan(d_cl) else "",
            "dCd": round(d_cd, 6) if not math.isnan(d_cd) else "",
            "dCl_pct": round(d_cl_pct, 2) if not math.isnan(d_cl_pct) else "",
            "dCd_pct": round(d_cd_pct, 2) if not math.isnan(d_cd_pct) else "",
            "dLD": round(d_ld, 3) if not math.isnan(d_ld) else "",
        })

    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    n_done = sum(r["completed"] for r in output_rows)
    print(f"Extracted {len(output_rows)} cases ({n_done} DONE) -> {OUT_CSV}")
    print(f"Matched transient baselines available for AoAs: {sorted(baselines_by_alpha.keys())}")
    for v_test in (7.0, 9.0, 11.0, 13.0, 15.0):
        f_s, c_m = compute_shyy_cmu(v_test, 2000.0)
        print(f"  [Ref f=2000 Hz, V={v_test:4.1f} kV] F_b' = {f_s:.6f} N/m | C_mu = {c_m:.6f}")


if __name__ == "__main__":
    main()
