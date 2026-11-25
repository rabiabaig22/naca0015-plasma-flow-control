import csv
import glob
import re
from pathlib import Path
import numpy as np

# ==============================================================================
# Phase 2 ML Surrogate Dataset Aggregator (NACA 0015 + DBD Plasma Control)
# ==============================================================================
SWEEP_DIR = Path("phase2_plasma_sweep")
MANIFEST_IN = SWEEP_DIR / "sweep_manifest.csv"
DATASET_OUT = Path("phase2_ml_dataset.csv")

# Averaging window: last 0.20 s (20 convective passes at U=15 m/s, c=0.15 m)
AVG_WINDOW_S = 0.20
MIN_REQUIRED_TIME_S = 0.25

# Baseline uncontrolled SST-LM URANS reference values (alpha_deg -> (Cl, Cd, Cm))
# Used to compute actuator control gains: delta_Cl, delta_Cd, delta_LD
BASELINE_URANS = {
    12.0: (1.0727, 0.04296, -0.0250),
    14.0: (0.9585, 0.12750, -0.1800),  # Update once sstlm_a14_urans hits 0.40s
    16.0: (0.8232, 0.09973, -0.1907),  # Verified at t=4000.000s
}


def read_force_coeffs(case_dir: Path):
    """Parse OpenFOAM forceCoeffs/coefficient.dat across all start-time folders."""
    files = sorted(glob.glob(str(case_dir / "postProcessing" / "forceCoeffs" / "*" / "coefficient.dat")))
    if not files:
        return None

    rows = []
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    for fp in files:
        with open(fp, "r") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                vals = [float(x) for x in num_re.findall(s)]
                # Standard OpenFOAM v2412 coefficient.dat columns:
                # 0:Time, 1:Cd, 2:Cd(f), 3:Cd(r), 4:Cl, 5:Cl(f), 6:Cl(r), 7:CmPitch
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4], vals[7]))

    if not rows:
        return None

    # Deduplicate overlapping restart timestamps and sort chronologically
    dedup = {r[0]: r for r in rows}
    arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
    return arr


# Auto-load apples-to-apples 16.0-deg URANS baseline from baseline_a16_v00 if available
_b16_dir = Path("phase2_plasma_sweep/baseline_a16_v00")
if _b16_dir.exists():
    try:
        _arr16 = read_force_coeffs(_b16_dir)
        if _arr16 is not None and len(_arr16) >= 10:
            _t16 = _arr16[:, 0]
            _mask16 = _t16 >= max(float(_t16[0]), float(_t16[-1]) - AVG_WINDOW_S)
            _cd16 = float(np.mean(_arr16[_mask16, 1]))
            _cl16 = float(np.mean(_arr16[_mask16, 2]))
            _cm16 = float(np.mean(_arr16[_mask16, 3]))
            BASELINE_URANS[16.0] = (_cl16, _cd16, _cm16)
            print(f"[Dataset] Loaded apples-to-apples URANS baseline 16.0 deg: Cl={_cl16:.4f}, Cd={_cd16:.5f}, Cm={_cm16:.4f}")
    except Exception as _exc:
        print(f"[Dataset] Warning: could not read baseline_a16_v00 ({_exc}); using fallback 16.0 anchor.")


def summarize_case(case_dir: Path, alpha_deg: float):
    """Compute stationary time-averaged metrics and cycle statistics."""
    arr = read_force_coeffs(case_dir)
    if arr is None or len(arr) < 10:
        return None

    t = arr[:, 0]
    t_end = float(t[-1])
    t_start_avg = max(float(t[0]), t_end - AVG_WINDOW_S)
    mask = t >= t_start_avg

    cd = arr[mask, 1]
    cl = arr[mask, 2]
    cm = arr[mask, 3]
    ld = cl / np.maximum(cd, 1e-8)

    cl_mean = float(np.mean(cl))
    cd_mean = float(np.mean(cd))
    cm_mean = float(np.mean(cm))
    ld_mean = float(np.mean(ld))

    # Relative control increments vs baseline uncontrolled airfoil
    if alpha_deg in BASELINE_URANS:
        cl0, cd0, _ = BASELINE_URANS[alpha_deg]
        ld0 = cl0 / cd0
        d_cl = cl_mean - cl0
        d_cd = cd_mean - cd0
        d_ld = ld_mean - ld0
    else:
        d_cl = d_cd = d_ld = float("nan")

    done_flag = (case_dir / "DONE").exists()
    if done_flag and t_end >= MIN_REQUIRED_TIME_S:
        run_status = "COMPLETE"
    elif t_end >= MIN_REQUIRED_TIME_S:
        run_status = "CONVERGED_NO_FLAG"
    else:
        run_status = "INCOMPLETE"

    return {
        "t_end_s": round(t_end, 5),
        "n_samples": int(np.sum(mask)),
        "Cl_mean": round(cl_mean, 6),
        "Cl_std": round(float(np.std(cl)), 6),
        "Cl_min": round(float(np.min(cl)), 6),
        "Cl_max": round(float(np.max(cl)), 6),
        "Cd_mean": round(cd_mean, 6),
        "Cd_std": round(float(np.std(cd)), 6),
        "Cm_mean": round(cm_mean, 6),
        "LD_mean": round(ld_mean, 4),
        "delta_Cl": round(d_cl, 6) if not np.isnan(d_cl) else "",
        "delta_Cd": round(d_cd, 6) if not np.isnan(d_cd) else "",
        "delta_LD": round(d_ld, 4) if not np.isnan(d_ld) else "",
        "status": run_status,
    }


def main():
    if not MANIFEST_IN.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_IN}. Run generate_phase2_plasma_sweep.py first.")

    with open(MANIFEST_IN, "r", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    output_rows = []
    complete_cnt = 0
    incomplete_cnt = 0

    for row in manifest_rows:
        case_name = row["case_name"]
        case_dir = SWEEP_DIR / case_name
        alpha_deg = float(row["alpha_deg"])

        # Dimensionless physics-informed features for ML surrogate training
        v_eff = float(row["V_eff_kV"])
        freq = float(row["freq_Hz"])
        # Normalized actuator strength proxy (scales with V_eff * freq)
        actuation_index = round((v_eff / 10.0) * (freq / 2000.0), 4)

        metrics = summarize_case(case_dir, alpha_deg) if case_dir.exists() else None

        merged = {
            "case_name": case_name,
            "Re": int(float(row["Re"])),
            "alpha_deg": alpha_deg,
            "V_app_kV": float(row["V_app_kV"]),
            "V_eff_kV": v_eff,
            "freq_Hz": freq,
            "xc": float(row["xc"]),
            "x_act_m": float(row["x_act_m"]),
            "tangent_angle_deg": float(row["tangent_angle_deg"]),
            "actuation_index": actuation_index,
        }

        if metrics is not None:
            merged.update(metrics)
            if metrics["status"] == "COMPLETE":
                complete_cnt += 1
            else:
                incomplete_cnt += 1
        else:
            merged.update({
                "t_end_s": 0.0,
                "n_samples": 0,
                "Cl_mean": "",
                "Cl_std": "",
                "Cl_min": "",
                "Cl_max": "",
                "Cd_mean": "",
                "Cd_std": "",
                "Cm_mean": "",
                "LD_mean": "",
                "delta_Cl": "",
                "delta_Cd": "",
                "delta_LD": "",
                "status": "NOT_STARTED",
            })

        output_rows.append(merged)

    fieldnames = list(output_rows[0].keys())
    with open(DATASET_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Saved {len(output_rows)} records to {DATASET_OUT}")
    print(f"Summary -> COMPLETE: {complete_cnt} | INCOMPLETE: {incomplete_cnt} | NOT_STARTED: {len(output_rows) - complete_cnt - incomplete_cnt}")


if __name__ == "__main__":
    main()
