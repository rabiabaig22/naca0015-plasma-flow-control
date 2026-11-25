import argparse
import csv
import glob
import json
import re
from pathlib import Path
import numpy as np

# ==============================================================================
# Closed-Loop Active Learning Verification & Dataset Infill Script
# Compares completed OpenFOAM verification run vs. surrogate_prediction.json
# and appends/updates the verified data point in phase2_ml_dataset.csv.
# ==============================================================================
DATASET_PATH = Path("phase2_ml_dataset.csv")
V_BREAKDOWN_KV = 3.0


def extract_stationary_forces(case_dir: Path, avg_window: float = 0.20):
    files = sorted(glob.glob(str(case_dir / "postProcessing/forceCoeffs/*/coefficient.dat")))
    if not files:
        raise FileNotFoundError(f"No coefficient.dat found in {case_dir}/postProcessing/forceCoeffs")

    rows = []
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    for fp in files:
        with open(fp) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                vals = [float(x) for x in num_re.findall(s)]
                # Columns: 0=Time, 1=Cd, 4=Cl, 7=CmPitch
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4], vals[7]))

    if not rows:
        raise ValueError(f"No valid force rows parsed in {case_dir}")

    dedup = {r[0]: r for r in rows}
    arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
    t_end = float(arr[-1, 0])
    mask = arr[:, 0] >= (t_end - avg_window)

    cd_mean = float(np.mean(arr[mask, 1]))
    cl_mean = float(np.mean(arr[mask, 2]))
    cm_mean = float(np.mean(arr[mask, 3]))
    ld_mean = cl_mean / cd_mean if abs(cd_mean) > 1e-9 else 0.0
    cl_amp = float(0.5 * (np.max(arr[mask, 2]) - np.min(arr[mask, 2])))

    return {
        "t_end": t_end,
        "n_samples": int(np.sum(mask)),
        "Cl_mean": cl_mean,
        "Cd_mean": cd_mean,
        "Cm_mean": cm_mean,
        "LD_mean": ld_mean,
        "Cl_amp": cl_amp,
    }


def append_or_update_csv(csv_path: Path, new_row: dict):
    default_fields = [
        "case_name", "status", "alpha_deg", "V_app_kV", "V_eff_kV",
        "freq_Hz", "xc", "actuation_index", "t_end",
        "Cl_mean", "Cd_mean", "Cm_mean", "LD_mean", "Cl_amp",
    ]

    if csv_path.exists():
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or default_fields
            existing = list(reader)
    else:
        fieldnames = default_fields
        existing = []

    # Fill any extra columns present in extract_phase2_dataset.py (e.g., delta_Cl, delta_LD) with empty/computed defaults
    for col in fieldnames:
        if col not in new_row:
            new_row[col] = ""

    updated = False
    for idx, row in enumerate(existing):
        if row.get("case_name") == new_row["case_name"]:
            existing[idx] = {k: new_row.get(k, row.get(k, "")) for k in fieldnames}
            updated = True
            break

    if not updated:
        existing.append({k: new_row.get(k, "") for k in fieldnames})

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing)

    return "UPDATED" if updated else "APPENDED", len(existing)


def main():
    parser = argparse.ArgumentParser(
        description="Verify completed OpenFOAM run against surrogate_prediction.json and append to phase2_ml_dataset.csv."
    )
    parser.add_argument("case_dir", type=Path, help="Path to verification case directory")
    parser.add_argument("--window", type=float, default=0.20, help="Stationary averaging window in seconds (default: 0.20)")
    parser.add_argument("--min-time", type=float, default=0.399, help="Minimum t_end required to mark COMPLETE (default: 0.399)")
    parser.add_argument("--csv", type=Path, default=DATASET_PATH, help="Target ML dataset CSV path")
    args = parser.parse_args()

    meta_path = args.case_dir / "surrogate_prediction.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Was this case created by spawn_optimal_verification_case.py?")

    meta = json.loads(meta_path.read_text())
    cfd = extract_stationary_forces(args.case_dir, avg_window=args.window)

    status = "COMPLETE" if cfd["t_end"] >= args.min_time else "INCOMPLETE"
    preds = meta.get("surrogate_predictions", {})

    print(f"=== Closed-Loop Verification Report: {meta['case_name']} ===")
    print(f"Controls : alpha = {meta['alpha_deg']:.1f} deg | V_app = {meta['V_app_kV']:.3f} kV | freq = {meta['freq_Hz']:.1f} Hz | x/c = {meta['xc']:.4f}")
    print(f"CFD State: t_end = {cfd['t_end']:.4f} s ({status}, N = {cfd['n_samples']} samples over last {args.window:.2f} s)\n")

    for metric, gpr_key, ci_key in [
        ("Cl_mean", "Cl_gpr", "Cl_95ci"),
        ("Cd_mean", "Cd_gpr", "Cd_95ci"),
        ("LD_mean", "LD_gpr", "LD_95ci"),
    ]:
        actual = cfd[metric]
        if gpr_key in preds:
            pred = float(preds[gpr_key])
            ci = float(preds.get(ci_key, 0.0))
            err = actual - pred
            rel_pct = 100.0 * abs(err) / max(abs(actual), 1e-8)
            in_ci = "YES" if abs(err) <= ci else "NO"
            print(
                f"  {metric:<8} -> OpenFOAM: {actual:.5f} | GPR: {pred:.5f} +/- {ci:.5f} | "
                f"RelErr: {rel_pct:5.2f}% | Inside 95% CI: {in_ci}"
            )
        else:
            print(f"  {metric:<8} -> OpenFOAM: {actual:.5f} (CLI override run — no prior GPR target)")

    if status != "COMPLETE":
        print(f"\n[Skipped CSV append] Run has only reached t = {cfd['t_end']:.4f} s (< {args.min_time:.3f} s).")
        return

    v_app = float(meta["V_app_kV"])
    v_eff = max(0.0, v_app - V_BREAKDOWN_KV)
    freq_hz = float(meta["freq_Hz"])
    act_idx = (v_eff / 10.0) * (freq_hz / 2000.0)

    row_payload = {
        "case_name": meta["case_name"],
        "status": status,
        "alpha_deg": f"{float(meta['alpha_deg']):.1f}",
        "V_app_kV": f"{v_app:.4f}",
        "V_eff_kV": f"{v_eff:.4f}",
        "freq_Hz": f"{freq_hz:.2f}",
        "xc": f"{float(meta['xc']):.5f}",
        "actuation_index": f"{act_idx:.5f}",
        "t_end": f"{cfd['t_end']:.4f}",
        "Cl_mean": f"{cfd['Cl_mean']:.5f}",
        "Cd_mean": f"{cfd['Cd_mean']:.6f}",
        "Cm_mean": f"{cfd['Cm_mean']:.5f}",
        "LD_mean": f"{cfd['LD_mean']:.4f}",
        "Cl_amp": f"{cfd['Cl_amp']:.5f}",
    }

    action, total_rows = append_or_update_csv(args.csv, row_payload)
    print(f"\n[{action}] {meta['case_name']} written to {args.csv} (total rows: {total_rows}).")
    print("Next step: Re-run `python3 train_phase2_surrogate.py` to incorporate this verified point into the surrogate.")


if __name__ == "__main__":
    main()
