import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PHASE1_CSV = Path("results/phase1_re100k_error_summary.csv")
PHASE2_CSV = Path("results/phase2_re100k_ml_dataset.csv")
PINN_PT = Path("results/phase3_surrogate_models/aero_plasma_pinn.pt")
WT_TEMPLATE_CSV = Path("results/phase4_wind_tunnel_template.csv")
OUT_COMPARISON_CSV = Path("results/phase4_validation_comparison.csv")
OUT_PLOT_PNG = Path("results/phase4_cfd_pinn_vs_experiment.png")

CHORD = 0.10  # m (100 mm model)


def generate_test_matrix_template(csv_path: Path):
    """Create the 30-run Phase 4 wind-tunnel matrix template if it does not exist."""
    rows = []
    # Block A: Baseline Polar (0-20 deg, Plasma OFF)
    for idx, al in enumerate([0, 4, 8, 10, 12, 14, 15, 16, 18, 20], start=1):
        rows.append(("A", f"WT-A{idx:02d}", al, 0.0, 0.0, 0.05))
    # Block B: Voltage Sweep at 14 & 16 deg (7, 11, 15 kV)
    idx = 1
    for al in (14, 16):
        for v_kv in (7.0, 11.0, 15.0):
            rows.append(("B", f"WT-B{idx:02d}", al, v_kv, 2000.0, 0.05))
            idx += 1
    # Block C: Location Sweep at 14 & 16 deg (x/c = 0.03, 0.05, 0.10)
    idx = 1
    for al in (14, 16):
        for xc in (0.03, 0.05, 0.10):
            rows.append(("C", f"WT-C{idx:02d}", al, 11.0, 2000.0, xc))
            idx += 1
    # Block D: Frequency Sweep at 16 deg (1000, 2000, 3000 Hz)
    for idx, freq in enumerate((1000.0, 2000.0, 3000.0), start=1):
        rows.append(("D", f"WT-D{idx:02d}", 16, 11.0, freq, 0.05))
    # Block E: Deep-Stall Recovery at 18 & 20 deg
    idx = 1
    for al in (18, 20):
        for v_kv, xc in ((11.0, 0.05), (15.0, 0.03), (15.0, 0.05)):
            rows.append(("E", f"WT-E{idx:02d}", al, v_kv, 2000.0, xc))
            idx += 1

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "block", "run_id", "alpha_deg", "V_app_kV", "freq_Hz", "xc",
        "span_m", "U_inf_meas", "rho_meas", "Lift_N", "Drag_N", "Power_W",
        "Cl_exp", "Cd_exp", "notes"
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for blk, rid, al, v_kv, freq, xc in rows:
            writer.writerow({
                "block": blk,
                "run_id": rid,
                "alpha_deg": al,
                "V_app_kV": v_kv,
                "freq_Hz": freq,
                "xc": xc,
                "span_m": 0.25,
                "U_inf_meas": 15.0,
                "rho_meas": 1.18,
                "Lift_N": "",
                "Drag_N": "",
                "Power_W": "",
                "Cl_exp": "",
                "Cd_exp": "",
                "notes": "",
            })
    print(f"Created Phase 4 wind-tunnel log template ({len(rows)} runs) -> {csv_path}")


def compute_exp_coeffs(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Cl_exp and Cd_exp from Lift_N/Drag_N if direct coefficients are blank."""
    df = df.copy()
    for i, r in df.iterrows():
        q = 0.5 * float(r["rho_meas"]) * (float(r["U_inf_meas"]) ** 2)
        s_ref = CHORD * float(r["span_m"])
        if pd.isna(r["Cl_exp"]) or str(r["Cl_exp"]).strip() == "":
            if pd.notna(r["Lift_N"]) and str(r["Lift_N"]).strip() != "":
                df.at[i, "Cl_exp"] = float(r["Lift_N"]) / max(q * s_ref, 1e-9)
        if pd.isna(r["Cd_exp"]) or str(r["Cd_exp"]).strip() == "":
            if pd.notna(r["Drag_N"]) and str(r["Drag_N"]).strip() != "":
                df.at[i, "Cd_exp"] = float(r["Drag_N"]) / max(q * s_ref, 1e-9)
    df["Cl_exp"] = pd.to_numeric(df["Cl_exp"], errors="coerce")
    df["Cd_exp"] = pd.to_numeric(df["Cd_exp"], errors="coerce")
    return df


def predict_with_pinn(df: pd.DataFrame) -> pd.DataFrame:
    """Attach Phase 3 AeroPlasmaPINN predictions if PyTorch & trained checkpoint exist."""
    df = df.copy()
    df["Cl_PINN"] = np.nan
    df["Cd_PINN"] = np.nan
    if not PINN_PT.exists():
        return df
    try:
        import torch
        from train_phase3_pinn_surrogate import AeroPlasmaPINN, compute_shyy_cmu_np

        model = AeroPlasmaPINN(hidden_dim=64)
        model.load_state_dict(torch.load(PINN_PT, map_location="cpu"))
        model.eval()

        al = df["alpha_deg"].to_numpy(dtype=float)
        v_kv = df["V_app_kV"].to_numpy(dtype=float)
        freq = df["freq_Hz"].to_numpy(dtype=float)
        xc = df["xc"].to_numpy(dtype=float)
        cmu = compute_shyy_cmu_np(v_kv, freq)
        inp = torch.tensor(np.column_stack([al, v_kv, freq, xc, cmu]), dtype=torch.float32)
        with torch.no_grad():
            pred, _, _ = model(inp)
        pred_np = pred.numpy()
        df["Cl_PINN"] = np.round(pred_np[:, 0], 5)
        df["Cd_PINN"] = np.round(pred_np[:, 1], 6)
    except Exception as exc:
        print(f"[INFO] Skipping PINN overlay ({exc})")
    return df


def match_cfd_values(df: pd.DataFrame) -> pd.DataFrame:
    """Match each wind-tunnel run to Phase 1 steady baseline or Phase 2 transient CFD."""
    df = df.copy()
    df["Cl_CFD"] = np.nan
    df["Cd_CFD"] = np.nan
    df["CFD_source"] = ""

    p1 = pd.read_csv(PHASE1_CSV) if PHASE1_CSV.exists() else pd.DataFrame()
    p2 = pd.read_csv(PHASE2_CSV) if PHASE2_CSV.exists() else pd.DataFrame()

    for i, r in df.iterrows():
        al = float(r["alpha_deg"])
        v_kv = float(r["V_app_kV"])
        freq = float(r["freq_Hz"])
        xc = float(r["xc"])

        # Prefer Phase 2 transient match when available (covers 10-20 deg baseline & active)
        matched = False
        if not p2.empty:
            if v_kv == 0.0:
                sub = p2[(np.isclose(p2["alpha_deg"], al)) & (np.isclose(p2["V_app_kV"], 0.0))]
            else:
                sub = p2[
                    (np.isclose(p2["alpha_deg"], al))
                    & (np.isclose(p2["V_app_kV"], v_kv))
                    & (np.isclose(p2["freq_Hz"], freq))
                    & (np.isclose(p2["xc"], xc))
                ]
            if not sub.empty:
                df.at[i, "Cl_CFD"] = float(sub.iloc[0]["Cl"])
                df.at[i, "Cd_CFD"] = float(sub.iloc[0]["Cd"])
                df.at[i, "CFD_source"] = "Phase2_pimpleFoam"
                matched = True

        # Fall back to Phase 1 steady baseline for unactuated 0-20 deg runs
        if not matched and v_kv == 0.0 and not p1.empty:
            sub1 = p1[np.isclose(p1["alpha_deg"], al)]
            if not sub1.empty:
                df.at[i, "Cl_CFD"] = float(sub1.iloc[0]["Cl_OF"])
                df.at[i, "Cd_CFD"] = float(sub1.iloc[0]["Cd_OF"])
                df.at[i, "CFD_source"] = "Phase1_simpleFoam"

    return df


def plot_comparison(df: pd.DataFrame):
    valid = df.dropna(subset=["Cl_exp"])
    if valid.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Unactuated Baseline Polar (Block A)
    base = valid[valid["V_app_kV"] == 0.0].sort_values("alpha_deg")
    if not base.empty:
        axes[0].plot(base["alpha_deg"], base["Cl_exp"], "ko-", linewidth=2, label="Wind Tunnel (Exp)")
        if base["Cl_CFD"].notna().any():
            axes[0].plot(base["alpha_deg"], base["Cl_CFD"], "bs--", linewidth=1.8, label="OpenFOAM CFD")
        if base["Cl_PINN"].notna().any():
            axes[0].plot(base["alpha_deg"], base["Cl_PINN"], "r^:", linewidth=1.8, label="Phase 3 PINN")
    axes[0].set_title("Phase 4 Baseline Lift Polar (c = 100 mm, Re = 100,000)")
    axes[0].set_xlabel("Angle of Attack alpha [deg]")
    axes[0].set_ylabel("Lift Coefficient Cl [-]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right: Active Plasma Voltage Sweep at alpha = 16 deg (x/c = 0.05, f = 2 kHz)
    act = valid[(np.isclose(valid["alpha_deg"], 16.0)) & (np.isclose(valid["xc"], 0.05)) & ((valid["V_app_kV"] == 0.0) | (np.isclose(valid["freq_Hz"], 2000.0)))].sort_values("V_app_kV")
    if not act.empty:
        axes[1].plot(act["V_app_kV"], act["Cl_exp"], "ko-", linewidth=2, label="Wind Tunnel (Exp)")
        if act["Cl_CFD"].notna().any():
            axes[1].plot(act["V_app_kV"], act["Cl_CFD"], "bs--", linewidth=1.8, label="OpenFOAM CFD")
        if act["Cl_PINN"].notna().any():
            axes[1].plot(act["V_app_kV"], act["Cl_PINN"], "r^:", linewidth=1.8, label="Phase 3 PINN")
    axes[1].set_title("Plasma Lift Authority at alpha = 16 deg (x/c = 0.05)")
    axes[1].set_xlabel("Applied Voltage V_app [kV]")
    axes[1].set_ylabel("Lift Coefficient Cl [-]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(OUT_PLOT_PNG, dpi=200)
    plt.close(fig)
    print(f"Saved Phase 4 validation plot -> {OUT_PLOT_PNG}")


def main():
    if not WT_TEMPLATE_CSV.exists():
        generate_test_matrix_template(WT_TEMPLATE_CSV)

    df = pd.read_csv(WT_TEMPLATE_CSV)
    df = compute_exp_coeffs(df)
    df = match_cfd_values(df)
    df = predict_with_pinn(df)

    df["Cl_CFD_err_pct"] = 100.0 * (df["Cl_CFD"] - df["Cl_exp"]).abs() / df["Cl_exp"].abs().clip(lower=1e-4)
    df["Cd_CFD_err_pct"] = 100.0 * (df["Cd_CFD"] - df["Cd_exp"]).abs() / df["Cd_exp"].abs().clip(lower=1e-4)
    df["Cl_PINN_err_pct"] = 100.0 * (df["Cl_PINN"] - df["Cl_exp"]).abs() / df["Cl_exp"].abs().clip(lower=1e-4)

    df.to_csv(OUT_COMPARISON_CSV, index=False)
    print(f"Saved full Phase 4 comparison table -> {OUT_COMPARISON_CSV}")

    valid = df.dropna(subset=["Cl_exp", "Cl_CFD"])
    if valid.empty:
        print("No experimental Lift_N / Cl_exp rows populated yet in results/phase4_wind_tunnel_template.csv.")
        print("Fill in Lift_N and Drag_N (or Cl_exp and Cd_exp) after your wind-tunnel runs, then re-run this script.")
        return

    cl_rmse = math.sqrt(float(np.mean((valid["Cl_CFD"] - valid["Cl_exp"]) ** 2)))
    cd_rmse = math.sqrt(float(np.mean((valid["Cd_CFD"] - valid["Cd_exp"]) ** 2)))
    print(f"\n=== Phase 4 OpenFOAM vs. Wind-Tunnel Summary ({len(valid)} measured runs) ===")
    print(f"OpenFOAM CFD : Cl RMSE = {cl_rmse:.4f} | Cd RMSE = {cd_rmse:.5f}")
    if valid["Cl_PINN"].notna().any():
        pinn_rmse = math.sqrt(float(np.mean((valid["Cl_PINN"] - valid["Cl_exp"]) ** 2)))
        print(f"Phase 3 PINN : Cl RMSE = {pinn_rmse:.4f}")

    plot_comparison(df)


if __name__ == "__main__":
    main()
