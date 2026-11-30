import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize
import torch

from train_phase3_pinn_surrogate import AeroPlasmaPINN, compute_shyy_cmu_np

# ==============================================================================
# Phase 3 PINN + GPR Multi-Angle DBD Plasma Control Optimizer (Re = 100,000)
# ==============================================================================
MODEL_DIR = Path("results/phase3_surrogate_models")
PINN_PT = MODEL_DIR / "aero_plasma_pinn.pt"
SKLEARN_JOBLIB = MODEL_DIR / "sklearn_surrogates.joblib"
OUT_JSON = MODEL_DIR / "optimal_plasma_schedule.json"
OUT_PLOT = MODEL_DIR / "optimal_plasma_surface_a16.png"

POST_STALL_ALPHAS = [14.0, 16.0, 18.0, 20.0]

# Search bounds matching Phase 2 Re = 100,000 sweep & Phase 4 wind-tunnel matrix:
# (V_app_kV, freq_Hz, xc)
BOUNDS = [
    (7.0, 15.0),       # Applied voltage [kV]
    (1000.0, 3000.0),  # AC carrier frequency [Hz]
    (0.03, 0.10),      # Chordwise actuator location x/c [-]
]


def make_feature_matrix(alpha_deg: np.ndarray, v_kv: np.ndarray, freq_hz: np.ndarray, xc: np.ndarray) -> np.ndarray:
    c_mu = compute_shyy_cmu_np(v_kv, freq_hz)
    return np.column_stack([alpha_deg, v_kv, freq_hz, xc, c_mu]).astype(float)


def predict_pinn(pinn: AeroPlasmaPINN, X_query: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        pred, _, _ = pinn(torch.tensor(X_query, dtype=torch.float32))
    return pred.numpy()


def predict_gpr_with_std(bundle: dict, X_query: np.ndarray):
    X_s = bundle["scaler_x"].transform(X_query)
    mu_s, std_s = bundle["gpr"].predict(X_s, return_std=True)
    y_scale = bundle["scaler_y"].scale_
    mu = bundle["scaler_y"].inverse_transform(mu_s)
    std = std_s * y_scale
    return mu, std


def solve_optimal_actuation(pinn: AeroPlasmaPINN, bundle: dict, alpha_deg: float, power_penalty: float = 0.0):
    """
    Maximize: J(V, f, x/c) = (Cl / Cd) - power_penalty * (C_mu * 1e3)
    Uses global Differential Evolution followed by L-BFGS-B local refinement.
    """
    def objective(params):
        v_kv, freq_hz, xc = params
        xq = make_feature_matrix(
            np.array([alpha_deg]), np.array([v_kv]), np.array([freq_hz]), np.array([xc])
        )
        pred = predict_pinn(pinn, xq)[0]
        cl, cd = float(pred[0]), max(float(pred[1]), 0.015)
        ld = cl / cd
        cmu_milli = float(xq[0, 4]) * 1e3
        return -(ld - power_penalty * cmu_milli)

    de_res = differential_evolution(
        objective,
        bounds=BOUNDS,
        seed=42,
        maxiter=300,
        tol=1e-7,
        polish=False,
    )
    loc_res = minimize(
        objective,
        x0=de_res.x,
        method="L-BFGS-B",
        bounds=BOUNDS,
    )
    best_x = loc_res.x if loc_res.fun <= de_res.fun else de_res.x
    v_opt, f_opt, xc_opt = [float(val) for val in best_x]

    xq_opt = make_feature_matrix(
        np.array([alpha_deg]), np.array([v_opt]), np.array([f_opt]), np.array([xc_opt])
    )
    pinn_pred = predict_pinn(pinn, xq_opt)[0]
    gpr_mu, gpr_std = predict_gpr_with_std(bundle, xq_opt)
    mlp_pred = bundle["scaler_y"].inverse_transform(
        bundle["mlp"].predict(bundle["scaler_x"].transform(xq_opt))
    )[0]

    cl_pinn, cd_pinn = float(pinn_pred[0]), float(pinn_pred[1])
    return {
        "alpha_deg": alpha_deg,
        "V_app_kV": round(v_opt, 3),
        "freq_Hz": round(f_opt, 1),
        "xc": round(xc_opt, 4),
        "C_mu": float(xq_opt[0, 4]),
        "Cl_PINN": round(cl_pinn, 4),
        "Cd_PINN": round(cd_pinn, 5),
        "LD_PINN": round(cl_pinn / max(cd_pinn, 0.015), 3),
        "Cl_GPR": round(float(gpr_mu[0, 0]), 4),
        "Cl_GPR_95ci": round(1.96 * float(gpr_std[0, 0]), 4),
        "Cd_GPR": round(float(gpr_mu[0, 1]), 5),
        "Cl_MLP": round(float(mlp_pred[0]), 4),
    }


def plot_response_surface(pinn: AeroPlasmaPINN, bundle: dict, alpha_deg: float, opt_max: dict, opt_eff: dict):
    f_slice = opt_max["freq_Hz"]
    v_grid = np.linspace(BOUNDS[0][0], BOUNDS[0][1], 60)
    xc_grid = np.linspace(BOUNDS[2][0], BOUNDS[2][1], 60)
    VV, XX = np.meshgrid(v_grid, xc_grid)

    flat_v = VV.ravel()
    flat_xc = XX.ravel()
    flat_al = np.full_like(flat_v, alpha_deg)
    flat_f = np.full_like(flat_v, f_slice)
    xq = make_feature_matrix(flat_al, flat_v, flat_f, flat_xc)

    pinn_pred = predict_pinn(pinn, xq)
    zz_ld = (pinn_pred[:, 0] / np.maximum(pinn_pred[:, 1], 0.015)).reshape(VV.shape)
    _, gpr_std = predict_gpr_with_std(bundle, xq)
    zz_ci = (1.96 * gpr_std[:, 0]).reshape(VV.shape)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=180)

    c1 = ax1.contourf(VV, XX, zz_ld, levels=20, cmap="viridis")
    fig.colorbar(c1, ax=ax1, label=r"PINN Predicted $L/D$")
    ax1.scatter(
        opt_max["V_app_kV"], opt_max["xc"],
        color="red", marker="*", s=180, edgecolor="white", linewidth=0.9,
        label=f"Max $L/D$ ({opt_max['V_app_kV']:.1f} kV, $x/c={opt_max['xc']:.3f}$)"
    )
    ax1.scatter(
        opt_eff["V_app_kV"], opt_eff["xc"],
        color="orange", marker="D", s=70, edgecolor="black", linewidth=0.8,
        label=f"Power-Aware ({opt_eff['V_app_kV']:.1f} kV, $x/c={opt_eff['xc']:.3f}$)"
    )
    ax1.set_xlabel(r"Applied Voltage $V_{\mathrm{app}}$ (kV)")
    ax1.set_ylabel(r"Chordwise Location $x_{\mathrm{act}}/c$")
    ax1.set_title(rf"PINN $L/D$ Response Surface ($\alpha={alpha_deg:.0f}^\circ, f={f_slice:.0f}$ Hz)")
    ax1.legend(loc="lower right", fontsize=8)

    c2 = ax2.contourf(VV, XX, zz_ci, levels=20, cmap="magma")
    fig.colorbar(c2, ax=ax2, label=r"GPR $C_l$ 95% CI Half-Width ($\pm 1.96\sigma$)")
    ax2.scatter(opt_max["V_app_kV"], opt_max["xc"], color="cyan", marker="*", s=160)
    ax2.set_xlabel(r"Applied Voltage $V_{\mathrm{app}}$ (kV)")
    ax2.set_ylabel(r"Chordwise Location $x_{\mathrm{act}}/c$")
    ax2.set_title(r"Surrogate Epistemic Uncertainty (Active Learning Guide)")

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=220)
    plt.close(fig)
    print(f"Saved optimization response surface -> {OUT_PLOT}")


def main():
    if not PINN_PT.exists() or not SKLEARN_JOBLIB.exists():
        raise FileNotFoundError(
            f"Trained Phase 3 models not found in {MODEL_DIR}. "
            "Run train_phase3_pinn_surrogate.py once >= 12 Phase 2 cases complete."
        )

    pinn = AeroPlasmaPINN(hidden_dim=64)
    pinn.load_state_dict(torch.load(PINN_PT, map_location="cpu"))
    pinn.eval()
    bundle = joblib.load(SKLEARN_JOBLIB)

    schedule = {"unconstrained_max_LD": [], "power_aware": []}
    print("=== Phase 3 PINN + GPR Optimal DBD Plasma Schedule (Re = 100,000) ===")
    for al in POST_STALL_ALPHAS:
        opt_max = solve_optimal_actuation(pinn, bundle, al, power_penalty=0.0)
        opt_eff = solve_optimal_actuation(pinn, bundle, al, power_penalty=0.75)
        schedule["unconstrained_max_LD"].append(opt_max)
        schedule["power_aware"].append(opt_eff)

        print(
            f"alpha = {al:4.1f} deg | Max L/D: V={opt_max['V_app_kV']:5.2f} kV, f={opt_max['freq_Hz']:6.1f} Hz, "
            f"x/c={opt_max['xc']:.3f} -> Cl={opt_max['Cl_PINN']:.3f}, Cd={opt_max['Cd_PINN']:.4f}, L/D={opt_max['LD_PINN']:.2f} "
            f"(GPR Cl={opt_max['Cl_GPR']:.3f} +/- {opt_max['Cl_GPR_95ci']:.3f})"
        )
        if al == 16.0:
            plot_response_surface(pinn, bundle, al, opt_max, opt_eff)

    with open(OUT_JSON, "w") as f:
        json.dump(schedule, f, indent=2)
    print(f"Saved optimal actuation schedule -> {OUT_JSON}")


if __name__ == "__main__":
    main()
