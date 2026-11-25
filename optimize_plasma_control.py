import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.optimize import differential_evolution, minimize

# ==============================================================================
# Surrogate-Based DBD Plasma Actuator Optimization at Fixed Angle of Attack
# ==============================================================================
MODEL_PATH = Path("surrogate_models/phase2_surrogates.joblib")
OUT_PLOT = Path("surrogate_models/optimal_plasma_surface_a14.png")

TARGET_ALPHA_DEG = 14.0
V_BREAKDOWN_KV = 3.0

# Search bounds matching Phase 2 parameter space:
# (V_app_kV, freq_Hz, xc)
BOUNDS = [
    (6.0, 12.0),       # Applied voltage [kV]
    (1000.0, 3000.0),  # AC carrier frequency [Hz]
    (0.03, 0.10),      # Chordwise actuator location x/c [-]
]


def make_feature_vector(alpha_deg: float, v_kv: float, freq_hz: float, xc: float) -> np.ndarray:
    v_eff = max(0.0, v_kv - V_BREAKDOWN_KV)
    actuation_index = (v_eff / 10.0) * (freq_hz / 2000.0)
    return np.array([[alpha_deg, v_eff, freq_hz, xc, actuation_index]], dtype=float)


def predict_gpr_with_std(gpr_pipe, X_query: np.ndarray):
    X_scaled = gpr_pipe.named_steps["scaler"].transform(X_query)
    mu, std = gpr_pipe.named_steps["model"].predict(X_scaled, return_std=True)
    return float(mu[0]), float(std[0])


def solve_optimal_actuation(bundle: dict, alpha_deg: float, power_penalty: float = 0.0):
    """
    Maximize: J(V, f, x/c) = L/D(alpha, V, f, x/c) - power_penalty * actuation_index
    Returns optimal parameters, GPR predictions + 95% CI, and MLP cross-check.
    """
    gpr_ld = bundle["gpr"]["LD_mean"]
    gpr_cl = bundle["gpr"]["Cl_mean"]
    gpr_cd = bundle["gpr"]["Cd_mean"]
    mlp_ld = bundle["mlp"]["LD_mean"]

    def objective(params):
        v_kv, freq_hz, xc = params
        xq = make_feature_vector(alpha_deg, v_kv, freq_hz, xc)
        ld_mu, _ = predict_gpr_with_std(gpr_ld, xq)
        act_idx = xq[0, 4]
        return -(ld_mu - power_penalty * act_idx)

    # 1. Global search via Differential Evolution
    de_res = differential_evolution(
        objective,
        bounds=BOUNDS,
        seed=42,
        maxiter=300,
        tol=1e-7,
        polish=False,
    )

    # 2. Local gradient-based refinement via L-BFGS-B
    loc_res = minimize(
        objective,
        x0=de_res.x,
        method="L-BFGS-B",
        bounds=BOUNDS,
    )
    best_x = loc_res.x if loc_res.fun <= de_res.fun else de_res.x
    v_opt, f_opt, xc_opt = [float(val) for val in best_x]

    xq_opt = make_feature_vector(alpha_deg, v_opt, f_opt, xc_opt)
    ld_mu, ld_std = predict_gpr_with_std(gpr_ld, xq_opt)
    cl_mu, cl_std = predict_gpr_with_std(gpr_cl, xq_opt)
    cd_mu, cd_std = predict_gpr_with_std(gpr_cd, xq_opt)
    ld_mlp = float(mlp_ld.predict(xq_opt)[0])

    return {
        "V_app_kV": v_opt,
        "freq_Hz": f_opt,
        "xc": xc_opt,
        "actuation_index": float(xq_opt[0, 4]),
        "LD_gpr": ld_mu,
        "LD_95ci": 1.96 * ld_std,
        "LD_mlp": ld_mlp,
        "Cl_gpr": cl_mu,
        "Cl_95ci": 1.96 * cl_std,
        "Cd_gpr": cd_mu,
        "Cd_95ci": 1.96 * cd_std,
    }


def plot_response_surface(bundle: dict, alpha_deg: float, opt_unconstrained: dict, opt_penalized: dict):
    gpr_ld = bundle["gpr"]["LD_mean"]
    f_slice = opt_unconstrained["freq_Hz"]

    v_grid = np.linspace(BOUNDS[0][0], BOUNDS[0][1], 60)
    xc_grid = np.linspace(BOUNDS[2][0], BOUNDS[2][1], 60)
    VV, XX = np.meshgrid(v_grid, xc_grid)
    ZZ_mu = np.zeros_like(VV)
    ZZ_std = np.zeros_like(VV)

    for i in range(VV.shape[0]):
        for j in range(VV.shape[1]):
            xq = make_feature_vector(alpha_deg, VV[i, j], f_slice, XX[i, j])
            mu, std = predict_gpr_with_std(gpr_ld, xq)
            ZZ_mu[i, j] = mu
            ZZ_std[i, j] = 1.96 * std

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=180)

    c1 = ax1.contourf(VV, XX, ZZ_mu, levels=20, cmap="viridis")
    fig.colorbar(c1, ax=ax1, label=r"Predicted $L/D$")
    ax1.scatter(
        opt_unconstrained["V_app_kV"], opt_unconstrained["xc"],
        color="red", marker="*", s=180, edgecolor="white", linewidth=0.9,
        label=f"Max $L/D$ ({opt_unconstrained['V_app_kV']:.2f} kV, $x/c={opt_unconstrained['xc']:.3f}$)"
    )
    ax1.scatter(
        opt_penalized["V_app_kV"], opt_penalized["xc"],
        color="orange", marker="D", s=70, edgecolor="black", linewidth=0.8,
        label=f"Power-Aware ({opt_penalized['V_app_kV']:.2f} kV, $x/c={opt_penalized['xc']:.3f}$)"
    )
    ax1.set_xlabel(r"Applied Voltage $V_{\mathrm{app}}$ (kV)")
    ax1.set_ylabel(r"Chordwise Location $x_{\mathrm{act}}/c$")
    ax1.set_title(rf"GPR $L/D$ Response Surface ($\alpha={alpha_deg:.0f}^\circ, f={f_slice:.0f}$ Hz)")
    ax1.legend(loc="lower right", fontsize=8)

    c2 = ax2.contourf(VV, XX, ZZ_std, levels=20, cmap="magma")
    fig.colorbar(c2, ax=ax2, label=r"95% Confidence Half-Width ($\pm 1.96\sigma$)")
    ax2.scatter(opt_unconstrained["V_app_kV"], opt_unconstrained["xc"], color="cyan", marker="*", s=160)
    ax2.set_xlabel(r"Applied Voltage $V_{\mathrm{app}}$ (kV)")
    ax2.set_ylabel(r"Chordwise Location $x_{\mathrm{act}}/c$")
    ax2.set_title(r"Surrogate Epistemic Uncertainty (Active Learning Guide)")

    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=220)
    print(f"Saved optimization response surface: {OUT_PLOT}")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}. Run train_phase2_surrogate.py first.")

    bundle = joblib.load(MODEL_PATH)

    opt_max = solve_optimal_actuation(bundle, TARGET_ALPHA_DEG, power_penalty=0.0)
    opt_eff = solve_optimal_actuation(bundle, TARGET_ALPHA_DEG, power_penalty=1.5)

    print(f"=== Optimal DBD Plasma Control at alpha = {TARGET_ALPHA_DEG:.1f} deg ===")
    for label, res in [
        ("1. Unconstrained Max L/D", opt_max),
        ("2. Power-Penalized Efficiency (lambda=1.5)", opt_eff),
    ]:
        print(f"\n{label}:")
        print(f"  Optimal Controls -> V_app = {res['V_app_kV']:.3f} kV | freq = {res['freq_Hz']:.1f} Hz | x/c = {res['xc']:.4f}")
        print(f"  Actuation Index  -> {res['actuation_index']:.3f}")
        print(f"  Predicted L/D    -> {res['LD_gpr']:.3f} +/- {res['LD_95ci']:.3f} (GPR 95% CI) | {res['LD_mlp']:.3f} (MLP)")
        print(f"  Predicted Cl     -> {res['Cl_gpr']:.4f} +/- {res['Cl_95ci']:.4f}")
        print(f"  Predicted Cd     -> {res['Cd_gpr']:.5f} +/- {res['Cd_95ci']:.5f}")

    plot_response_surface(bundle, TARGET_ALPHA_DEG, opt_max, opt_eff)


if __name__ == "__main__":
    main()
