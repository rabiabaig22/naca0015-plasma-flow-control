import csv
import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

DATA_CSV = Path("results/phase2_re100k_ml_dataset.csv")
OUT_DIR = Path("results/phase3_surrogate_models")

# Shyy / Jayaraman physical constants (matching OpenFOAM system/fvOptions)
RHO = 1.225
U_INF = 15.0
CHORD = 0.10
D_GAP = 0.002
E_BREAK = 3.0e6
V_BREAK_KV = 3.0
B_LEN = 0.005
A_HGT = 0.0015
E_CHARGE = 1.602e-19
N_CHARGE = 1.0e17
Q_DYN = 0.5 * RHO * (U_INF ** 2)

FEATURE_COLS = ["alpha_deg", "V_app_kV", "freq_Hz", "xc", "C_mu"]
TARGET_COLS = ["Cl", "Cd"]


def compute_shyy_cmu_np(v_kv: np.ndarray, freq_hz: np.ndarray) -> np.ndarray:
    """Vectorized Shyy momentum coefficient C_mu matching OpenFOAM fvOptions."""
    v_app = np.maximum(v_kv, 0.0) * 1000.0
    e0 = v_app / D_GAP
    active = (e0 > E_BREAK) & (freq_hz > 0.0)
    c_mu = np.zeros_like(v_kv, dtype=float)
    ratio = np.where(active, E_BREAK / np.maximum(e0, 1.0), 1.0)
    alpha_coll = freq_hz / 2000.0
    integral_e = (1.0 / 6.0) * A_HGT * B_LEN * e0 * ((1.0 - ratio) ** 2) * (1.0 + 2.0 * ratio)
    f_span = alpha_coll * E_CHARGE * N_CHARGE * integral_e
    c_mu[active] = f_span[active] / (Q_DYN * CHORD)
    return c_mu


def compute_shyy_cmu_torch(v_kv: torch.Tensor, freq_hz: torch.Tensor) -> torch.Tensor:
    """Differentiable Shyy momentum coefficient C_mu in PyTorch."""
    v_app = torch.clamp(v_kv, min=0.0) * 1000.0
    e0 = v_app / D_GAP
    e0_safe = torch.clamp(e0, min=E_BREAK + 1e-3)
    ratio = E_BREAK / e0_safe
    alpha_coll = torch.clamp(freq_hz, min=0.0) / 2000.0
    integral_e = (1.0 / 6.0) * A_HGT * B_LEN * e0_safe * ((1.0 - ratio) ** 2) * (1.0 + 2.0 * ratio)
    f_span = alpha_coll * E_CHARGE * N_CHARGE * integral_e
    c_mu = f_span / (Q_DYN * CHORD)
    mask = ((e0 > E_BREAK) & (freq_hz > 0.0)).to(v_kv.dtype)
    return c_mu * mask


class AeroPlasmaPINN(nn.Module):
    """
    Physics-Informed Neural Network for NACA 0015 DBD Plasma Flow Control.
    Decomposes output into:
      [Cl, Cd] = BaseNet(alpha) + ReLU(V_app - V_break) * DeltaNet(alpha, V_app, freq, xc, C_mu)
    guaranteeing exact recovery of the unactuated baseline below breakdown voltage (3.0 kV).
    """

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.base_net = nn.Sequential(
            nn.Linear(1, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
        )
        self.delta_net = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x_raw: torch.Tensor):
        # x_raw columns: [alpha_deg, V_app_kV, freq_Hz, xc, C_mu]
        alpha = x_raw[:, 0:1]
        v_kv = x_raw[:, 1:2]
        freq = x_raw[:, 2:3]
        xc = x_raw[:, 3:4]
        c_mu = x_raw[:, 4:5]

        # Normalize inputs smoothly inside the graph so autograd wrt physical inputs is clean
        alpha_n = (alpha - 15.0) / 5.0
        v_n = (v_kv - 9.0) / 6.0
        f_n = (freq - 2000.0) / 1000.0
        xc_n = (xc - 0.06) / 0.04
        cmu_n = c_mu / 0.005

        base_pred = self.base_net(alpha_n)
        delta_raw = self.delta_net(torch.cat([alpha_n, v_n, f_n, xc_n, cmu_n], dim=1))

        # Physical breakdown gate: zero plasma actuation for V_app <= 3.0 kV
        gate = torch.relu(v_kv - V_BREAK_KV) / 10.0
        delta_pred = gate * delta_raw
        total_pred = base_pred + delta_pred
        return total_pred, base_pred, delta_pred


def pinn_physics_loss(model: AeroPlasmaPINN, x_colloc: torch.Tensor):
    """
    Evaluate aerodynamic & plasma physics residuals on collocation points:
      1. Sub-breakdown zero-actuation residual (V_app <= 3.0 kV -> dCl = dCd = 0)
      2. Post-stall lift-enhancement monotonicity (alpha >= 12 deg, V > 3 kV -> d(Cl)/d(V) >= 0)
      3. Positive drag & induced-drag convexity consistency (Cd > 0.015)
    """
    x_req = x_colloc.clone().detach().requires_grad_(True)
    total_pred, _, delta_pred = model(x_req)
    cl_pred = total_pred[:, 0:1]
    cd_pred = total_pred[:, 1:2]

    # 1. Sub-breakdown penalty (explicit check on V <= 3.0 kV collocation slice)
    sub_mask = (x_req[:, 1:2] <= V_BREAK_KV).to(x_req.dtype)
    loss_breakdown = torch.mean(sub_mask * (delta_pred ** 2))

    # 2. Monotonicity: d(Cl)/d(V_app) >= 0 for post-stall active plasma (alpha >= 12, V > 3.2 kV)
    dcl_dx = torch.autograd.grad(
        outputs=cl_pred.sum(),
        inputs=x_req,
        create_graph=True,
    )[0]
    dcl_dv = dcl_dx[:, 1:2]
    active_post_stall = ((x_req[:, 0:1] >= 12.0) & (x_req[:, 1:2] > V_BREAK_KV + 0.2)).to(x_req.dtype)
    loss_monotonic = torch.mean(active_post_stall * (torch.relu(-dcl_dv) ** 2))

    # 3. Physical drag floor & induced-drag lower bound (Cd >= 0.015)
    loss_drag = torch.mean(torch.relu(0.015 - cd_pred) ** 2)

    return loss_breakdown, loss_monotonic, loss_drag


def sample_collocation_points(n_points: int = 512, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    alpha = rng.uniform(10.0, 20.0, size=n_points)
    # Mix sub-breakdown (0..3 kV) and active plasma (3..15 kV)
    n_sub = n_points // 5
    v_sub = rng.uniform(0.0, V_BREAK_KV, size=n_sub)
    v_act = rng.uniform(V_BREAK_KV, 15.0, size=n_points - n_sub)
    v_kv = np.concatenate([v_sub, v_act])
    rng.shuffle(v_kv)
    freq = rng.uniform(1000.0, 3000.0, size=n_points)
    xc = rng.uniform(0.03, 0.10, size=n_points)
    c_mu = compute_shyy_cmu_np(v_kv, freq)
    pts = np.column_stack([alpha, v_kv, freq, xc, c_mu]).astype(np.float32)
    return torch.tensor(pts)


def train_pinn_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 2500,
    lr: float = 2e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    model = AeroPlasmaPINN(hidden_dim=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    x_colloc = sample_collocation_points(n_points=512, seed=seed)

    # Weight Cd loss higher so O(0.02..0.25) Cd has equal gradient scale to O(1.0) Cl
    target_weights = torch.tensor([[1.0, 25.0]], dtype=torch.float32)

    model.train()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred, _, _ = model(x_t)
        loss_data = torch.mean(target_weights * ((pred - y_t) ** 2))
        l_bc, l_mono, l_drag = pinn_physics_loss(model, x_colloc)
        loss = loss_data + 2.0 * l_bc + 0.5 * l_mono + 5.0 * l_drag
        loss.backward()
        optimizer.step()
        scheduler.step()

    model.eval()
    return model


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "Cl_RMSE": float(np.sqrt(mean_squared_error(y_true[:, 0], y_pred[:, 0]))),
        "Cl_MAE": float(mean_absolute_error(y_true[:, 0], y_pred[:, 0])),
        "Cl_R2": float(r2_score(y_true[:, 0], y_pred[:, 0])),
        "Cd_RMSE": float(np.sqrt(mean_squared_error(y_true[:, 1], y_pred[:, 1]))),
        "Cd_MAE": float(mean_absolute_error(y_true[:, 1], y_pred[:, 1])),
        "Cd_R2": float(r2_score(y_true[:, 1], y_pred[:, 1])),
    }


def generate_response_surface_plots(pinn_model: AeroPlasmaPINN, df: pd.DataFrame, out_dir: Path):
    """Plot PINN predicted Cl(alpha, V_app) and optimal actuator location response."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: Cl vs AoA across applied voltages (f = 2000 Hz, x/c = 0.05)
    alphas = np.linspace(10.0, 20.0, 60)
    for v_kv, style in [(0.0, "k--"), (7.0, "-"), (11.0, "-"), (15.0, "-")]:
        freq = np.full_like(alphas, 2000.0 if v_kv > 0 else 0.0)
        xc = np.full_like(alphas, 0.05)
        v_arr = np.full_like(alphas, v_kv)
        cmu = compute_shyy_cmu_np(v_arr, freq)
        inp = torch.tensor(np.column_stack([alphas, v_arr, freq, xc, cmu]), dtype=torch.float32)
        with torch.no_grad():
            pred, _, _ = pinn_model(inp)
        pred_np = pred.numpy()
        label = "Unactuated Baseline (0 kV)" if v_kv == 0 else f"PINN Plasma V = {int(v_kv)} kV"
        axes[0].plot(alphas, pred_np[:, 0], style, linewidth=2, label=label)

    # Overlay actual CFD points at x/c = 0.05, f = 2000 Hz
    sub = df[(np.isclose(df["xc"], 0.05)) & ((df["V_app_kV"] == 0) | (np.isclose(df["freq_Hz"], 2000.0)))]
    if not sub.empty:
        axes[0].scatter(sub["alpha_deg"], sub["Cl"], c="crimson", s=28, zorder=5, label="OpenFOAM CFD")

    axes[0].set_title("PINN Lift Polar Recovery (x/c = 0.05, f = 2 kHz)")
    axes[0].set_xlabel("Angle of Attack alpha [deg]")
    axes[0].set_ylabel("Lift Coefficient Cl [-]")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Right panel: Lift gain dCl vs Momentum Coefficient C_mu at alpha = 16 deg
    v_grid = np.linspace(3.0, 15.0, 60)
    for xc_val in [0.03, 0.05, 0.10]:
        al_arr = np.full_like(v_grid, 16.0)
        f_arr = np.full_like(v_grid, 2000.0)
        xc_arr = np.full_like(v_grid, xc_val)
        cmu_arr = compute_shyy_cmu_np(v_grid, f_arr)
        inp = torch.tensor(np.column_stack([al_arr, v_grid, f_arr, xc_arr, cmu_arr]), dtype=torch.float32)
        with torch.no_grad():
            _, _, delta = pinn_model(inp)
        axes[1].plot(cmu_arr * 1e3, delta.numpy()[:, 0], linewidth=2, label=f"x/c = {xc_val:.2f}")

    axes[1].set_title("PINN Lift Gain dCl vs. Momentum Coeff C_mu (alpha = 16 deg)")
    axes[1].set_xlabel("Momentum Coefficient C_mu [x 10^-3]")
    axes[1].set_ylabel("Lift Increment dCl [-]")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plot_path = out_dir / "phase3_pinn_surrogate_response.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved response curves -> {plot_path}")


def main():
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_CSV}. Run extract_phase2_re100k_dataset.py first.")

    df = pd.read_csv(DATA_CSV)
    # Train on all completed CFD runs (or all available rows if sweep is partially complete)
    done_df = df[df["completed"] == 1].copy()
    if len(done_df) >= 12:
        df_use = done_df
        print(f"Using {len(df_use)} completed (DONE) CFD runs from {DATA_CSV}")
    else:
        df_use = df.copy()
        print(f"Only {len(done_df)} DONE runs so far; using all {len(df_use)} extracted rows.")

    if len(df_use) < 8:
        raise ValueError(f"Need at least 8 CFD cases to run cross-validation (found {len(df_use)}).")

    X = df_use[FEATURE_COLS].to_numpy(dtype=float)
    y = df_use[TARGET_COLS].to_numpy(dtype=float)

    n_splits = min(5, len(df_use))
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    oof_gpr = np.zeros_like(y)
    oof_mlp = np.zeros_like(y)
    oof_pinn = np.zeros_like(y)

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        scaler_x = StandardScaler().fit(X_tr)
        scaler_y = StandardScaler().fit(y_tr)
        X_tr_s = scaler_x.transform(X_tr)
        X_va_s = scaler_x.transform(X_va)
        y_tr_s = scaler_y.transform(y_tr)

        # 1. Gaussian Process Regressor (Matern 5/2 + WhiteKernel)
        kernel = ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5) + WhiteKernel(noise_level=1e-4)
        gpr = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, random_state=42 + fold)
        gpr.fit(X_tr_s, y_tr_s)
        oof_gpr[va_idx] = scaler_y.inverse_transform(gpr.predict(X_va_s))

        # 2. Standard Scikit-Learn MLP Regressor
        mlp = MLPRegressor(
            hidden_layer_sizes=(64, 64),
            activation="tanh",
            solver="lbfgs",
            alpha=1e-3,
            max_iter=2000,
            random_state=42 + fold,
        )
        mlp.fit(X_tr_s, y_tr_s)
        oof_mlp[va_idx] = scaler_y.inverse_transform(mlp.predict(X_va_s))

        # 3. PyTorch AeroPlasmaPINN
        pinn = train_pinn_fold(X_tr, y_tr, epochs=2200, lr=2e-3, seed=42 + fold)
        with torch.no_grad():
            pred_va, _, _ = pinn(torch.tensor(X_va, dtype=torch.float32))
        oof_pinn[va_idx] = pred_va.numpy()

    metrics_summary = {
        "n_samples": int(len(df_use)),
        "cv_folds": int(n_splits),
        "GPR_Matern52": eval_metrics(y, oof_gpr),
        "Sklearn_MLP": eval_metrics(y, oof_mlp),
        "PyTorch_AeroPlasmaPINN": eval_metrics(y, oof_pinn),
    }

    print("\n=== Phase 3 Cross-Validated Surrogate & PINN Benchmark ===")
    print(f"{'Model':<24} | {'Cl RMSE':>8} | {'Cl R2':>7} | {'Cd RMSE':>9} | {'Cd R2':>7}")
    print("-" * 66)
    for mname in ("GPR_Matern52", "Sklearn_MLP", "PyTorch_AeroPlasmaPINN"):
        m = metrics_summary[mname]
        print(
            f"{mname:<24} | {m['Cl_RMSE']:8.4f} | {m['Cl_R2']:7.4f} | "
            f"{m['Cd_RMSE']:9.5f} | {m['Cd_R2']:7.4f}"
        )

    # Fit final production models on 100% of dataset & save artifacts
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scaler_x_full = StandardScaler().fit(X)
    scaler_y_full = StandardScaler().fit(y)

    gpr_full = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5) + WhiteKernel(1e-4),
        n_restarts_optimizer=8,
        random_state=42,
    ).fit(scaler_x_full.transform(X), scaler_y_full.transform(y))

    mlp_full = MLPRegressor(
        hidden_layer_sizes=(64, 64),
        activation="tanh",
        solver="lbfgs",
        alpha=1e-3,
        max_iter=2500,
        random_state=42,
    ).fit(scaler_x_full.transform(X), scaler_y_full.transform(y))

    pinn_full = train_pinn_fold(X, y, epochs=3000, lr=2e-3, seed=42)

    joblib.dump({"gpr": gpr_full, "mlp": mlp_full, "scaler_x": scaler_x_full, "scaler_y": scaler_y_full}, OUT_DIR / "sklearn_surrogates.joblib")
    torch.save(pinn_full.state_dict(), OUT_DIR / "aero_plasma_pinn.pt")
    with open(OUT_DIR / "phase3_cv_metrics.json", "w") as f:
        json.dump(metrics_summary, f, indent=2)

    generate_response_surface_plots(pinn_full, df_use, OUT_DIR)
    print(f"\nSaved all Phase 3 models & metrics -> {OUT_DIR}/")


if __name__ == "__main__":
    main()
