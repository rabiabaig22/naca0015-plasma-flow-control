import csv
import joblib
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# Phase 2 Aerodynamic Surrogate Model Training & 5-Fold Cross-Validation
# Inputs:  [alpha_deg, V_eff_kV, freq_Hz, xc, actuation_index]
# Targets: [Cl_mean, Cd_mean, LD_mean]
# ==============================================================================
DATASET_PATH = Path("phase2_ml_dataset.csv")
MODEL_OUT_DIR = Path("surrogate_models")

FEATURE_COLS = ["alpha_deg", "V_eff_kV", "freq_Hz", "xc", "actuation_index"]
TARGET_COLS = ["Cl_mean", "Cd_mean", "LD_mean"]
VALID_STATUSES = {"COMPLETE", "CONVERGED_NO_FLAG"}


def load_clean_dataset(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}. Run extract_phase2_dataset.py first.")

    X_rows, Y_rows, case_names = [], [], []
    with open(csv_path, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("status") not in VALID_STATUSES:
                continue
            try:
                x_vals = [float(row[c]) for c in FEATURE_COLS]
                y_vals = [float(row[c]) for c in TARGET_COLS]
            except (ValueError, KeyError):
                continue
            X_rows.append(x_vals)
            Y_rows.append(y_vals)
            case_names.append(row["case_name"])

    if len(X_rows) < 6:
        raise ValueError(
            f"Only {len(X_rows)} completed rows found in {csv_path}. "
            "Need at least 6 completed cases for 5-fold cross-validation."
        )

    return np.array(X_rows, dtype=float), np.array(Y_rows, dtype=float), case_names


def build_gpr(n_features: int):
    # Anisotropic Matern-5/2 kernel captures smooth non-linear stall & actuator response
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.ones(n_features), length_scale_bounds=(1e-2, 1e2), nu=2.5)
        + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-7, 1e-1))
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=10,
            normalize_y=True,
            random_state=42,
        )),
    ])


def build_mlp():
    # Compact L-BFGS MLP works reliably on small-to-medium CFD tabular datasets (36-108 runs)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="tanh",
            solver="lbfgs",
            alpha=1e-2,
            max_iter=2000,
            random_state=42,
        )),
    ])


def evaluate_cv(X: np.ndarray, Y: np.ndarray, n_splits: int = 5):
    n_samples, n_features = X.shape
    k = min(n_splits, n_samples)
    kf = KFold(n_splits=k, shuffle=True, random_state=42)

    results = {}
    for model_name, builder in [
        ("GPR (Matern-5/2)", lambda: build_gpr(n_features)),
        ("MLP (32-16 tanh)", build_mlp),
    ]:
        oof_pred = np.zeros_like(Y)
        oof_std = np.full_like(Y, np.nan)

        for train_idx, val_idx in kf.split(X):
            X_tr, X_va = X[train_idx], X[val_idx]
            for t_idx in range(Y.shape[1]):
                pipe = builder()
                pipe.fit(X_tr, Y[train_idx, t_idx])
                if model_name.startswith("GPR"):
                    X_va_scaled = pipe.named_steps["scaler"].transform(X_va)
                    mu, sigma = pipe.named_steps["model"].predict(X_va_scaled, return_std=True)
                    oof_pred[val_idx, t_idx] = mu
                    oof_std[val_idx, t_idx] = sigma
                else:
                    oof_pred[val_idx, t_idx] = pipe.predict(X_va)

        metrics = {}
        for t_idx, col in enumerate(TARGET_COLS):
            y_true = Y[:, t_idx]
            y_hat = oof_pred[:, t_idx]
            rmse = float(np.sqrt(mean_squared_error(y_true, y_hat)))
            mae = float(mean_absolute_error(y_true, y_hat))
            r2 = float(r2_score(y_true, y_hat))
            metrics[col] = {"RMSE": rmse, "MAE": mae, "R2": r2}

        results[model_name] = {
            "oof_pred": oof_pred,
            "oof_std": oof_std,
            "metrics": metrics,
        }

    return results


def plot_parity(Y: np.ndarray, results: dict, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), dpi=180)
    labels = [r"$C_L$", r"$C_D$", r"$L/D$"]

    for i, (ax, col, lbl) in enumerate(zip(axes, TARGET_COLS, labels)):
        y_true = Y[:, i]
        lo, hi = float(np.min(y_true)), float(np.max(y_true))
        pad = 0.08 * max(hi - lo, 1e-4)
        lims = [lo - pad, hi + pad]

        ax.plot(lims, lims, "k--", linewidth=1.2, label="Ideal (1:1)")

        gpr_pred = results["GPR (Matern-5/2)"]["oof_pred"][:, i]
        gpr_std = results["GPR (Matern-5/2)"]["oof_std"][:, i]
        gpr_r2 = results["GPR (Matern-5/2)"]["metrics"][col]["R2"]
        ax.errorbar(
            y_true, gpr_pred, yerr=1.96 * gpr_std,
            fmt="o", color="#1f77b4", markersize=5.5, capsize=3, alpha=0.85,
            label=f"GPR ($R^2={gpr_r2:.3f}$)"
        )

        mlp_pred = results["MLP (32-16 tanh)"]["oof_pred"][:, i]
        mlp_r2 = results["MLP (32-16 tanh)"]["metrics"][col]["R2"]
        ax.scatter(
            y_true, mlp_pred, marker="^", color="#ff7f0e", s=36, alpha=0.85,
            label=f"MLP ($R^2={mlp_r2:.3f}$)"
        )

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel(f"OpenFOAM URANS {lbl}")
        ax.set_ylabel(f"CV Predicted {lbl}")
        ax.set_title(f"{lbl} Out-of-Fold Parity")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    print(f"Saved parity plot: {out_path}")


def main():
    X, Y, _ = load_clean_dataset(DATASET_PATH)
    print(f"Loaded {len(X)} completed CFD samples | Features: {FEATURE_COLS}")

    results = evaluate_cv(X, Y, n_splits=5)

    print("\n=== 5-Fold Out-of-Fold Cross-Validation Results ===")
    for model_name, res in results.items():
        print(f"\nModel: {model_name}")
        for col in TARGET_COLS:
            m = res["metrics"][col]
            print(f"  {col:<8} -> RMSE: {m['RMSE']:.5f} | MAE: {m['MAE']:.5f} | R2: {m['R2']:.4f}")

    # Fit final full-dataset models and persist artifacts for rapid optimization / inference
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_models = {"gpr": {}, "mlp": {}, "features": FEATURE_COLS}
    for t_idx, col in enumerate(TARGET_COLS):
        gpr_pipe = build_gpr(X.shape[1]).fit(X, Y[:, t_idx])
        mlp_pipe = build_mlp().fit(X, Y[:, t_idx])
        full_models["gpr"][col] = gpr_pipe
        full_models["mlp"][col] = mlp_pipe

    artifact_path = MODEL_OUT_DIR / "phase2_surrogates.joblib"
    joblib.dump(full_models, artifact_path)
    print(f"\nSaved trained surrogate bundle: {artifact_path}")

    plot_parity(Y, results, MODEL_OUT_DIR / "surrogate_cv_parity.png")


if __name__ == "__main__":
    main()
