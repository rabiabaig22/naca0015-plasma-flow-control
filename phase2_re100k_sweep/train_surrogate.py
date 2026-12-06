from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_COLS = [
    "alpha_deg",
    "is_actuated",
    "V_eff_kV",
    "freq_Hz",
    "xc",
    "tangent_angle_deg",
]
TARGET_COLS = ["mean_cl", "mean_cd", "cl_cd_ratio"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(csv_path: Path, allow_running: bool = False) -> tuple[list[str], np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    case_names: list[str] = []
    x_rows: list[list[float]] = []
    y_rows: list[list[float]] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not allow_running and str(row.get("is_done", "0")).strip() != "1":
                continue

            # Fallback to parsed columns if manifest columns are blank
            mapped = {
                "alpha_deg": row.get("alpha_deg") or row.get("aoa_deg") or "",
                "is_actuated": row.get("is_actuated") or "0",
                "V_eff_kV": row.get("V_eff_kV") or row.get("V_app_kV") or row.get("voltage_kv") or "0",
                "freq_Hz": row.get("freq_Hz") or (
                    str(float(row["freq_khz"]) * 1000.0) if row.get("freq_khz") not in (None, "") else "0"
                ),
                "xc": row.get("xc") or row.get("x_loc_chord") or "0.05",
                "tangent_angle_deg": row.get("tangent_angle_deg") or "0.0",
            }

            try:
                feats = [float(mapped[c]) for c in FEATURE_COLS]
                targs = [float(row[c]) for c in TARGET_COLS]
            except (ValueError, KeyError, TypeError):
                continue

            if any(math.isnan(v) or math.isinf(v) for v in feats + targs):
                continue

            case_names.append(row.get("case_name", f"case_{len(case_names)}"))
            x_rows.append(feats)
            y_rows.append(targs)

    if not x_rows:
        raise ValueError(
            "No valid training rows found. Run completed cases first or pass --allow-running to test on in-progress runs."
        )

    return case_names, np.asarray(x_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.float32)


class StandardScaler:
    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale_ = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return (x - self.mean_) / self.scale_

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.scale_ is not None
        return z * self.scale_ + self.mean_

    def state_dict(self) -> dict[str, list[float]]:
        assert self.mean_ is not None and self.scale_ is not None
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}


class HeteroscedasticMLP(nn.Module):
    """Predicts normalized target mean and log-variance for Gaussian NLL training."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim * 2),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.net(x)
        mean = raw[:, : self.out_dim]
        log_var = torch.clamp(raw[:, self.out_dim :], min=-10.0, max=4.0)
        return mean, log_var


def gaussian_nll(mean: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-log_var)
    return 0.5 * torch.mean(log_var + (target - mean) ** 2 * inv_var)


def train_single_member(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    hidden_dim: int,
    device: torch.device,
) -> HeteroscedasticMLP:
    set_seed(seed)
    model = HeteroscedasticMLP(x_train.shape[1], y_train.shape[1], hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    batch_size = min(16, len(ds))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            mean, log_var = model(bx)
            loss = gaussian_nll(mean, log_var, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


@torch.no_grad()
def predict_ensemble(
    models: list[HeteroscedasticMLP],
    x_raw: np.ndarray,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    device: torch.device,
) -> dict[str, np.ndarray]:
    x_norm = torch.from_numpy(x_scaler.transform(x_raw).astype(np.float32)).to(device)
    y_scale = y_scaler.scale_
    assert y_scale is not None

    member_means: list[np.ndarray] = []
    member_vars: list[np.ndarray] = []

    for model in models:
        m_norm, lv_norm = model(x_norm)
        m_phys = y_scaler.inverse_transform(m_norm.cpu().numpy())
        v_phys = np.exp(lv_norm.cpu().numpy()) * (y_scale ** 2)
        member_means.append(m_phys)
        member_vars.append(v_phys)

    means_arr = np.stack(member_means, axis=0)  # [M, N, D]
    vars_arr = np.stack(member_vars, axis=0)    # [M, N, D]

    pred_mean = means_arr.mean(axis=0)
    aleatoric_var = vars_arr.mean(axis=0)
    epistemic_var = means_arr.var(axis=0)
    total_std = np.sqrt(np.maximum(1e-12, aleatoric_var + epistemic_var))

    return {
        "mean": pred_mean,
        "aleatoric_std": np.sqrt(np.maximum(1e-12, aleatoric_var)),
        "epistemic_std": np.sqrt(np.maximum(1e-12, epistemic_var)),
        "total_std": total_std,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train heteroscedastic ensemble surrogate on Phase 2 CFD dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path.home() / "OpenFOAM/naca0015-baseline/phase2_re100k_sweep/phase2_modeling_dataset.csv",
        help="Path to phase2_modeling_dataset.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "OpenFOAM/naca0015-baseline/phase2_re100k_sweep/surrogate_artifacts",
        help="Directory to save ensemble checkpoints, scalers, and metrics.",
    )
    parser.add_argument("--ensemble-size", type=int, default=5, help="Number of ensemble members.")
    parser.add_argument("--epochs", type=int, default=600, help="Training epochs per member.")
    parser.add_argument("--lr", type=float, default=3e-3, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden layer width.")
    parser.add_argument("--val-frac", type=float, default=0.2, help="Validation split fraction when N >= 8.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument(
        "--allow-running",
        action="store_true",
        help="Include in-progress cases (is_done=0) for pipeline smoke-testing.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case_names, x_all, y_all = load_dataset(args.csv, allow_running=args.allow_running)
    n_total = len(case_names)
    print(f"Loaded {n_total} cases on device={device}")

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(n_total)

    if n_total >= 8 and args.val_frac > 0.0:
        n_val = max(2, int(round(n_total * args.val_frac)))
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
    else:
        train_idx = indices
        val_idx = indices
        print(f"Small-sample mode (N={n_total}): fitting on all available rows for smoke-test/initial surrogate.")

    x_scaler = StandardScaler().fit(x_all[train_idx])
    y_scaler = StandardScaler().fit(y_all[train_idx])

    x_train_norm = x_scaler.transform(x_all[train_idx]).astype(np.float32)
    y_train_norm = y_scaler.transform(y_all[train_idx]).astype(np.float32)

    models = [
        train_single_member(
            x_train=x_train_norm,
            y_train=y_train_norm,
            seed=args.seed + m * 101,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            hidden_dim=args.hidden_dim,
            device=device,
        )
        for m in range(args.ensemble_size)
    ]

    val_preds = predict_ensemble(models, x_all[val_idx], x_scaler, y_scaler, device)
    y_val = y_all[val_idx]
    abs_err = np.abs(y_val - val_preds["mean"])
    rmse = np.sqrt(np.mean((y_val - val_preds["mean"]) ** 2, axis=0))
    mae = np.mean(abs_err, axis=0)

    # Split-conformal normalized residual quantile (90% nominal coverage)
    z_scores = abs_err / val_preds["total_std"]
    q_90 = np.quantile(z_scores, 0.90, axis=0) if len(val_idx) >= 5 else np.full(len(TARGET_COLS), 1.645)
    coverage_90 = np.mean(abs_err <= q_90 * val_preds["total_std"], axis=0)

    print("\nValidation / Calibration Summary:")
    for idx, tname in enumerate(TARGET_COLS):
        print(
            f"  {tname:12s} | MAE={mae[idx]:.5f} | RMSE={rmse[idx]:.5f} | "
            f"mean_std={val_preds['total_std'][:, idx].mean():.5f} | "
            f"conformal_q90={q_90[idx]:.3f} | emp_cov90={coverage_90[idx]*100:.1f}%"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for m_idx, model in enumerate(models):
        torch.save(model.state_dict(), args.out_dir / f"member_{m_idx}.pt")

    meta = {
        "feature_cols": FEATURE_COLS,
        "target_cols": TARGET_COLS,
        "hidden_dim": args.hidden_dim,
        "ensemble_size": args.ensemble_size,
        "n_total": n_total,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "x_scaler": x_scaler.state_dict(),
        "y_scaler": y_scaler.state_dict(),
        "conformal_q90": q_90.tolist(),
        "val_mae": mae.tolist(),
        "val_rmse": rmse.tolist(),
    }
    with (args.out_dir / "surrogate_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Write per-case predictions with decomposed uncertainty
    all_preds = predict_ensemble(models, x_all, x_scaler, y_scaler, device)
    pred_csv = args.out_dir / "surrogate_predictions.csv"
    header = ["case_name", "split"]
    for tname in TARGET_COLS:
        header.extend([f"true_{tname}", f"pred_{tname}", f"ale_std_{tname}", f"epi_std_{tname}", f"tot_std_{tname}"])

    val_set = set(val_idx.tolist())
    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, cname in enumerate(case_names):
            split_lbl = "val" if (i in val_set and n_total >= 8) else "train"
            row_out: list[object] = [cname, split_lbl]
            for j in range(len(TARGET_COLS)):
                row_out.extend([
                    f"{y_all[i, j]:.6f}",
                    f"{all_preds['mean'][i, j]:.6f}",
                    f"{all_preds['aleatoric_std'][i, j]:.6f}",
                    f"{all_preds['epistemic_std'][i, j]:.6f}",
                    f"{all_preds['total_std'][i, j]:.6f}",
                ])
            writer.writerow(row_out)

    print(f"\nSaved ensemble weights, metadata, and predictions to {args.out_dir}")


if __name__ == "__main__":
    main()
