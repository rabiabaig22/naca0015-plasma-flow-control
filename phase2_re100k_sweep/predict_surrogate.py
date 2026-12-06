from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class HeteroscedasticMLP(nn.Module):
    """Matches the architecture saved by train_surrogate.py."""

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


def naca0015_tangent_angle_deg(xc: float) -> float:
    """Compute upper-surface tangent angle (deg) for NACA 0015 (closed TE)."""
    t = 0.15
    x = float(np.clip(xc, 1e-5, 1.0))
    dy_dx = 5.0 * t * (
        0.2969 * 0.5 / math.sqrt(x)
        - 0.1260
        - 2.0 * 0.3516 * x
        + 3.0 * 0.2843 * (x ** 2)
        - 4.0 * 0.1036 * (x ** 3)
    )
    return math.degrees(math.atan(dy_dx))


def load_manifest_angles(manifest_path: Path) -> dict[float, float]:
    """Read exact xc -> tangent_angle_deg mappings from sweep_manifest.csv when available."""
    mapping: dict[float, float] = {}
    if not manifest_path.exists():
        return mapping
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                xc_val = round(float(row["xc"]), 4)
                ang_val = float(row["tangent_angle_deg"])
                mapping[xc_val] = ang_val
            except (KeyError, ValueError, TypeError):
                continue
    return mapping


def parse_float_list(raw: str) -> list[float]:
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


@torch.no_grad()
def run_inference(
    artifacts_dir: Path,
    x_raw: np.ndarray,
    device: torch.device,
) -> tuple[dict, dict[str, np.ndarray]]:
    meta_path = artifacts_dir / "surrogate_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing surrogate metadata: {meta_path}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    in_dim = len(meta["feature_cols"])
    out_dim = len(meta["target_cols"])
    hidden_dim = int(meta["hidden_dim"])
    ensemble_size = int(meta["ensemble_size"])

    x_mean = np.asarray(meta["x_scaler"]["mean"], dtype=np.float32)
    x_scale = np.asarray(meta["x_scaler"]["scale"], dtype=np.float32)
    y_mean = np.asarray(meta["y_scaler"]["mean"], dtype=np.float32)
    y_scale = np.asarray(meta["y_scaler"]["scale"], dtype=np.float32)

    x_norm = torch.from_numpy(((x_raw - x_mean) / x_scale).astype(np.float32)).to(device)

    member_means: list[np.ndarray] = []
    member_vars: list[np.ndarray] = []

    for m_idx in range(ensemble_size):
        ckpt_path = artifacts_dir / f"member_{m_idx}.pt"
        model = HeteroscedasticMLP(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()

        m_norm, lv_norm = model(x_norm)
        m_phys = m_norm.cpu().numpy() * y_scale + y_mean
        v_phys = np.exp(lv_norm.cpu().numpy()) * (y_scale ** 2)
        member_means.append(m_phys)
        member_vars.append(v_phys)

    means_arr = np.stack(member_means, axis=0)
    vars_arr = np.stack(member_vars, axis=0)

    pred_mean = means_arr.mean(axis=0)
    ale_var = vars_arr.mean(axis=0)
    epi_var = means_arr.var(axis=0)
    tot_std = np.sqrt(np.maximum(1e-12, ale_var + epi_var))

    return meta, {
        "mean": pred_mean,
        "aleatoric_std": np.sqrt(np.maximum(1e-12, ale_var)),
        "epistemic_std": np.sqrt(np.maximum(1e-12, epi_var)),
        "total_std": tot_std,
    }


def main() -> None:
    sweep_default = Path.home() / "OpenFOAM/naca0015-baseline/phase2_re100k_sweep"
    parser = argparse.ArgumentParser(description="Infer aerodynamic forces & uncertainty over a DBD parameter grid.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=sweep_default / "surrogate_artifacts",
        help="Path to surrogate_artifacts directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=sweep_default / "sweep_manifest.csv",
        help="Optional sweep_manifest.csv for exact xc -> tangent_angle_deg lookup.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=sweep_default / "surrogate_artifacts/grid_predictions.csv",
        help="Output CSV path for ranked grid predictions.",
    )
    parser.add_argument("--aoas", type=str, default="10,12,14,16,18,20", help="Comma-separated AoA grid (deg).")
    parser.add_argument("--voltages", type=str, default="7,8,9,10,11,12,13,14,15", help="Comma-separated V_eff grid (kV).")
    parser.add_argument("--freqs", type=str, default="1000,1500,2000,2500,3000", help="Comma-separated frequency grid (Hz).")
    parser.add_argument("--xcs", type=str, default="0.03,0.05,0.10", help="Comma-separated chordwise actuator locations (x/c).")
    parser.add_argument(
        "--lcb-beta",
        type=float,
        default=1.0,
        help="Uncertainty penalty weight beta for LCB = pred_cl_cd - beta * tot_std_cl_cd.",
    )
    parser.add_argument("--top-k", type=int, default=15, help="Number of top candidates to print.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aoas = parse_float_list(args.aoas)
    voltages = parse_float_list(args.voltages)
    freqs = parse_float_list(args.freqs)
    xcs = parse_float_list(args.xcs)

    angle_map = load_manifest_angles(args.manifest)

    def get_angle(xc_val: float) -> float:
        key = round(xc_val, 4)
        return angle_map[key] if key in angle_map else naca0015_tangent_angle_deg(xc_val)

    # Build grid: unactuated baseline at each AoA + full Cartesian DBD plasma grid
    grid_rows: list[list[float]] = []
    for alpha in aoas:
        grid_rows.append([alpha, 0.0, 0.0, 0.0, 0.05, get_angle(0.05)])

    for alpha, v_eff, freq_hz, xc_val in itertools.product(aoas, voltages, freqs, xcs):
        grid_rows.append([alpha, 1.0, v_eff, freq_hz, xc_val, get_angle(xc_val)])

    x_grid = np.asarray(grid_rows, dtype=np.float32)
    meta, preds = run_inference(args.artifacts_dir, x_grid, device)

    target_cols: list[str] = meta["target_cols"]
    q_90 = np.asarray(meta.get("conformal_q90", [1.645] * len(target_cols)), dtype=np.float32)

    cl_idx = target_cols.index("mean_cl")
    cd_idx = target_cols.index("mean_cd")
    eff_idx = target_cols.index("cl_cd_ratio")

    # Map baseline mean Cl/Cd per AoA to compute predicted efficiency gain
    baseline_eff: dict[float, float] = {}
    for i, row in enumerate(x_grid):
        if row[1] == 0.0:
            baseline_eff[float(row[0])] = float(preds["mean"][i, eff_idx])

    eff_mean = preds["mean"][:, eff_idx]
    eff_std = preds["total_std"][:, eff_idx]
    lcb_score = eff_mean - args.lcb_beta * eff_std
    rank_order = np.argsort(-lcb_score)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "rank_lcb",
        "alpha_deg",
        "is_actuated",
        "V_eff_kV",
        "freq_Hz",
        "xc",
        "tangent_angle_deg",
        "pred_cl",
        "tot_std_cl",
        "conf90_halfwidth_cl",
        "pred_cd",
        "tot_std_cd",
        "conf90_halfwidth_cd",
        "pred_cl_cd",
        "ale_std_cl_cd",
        "epi_std_cl_cd",
        "tot_std_cl_cd",
        "conf90_halfwidth_cl_cd",
        "lcb_cl_cd",
        "delta_cl_cd_vs_baseline",
    ]

    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for rank_idx, i in enumerate(rank_order, start=1):
            alpha = float(x_grid[i, 0])
            is_act = int(round(float(x_grid[i, 1])))
            base_val = baseline_eff.get(alpha, float("nan"))
            delta_eff = float(eff_mean[i]) - base_val if not math.isnan(base_val) else float("nan")

            writer.writerow([
                rank_idx,
                f"{alpha:g}",
                is_act,
                f"{x_grid[i, 2]:g}",
                f"{x_grid[i, 3]:g}",
                f"{x_grid[i, 4]:.3f}",
                f"{x_grid[i, 5]:.3f}",
                f"{preds['mean'][i, cl_idx]:.6f}",
                f"{preds['total_std'][i, cl_idx]:.6f}",
                f"{q_90[cl_idx] * preds['total_std'][i, cl_idx]:.6f}",
                f"{preds['mean'][i, cd_idx]:.6f}",
                f"{preds['total_std'][i, cd_idx]:.6f}",
                f"{q_90[cd_idx] * preds['total_std'][i, cd_idx]:.6f}",
                f"{preds['mean'][i, eff_idx]:.6f}",
                f"{preds['aleatoric_std'][i, eff_idx]:.6f}",
                f"{preds['epistemic_std'][i, eff_idx]:.6f}",
                f"{preds['total_std'][i, eff_idx]:.6f}",
                f"{q_90[eff_idx] * preds['total_std'][i, eff_idx]:.6f}",
                f"{lcb_score[i]:.6f}",
                f"{delta_eff:+.6f}",
            ])

    print(f"Evaluated {len(x_grid)} grid points (6 baselines + {len(x_grid) - 6} actuated) -> {args.out}")
    print(f"\nTop {min(args.top_k, len(rank_order))} Candidates Ranked by Uncertainty-Penalized LCB (beta={args.lcb_beta}):")
    print(f"{'Rank':>4s} | {'AoA':>4s} | {'Act':>3s} | {'V_eff':>5s} | {'Freq':>5s} | {'x/c':>4s} | {'Cl':>7s} | {'Cd':>7s} | {'Cl/Cd':>7s} | {'±Std':>6s} | {'LCB':>7s} | {'d(Cl/Cd)':>8s}")
    print("-" * 96)
    for rank_idx, i in enumerate(rank_order[: args.top_k], start=1):
        alpha = float(x_grid[i, 0])
        is_act = int(round(float(x_grid[i, 1])))
        delta_eff = float(eff_mean[i]) - baseline_eff[alpha]
        print(
            f"{rank_idx:4d} | {alpha:4.0f} | {is_act:3d} | {x_grid[i, 2]:5.1f} | {x_grid[i, 3]:5.0f} | "
            f"{x_grid[i, 4]:4.2f} | {preds['mean'][i, cl_idx]:7.4f} | {preds['mean'][i, cd_idx]:7.4f} | "
            f"{preds['mean'][i, eff_idx]:7.3f} | {preds['total_std'][i, eff_idx]:6.3f} | "
            f"{lcb_score[i]:7.3f} | {delta_eff:+8.3f}"
        )


if __name__ == "__main__":
    main()
