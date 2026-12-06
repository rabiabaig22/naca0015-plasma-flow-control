#!/usr/bin/env python3
"""Plot NACA 0015 surrogate aerodynamic polars with calibrated uncertainty bands."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot surrogate aerodynamic polars and calibrated uncertainty envelopes."
    )
    parser.add_argument(
        "--grid-csv",
        type=Path,
        default=Path("phase2_re100k_sweep/surrogate_artifacts/grid_predictions.csv"),
        help="Path to grid_predictions.csv.",
    )
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        default=Path("phase2_re100k_sweep/phase2_modeling_dataset.csv"),
        help="Path to phase2_modeling_dataset.csv for OpenFOAM CFD ground-truth overlays.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("phase2_re100k_sweep/surrogate_artifacts"),
        help="Output directory for polar figures.",
    )
    parser.add_argument(
        "--zoom-physical",
        action="store_true",
        help="Also generate zoomed physical-bounds figures (surrogate_aerodynamic_polars_zoomed.png/.pdf).",
    )
    return parser.parse_args()


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fval(row: dict[str, str], key: str) -> float:
    raw = row.get(key, "")
    if raw is None or raw.strip() == "":
        return math.nan
    return float(raw)


def render_polar_figure(
    base_rows: list[dict[str, str]],
    act_rows: list[dict[str, str]],
    act_label: str,
    cfd_base: list[dict[str, str]],
    cfd_act: list[dict[str, str]],
    out_stem: Path,
    zoom_physical: bool = False,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.2,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)

    metrics = [
        ("cl", "Lift Coefficient ($C_L$)", "$C_L$ vs. Angle of Attack", (-0.2, 2.2)),
        ("cd", "Drag Coefficient ($C_D$)", "$C_D$ vs. Angle of Attack", (0.0, 0.45)),
        ("cl_cd", "Aerodynamic Efficiency ($C_L / C_D$)", "$C_L / C_D$ vs. Angle of Attack", (-5.0, 50.0)),
    ]

    a_base = np.array([fval(r, "alpha_deg") for r in base_rows], dtype=float)
    a_act = np.array([fval(r, "alpha_deg") for r in act_rows], dtype=float)

    for idx, (prefix, ylabel, title, ylim_phys) in enumerate(metrics):
        ax = axes[idx]
        mean_col = f"pred_{prefix}"
        std_col = f"tot_std_{prefix}"
        q90_col = f"conf_halfwidth_{prefix}"

        if len(a_base) > 0:
            mb = np.array([fval(r, mean_col) for r in base_rows], dtype=float)
            sb = np.array([fval(r, std_col) for r in base_rows], dtype=float)
            qb = np.array([fval(r, q90_col) for r in base_rows], dtype=float)
            if np.all(np.isnan(qb)):
                qb = 1.645 * sb

            ax.fill_between(a_base, mb - qb, mb + qb, color="#6b7280", alpha=0.14, label="Baseline 90% Conformal")
            ax.fill_between(a_base, mb - sb, mb + sb, color="#374151", alpha=0.22, label="Baseline $\\pm 1\\sigma_{\\mathrm{tot}}$")
            ax.plot(a_base, mb, color="#1f2937", marker="o", markersize=4.5, linewidth=1.9, label="Baseline Surrogate Mean")

        if len(a_act) > 0:
            ma = np.array([fval(r, mean_col) for r in act_rows], dtype=float)
            sa = np.array([fval(r, std_col) for r in act_rows], dtype=float)
            qa = np.array([fval(r, q90_col) for r in act_rows], dtype=float)
            if np.all(np.isnan(qa)):
                qa = 1.645 * sa

            ax.fill_between(a_act, ma - qa, ma + qa, color="#0d9488", alpha=0.12, label="DBD 90% Conformal")
            ax.fill_between(a_act, ma - sa, ma + sa, color="#0f766e", alpha=0.20, label="DBD $\\pm 1\\sigma_{\\mathrm{tot}}$")
            ax.plot(
                a_act,
                ma,
                color="#0f766e",
                linestyle="-.",
                marker="s",
                markersize=4.5,
                linewidth=1.9,
                label=act_label,
            )

        cfd_key = {"cl": "mean_cl", "cd": "mean_cd", "cl_cd": "cl_cd_ratio"}[prefix]
        if cfd_base:
            xb = [fval(r, "alpha_deg") for r in cfd_base]
            yb = [fval(r, cfd_key) for r in cfd_base]
            ax.scatter(
                xb,
                yb,
                marker="D",
                s=52,
                facecolor="#ea580c",
                edgecolor="#111827",
                linewidth=0.8,
                zorder=6,
                label="OpenFOAM Baseline CFD",
            )
        if cfd_act:
            xa = [fval(r, "alpha_deg") for r in cfd_act]
            ya = [fval(r, cfd_key) for r in cfd_act]
            ax.scatter(
                xa,
                ya,
                marker="^",
                s=58,
                facecolor="#d97706",
                edgecolor="#111827",
                linewidth=0.8,
                zorder=6,
                label="OpenFOAM Actuated CFD",
            )

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel("Angle of Attack, $\\alpha$ (deg)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, color="#cbd5e1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if zoom_physical:
            ax.set_ylim(*ylim_phys)
            ax.axhline(0.0, color="#94a3b8", linewidth=0.7, linestyle=":")

        if idx == 2:
            ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#e2e8f0")

    suffix_title = " [Zoomed Physical Bounds]" if zoom_physical else ""
    fig.suptitle(
        f"NACA 0015 ($Re = 100,000$, $c = 0.10\\,\\mathrm{{m}}$) Surrogate Polars & Calibrated Uncertainty{suffix_title}",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = out_stem.with_suffix(".png")
    pdf_path = out_stem.with_suffix(".pdf")
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


def main() -> None:
    args = parse_args()
    grid_rows = load_csv(args.grid_csv)
    if not grid_rows:
        raise FileNotFoundError(f"No rows found in {args.grid_csv}")

    dataset_rows = load_csv(args.dataset_csv)

    base_rows = sorted(
        [r for r in grid_rows if int(float(r.get("is_actuated", 0))) == 0],
        key=lambda r: fval(r, "alpha_deg"),
    )

    act_all = [r for r in grid_rows if int(float(r.get("is_actuated", 0))) == 1]
    act_rows: list[dict[str, str]] = []
    act_label = "DBD Surrogate Mean"
    if act_all:
        best_row = max(act_all, key=lambda r: fval(r, "lcb_cl_cd"))
        best_v = fval(best_row, "V_eff_kV")
        best_f = fval(best_row, "freq_Hz")
        best_xc = fval(best_row, "xc")
        act_rows = sorted(
            [
                r
                for r in act_all
                if math.isclose(fval(r, "V_eff_kV"), best_v, rel_tol=1e-5)
                and math.isclose(fval(r, "freq_Hz"), best_f, rel_tol=1e-5)
                and math.isclose(fval(r, "xc"), best_xc, rel_tol=1e-5)
            ],
            key=lambda r: fval(r, "alpha_deg"),
        )
        act_label = f"DBD ($V_{{eff}} = {best_v:g}\\,\\mathrm{{kV}}, f = {best_f/1000.0:g}\\,\\mathrm{{kHz}}, x/c = {best_xc:.2f}$)"

    cfd_base = [r for r in dataset_rows if int(float(r.get("is_actuated", 0))) == 0]
    cfd_act = [r for r in dataset_rows if int(float(r.get("is_actuated", 0))) == 1]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    render_polar_figure(
        base_rows=base_rows,
        act_rows=act_rows,
        act_label=act_label,
        cfd_base=cfd_base,
        cfd_act=cfd_act,
        out_stem=args.out_dir / "surrogate_aerodynamic_polars",
        zoom_physical=False,
    )

    if args.zoom_physical:
        render_polar_figure(
            base_rows=base_rows,
            act_rows=act_rows,
            act_label=act_label,
            cfd_base=cfd_base,
            cfd_act=cfd_act,
            out_stem=args.out_dir / "surrogate_aerodynamic_polars_zoomed",
            zoom_physical=True,
        )


if __name__ == "__main__":
    main()
