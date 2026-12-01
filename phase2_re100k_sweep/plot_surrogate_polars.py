from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def to_float(val: str) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return float("nan")


def load_grid_predictions(csv_path: Path) -> list[dict[str, float]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Grid predictions not found: {csv_path}")
    rows: list[dict[str, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            parsed = {k: to_float(v) for k, v in row.items()}
            rows.append(parsed)
    return rows


def load_cfd_truth(csv_path: Path) -> list[dict[str, object]]:
    if not csv_path.exists():
        return []
    rows: list[dict[str, object]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "case_name": (row.get("case_name") or "").strip(),
                "is_actuated": int(round(to_float(row.get("is_actuated", "0")))),
                "is_done": int(round(to_float(row.get("is_done", "0")))),
                "alpha_deg": to_float(row.get("alpha_deg") or row.get("aoa_deg") or ""),
                "V_eff_kV": to_float(row.get("V_eff_kV") or row.get("voltage_kv") or "0"),
                "freq_Hz": to_float(row.get("freq_Hz") or "0"),
                "xc": to_float(row.get("xc") or row.get("x_loc_chord") or "0.05"),
                "mean_cl": to_float(row.get("mean_cl", "")),
                "std_cl": to_float(row.get("std_cl", "0")),
                "mean_cd": to_float(row.get("mean_cd", "")),
                "std_cd": to_float(row.get("std_cd", "0")),
                "cl_cd_ratio": to_float(row.get("cl_cd_ratio", "")),
            })
    return rows


def select_actuated_slice(
    grid_rows: list[dict[str, float]],
    v_eff: float | None,
    freq_hz: float | None,
    xc: float | None,
) -> tuple[list[dict[str, float]], tuple[float, float, float]]:
    act_rows = [r for r in grid_rows if int(round(r.get("is_actuated", 0))) == 1]
    if not act_rows:
        return [], (float("nan"), float("nan"), float("nan"))

    if v_eff is None or freq_hz is None or xc is None:
        # Pick the (V_eff, freq_Hz, xc) triplet with highest mean LCB across AoAs
        groups: dict[tuple[float, float, float], list[dict[str, float]]] = {}
        for r in act_rows:
            key = (round(r["V_eff_kV"], 3), round(r["freq_Hz"], 1), round(r["xc"], 4))
            groups.setdefault(key, []).append(r)
        best_key = max(
            groups.keys(),
            key=lambda k: np.nanmean([item["lcb_cl_cd"] for item in groups[k]]),
        )
        selected = groups[best_key]
    else:
        best_key = (round(v_eff, 3), round(freq_hz, 1), round(xc, 4))
        selected = [
            r for r in act_rows
            if abs(r["V_eff_kV"] - best_key[0]) < 1e-2
            and abs(r["freq_Hz"] - best_key[1]) < 1.0
            and abs(r["xc"] - best_key[2]) < 1e-3
        ]

    selected.sort(key=lambda r: r["alpha_deg"])
    return selected, best_key


def main() -> None:
    sweep_default = Path.home() / "OpenFOAM/naca0015-baseline/phase2_re100k_sweep"
    parser = argparse.ArgumentParser(description="Plot aerodynamic polars with uncertainty bands from surrogate predictions.")
    parser.add_argument(
        "--grid-csv",
        type=Path,
        default=sweep_default / "surrogate_artifacts/grid_predictions.csv",
        help="Path to surrogate grid_predictions.csv",
    )
    parser.add_argument(
        "--dataset-csv",
        type=Path,
        default=sweep_default / "phase2_modeling_dataset.csv",
        help="Path to phase2_modeling_dataset.csv for overlaying CFD points.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=sweep_default / "surrogate_artifacts",
        help="Directory to write PNG and PDF polar figures.",
    )
    parser.add_argument("--v-eff", type=float, default=None, help="Optional V_eff_kV slice (defaults to top LCB setting).")
    parser.add_argument("--freq", type=float, default=None, help="Optional freq_Hz slice (defaults to top LCB setting).")
    parser.add_argument("--xc", type=float, default=None, help="Optional x/c slice (defaults to top LCB setting).")
    args = parser.parse_args()

    grid_rows = load_grid_predictions(args.grid_csv)
    cfd_rows = load_cfd_truth(args.dataset_csv)

    base_rows = sorted(
        [r for r in grid_rows if int(round(r.get("is_actuated", 0))) == 0],
        key=lambda r: r["alpha_deg"],
    )
    act_rows, (sel_v, sel_f, sel_xc) = select_actuated_slice(grid_rows, args.v_eff, args.freq, args.xc)

    if not base_rows:
        raise ValueError("No unactuated baseline rows found in grid_predictions.csv")

    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#2B2D42",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E5E7EB",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300, constrained_layout=True)

    panels = [
        ("pred_cl", "tot_std_cl", "conf90_halfwidth_cl", "mean_cl", r"Lift Coefficient ($C_L$)", r"$C_L$ vs. Angle of Attack"),
        ("pred_cd", "tot_std_cd", "conf90_halfwidth_cd", "mean_cd", r"Drag Coefficient ($C_D$)", r"$C_D$ vs. Angle of Attack"),
        ("pred_cl_cd", "tot_std_cl_cd", "conf90_halfwidth_cl_cd", "cl_cd_ratio", r"Aerodynamic Efficiency ($C_L / C_D$)", r"$C_L / C_D$ vs. Angle of Attack"),
    ]

    base_aoa = np.array([r["alpha_deg"] for r in base_rows])
    act_aoa = np.array([r["alpha_deg"] for r in act_rows]) if act_rows else np.array([])

    base_color = "#1F2937"   # Charcoal slate
    act_color = "#0D9488"    # Teal accent

    for ax, (mean_col, std_col, conf_col, cfd_col, ylabel, title) in zip(axes, panels):
        # Unactuated baseline curve + conformal 90% & ±1 std bands
        b_mean = np.array([r[mean_col] for r in base_rows])
        b_std = np.array([r[std_col] for r in base_rows])
        b_c90 = np.array([r[conf_col] for r in base_rows])

        ax.fill_between(base_aoa, b_mean - b_c90, b_mean + b_c90, color=base_color, alpha=0.10, label="Baseline 90% Conformal")
        ax.fill_between(base_aoa, b_mean - b_std, b_mean + b_std, color=base_color, alpha=0.20, label=r"Baseline $\pm 1\sigma_{\mathrm{tot}}$")
        ax.plot(base_aoa, b_mean, color=base_color, lw=2.0, marker="o", markersize=4.5, label="Baseline Surrogate Mean")

        # Actuated DBD plasma slice
        if act_rows:
            a_mean = np.array([r[mean_col] for r in act_rows])
            a_std = np.array([r[std_col] for r in act_rows])
            a_c90 = np.array([r[conf_col] for r in act_rows])

            act_lbl = f"DBD ($V_{{eff}}={sel_v:g}\\,\\mathrm{{kV}}, f={sel_f/1000:g}\\,\\mathrm{{kHz}}, x/c={sel_xc:.2f}$)"
            ax.fill_between(act_aoa, a_mean - a_c90, a_mean + a_c90, color=act_color, alpha=0.12, label="DBD 90% Conformal")
            ax.fill_between(act_aoa, a_mean - a_std, a_mean + a_std, color=act_color, alpha=0.22, label=r"DBD $\pm 1\sigma_{\mathrm{tot}}$")
            ax.plot(act_aoa, a_mean, color=act_color, lw=2.0, linestyle="-.", marker="s", markersize=4.5, label=act_lbl)

        # Overlay actual OpenFOAM CFD ground-truth points
        cfd_base = [r for r in cfd_rows if r["is_actuated"] == 0 and not np.isnan(float(r[cfd_col]))]
        if cfd_base:
            ax.scatter(
                [float(r["alpha_deg"]) for r in cfd_base],
                [float(r[cfd_col]) for r in cfd_base],
                color="#D97706",
                edgecolor="#111827",
                linewidth=0.8,
                s=55,
                zorder=6,
                marker="D",
                label="OpenFOAM Baseline CFD",
            )

        if act_rows:
            cfd_act = [
                r for r in cfd_rows
                if r["is_actuated"] == 1
                and not np.isnan(float(r[cfd_col]))
                and abs(float(r["V_eff_kV"]) - sel_v) < 1e-2
                and abs(float(r["freq_Hz"]) - sel_f) < 1.0
                and abs(float(r["xc"]) - sel_xc) < 1e-3
            ]
            if cfd_act:
                ax.scatter(
                    [float(r["alpha_deg"]) for r in cfd_act],
                    [float(r[cfd_col]) for r in cfd_act],
                    color="#059669",
                    edgecolor="#111827",
                    linewidth=0.8,
                    s=55,
                    zorder=6,
                    marker="^",
                    label="OpenFOAM DBD CFD",
                )

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(r"Angle of Attack, $\alpha$ (deg)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(base_aoa)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[2].legend(loc="best", frameon=True, facecolor="#FFFFFF", edgecolor="#D1D5DB")
    fig.suptitle(
        r"NACA 0015 ($Re = 100{,}000$, $c = 0.10\,\mathrm{m}$) Surrogate Polars & Calibrated Uncertainty",
        fontsize=12.5,
        fontweight="bold",
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.out_dir / "surrogate_aerodynamic_polars.png"
    pdf_path = args.out_dir / "surrogate_aerodynamic_polars.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    print(f"Saved polar plots to:\n  {png_path}\n  {pdf_path}")


if __name__ == "__main__":
    main()
