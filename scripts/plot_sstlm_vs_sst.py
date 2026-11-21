#!/usr/bin/env python3
import csv
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
TAIL_N = 500
ANGLES = [0.0, 4.0, 8.0, 14.0]


def find_coeff_file(case_dir: Path) -> Path | None:
    pp = case_dir / "postProcessing" / "forceCoeffs"
    if not pp.exists():
        return None
    matches = sorted(pp.rglob("coefficient.dat"))
    return matches[-1] if matches else None


def load_tail_means(case_dir: Path, n: int = TAIL_N) -> dict[str, float] | None:
    f = find_coeff_file(case_dir)
    if f is None or not f.exists():
        return None

    by_step: dict[str, tuple[float, float, float, float]] = {}
    ordered_steps: list[str] = []

    for line in f.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        nums = [float(x) for x in NUM_RE.findall(s)]
        if len(nums) < 5:
            continue
        step_key = s.split()[0]
        cd_val = nums[1]
        cdv_val = nums[2]
        cdp_val = nums[3]
        cl_val = nums[4]
        if step_key not in by_step:
            ordered_steps.append(step_key)
        by_step[step_key] = (cl_val, cd_val, cdp_val, cdv_val)

    if not ordered_steps:
        return None

    tail = ordered_steps[-n:]
    return {
        "Cl": float(np.mean([by_step[k][0] for k in tail])),
        "Cd": float(np.mean([by_step[k][1] for k in tail])),
        "Cd_p": float(np.mean([by_step[k][2] for k in tail])),
        "Cd_v": float(np.mean([by_step[k][3] for k in tail])),
    }


def load_rows_from_csv(csv_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with csv_path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append({k: float(v) for k, v in r.items() if v is not None and v != ""})
            except ValueError:
                continue
    return rows


def load_rows_from_cases(root: Path) -> list[dict[str, float]]:
    sst_dir = root / "alpha_sweep_nfwd48"
    sstlm_dir = root / "sstlm_4angle_nfwd48"
    rows: list[dict[str, float]] = []

    for a in ANGLES:
        tag = f"a{int(round(a)):02d}"
        m_sst = load_tail_means(sst_dir / f"nfwd48_{tag}")
        m_lm = load_tail_means(sstlm_dir / f"sstlm_{tag}")
        if m_sst is None or m_lm is None:
            continue
        rows.append({
            "alpha_deg": a,
            "Cl_SST": m_sst["Cl"],
            "Cl_SSTLM": m_lm["Cl"],
            "dCl": m_lm["Cl"] - m_sst["Cl"],
            "Cd_SST": m_sst["Cd"],
            "Cd_SSTLM": m_lm["Cd"],
            "dCd": m_lm["Cd"] - m_sst["Cd"],
            "Cd_p_SST": m_sst["Cd_p"],
            "Cd_p_SSTLM": m_lm["Cd_p"],
            "Cd_v_SST": m_sst["Cd_v"],
            "Cd_v_SSTLM": m_lm["Cd_v"],
        })
    return rows


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "sstlm_vs_komegasst_4angle.csv"

    rows = load_rows_from_cases(root)
    if len(rows) < len(ANGLES) and csv_path.exists():
        csv_rows = load_rows_from_csv(csv_path)
        if len(csv_rows) > len(rows):
            rows = csv_rows

    if not rows:
        raise RuntimeError("No complete comparison data found in cases or CSV yet.")

    rows.sort(key=lambda r: r["alpha_deg"])
    alpha = np.array([r["alpha_deg"] for r in rows])

    cl_sst = np.array([r["Cl_SST"] for r in rows])
    cl_lm = np.array([r["Cl_SSTLM"] for r in rows])
    cd_sst = np.array([r["Cd_SST"] for r in rows])
    cd_lm = np.array([r["Cd_SSTLM"] for r in rows])
    cdp_sst = np.array([r["Cd_p_SST"] for r in rows])
    cdp_lm = np.array([r["Cd_p_SSTLM"] for r in rows])
    cdv_sst = np.array([r["Cd_v_SST"] for r in rows])
    cdv_lm = np.array([r["Cd_v_SSTLM"] for r in rows])

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.5), dpi=160)
    fig.suptitle("NACA 0015: kOmegaSSTLM vs. kOmegaSST (0°, 4°, 8°, 14°)", fontsize=13, fontweight="bold")

    # 1. Cl vs alpha
    ax = axes[0, 0]
    ax.plot(alpha, cl_sst, "o--", label="kOmegaSST", linewidth=1.8)
    ax.plot(alpha, cl_lm, "s-", label="kOmegaSSTLM", linewidth=2.0)
    ax.set_title("Lift Coefficient vs. Angle of Attack")
    ax.set_xlabel("Angle of Attack, α (deg)")
    ax.set_ylabel("C_l")
    ax.set_xticks(alpha)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Cd vs alpha
    ax = axes[0, 1]
    ax.plot(alpha, cd_sst, "o--", label="kOmegaSST", linewidth=1.8)
    ax.plot(alpha, cd_lm, "s-", label="kOmegaSSTLM", linewidth=2.0)
    ax.set_title("Total Drag Coefficient vs. Angle of Attack")
    ax.set_xlabel("Angle of Attack, α (deg)")
    ax.set_ylabel("C_d")
    ax.set_xticks(alpha)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 3. Cd_p vs alpha
    ax = axes[1, 0]
    ax.plot(alpha, cdp_sst, "o--", label="kOmegaSST (C_dp)", linewidth=1.8)
    ax.plot(alpha, cdp_lm, "s-", label="kOmegaSSTLM (C_dp)", linewidth=2.0)
    ax.set_title("Pressure Drag (C_dp) vs. Angle of Attack")
    ax.set_xlabel("Angle of Attack, α (deg)")
    ax.set_ylabel("C_dp")
    ax.set_xticks(alpha)
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 4. Cd_v vs alpha
    ax = axes[1, 1]
    ax.plot(alpha, cdv_sst, "o--", label="kOmegaSST (C_dv)", linewidth=1.8)
    ax.plot(alpha, cdv_lm, "s-", label="kOmegaSSTLM (C_dv)", linewidth=2.0)
    ax.set_title("Viscous Drag (C_dv) vs. Angle of Attack")
    ax.set_xlabel("Angle of Attack, α (deg)")
    ax.set_ylabel("C_dv")
    ax.set_xticks(alpha)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_png = root / "sstlm_vs_komegasst_4angle.png"
    fig.savefig(out_png)
    print(f"Saved plot to {out_png}")


if __name__ == "__main__":
    main()
