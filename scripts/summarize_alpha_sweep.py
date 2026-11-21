#!/usr/bin/env python3
"""Summarize Cl, Cd, Cd_p (Cd(r)), and Cd_v (Cd(f)) over the final 500 steps."""

from __future__ import annotations

import csv
import re
import statistics
import sys
from pathlib import Path

TAIL_N = 500
NUM_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def parse_alpha_from_name(name: str) -> float:
    m = re.search(r"_a(\d+(?:p\d+)?)$", name)
    if not m:
        return float("inf")
    return float(m.group(1).replace("p", "."))


def load_coeffs_tail(case_dir: Path, n: int = TAIL_N) -> dict[str, list[float]]:
    """Return last-n lists for Cl, Cd, Cd_p (Cd(r)), and Cd_v (Cd(f)) from coefficient.dat."""
    files = sorted(case_dir.glob("postProcessing/forceCoeffs/*/coefficient.dat"))
    if not files:
        return {"Cl": [], "Cd": [], "Cd_p": [], "Cd_v": []}

    by_step: dict[str, tuple[float, float, float, float]] = {}
    ordered_steps: list[str] = []

    for f in files:
        for line in f.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            nums = [float(x) for x in NUM_RE.findall(s)]
            # Standard coefficient.dat layout:
            # [0]=Time, [1]=Cd, [2]=Cd(f), [3]=Cd(r), [4]=Cl, [5]=Cl(f), [6]=Cl(r), ...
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

    tail = ordered_steps[-n:]
    return {
        "Cl": [by_step[k][0] for k in tail],
        "Cd": [by_step[k][1] for k in tail],
        "Cd_p": [by_step[k][2] for k in tail],
        "Cd_v": [by_step[k][3] for k in tail],
    }


def mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    if not vals:
        return None, None
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.fmean(vals), statistics.stdev(vals)


def fmt_val(v: float | None, width: int = 9, prec: int = 5) -> str:
    if v is None:
        return f"{'N/A':>{width}}"
    return f"{v:{width}.{prec}f}"


def main() -> int:
    root = Path.cwd()
    sweep_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "alpha_sweep_nfwd48"
    if not sweep_dir.is_dir():
        print(f"Directory not found: {sweep_dir}", file=sys.stderr)
        return 1

    cases = sorted(
        [p for p in sweep_dir.iterdir() if p.is_dir() and re.search(r"_a\d+", p.name)],
        key=lambda p: (parse_alpha_from_name(p.name), p.name),
    )
    if not cases:
        print(f"No angle cases found under {sweep_dir}", file=sys.stderr)
        return 1

    rows: list[dict[str, object]] = []
    for c in cases:
        alpha_deg = parse_alpha_from_name(c.name)
        series = load_coeffs_tail(c, TAIL_N)
        cl_m, cl_s = mean_std(series["Cl"])
        cd_m, cd_s = mean_std(series["Cd"])
        cdp_m, cdp_s = mean_std(series["Cd_p"])
        cdv_m, cdv_s = mean_std(series["Cd_v"])

        rows.append(
            {
                "case": c.name,
                "alpha_deg": alpha_deg,
                "n_steps": len(series["Cd"]),
                "Cl_mean": cl_m,
                "Cl_std": cl_s,
                "Cd_mean": cd_m,
                "Cd_std": cd_s,
                "Cd_p_mean": cdp_m,
                "Cd_p_std": cdp_s,
                "Cd_v_mean": cdv_m,
                "Cd_v_std": cdv_s,
            }
        )

    header = (
        f"{'Case':<16} {'Alpha':>6} "
        f"{'Cl_mean':>9} {'Cl_std':>9} "
        f"{'Cd_mean':>9} {'Cd_std':>9} "
        f"{'Cd_p_mean':>9} {'Cd_p_std':>9} "
        f"{'Cd_v_mean':>9} {'Cd_v_std':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['case']:<16} {float(r['alpha_deg']):>6.1f} "
            f"{fmt_val(r['Cl_mean'])} {fmt_val(r['Cl_std'])} "
            f"{fmt_val(r['Cd_mean'])} {fmt_val(r['Cd_std'])} "
            f"{fmt_val(r['Cd_p_mean'])} {fmt_val(r['Cd_p_std'])} "
            f"{fmt_val(r['Cd_v_mean'])} {fmt_val(r['Cd_v_std'])}"
        )

    out_csv = root / "alpha_sweep_nfwd48_summary.csv"
    fieldnames = [
        "case",
        "alpha_deg",
        "n_steps",
        "Cl_mean",
        "Cl_std",
        "Cd_mean",
        "Cd_std",
        "Cd_p_mean",
        "Cd_p_std",
        "Cd_v_mean",
        "Cd_v_std",
    ]
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: ("" if v is None else (f"{v:.8f}" if isinstance(v, float) and k != "alpha_deg" else v))
                    for k, v in r.items()
                }
            )

    print(f"\nSaved summary CSV to {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
