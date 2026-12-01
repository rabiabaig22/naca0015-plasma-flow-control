from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


CASE_RE = re.compile(
    r"^(?P<mode>baseline|dbd|plasma)_a(?P<aoa_deg>\d+(?:\.\d+)?)_v(?P<voltage>\d+)(?:_f(?P<freq_khz>\d+(?:\.\d+)?)k_x(?P<x_loc>\d+))?$"
)
FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")


def parse_case_name(case_name: str) -> dict[str, str]:
    match = CASE_RE.match(case_name.strip())
    if not match:
        return {
            "actuation_mode": "unknown",
            "is_actuated": "",
            "aoa_deg": "",
            "voltage_kv": "",
            "freq_khz": "",
            "x_loc_chord": "",
        }
    mode = match.group("mode")
    is_actuated = "0" if mode == "baseline" else "1"
    voltage_raw = int(match.group("voltage"))
    freq_raw = match.group("freq_khz")
    x_raw = match.group("x_loc")

    return {
        "actuation_mode": mode,
        "is_actuated": is_actuated,
        "aoa_deg": f"{float(match.group('aoa_deg')):g}",
        "voltage_kv": "0" if is_actuated == "0" else f"{voltage_raw:g}",
        "freq_khz": "0" if is_actuated == "0" else (f"{float(freq_raw):g}" if freq_raw else ""),
        "x_loc_chord": "" if is_actuated == "0" else (f"{int(x_raw) / 100.0:.2f}" if x_raw else ""),
    }


def read_csv_by_case(path: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    if not path.exists():
        return [], {}
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            cname = (row.get("case_name") or row.get("case") or row.get("dir") or "").strip().rstrip("/")
            if cname:
                rows[cname] = {k: (v or "").strip() for k, v in row.items()}
        return headers, rows


def load_force_series(case_dir: Path) -> list[tuple[float, float, float]]:
    """Read deduplicated (t, cd, cl) series from postProcessing/forceCoeffs/*/coefficient*.dat,
    falling back to log.pimpleFoam if needed."""
    by_time: dict[float, tuple[float, float]] = {}

    fc_root = case_dir / "postProcessing" / "forceCoeffs"
    if fc_root.exists():
        # Sort so coefficient_0.dat is read before coefficient.dat (latest values overwrite)
        dat_files = sorted(
            fc_root.glob("*/coefficient*.dat"),
            key=lambda p: (0 if "_" in p.stem else 1, p.name),
        )
        for dat_path in dat_files:
            with dat_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    nums = FLOAT_RE.findall(s)
                    # OpenFOAM coefficient.dat columns: 0=Time, 1=Cd, 2=Cd(f), 3=Cd(r), 4=Cl
                    if len(nums) >= 5:
                        try:
                            t = float(nums[0])
                            cd = float(nums[1])
                            cl = float(nums[4])
                            if math.isfinite(t) and math.isfinite(cd) and math.isfinite(cl):
                                by_time[round(t, 9)] = (cd, cl)
                        except ValueError:
                            continue

    if by_time:
        return [(t, cd, cl) for t, (cd, cl) in sorted(by_time.items())]

    # Fallback: parse log.pimpleFoam if Cd:/Cl: lines exist
    log_path = case_dir / "log.pimpleFoam"
    if log_path.exists():
        t_cur: float | None = None
        cd_cur: float | None = None
        with log_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Time = "):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            t_cur = float(parts[2])
                        except ValueError:
                            t_cur = None
                else:
                    s = line.lstrip()
                    if s.startswith("Cd:"):
                        parts = s.split()
                        if len(parts) >= 2:
                            try:
                                cd_cur = float(parts[1])
                            except ValueError:
                                cd_cur = None
                    elif s.startswith("Cl:"):
                        parts = s.split()
                        if len(parts) >= 2 and t_cur is not None and cd_cur is not None:
                            try:
                                cl_cur = float(parts[1])
                                by_time[round(t_cur, 9)] = (cd_cur, cl_cur)
                            except ValueError:
                                pass

    return [(t, cd, cl) for t, (cd, cl) in sorted(by_time.items())]


def summarize_window(series: list[tuple[float, float, float]], t_lo: float, t_hi: float) -> dict[str, str]:
    vals = [(cd, cl) for (t, cd, cl) in series if t_lo <= t <= t_hi]
    n = len(vals)
    if n == 0:
        return {"n_samples": "0", "mean_cl": "", "std_cl": "", "mean_cd": "", "std_cd": ""}

    mcl = sum(cl for _, cl in vals) / n
    mcd = sum(cd for cd, _ in vals) / n
    vcl = max(0.0, sum((cl - mcl) ** 2 for _, cl in vals) / n)
    vcd = max(0.0, sum((cd - mcd) ** 2 for cd, _ in vals) / n)
    return {
        "n_samples": str(n),
        "mean_cl": f"{mcl:.6f}",
        "std_cl": f"{math.sqrt(vcl):.6f}" if n > 1 else "0.000000",
        "mean_cd": f"{mcd:.6f}",
        "std_cd": f"{math.sqrt(vcd):.6f}" if n > 1 else "0.000000",
    }


def to_float(val: str) -> float | None:
    try:
        return float(val) if val != "" else None
    except ValueError:
        return None


def build_dataset(sweep_dir: Path, output_path: Path, include_running: bool = False) -> int:
    forces_path = sweep_dir / "phase2_forces_summary.csv"
    deltas_path = sweep_dir / "phase2_window_deltas.csv"
    manifest_path = sweep_dir / "sweep_manifest.csv"

    _, manifest_rows = read_csv_by_case(manifest_path)
    manifest_headers = list(next(iter(manifest_rows.values())).keys()) if manifest_rows else []

    force_headers = ["case_name", "t_start_s", "t_end_s", "n_samples", "mean_cl", "std_cl", "mean_cd", "std_cd"]
    delta_headers = [
        "case_name", "w1_start_s", "w1_end_s", "w1_n", "w1_mean_cl", "w1_mean_cd",
        "w2_start_s", "w2_end_s", "w2_n", "w2_mean_cl", "w2_mean_cd", "d_cl", "d_cd",
    ]

    force_rows: dict[str, dict[str, str]] = {}
    delta_rows: dict[str, dict[str, str]] = {}

    for case_dir in sorted(sweep_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        is_done = (case_dir / "DONE").exists()
        is_running = (case_dir / "log.pimpleFoam").exists() or (case_dir / "postProcessing").exists()
        if not is_done and not (include_running and is_running):
            continue

        series = load_force_series(case_dir)
        w1 = summarize_window(series, 0.18, 0.25)
        w2 = summarize_window(series, 0.18, 0.272)

        if int(w1["n_samples"]) > 0:
            force_rows[case_dir.name] = {
                "case_name": case_dir.name,
                "t_start_s": "0.18",
                "t_end_s": "0.25",
                **w1,
            }
            if int(w2["n_samples"]) > 0:
                d_cl = float(w2["mean_cl"]) - float(w1["mean_cl"])
                d_cd = float(w2["mean_cd"]) - float(w1["mean_cd"])
                delta_rows[case_dir.name] = {
                    "case_name": case_dir.name,
                    "w1_start_s": "0.180",
                    "w1_end_s": "0.250",
                    "w1_n": w1["n_samples"],
                    "w1_mean_cl": w1["mean_cl"],
                    "w1_mean_cd": w1["mean_cd"],
                    "w2_start_s": "0.180",
                    "w2_end_s": "0.272",
                    "w2_n": w2["n_samples"],
                    "w2_mean_cl": w2["mean_cl"],
                    "w2_mean_cd": w2["mean_cd"],
                    "d_cl": f"{d_cl:+.6f}",
                    "d_cd": f"{d_cd:+.6f}",
                }

    # Write clean phase2_forces_summary.csv and phase2_window_deltas.csv
    with forces_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=force_headers)
        w.writeheader()
        for cname in sorted(force_rows):
            w.writerow(force_rows[cname])

    with deltas_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=delta_headers)
        w.writeheader()
        for cname in sorted(delta_rows):
            w.writerow(delta_rows[cname])

    base_cols = ["case_name", "actuation_mode", "is_actuated", "aoa_deg", "voltage_kv", "freq_khz", "x_loc_chord"]
    manifest_cols = [c for c in manifest_headers if c not in {"case_name", "case", "dir"} and c not in base_cols]
    force_cols = [c for c in force_headers if c != "case_name" and c not in base_cols and c not in manifest_cols]
    delta_cols = [c for c in delta_headers if c != "case_name" and c not in base_cols and c not in manifest_cols and c not in force_cols]
    derived_cols = [c for c in ["u_inf_ms", "aoa_rad", "cl_cd_ratio", "is_done"] if c not in manifest_cols]
    all_cols = base_cols + manifest_cols + force_cols + delta_cols + derived_cols

    records: list[dict[str, str]] = []
    for cname, frow in force_rows.items():
        n_samples = to_float(frow.get("n_samples", "0")) or 0.0
        if n_samples <= 0:
            continue

        is_done = (sweep_dir / cname / "DONE").exists()
        rec: dict[str, str] = {"case_name": cname}
        rec.update(parse_case_name(cname))

        mrow = manifest_rows.get(cname, {})
        for col in manifest_cols:
            rec[col] = mrow.get(col, "")
        if "status" in rec:
            rec["status"] = "DONE" if is_done else "RUNNING"

        for col in force_cols:
            rec[col] = frow.get(col, "")

        drow = delta_rows.get(cname, {})
        for col in delta_cols:
            rec[col] = drow.get(col, "")

        aoa_val = to_float(rec.get("aoa_deg", ""))
        mean_cl = to_float(rec.get("mean_cl", ""))
        mean_cd = to_float(rec.get("mean_cd", ""))

        rec["u_inf_ms"] = "15.0"
        rec["aoa_rad"] = f"{math.radians(aoa_val):.6f}" if aoa_val is not None else ""
        rec["cl_cd_ratio"] = (
            f"{(mean_cl / mean_cd):.6f}"
            if (mean_cl is not None and mean_cd is not None and abs(mean_cd) > 1e-12)
            else ""
        )
        rec["is_done"] = "1" if is_done else "0"
        records.append(rec)

    records.sort(
        key=lambda r: (
            to_float(r.get("aoa_deg", "")) if to_float(r.get("aoa_deg", "")) is not None else float("inf"),
            to_float(r.get("is_actuated", "")) if to_float(r.get("is_actuated", "")) is not None else float("inf"),
            to_float(r.get("voltage_kv", "")) if to_float(r.get("voltage_kv", "")) is not None else float("inf"),
            to_float(r.get("freq_khz", "")) if to_float(r.get("freq_khz", "")) is not None else float("inf"),
            r["case_name"],
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean Phase 2 aerodynamic modeling dataset.")
    parser.add_argument(
        "--sweep-dir",
        type=Path,
        default=Path.home() / "OpenFOAM/naca0015-baseline/phase2_re100k_sweep",
        help="Path to phase2_re100k_sweep directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (defaults to <sweep-dir>/phase2_modeling_dataset.csv).",
    )
    parser.add_argument(
        "--include-running",
        action="store_true",
        help="Also parse in-progress cases with samples in [0.18, 0.25] s.",
    )
    args = parser.parse_args()

    out_path = args.out or (args.sweep_dir / "phase2_modeling_dataset.csv")
    n_rows = build_dataset(args.sweep_dir, out_path, include_running=args.include_running)
    print(f"Wrote {n_rows} rows to {out_path}")


if __name__ == "__main__":
    main()
