from __future__ import annotations

import argparse
import csv
import math
import re
from pathlib import Path


CASE_RE = re.compile(
    r"^(?P<mode>baseline|dbd|plasma)_a(?P<aoa_deg>\d+(?:\.\d+)?)_v(?P<voltage>\d+)(?:_f(?P<freq_khz>\d+(?:\.\d+)?)k_x(?P<x_loc>\d+))?$"
)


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


def parse_log_window(log_path: Path, t_lo: float, t_hi: float) -> dict[str, str]:
    if not log_path.exists():
        return {"n_samples": "0", "mean_cl": "", "std_cl": "", "mean_cd": "", "std_cd": ""}

    n = 0
    sc = sd = sc2 = sd2 = 0.0
    t: float | None = None
    cd: float | None = None

    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("Time = "):
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        t = float(parts[2])
                    except ValueError:
                        t = None
            else:
                s = line.lstrip()
                if s.startswith("Cd:"):
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            cd = float(parts[1])
                        except ValueError:
                            cd = None
                elif s.startswith("Cl:"):
                    parts = s.split()
                    if len(parts) >= 2 and t is not None and cd is not None and t_lo <= t <= t_hi:
                        try:
                            cl = float(parts[1])
                            n += 1
                            sc += cl
                            sd += cd
                            sc2 += cl * cl
                            sd2 += cd * cd
                        except ValueError:
                            pass

    if n == 0:
        return {"n_samples": "0", "mean_cl": "", "std_cl": "", "mean_cd": "", "std_cd": ""}

    mcl = sc / n
    mcd = sd / n
    vcl = max(0.0, sc2 / n - mcl * mcl)
    vcd = max(0.0, sd2 / n - mcd * mcd)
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

    force_headers, force_rows = read_csv_by_case(forces_path)
    delta_headers, delta_rows = read_csv_by_case(deltas_path)
    manifest_headers, manifest_rows = read_csv_by_case(manifest_path)

    if include_running:
        for case_dir in sorted(sweep_dir.iterdir()):
            if case_dir.is_dir() and (case_dir / "log.pimpleFoam").exists() and case_dir.name not in force_rows:
                w1 = parse_log_window(case_dir / "log.pimpleFoam", 0.12, 0.25)
                if int(w1["n_samples"]) > 0:
                    force_rows[case_dir.name] = {
                        "case_name": case_dir.name,
                        "t_start_s": "0.12",
                        "t_end_s": "0.25",
                        **w1,
                    }
                    w2 = parse_log_window(case_dir / "log.pimpleFoam", 0.12, 0.272)
                    if int(w2["n_samples"]) > 0 and case_dir.name not in delta_rows:
                        d_cl = float(w2["mean_cl"]) - float(w1["mean_cl"])
                        d_cd = float(w2["mean_cd"]) - float(w1["mean_cd"])
                        delta_rows[case_dir.name] = {
                            "case_name": case_dir.name,
                            "w1_start_s": "0.120",
                            "w1_end_s": "0.250",
                            "w1_n": w1["n_samples"],
                            "w1_mean_cl": w1["mean_cl"],
                            "w1_mean_cd": w1["mean_cd"],
                            "w2_start_s": "0.120",
                            "w2_end_s": "0.272",
                            "w2_n": w2["n_samples"],
                            "w2_mean_cl": w2["mean_cl"],
                            "w2_mean_cd": w2["mean_cd"],
                            "d_cl": f"{d_cl:+.6f}",
                            "d_cd": f"{d_cd:+.6f}",
                        }

    if not force_headers:
        force_headers = ["case_name", "t_start_s", "t_end_s", "n_samples", "mean_cl", "std_cl", "mean_cd", "std_cd"]
    if not delta_headers:
        delta_headers = [
            "case_name", "w1_start_s", "w1_end_s", "w1_n", "w1_mean_cl", "w1_mean_cd",
            "w2_start_s", "w2_end_s", "w2_n", "w2_mean_cl", "w2_mean_cd", "d_cl", "d_cd",
        ]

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

        rec: dict[str, str] = {"case_name": cname}
        rec.update(parse_case_name(cname))

        mrow = manifest_rows.get(cname, {})
        for col in manifest_cols:
            rec[col] = mrow.get(col, "")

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
        rec["is_done"] = "1" if (sweep_dir / cname / "DONE").exists() else "0"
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
        help="Also parse in-progress cases with log.pimpleFoam samples in [0.12, 0.25] s.",
    )
    args = parser.parse_args()

    out_path = args.out or (args.sweep_dir / "phase2_modeling_dataset.csv")
    n_rows = build_dataset(args.sweep_dir, out_path, include_running=args.include_running)
    print(f"Wrote {n_rows} rows to {out_path}")


if __name__ == "__main__":
    main()
