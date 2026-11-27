import csv
import glob
import re
from pathlib import Path
import numpy as np

ALPHAS = [0, 4, 8, 10, 12, 14, 15, 16, 18, 20]
SWEEP_DIR = Path("phase1_re100k_sweep")
NF_REF_CSV = Path("results/neuralfoil_ref_re100k.csv")
OUT_METRICS_CSV = Path("results/phase1_re100k_error_summary.csv")


def read_steady_coeffs(case_dir: Path, window: int = 500):
    files = sorted(glob.glob(str(case_dir / "postProcessing" / "forceCoeffs" / "*" / "coefficient.dat")))
    if not files:
        return None
    rows = []
    num_re = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")
    for fp in files:
        with open(fp) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                vals = [float(x) for x in num_re.findall(s)]
                # 0:Time, 1:Cd, 4:Cl, 7:CmPitch
                if len(vals) >= 8:
                    rows.append((vals[0], vals[1], vals[4], vals[7]))
    if not rows:
        return None
    dedup = {r[0]: r for r in rows}
    arr = np.array([dedup[t] for t in sorted(dedup.keys())], dtype=float)
    t = arr[:, 0]
    mask = t >= max(t[0], t[-1] - window)
    cd = float(np.mean(arr[mask, 1]))
    cl = float(np.mean(arr[mask, 2]))
    cm = float(np.mean(arr[mask, 3]))
    is_done = (case_dir / "DONE").exists()
    return int(t[-1]), is_done, cl, cd, cm


def load_neuralfoil_ref(csv_path: Path):
    ref = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            al = int(round(float(row["alpha"])))
            ref[al] = {
                "CL_N9": float(row["CL_N9"]),
                "CD_N9": float(row["CD_N9"]),
                "CL_N4p3": float(row["CL_N4p3"]),
                "CD_N4p3": float(row["CD_N4p3"]),
            }
    return ref


def pct_err(pred: float, ref_val: float):
    if abs(ref_val) < 1e-4:
        return float("nan")
    return 100.0 * abs(pred - ref_val) / abs(ref_val)


def main():
    if not NF_REF_CSV.exists():
        raise FileNotFoundError(f"Missing reference file: {NF_REF_CSV}")
    nf_ref = load_neuralfoil_ref(NF_REF_CSV)

    records = []
    header = (
        f"{'AoA':>5} | {'Done':>4} | {'Cl_OF':>7} | {'Cl_NF9':>7} | {'ErrCl9%':>8} | "
        f"{'ErrCl4%':>8} | {'Cd_OF':>8} | {'Cd_NF9':>8} | {'ErrCd9%':>8} | {'ErrCd4%':>8}"
    )
    print(header)
    print("-" * len(header))

    for al in ALPHAS:
        cdir = SWEEP_DIR / f"c010_a{al:02d}"
        if not cdir.exists():
            continue
        res = read_steady_coeffs(cdir)
        if res is None or al not in nf_ref:
            continue
        it, is_done, cl_of, cd_of, cm_of = res
        r = nf_ref[al]

        err_cl_9 = pct_err(cl_of, r["CL_N9"])
        err_cl_4 = pct_err(cl_of, r["CL_N4p3"])
        err_cd_9 = pct_err(cd_of, r["CD_N9"])
        err_cd_4 = pct_err(cd_of, r["CD_N4p3"])

        def fmt_pct(v):
            return f"{v:7.2f}%" if not np.isnan(v) else f"{'N/A':>8}"

        print(
            f"{al:5d} | {('YES' if is_done else 'RUN'):>4} | {cl_of:7.4f} | {r['CL_N9']:7.4f} | "
            f"{fmt_pct(err_cl_9)} | {fmt_pct(err_cl_4)} | {cd_of:8.5f} | {r['CD_N9']:8.5f} | "
            f"{fmt_pct(err_cd_9)} | {fmt_pct(err_cd_4)}"
        )

        records.append({
            "alpha_deg": al,
            "done": int(is_done),
            "iter": it,
            "Cl_OF": round(cl_of, 5),
            "Cd_OF": round(cd_of, 6),
            "Cm_OF": round(cm_of, 6),
            "CL_NF_N9": r["CL_N9"],
            "CD_NF_N9": r["CD_N9"],
            "CL_NF_N4p3": r["CL_N4p3"],
            "CD_NF_N4p3": r["CD_N4p3"],
            "pct_err_Cl_N9": round(err_cl_9, 3) if not np.isnan(err_cl_9) else "",
            "pct_err_Cl_N4p3": round(err_cl_4, 3) if not np.isnan(err_cl_4) else "",
            "pct_err_Cd_N9": round(err_cd_9, 3) if not np.isnan(err_cd_9) else "",
            "pct_err_Cd_N4p3": round(err_cd_4, 3) if not np.isnan(err_cd_4) else "",
        })

    if not records:
        print("No completed or active cases found.")
        return

    cl_vals = [rec["Cl_OF"] for rec in records]
    peak_idx = int(np.argmax(cl_vals))
    stall_aoa_of = records[peak_idx]["alpha_deg"]
    peak_cl_of = records[peak_idx]["Cl_OF"]

    nf9_peak_aoa = max(ALPHAS, key=lambda a: nf_ref[a]["CL_N9"])
    nf9_peak_cl = nf_ref[nf9_peak_aoa]["CL_N9"]
    nf4_peak_aoa = max(ALPHAS, key=lambda a: nf_ref[a]["CL_N4p3"])
    nf4_peak_cl = nf_ref[nf4_peak_aoa]["CL_N4p3"]

    print("\n=== Phase 1 Re = 100,000 Stall & Peak Cl Summary ===")
    print(f"OpenFOAM k-omega SST : Peak Cl = {peak_cl_of:.4f} at alpha_stall = {stall_aoa_of} deg")
    print(f"NeuralFoil (Ncrit=9) : Peak Cl = {nf9_peak_cl:.4f} at alpha_stall = {nf9_peak_aoa} deg (Peak Cl err: {pct_err(peak_cl_of, nf9_peak_cl):.2f}%)")
    print(f"NeuralFoil (Ncrit=4.3): Peak Cl = {nf4_peak_cl:.4f} at alpha_stall = {nf4_peak_aoa} deg (Peak Cl err: {pct_err(peak_cl_of, nf4_peak_cl):.2f}%)")

    def mean_valid(vals):
        clean = [v for v in vals if v != ""]
        return float(np.mean(clean)) if clean else float("nan")

    pre = [r for r in records if 4 <= r["alpha_deg"] <= 12]
    print("\n=== Mean Absolute Percentage Error (MAPE) ===")
    print(
        f"Pre-stall (4-12 deg) : Cl MAPE = {mean_valid([r['pct_err_Cl_N9'] for r in pre]):.2f}% (N9) / "
        f"{mean_valid([r['pct_err_Cl_N4p3'] for r in pre]):.2f}% (N4.3) | "
        f"Cd MAPE = {mean_valid([r['pct_err_Cd_N9'] for r in pre]):.2f}% (N9) / "
        f"{mean_valid([r['pct_err_Cd_N4p3'] for r in pre]):.2f}% (N4.3)"
    )
    print(
        f"Full sweep (0-20 deg): Cl MAPE = {mean_valid([r['pct_err_Cl_N9'] for r in records]):.2f}% (N9) / "
        f"{mean_valid([r['pct_err_Cl_N4p3'] for r in records]):.2f}% (N4.3) | "
        f"Cd MAPE = {mean_valid([r['pct_err_Cd_N9'] for r in records]):.2f}% (N9) / "
        f"{mean_valid([r['pct_err_Cd_N4p3'] for r in records]):.2f}% (N4.3)"
    )

    OUT_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_METRICS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"\nSaved detailed error table -> {OUT_METRICS_CSV}")


if __name__ == "__main__":
    main()
