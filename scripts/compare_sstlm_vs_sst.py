#!/usr/bin/env python3
import csv
import re
import sys
from pathlib import Path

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
        "Cl": sum(by_step[k][0] for k in tail) / len(tail),
        "Cd": sum(by_step[k][1] for k in tail) / len(tail),
        "Cd_p": sum(by_step[k][2] for k in tail) / len(tail),
        "Cd_v": sum(by_step[k][3] for k in tail) / len(tail),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sst_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "alpha_sweep_nfwd48"
    sstlm_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else root / "sstlm_4angle_nfwd48"

    header = (
        f"{'Alpha':>5} | "
        f"{'Cl_SST':>8} {'Cl_LM':>8} {'dCl':>8} | "
        f"{'Cd_SST':>8} {'Cd_LM':>8} {'dCd':>8} | "
        f"{'Cdp_SST':>8} {'Cdp_LM':>8} | "
        f"{'Cdv_SST':>8} {'Cdv_LM':>8}"
    )
    print(header)
    print("-" * len(header))

    out_rows: list[dict[str, object]] = []

    for a in ANGLES:
        tag = f"a{int(round(a)):02d}"
        c_sst = sst_dir / f"nfwd48_{tag}"
        c_lm = sstlm_dir / f"sstlm_{tag}"

        m_sst = load_tail_means(c_sst)
        m_lm = load_tail_means(c_lm)

        if m_sst is None or m_lm is None:
            print(f"{a:5.1f} | missing data (SST={m_sst is not None}, SSTLM={m_lm is not None})")
            continue

        d_cl = m_lm["Cl"] - m_sst["Cl"]
        d_cd = m_lm["Cd"] - m_sst["Cd"]

        print(
            f"{a:5.1f} | "
            f"{m_sst['Cl']:8.5f} {m_lm['Cl']:8.5f} {d_cl:+8.5f} | "
            f"{m_sst['Cd']:8.5f} {m_lm['Cd']:8.5f} {d_cd:+8.5f} | "
            f"{m_sst['Cd_p']:8.5f} {m_lm['Cd_p']:8.5f} | "
            f"{m_sst['Cd_v']:8.5f} {m_lm['Cd_v']:8.5f}"
        )

        out_rows.append({
            "alpha_deg": a,
            "Cl_SST": m_sst["Cl"],
            "Cl_SSTLM": m_lm["Cl"],
            "dCl": d_cl,
            "Cd_SST": m_sst["Cd"],
            "Cd_SSTLM": m_lm["Cd"],
            "dCd": d_cd,
            "Cd_p_SST": m_sst["Cd_p"],
            "Cd_p_SSTLM": m_lm["Cd_p"],
            "Cd_v_SST": m_sst["Cd_v"],
            "Cd_v_SSTLM": m_lm["Cd_v"],
        })

    csv_path = root / "sstlm_vs_komegasst_4angle.csv"
    if out_rows:
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)
        print(f"\nSaved comparison CSV to {csv_path}")


if __name__ == "__main__":
    main()
