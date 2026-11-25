import csv
import math
import os
import re
import shutil

CHORD = 0.15       # m
NU = 1.5e-5        # m^2/s (Re = U_inf * CHORD / NU = 1e4 * U_inf)

# Template cases from Phase 1
STEADY_TEMPLATE = "sstlm_4angle_nfwd48/sstlm_a08_relax"
URANS_TEMPLATE = "sstlm_4angle_nfwd48/sstlm_a12_urans"
OUT_ROOT = "phase2_sweep"

# Training Grid: 4 Re x 11 alpha = 44 cases
TRAIN_RE_LIST = [1.0e5, 1.5e5, 2.25e5, 3.0e5]
TRAIN_ALPHAS = [0.0, 4.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 16.0]

# Held-Out Validation Grid: 6 unseen cases
VAL_CASES = [
    (5.0, 1.5e5),
    (10.5, 1.5e5),
    (11.5, 2.25e5),
    (13.5, 2.25e5),
    (7.0, 1.8e5),
    (12.5, 1.8e5),
]


def format_vec(x: float, y: float, z: float = 0.0) -> str:
    return f"({x:.8f} {y:.8f} {z:.8f})"


def copy_clean_template(src_dir: str, dst_dir: str):
    """Copy constant/, system/, and 0/ (or latest initial field) without old time/processor dirs."""
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(dst_dir, exist_ok=True)

    for folder in ["constant", "system", "0"]:
        src_sub = os.path.join(src_dir, folder)
        if os.path.isdir(src_sub):
            shutil.copytree(src_sub, os.path.join(dst_dir, folder))
        elif folder == "0":
            # Fallback if template uses 0.orig
            src_orig = os.path.join(src_dir, "0.orig")
            if os.path.isdir(src_orig):
                shutil.copytree(src_orig, os.path.join(dst_dir, "0"))
            else:
                raise FileNotFoundError(f"Neither 0/ nor 0.orig/ found in {src_dir}")


def update_velocity_file(u_path: str, u_inf: float, alpha_deg: float):
    """Update internalField and inlet/freestream velocity vectors in 0/U."""
    rad = math.radians(alpha_deg)
    ux = u_inf * math.cos(rad)
    uy = u_inf * math.sin(rad)
    vec_str = format_vec(ux, uy, 0.0)

    with open(u_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Replace internalField uniform (...)
    text = re.sub(
        r"(internalField\s+uniform\s*)\([^)]+\)",
        rf"\g<1>{vec_str}",
        text,
    )

    # Replace freestreamValue / inlet value uniform (...) inside boundaryField
    text = re.sub(
        r"((?:value|freestreamValue)\s+uniform\s*)\([^)]+\)",
        rf"\g<1>{vec_str}",
        text,
    )

    with open(u_path, "w", encoding="utf-8") as f:
        f.write(text)


def update_control_dict(cd_path: str, u_inf: float, alpha_deg: float, is_urans: bool):
    """Set solver application, endTime, writeInterval, magUInf, dragDir, and liftDir."""
    rad = math.radians(alpha_deg)
    drag_str = format_vec(math.cos(rad), math.sin(rad), 0.0)
    lift_str = format_vec(-math.sin(rad), math.cos(rad), 0.0)

    t_conv = CHORD / u_inf

    if is_urans:
        application = "pimpleFoam"
        end_time = round(40.0 * t_conv, 6)        # 40 convective passes (e.g., 0.40s at 15 m/s)
        write_interval = round(5.0 * t_conv, 6)   # Save snapshot every 5 convective passes
        fc_start_time = round(10.0 * t_conv, 6)   # Log forces across full run or post-transient
    else:
        application = "simpleFoam"
        end_time = 5000
        write_interval = 1000
        fc_start_time = 0

    with open(cd_path, "r", encoding="utf-8") as f:
        text = f.read()

    text = re.sub(r"(application\s+)\S+;", rf"\g<1>{application};", text)
    text = re.sub(r"(endTime\s+)[^;]+;", rf"\g<1>{end_time};", text, count=1)
    text = re.sub(r"(writeInterval\s+)[^;]+;", rf"\g<1>{write_interval};", text, count=1)

    # Update forceCoeffs dictionary entries
    text = re.sub(r"(magUInf\s+)[^;]+;", rf"\g<1>{u_inf:.6f};", text)
    text = re.sub(r"(dragDir\s*)\([^)]+\);", rf"\g<1>{drag_str};", text)
    text = re.sub(r"(liftDir\s*)\([^)]+\);", rf"\g<1>{lift_str};", text)

    # Ensure forceCoeffs writes at every step/iteration for clean averaging
    if is_urans:
        text = re.sub(r"(timeStart\s+)[^;]+;", rf"\g<1>0;", text)

    with open(cd_path, "w", encoding="utf-8") as f:
        f.write(text)

    return application, end_time, t_conv, fc_start_time


def build_case_list():
    cases = []
    for re_val in TRAIN_RE_LIST:
        for alpha in TRAIN_ALPHAS:
            cases.append(("train", alpha, re_val))
    for alpha, re_val in VAL_CASES:
        cases.append(("val", alpha, re_val))
    return cases


def main():
    for tpl in [STEADY_TEMPLATE, URANS_TEMPLATE]:
        if not os.path.isdir(tpl):
            raise FileNotFoundError(f"Template directory not found: {tpl}")

    os.makedirs(OUT_ROOT, exist_ok=True)
    manifest_rows = []
    run_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        'NP="${1:-6}"',
        'echo "Running Phase 2 sweep with $NP MPI ranks per case..."',
        "",
    ]

    for split, alpha, re_val in build_case_list():
        u_inf = re_val * NU / CHORD
        is_urans = alpha >= 10.0
        regime = "urans" if is_urans else "steady"
        tpl_dir = URANS_TEMPLATE if is_urans else STEADY_TEMPLATE

        re_tag = f"re{re_val / 1e5:.2f}e5".replace(".00", "")
        a_tag = f"a{alpha:04.1f}".replace(".0", "")
        case_name = f"{split}_{re_tag}_{a_tag}_{regime}"
        case_dir = os.path.join(OUT_ROOT, case_name)

        copy_clean_template(tpl_dir, case_dir)
        update_velocity_file(os.path.join(case_dir, "0", "U"), u_inf, alpha)
        app, end_t, t_conv, avg_start = update_control_dict(
            os.path.join(case_dir, "system", "controlDict"), u_inf, alpha, is_urans
        )

        manifest_rows.append({
            "case_name": case_name,
            "split": split,
            "alpha_deg": f"{alpha:.1f}",
            "Re": f"{re_val:.0f}",
            "U_inf_ms": f"{u_inf:.4f}",
            "regime": regime,
            "solver": app,
            "t_conv_s": f"{t_conv:.6f}",
            "end_time": str(end_t),
            "avg_start_time": str(avg_start) if is_urans else "4000",
        })

        log_file = f"log.{app}"
        run_lines.extend([
            f'echo "=== [{split.upper()}] {case_name} (alpha={alpha} deg, Re={re_val:.0f}, U={u_inf:.2f} m/s) ==="',
            f"(cd {case_dir} && decomposePar -force > log.decomposePar && mpirun -np $NP {app} -parallel > {log_file} && reconstructPar -latestTime > log.reconstructPar)",
        ])

    manifest_path = os.path.join(OUT_ROOT, "phase2_sweep_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    script_path = os.path.join(OUT_ROOT, "run_phase2_batch.sh")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write("\n".join(run_lines) + "\n")
    os.chmod(script_path, 0o755)

    n_steady = sum(1 for r in manifest_rows if r["regime"] == "steady")
    n_urans = sum(1 for r in manifest_rows if r["regime"] == "urans")
    print(f"Generated {len(manifest_rows)} cases in {os.path.abspath(OUT_ROOT)}:")
    print(f"  - Steady simpleFoam cases (alpha <= 9 deg): {n_steady}")
    print(f"  - URANS pimpleFoam cases (alpha >= 10 deg): {n_urans}")
    print(f"  - Manifest : {manifest_path}")
    print(f"  - Batch run: {script_path}")


if __name__ == "__main__":
    main()
