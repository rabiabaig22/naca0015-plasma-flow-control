import csv
import itertools
import math
import os
import re
import shutil
from pathlib import Path

# ==============================================================================
# Phase 2 DBD Plasma Actuator Parameter Sweep Generator (NACA 0015, Re = 1.5e5)
# ==============================================================================
TEMPLATE_CASE = Path("sstlm_4angle_nfwd48/plasma_a12_val")
OUT_ROOT = Path("phase2_plasma_sweep")

CHORD = 0.15          # m
U_INF = 15.0          # m/s (Re = 1.5e5 at nu = 1.5e-5 m^2/s)
V_BREAKDOWN = 3.0     # kV breakdown threshold in Shyy/Jayaraman model

# Parameter Grid (3 x 4 x 3 x 3 = 108 cases; compact subset = 36 cases)
ALPHAS_DEG = [12.0, 14.0, 16.0]
VOLTAGES_KV = [6.0, 8.0, 10.0, 12.0]
FREQS_HZ = [1000.0, 2000.0, 3000.0]
XC_POSITIONS = [0.03, 0.05, 0.10]

USE_COMPACT_SUBSET = True


def naca0015_surface_tangent(xc: float):
    """Return (y_surf, tx, ty, theta_deg) on the upper surface at x/c."""
    t = 0.15
    yt_over_c = 5.0 * t * (
        0.2969 * math.sqrt(xc)
        - 0.1260 * xc
        - 0.3516 * (xc ** 2)
        + 0.2843 * (xc ** 3)
        - 0.1036 * (xc ** 4)
    )
    dydx = 5.0 * t * (
        0.5 * 0.2969 / math.sqrt(xc)
        - 0.1260
        - 2.0 * 0.3516 * xc
        + 3.0 * 0.2843 * (xc ** 2)
        - 4.0 * 0.1036 * (xc ** 3)
    )
    theta = math.atan(dydx)
    return yt_over_c * CHORD, math.cos(theta), math.sin(theta), math.degrees(theta)


def build_parameter_grid():
    full = list(itertools.product(ALPHAS_DEG, VOLTAGES_KV, FREQS_HZ, XC_POSITIONS))
    if not USE_COMPACT_SUBSET:
        return full

    selected = []
    for idx, (al, v_kv, freq, xc) in enumerate(full):
        is_ref = (v_kv == 10.0 and freq == 2000.0 and xc == 0.05)
        is_oat = (
            (freq == 2000.0 and xc == 0.05)
            or (v_kv == 10.0 and xc == 0.05)
            or (v_kv == 10.0 and freq == 2000.0)
        )
        is_cross = (idx % 5 == 0)
        if is_ref or is_oat or is_cross:
            selected.append((al, v_kv, freq, xc))
    return sorted(set(selected))


def update_fv_options(fv_path: Path, v_kv: float, freq_hz: float, xc: float):
    """Patch Vapp, alphaColl (freq/2000), x0, y0, and surface slope theta in fvOptions."""
    txt = fv_path.read_text()
    v_volts = v_kv * 1000.0
    alpha_coll = freq_hz / 2000.0  # Calibrated: alphaColl = 1.0 at f = 2000 Hz
    x0 = xc * CHORD
    y0, tx, ty, theta_deg = naca0015_surface_tangent(xc)

    replacements = [
        (r"((?:const\s+)?scalar\s+Vapp\s*=)\s*[^;]+;", rf"\1 {v_volts:.1f};"),
        (r"((?:const\s+)?scalar\s+alphaColl\s*=)\s*[^;]+;", rf"\1 {alpha_coll:.4f};"),
        (r"((?:const\s+)?scalar\s+x0\s*=)\s*[^;]+;", rf"\1 {x0:.6f};"),
        (r"((?:const\s+)?scalar\s+y0\s*=)\s*[^;]+;", rf"\1 {y0:.6f};"),
        (r"((?:const\s+)?scalar\s+theta\s*=)\s*[0-9.+-]+(\s*\*\s*Foam::constant::mathematical::pi)", rf"\1 {theta_deg:.4f}\2"),
    ]
    for pat, rep in replacements:
        txt, n = re.subn(pat, rep, txt)
        if n == 0:
            raise ValueError(f"Pattern not found in {fv_path}: {pat}")
    fv_path.write_text(txt)
    topo_path = fv_path.parent / "topoSetDict"
    if topo_path.exists():
        topo_txt = re.sub(
            r"box\s*\([^)]+\)\s*\([^)]+\)\s*;",
            "box (0.0030 0.0020 -1.0) (0.0250 0.0160 1.0);",
            topo_path.read_text(),
        )
        topo_path.write_text(topo_txt)


def update_angle_of_attack(case_dir: Path, alpha_deg: float):
    """Update freestream U in 0/U and wind axes in system/forceCoeffs or system/controlDict."""
    rad = math.radians(alpha_deg)
    ux = U_INF * math.cos(rad)
    uy = U_INF * math.sin(rad)
    dx, dy = math.cos(rad), math.sin(rad)
    lx, ly = -math.sin(rad), math.cos(rad)

    u_file = case_dir / "0" / "U"
    u_txt = u_file.read_text()
    u_txt = re.sub(
        r"(internalField\s+uniform\s*\()\s*[^)]+(\)\s*;)",
        rf"\g<1>{ux:.6f} {uy:.6f} 0\2",
        u_txt,
    )
    u_txt = re.sub(
        r"(Uinlet\s*\(\s*)[-0-9.eE+\s]+(\)\s*;)",
        rf"\g<1>{ux:.6f} {uy:.6f} 0\2",
        u_txt,
    )
    u_file.write_text(u_txt)

    for fname in ("forceCoeffs", "controlDict"):
        fpath = case_dir / "system" / fname
        if fpath.exists():
            txt = fpath.read_text()
            txt = re.sub(r"(dragDir\s*\()\s*[^)]+(\)\s*;)", rf"\g<1>{dx:.6f} {dy:.6f} 0\2", txt)
            txt = re.sub(r"(liftDir\s*\()\s*[^)]+(\)\s*;)", rf"\g<1>{lx:.6f} {ly:.6f} 0\2", txt)
            fpath.write_text(txt)


def main():
    if not TEMPLATE_CASE.exists():
        raise FileNotFoundError(f"Template case missing: {TEMPLATE_CASE}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    grid = build_parameter_grid()
    manifest_rows = []

    for al, v_kv, freq, xc in grid:
        case_name = (
            f"plasma_a{int(round(al)):02d}"
            f"_v{int(round(v_kv)):02d}"
            f"_f{int(round(freq / 1000.0))}k"
            f"_x{int(round(xc * 100)):02d}"
        )
        dst = OUT_ROOT / case_name
        if dst.exists():
            shutil.rmtree(dst)

        shutil.copytree(
            TEMPLATE_CASE,
            dst,
            ignore=shutil.ignore_patterns(
                "processor*", "VTK", "postProcessing", "dynamicCode",
                "log.*", "*.png", "*.py",
            ),
        )

        update_fv_options(dst / "system" / "fvOptions", v_kv, freq, xc)
        update_angle_of_attack(dst, al)

        y_surf, tx, ty, theta_deg = naca0015_surface_tangent(xc)
        manifest_rows.append({
            "case_name": case_name,
            "Re": 150000,
            "alpha_deg": al,
            "V_app_kV": v_kv,
            "V_eff_kV": max(0.0, v_kv - V_BREAKDOWN),
            "freq_Hz": freq,
            "xc": xc,
            "x_act_m": round(xc * CHORD, 6),
            "y_surf_m": round(y_surf, 6),
            "tangent_angle_deg": round(theta_deg, 3),
            "status": "PENDING",
        })

    manifest_path = OUT_ROOT / "sweep_manifest.csv"
    with open(manifest_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    runner_path = OUT_ROOT / "run_sweep.sh"
    runner_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "NP=${1:-8}\n"
        "for d in plasma_a*/; do\n"
        "  [ -d \"$d\" ] || continue\n"
        "  if [ -f \"$d/DONE\" ]; then\n"
        "    echo \"[SKIP] $d already completed\"\n"
        "    continue\n"
        "  fi\n"
        "  echo \"[RUN] $d on $NP cores...\"\n"
        "  (\n"
        "    cd \"$d\"\n"
        "    sed -i \"s/numberOfSubdomains.*/numberOfSubdomains $NP;/\" system/decomposeParDict\n"
        "    topoSet > log.topoSet 2>&1
    decomposePar -force > log.decomposePar 2>&1\n"
        "    mpirun -np \"$NP\" pimpleFoam -parallel > log.pimpleFoam 2>&1\n"
        "    touch DONE\n"
        "  )\n"
        "done\n"
    )
    os.chmod(runner_path, 0o755)

    print(f"Generated {len(manifest_rows)} plasma sweep cases in {OUT_ROOT}/")
    print(f"Manifest saved: {manifest_path}")
    print(f"Cloud batch runner saved: {runner_path}")


if __name__ == "__main__":
    main()
