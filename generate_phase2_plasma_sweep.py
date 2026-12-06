import csv
import itertools
import math
import os
import re
import shutil
from pathlib import Path

# ==============================================================================
# Amended Phase 2 DBD Plasma Actuator Sweep Generator (NACA 0015, c = 0.10 m, Re = 1e5)
# ==============================================================================
BASE_MESH_CASE = Path("phase1_c010_template")
PLASMA_REF_CASE = Path("sstlm_4angle_nfwd48/plasma_a12_val")
OUT_ROOT = Path("phase2_re100k_sweep")

CHORD = 0.10          # m (100 mm per technical manual)
SPAN_2D = 0.01        # m (10 mm 2D slice thickness -> Aref = 0.001 m^2)
U_INF = 15.0          # m/s (Re = 100,000 at nu = 1.5e-5 m^2/s)
V_BREAKDOWN = 3.0     # kV breakdown threshold in Shyy/Jayaraman model

# Manual-aligned parameter grid: AoA 10-20 deg, Voltage 7-15 kV, x/c = 0.03, 0.05, 0.10
ALPHAS_DEG = [10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
VOLTAGES_KV = [7.0, 9.0, 11.0, 13.0, 15.0]
FREQS_HZ = [1000.0, 2000.0, 3000.0]
XC_POSITIONS = [0.03, 0.05, 0.10]

USE_COMPACT_SUBSET = True


def naca0015_surface_tangent(xc: float):
    """Return (y_surf, tx, ty, theta_deg) on the upper surface at x/c for c = 0.10 m."""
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
        # Reference operating point (11 kV, 2000 Hz, x/c = 0.05) + one-at-a-time sweeps + sparse cross-terms
        is_ref = (v_kv == 11.0 and freq == 2000.0 and xc == 0.05)
        is_oat = (
            (freq == 2000.0 and xc == 0.05)
            or (v_kv == 11.0 and xc == 0.05)
            or (v_kv == 11.0 and freq == 2000.0)
        )
        is_cross = (idx % 9 == 0)
        if is_ref or is_oat or is_cross:
            selected.append((al, v_kv, freq, xc))
    return sorted(set(selected))


def configure_transient_plasma_files(case_dir: Path):
    """Copy transient pimpleFoam dictionaries & Shyy fvOptions onto the c = 0.10 m mesh."""
    for fname in ("fvOptions", "topoSetDict", "controlDict", "fvSchemes", "fvSolution", "decomposeParDict"):
        src = PLASMA_REF_CASE / "system" / fname
        if src.exists():
            shutil.copy2(src, case_dir / "system" / fname)

    # Enforce c = 0.10 m reference length and area in controlDict
    cd_path = case_dir / "system" / "controlDict"
    cd_txt = cd_path.read_text()
    cd_txt = re.sub(r"lRef\s+[0-9.eE+-]+\s*;", f"lRef            {CHORD};", cd_txt)
    cd_txt = re.sub(r"Aref\s+[0-9.eE+-]+\s*;", f"Aref            {CHORD * SPAN_2D:.6f};", cd_txt)
    cd_path.write_text(cd_txt)


def update_fv_options(fv_path: Path, v_kv: float, freq_hz: float, xc: float):
    """Patch Vapp, alphaColl (freq/2000), x0, y0, theta, and c=0.10m topoSetDict box."""
    txt = fv_path.read_text()
    v_volts = v_kv * 1000.0
    alpha_coll = freq_hz / 2000.0 if v_kv > 0 else 0.0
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

    # Bounding box covering x/c in [0.02, 0.16] on c = 0.10 m upper surface (y in [0.0015, 0.012])
    topo_path = fv_path.parent / "topoSetDict"
    if topo_path.exists():
        topo_txt = re.sub(
            r"box\s*\([^)]+\)\s*\([^)]+\)\s*;",
            "box (0.0020 0.0015 -1.0) (0.0170 0.0120 1.0);",
            topo_path.read_text(),
        )
        topo_path.write_text(topo_txt)


def update_angle_of_attack(case_dir: Path, alpha_deg: float):
    """Update freestream U in 0/U and wind axes in system/controlDict."""
    rad = math.radians(alpha_deg)
    ux = U_INF * math.cos(rad)
    uy = U_INF * math.sin(rad)
    dx, dy = math.cos(rad), math.sin(rad)
    lx, ly = -math.sin(rad), math.cos(rad)
    vec_pat = r"\(\s*[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?(?:\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?){2}\s*\)"

    u_file = case_dir / "0" / "U"
    u_txt = u_file.read_text()
    vec_str = f"({ux:.8f} {uy:.8f} 0)"
    for key in ("Uinlet", "internalField", "value", "freestreamValue"):
        pat = rf"(\bUinlet\s*){vec_pat}" if key == "Uinlet" else rf"(\b{key}\s+uniform\s*){vec_pat}"
        u_txt = re.sub(pat, rf"\g<1>{vec_str}", u_txt)
    u_file.write_text(u_txt)

    for fname in ("forceCoeffs", "controlDict"):
        fpath = case_dir / "system" / fname
        if fpath.exists():
            txt = fpath.read_text()
            txt = re.sub(rf"(\bdragDir\s*){vec_pat}", rf"\g<1>({dx:.8f} {dy:.8f} 0)", txt)
            txt = re.sub(rf"(\bliftDir\s*){vec_pat}", rf"\g<1>({lx:.8f} {ly:.8f} 0)", txt)
            fpath.write_text(txt)


def clone_and_configure_case(case_name: str, al: float, v_kv: float, freq: float, xc: float):
    dst = OUT_ROOT / case_name
    if dst.exists():
        shutil.rmtree(dst)

    shutil.copytree(
        BASE_MESH_CASE,
        dst,
        ignore=shutil.ignore_patterns(
            "processor*", "VTK", "postProcessing", "dynamicCode",
            "log.*", "*.png", "*.py",
        ),
    )
    configure_transient_plasma_files(dst)
    update_fv_options(dst / "system" / "fvOptions", v_kv, freq, xc)
    update_angle_of_attack(dst, al)


def main():
    if not BASE_MESH_CASE.exists():
        raise FileNotFoundError(f"Base c=0.10m mesh case missing: {BASE_MESH_CASE}")
    if not PLASMA_REF_CASE.exists():
        raise FileNotFoundError(f"Reference plasma case missing: {PLASMA_REF_CASE}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    # 1. Generate transient unactuated baselines (v00) at each AoA (10-20 deg)
    for al in ALPHAS_DEG:
        bname = f"baseline_a{int(round(al)):02d}_v00"
        clone_and_configure_case(bname, al, 0.0, 2000.0, 0.05)
        y_surf, _, _, theta_deg = naca0015_surface_tangent(0.05)
        manifest_rows.append({
            "case_name": bname,
            "Re": 100000,
            "chord_m": CHORD,
            "alpha_deg": al,
            "V_app_kV": 0.0,
            "V_eff_kV": 0.0,
            "freq_Hz": 0.0,
            "xc": 0.05,
            "x_act_m": round(0.05 * CHORD, 6),
            "y_surf_m": round(y_surf, 6),
            "tangent_angle_deg": round(theta_deg, 3),
            "status": "PENDING",
        })

    # 2. Generate active plasma sweep cases (7-15 kV, x/c = 0.03, 0.05, 0.10)
    grid = build_parameter_grid()
    for al, v_kv, freq, xc in grid:
        case_name = (
            f"plasma_a{int(round(al)):02d}"
            f"_v{int(round(v_kv)):02d}"
            f"_f{int(round(freq / 1000.0))}k"
            f"_x{int(round(xc * 100)):02d}"
        )
        clone_and_configure_case(case_name, al, v_kv, freq, xc)
        y_surf, _, _, theta_deg = naca0015_surface_tangent(xc)
        manifest_rows.append({
            "case_name": case_name,
            "Re": 100000,
            "chord_m": CHORD,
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

    # Prioritized batch runner: baselines first -> 15/13/11/9 kV -> 7 kV
    runner_path = OUT_ROOT / "run_sweep.sh"
    runner_path.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "NP=${1:-8}\n"
        "run_one() {\n"
        "  local d=\"$1\"\n"
        "  [ -d \"$d\" ] || return 0\n"
        "  if [ -f \"$d/DONE\" ]; then\n"
        "    echo \"[SKIP] $d already completed\"\n"
        "    return 0\n"
        "  fi\n"
        "  echo \"[RUN] $d on $NP cores...\"\n"
        "  (\n"
        "    cd \"$d\"\n"
        "    sed -i \"s/numberOfSubdomains.*/numberOfSubdomains $NP;/\" system/decomposeParDict\n"
        "    topoSet > log.topoSet 2>&1\n"
        "    decomposePar -force > log.decomposePar 2>&1\n"
        "    mpirun -np \"$NP\" pimpleFoam -parallel > log.pimpleFoam 2>&1\n"
        "    rm -rf processor*\n"
        "    touch DONE\n"
        "  )\n"
        "}\n"
        "for d in baseline_a*_v00/; do run_one \"$d\"; done\n"
        "for v in v15 v13 v11 v09 v07; do\n"
        "  for d in plasma_a*_${v}_*/; do run_one \"$d\"; done\n"
        "done\n"
    )
    os.chmod(runner_path, 0o755)

    print(f"Generated {len(manifest_rows)} total cases ({len(ALPHAS_DEG)} baselines + {len(grid)} active) in {OUT_ROOT}/")
    print(f"Manifest saved: {manifest_path}")
    print(f"Prioritized runner saved: {runner_path}")


if __name__ == "__main__":
    main()
