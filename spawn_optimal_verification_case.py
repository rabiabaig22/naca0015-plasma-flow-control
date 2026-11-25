import argparse
import json
import shutil
from pathlib import Path
import joblib

from generate_phase2_plasma_sweep import (
    TEMPLATE_CASE,
    naca0015_surface_tangent,
    update_angle_of_attack,
    update_fv_options,
)
from optimize_plasma_control import (
    MODEL_PATH,
    TARGET_ALPHA_DEG,
    solve_optimal_actuation,
)

# ==============================================================================
# Spawn Ready-to-Run OpenFOAM URANS Verification Case from Surrogate Optimum
# ==============================================================================
OUT_BASE = Path("phase2_plasma_sweep")


def main():
    parser = argparse.ArgumentParser(
        description="Generate an OpenFOAM URANS verification case from surrogate-optimal plasma parameters."
    )
    parser.add_argument("--alpha", type=float, default=TARGET_ALPHA_DEG, help="Angle of attack in degrees (default: 14.0)")
    parser.add_argument("--penalty", type=float, default=0.0, help="Power penalty weight lambda (0.0 = max L/D, 1.5 = power-aware)")
    parser.add_argument("--v-app", type=float, default=None, help="Optional manual override for V_app [kV]")
    parser.add_argument("--freq", type=float, default=None, help="Optional manual override for frequency [Hz]")
    parser.add_argument("--xc", type=float, default=None, help="Optional manual override for chordwise x/c [-]")
    parser.add_argument("--np", type=int, default=6, help="Number of MPI subdomains for decomposeParDict (default: 6)")
    args = parser.parse_args()

    if not TEMPLATE_CASE.exists():
        raise FileNotFoundError(f"Template case missing: {TEMPLATE_CASE}")

    # Resolve optimal parameters from trained surrogate unless overridden via CLI
    if args.v_app is not None and args.freq is not None and args.xc is not None:
        opt = {
            "V_app_kV": float(args.v_app),
            "freq_Hz": float(args.freq),
            "xc": float(args.xc),
            "source": "CLI_OVERRIDE",
        }
    else:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained surrogate bundle not found: {MODEL_PATH}. Run train_phase2_surrogate.py first.")
        bundle = joblib.load(MODEL_PATH)
        opt = solve_optimal_actuation(bundle, args.alpha, power_penalty=args.penalty)
        opt["source"] = f"SURROGATE_OPT (penalty={args.penalty})"

    v_kv = opt["V_app_kV"]
    freq_hz = opt["freq_Hz"]
    xc = opt["xc"]
    y_surf, tx, ty, theta_deg = naca0015_surface_tangent(xc)

    tag = "maxLD" if args.penalty == 0.0 else f"pen{str(args.penalty).replace('.', 'p')}"
    case_name = f"plasma_opt_a{int(round(args.alpha)):02d}_{tag}"
    dst = OUT_BASE / case_name

    if dst.exists():
        shutil.rmtree(dst)

    shutil.copytree(
        TEMPLATE_CASE,
        dst,
        ignore=shutil.ignore_patterns(
            "processor*", "VTK", "postProcessing", "dynamicCode",
            "log.*", "*.png", "*.py", "DONE",
        ),
    )

    # Patch actuator parameters and freestream angle of attack
    update_fv_options(dst / "system" / "fvOptions", v_kv, freq_hz, xc)
    update_angle_of_attack(dst, args.alpha)

    # Set MPI subdomain count in system/decomposeParDict
    decomp_path = dst / "system" / "decomposeParDict"
    if decomp_path.exists():
        import re
        d_txt = decomp_path.read_text()
        d_txt = re.sub(r"(numberOfSubdomains\s+)\d+(\s*;)", rf"\g<1>{args.np}\2", d_txt)
        decomp_path.write_text(d_txt)

    # Save surrogate prediction metadata alongside the case for post-run error comparison
    meta = {
        "case_name": case_name,
        "alpha_deg": args.alpha,
        "V_app_kV": round(v_kv, 4),
        "freq_Hz": round(freq_hz, 2),
        "xc": round(xc, 5),
        "x0_m": round(xc * 0.15, 6),
        "y0_m": round(y_surf, 6),
        "tHat": [round(tx, 6), round(ty, 6), 0.0],
        "surface_slope_deg": round(theta_deg, 3),
        "surrogate_predictions": {
            k: round(v, 5) for k, v in opt.items() if isinstance(v, float)
        },
    }
    (dst / "surrogate_prediction.json").write_text(json.dumps(meta, indent=2))

    print(f"Created verification case: {dst}")
    print(f"  Optimal Controls -> Vapp = {v_kv:.3f} kV | freq = {freq_hz:.1f} Hz | x/c = {xc:.4f}")
    print(f"  Wall Tangent     -> x0 = {xc * 0.15:.6f} m, y0 = {y_surf:.6f} m, tHat = ({tx:.5f}, {ty:.5f}, 0)")
    if "LD_gpr" in opt:
        print(
            f"  Surrogate Target -> Cl = {opt['Cl_gpr']:.4f} +/- {opt['Cl_95ci']:.4f} | "
            f"Cd = {opt['Cd_gpr']:.5f} +/- {opt['Cd_95ci']:.5f} | "
            f"L/D = {opt['LD_gpr']:.2f} +/- {opt['LD_95ci']:.2f}"
        )
    print("\nTo launch URANS verification:")
    print(f"  cd {dst} && topoSet > log.topoSet 2>&1 && decomposePar -force > log.decomposePar 2>&1 && nohup mpirun -np {args.np} pimpleFoam -parallel > log.pimpleFoam 2>&1 &")


if __name__ == "__main__":
    main()
