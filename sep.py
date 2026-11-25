import glob
import os
import subprocess
import numpy as np
import pyvista as pv

CHORD = 0.15

CASES = [
    ("SST (a08_sst)", "naca0015_re1e5/a08_sst", "simpleFoam"),
    ("SST-LM (sstlm_a08_relax)", "sstlm_4angle_nfwd48/sstlm_a08_relax", "pimpleFoam"),
]

def latest_time_dir(case_dir):
    times = []
    for entry in os.listdir(case_dir):
        p = os.path.join(case_dir, entry)
        if os.path.isdir(p):
            try:
                val = float(entry)
                if val > 0:
                    times.append((val, entry))
            except ValueError:
                pass
    if not times:
        raise RuntimeError(f"No positive time directories in {case_dir}")
    times.sort(key=lambda x: x[0])
    return times[-1][1]

def find_vtp(case_dir, t_str):
    vtk_root = os.path.join(case_dir, "VTK")
    if not os.path.isdir(vtk_root):
        return []
    candidates = [
        p for p in glob.glob(os.path.join(vtk_root, "**", "*airfoil*.vtp"), recursive=True)
        if t_str in os.path.basename(p) or f"_{t_str}" in p or f"={t_str}" in p
    ]
    if not candidates:
        candidates = glob.glob(os.path.join(vtk_root, "**", "*airfoil*.vtp"), recursive=True)
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates

def ensure_wss_and_vtk(case_dir, t_str, solver):
    wss_path = os.path.join(case_dir, t_str, "wallShearStress")
    if not os.path.exists(wss_path):
        subprocess.run(
            [solver, "-postProcess", "-func", "wallShearStress", "-time", t_str],
            cwd=case_dir,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    vtk_matches = find_vtp(case_dir, t_str)
    if not vtk_matches:
        subprocess.run(
            ["foamToVTK", "-time", t_str, "-no-internal", "-patches", "(airfoil)"],
            cwd=case_dir,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        vtk_matches = find_vtp(case_dir, t_str)
    if not vtk_matches:
        all_vtk = glob.glob(os.path.join(case_dir, "VTK", "**", "*"), recursive=True)
        raise RuntimeError(
            f"No airfoil .vtp found for {case_dir} at time {t_str}. VTK contents: {all_vtk[:15]}"
        )
    return vtk_matches[0]

def find_separation(vtp_path):
    mesh = pv.read(vtp_path)
    if mesh.n_cells == 0:
        raise RuntimeError(f"Empty mesh in {vtp_path}")

    if "wallShearStress" in mesh.cell_data:
        wss = np.asarray(mesh.cell_data["wallShearStress"])
        centers = mesh.cell_centers().points
        normals = mesh.cell_normals
    elif "wallShearStress" in mesh.point_data:
        wss = np.asarray(mesh.point_data["wallShearStress"])
        centers = mesh.points
        poly = mesh.extract_surface().compute_normals(
            point_normals=True, cell_normals=False, auto_orient_normals=True
        )
        normals = np.asarray(poly.point_data["Normals"])
    else:
        raise RuntimeError(
            f"wallShearStress not found in {vtp_path}. "
            f"cell={list(mesh.cell_data.keys())}, point={list(mesh.point_data.keys())}"
        )

    if normals is None or len(normals) != len(centers):
        surf = mesh.extract_surface().compute_normals(
            cell_normals=True, point_normals=False, auto_orient_normals=True
        )
        normals = np.asarray(surf.cell_data["Normals"])

    chord_dir = np.array([1.0, 0.0, 0.0])
    tangents = chord_dir - np.sum(chord_dir * normals, axis=1, keepdims=True) * normals
    t_norm = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = np.where(t_norm > 1e-12, tangents / np.maximum(t_norm, 1e-12), chord_dir)

    tau_t = np.sum(wss * tangents, axis=1)
    x = centers[:, 0]
    y = centers[:, 1]
    xc = x / CHORD

    mask = y >= 0.0
    if not np.any(mask):
        mask = np.ones_like(x, dtype=bool)

    idx = np.argsort(x[mask])
    xc_s = xc[mask][idx]
    tau_s = tau_t[mask][idx]

    sep_xc = None
    for i in range(len(tau_s) - 1):
        if xc_s[i] > 0.01 and tau_s[i] > 0.0 and tau_s[i + 1] <= 0.0:
            denom = tau_s[i] - tau_s[i + 1]
            frac = (tau_s[i] / denom) if abs(denom) > 1e-15 else 0.0
            sep_xc = float(xc_s[i] + frac * (xc_s[i + 1] - xc_s[i]))
            break

    return {
        "xc_min": float(xc_s.min()),
        "xc_max": float(xc_s.max()),
        "tau_t_min": float(tau_s.min()),
        "tau_t_max": float(tau_s.max()),
        "sep_xc": sep_xc,
    }

for label, rel_case, solver in CASES:
    case_dir = os.path.join(os.getcwd(), rel_case)
    t_str = latest_time_dir(case_dir)
    vtp_path = ensure_wss_and_vtk(case_dir, t_str, solver)
    res = find_separation(vtp_path)
    sep_str = f"{res['sep_xc']:.4f}" if res["sep_xc"] is not None else "None (no reversal on upper surface)"
    print(
        f"{label} | time={t_str} | file={os.path.relpath(vtp_path, case_dir)} "
        f"| x/c in [{res['xc_min']:.3f}, {res['xc_max']:.3f}] "
        f"| tau_t in [{res['tau_t_min']:.4f}, {res['tau_t_max']:.4f}] | sep x/c = {sep_str}"
    )
