#!/usr/bin/env python3
import csv
import math
import re
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ANGLES = [0.0, 4.0, 8.0, 14.0]
PATCH_NAME = "airfoil"
FIELD_CANDIDATES = ["gammaInt", "gamma"]
TRANSITION_THRESHOLD = 0.5


def numeric_time_dirs(case_dir: Path) -> list[tuple[float, Path]]:
    times: list[tuple[float, Path]] = []
    for p in case_dir.iterdir():
        if not p.is_dir():
            continue
        name = p.name
        if name in {"0", "constant", "postProcessing", "system"} or name.startswith("processor"):
            continue
        try:
            t_val = float(name)
        except ValueError:
            continue
        if t_val > 0:
            times.append((t_val, p))
    times.sort(key=lambda item: item[0])
    return times


def strip_foam_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//.*", "", text)
    return text


def parse_scalar_list_values(raw_vals: str, expected_n: int) -> np.ndarray:
    tokens = raw_vals.strip().split()
    vals: list[float] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.endswith("*"):
            cnt = int(tok[:-1])
            val = float(tokens[i + 1])
            vals.extend([val] * cnt)
            i += 2
        elif "*" in tok and re.match(r"^\d+\*[+-]?\d", tok):
            cnt_s, val_s = tok.split("*", 1)
            vals.extend([float(val_s)] * int(cnt_s))
            i += 1
        else:
            vals.append(float(tok))
            i += 1
    arr = np.asarray(vals, dtype=float)
    if expected_n > 0 and arr.size != expected_n:
        raise ValueError(f"Expected {expected_n} values, parsed {arr.size}")
    return arr


def parse_vector_list(text: str) -> np.ndarray:
    cleaned = strip_foam_comments(text)
    m = re.search(r"(\d+)\s*\(\s*(.*?)\s*\)\s*$", cleaned, flags=re.S)
    if not m:
        raise ValueError("Could not parse vector list")
    n = int(m.group(1))
    body = m.group(2)
    triplets = re.findall(r"\(\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*\)", body)
    arr = np.asarray([[float(a), float(b), float(c)] for a, b, c in triplets], dtype=float)
    if arr.shape[0] != n:
        raise ValueError(f"Vector count mismatch: expected {n}, got {arr.shape[0]}")
    return arr


def extract_patch_block(body: str, patch_name: str) -> str | None:
    pattern = rf"\b{re.escape(patch_name)}\s*\{{"
    m = re.search(pattern, body)
    if not m:
        return None
    start = m.end()
    depth = 1
    idx = start
    while idx < len(body) and depth > 0:
        if body[idx] == "{":
            depth += 1
        elif body[idx] == "}":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return body[start : idx - 1]


def read_internal_scalar_field(field_path: Path) -> tuple[str, float | np.ndarray]:
    raw = strip_foam_comments(field_path.read_text(errors="ignore"))
    m_uni = re.search(
        r"\binternalField\s+uniform\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*;",
        raw,
    )
    if m_uni:
        return ("uniform", float(m_uni.group(1)))

    m_non = re.search(
        r"\binternalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*[\(\{]\s*(.*?)\s*[\)\}]\s*;",
        raw,
        flags=re.S,
    )
    if m_non:
        n = int(m_non.group(1))
        arr = parse_scalar_list_values(m_non.group(2).strip(), n)
        return ("nonuniform", arr)

    raise ValueError(f"Could not parse internalField in {field_path}")


def read_patch_owner_cells(case_dir: Path, patch_name: str) -> np.ndarray:
    pm = case_dir / "constant" / "polyMesh"
    b_raw = strip_foam_comments((pm / "boundary").read_text(errors="ignore"))
    m_b = re.search(r"\b\d+\s*\(\s*(.*?)\s*\)\s*$", b_raw, flags=re.S)
    if not m_b:
        raise ValueError("Could not parse polyMesh/boundary")
    p_block = extract_patch_block(m_b.group(1), patch_name)
    if p_block is None:
        raise ValueError(f"Patch '{patch_name}' not found in polyMesh/boundary")
    m_nf = re.search(r"\bnFaces\s+(\d+)\s*;", p_block)
    m_sf = re.search(r"\bstartFace\s+(\d+)\s*;", p_block)
    if not m_nf or not m_sf:
        raise ValueError(f"Missing nFaces/startFace for '{patch_name}'")
    n_faces = int(m_nf.group(1))
    start_face = int(m_sf.group(1))

    o_raw = strip_foam_comments((pm / "owner").read_text(errors="ignore"))
    m_o = re.search(r"\b(\d+)\s*[\(\{]\s*(.*?)\s*[\)\}]\s*$", o_raw, flags=re.S)
    if not m_o:
        raise ValueError("Could not parse polyMesh/owner")
    owner_all = parse_scalar_list_values(m_o.group(2).strip(), int(m_o.group(1))).astype(int)
    return owner_all[start_face : start_face + n_faces]


def read_patch_scalar_field(field_path: Path, patch_name: str, case_dir: Path | None = None) -> np.ndarray:
    raw = strip_foam_comments(field_path.read_text(errors="ignore"))
    m_bf = re.search(r"\bboundaryField\s*\{", raw)
    if not m_bf:
        raise ValueError(f"No boundaryField in {field_path}")
    bf_body = raw[m_bf.end() :]
    patch_block = extract_patch_block(bf_body, patch_name)
    if patch_block is None:
        raise ValueError(f"Patch '{patch_name}' not found in {field_path}")

    m_nonuniform = re.search(
        r"\bvalue\s+nonuniform\s+List<scalar>\s+(\d+)\s*[\(\{]\s*(.*?)\s*[\)\}]\s*;",
        patch_block,
        flags=re.S,
    )
    if m_nonuniform:
        n = int(m_nonuniform.group(1))
        body = m_nonuniform.group(2).strip()
        if not body:
            return np.zeros(n, dtype=float)
        return parse_scalar_list_values(body, n)

    m_uniform = re.search(
        r"\bvalue\s+uniform\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*;",
        patch_block,
    )
    if m_uniform:
        return np.asarray([float(m_uniform.group(1))], dtype=float)

    kind, internal_val = read_internal_scalar_field(field_path)
    if kind == "uniform":
        return np.asarray([float(internal_val)], dtype=float)
    if case_dir is not None:
        owner_cells = read_patch_owner_cells(case_dir, patch_name)
        return np.asarray(internal_val, dtype=float)[owner_cells]

    raise ValueError(f"Could not parse scalar value on '{patch_name}' in {field_path}")


def read_patch_centers_from_C(c_path: Path, patch_name: str) -> np.ndarray:
    raw = strip_foam_comments(c_path.read_text(errors="ignore"))
    m_bf = re.search(r"\bboundaryField\s*\{", raw)
    if not m_bf:
        raise ValueError(f"No boundaryField in {c_path}")
    patch_block = extract_patch_block(raw[m_bf.end() :], patch_name)
    if patch_block is None:
        raise ValueError(f"Patch '{patch_name}' not found in {c_path}")
    m_vec = re.search(r"\bvalue\s+nonuniform\s+List<vector>\s+(\d+\s*\(.*?\))\s*;", patch_block, flags=re.S)
    if not m_vec:
        raise ValueError(f"No nonuniform List<vector> for '{patch_name}' in {c_path}")
    return parse_vector_list(m_vec.group(1))


def read_patch_centers_from_polymesh(case_dir: Path, patch_name: str) -> np.ndarray:
    pm = case_dir / "constant" / "polyMesh"
    pts_raw = strip_foam_comments((pm / "points").read_text(errors="ignore"))
    m_pts = re.search(r"\b(\d+)\s*\(\s*(.*?)\s*\)\s*$", pts_raw, flags=re.S)
    if not m_pts:
        raise ValueError("Could not parse polyMesh/points")
    n_pts = int(m_pts.group(1))
    triplets = re.findall(r"\(\s*([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s+([+-]?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\s*\)", m_pts.group(2))
    points = np.asarray([[float(a), float(b), float(c)] for a, b, c in triplets], dtype=float)
    if points.shape[0] != n_pts:
        raise ValueError("Points count mismatch")

    b_raw = strip_foam_comments((pm / "boundary").read_text(errors="ignore"))
    m_b = re.search(r"\b\d+\s*\(\s*(.*?)\s*\)\s*$", b_raw, flags=re.S)
    if not m_b:
        raise ValueError("Could not parse polyMesh/boundary")
    b_body = m_b.group(1)
    p_block = extract_patch_block(b_body, patch_name)
    if p_block is None:
        raise ValueError(f"Patch '{patch_name}' not found in polyMesh/boundary")

    m_nf = re.search(r"\bnFaces\s+(\d+)\s*;", p_block)
    m_sf = re.search(r"\bstartFace\s+(\d+)\s*;", p_block)
    if not m_nf or not m_sf:
        raise ValueError(f"Missing nFaces/startFace for '{patch_name}'")
    n_faces = int(m_nf.group(1))
    start_face = int(m_sf.group(1))

    f_raw = strip_foam_comments((pm / "faces").read_text(errors="ignore"))
    m_f = re.search(r"\b(\d+)\s*\(\s*(.*?)\s*\)\s*$", f_raw, flags=re.S)
    if not m_f:
        raise ValueError("Could not parse polyMesh/faces")
    face_matches = re.findall(r"(\d+)\s*\(([^)]*)\)", m_f.group(2))
    if len(face_matches) < start_face + n_faces:
        raise ValueError("Faces list shorter than patch range")

    centers = np.zeros((n_faces, 3), dtype=float)
    for idx in range(n_faces):
        _, vert_str = face_matches[start_face + idx]
        v_ids = [int(v) for v in vert_str.strip().split()]
        centers[idx] = points[v_ids].mean(axis=0)
    return centers


def estimate_transition_xc(xc: np.ndarray, gamma: np.ndarray, thresh: float = TRANSITION_THRESHOLD) -> float | None:
    if xc.size == 0 or gamma.size == 0:
        return None
    order = np.argsort(xc)
    x_s = xc[order]
    g_s = gamma[order]
    idx = np.flatnonzero(g_s >= thresh)
    if idx.size == 0:
        return None
    i0 = int(idx[0])
    if i0 == 0 or g_s[i0] == g_s[i0 - 1]:
        return float(x_s[i0])
    frac = (thresh - g_s[i0 - 1]) / (g_s[i0] - g_s[i0 - 1])
    return float(x_s[i0 - 1] + frac * (x_s[i0] - x_s[i0 - 1]))


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sstlm_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "sstlm_4angle_nfwd48"

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8), dpi=160)
    fig.suptitle(f"Surface Intermittency Along Chord (x/c) at latestTime ({PATCH_NAME})", fontsize=13, fontweight="bold")

    summary_rows: list[dict[str, object]] = []
    plotted_any = False

    for ax, a in zip(axes.flat, ANGLES):
        tag = f"a{int(round(a)):02d}"
        case_dir = sstlm_dir / f"sstlm_{tag}"
        times = numeric_time_dirs(case_dir) if case_dir.exists() else []

        if not times:
            ax.set_title(f"α = {a:.0f}° (no time folder yet)")
            ax.text(0.5, 0.5, "Pending", ha="center", va="center", transform=ax.transAxes)
            ax.grid(True, alpha=0.3)
            continue

        t_val, t_dir = times[-1]
        field_name = None
        field_path = None
        for cand in FIELD_CANDIDATES:
            p = t_dir / cand
            if p.exists():
                field_name = cand
                field_path = p
                break

        if field_path is None or field_name is None:
            ax.set_title(f"α = {a:.0f}° (t={t_val:g}, no gammaInt/gamma)")
            ax.grid(True, alpha=0.3)
            continue

        gamma_vals = read_patch_scalar_field(field_path, PATCH_NAME, case_dir)
        c_file = t_dir / "C"
        if c_file.exists():
            centers = read_patch_centers_from_C(c_file, PATCH_NAME)
        else:
            centers = read_patch_centers_from_polymesh(case_dir, PATCH_NAME)

        if gamma_vals.size == 1 and centers.shape[0] > 1:
            gamma_vals = np.full(centers.shape[0], float(gamma_vals[0]), dtype=float)

        if centers.shape[0] != gamma_vals.size:
            raise ValueError(f"Face count mismatch in {case_dir} at t={t_val:g}: {centers.shape[0]} vs {gamma_vals.size}")

        # Rotate coordinates into airfoil chord frame if angle of attack was applied by rotating flow or geometry:
        # In standard CFD sweeps with fixed airfoil chord along x, normalize x over [x_min, x_max]
        x_raw = centers[:, 0]
        y_raw = centers[:, 1]
        x_min, x_max = float(np.min(x_raw)), float(np.max(x_raw))
        chord = max(x_max - x_min, 1e-12)
        xc = np.clip((x_raw - x_min) / chord, 0.0, 1.0)

        # Camber/thickness split: if airfoil rotated by +alpha, y_camber ~ x * tan(alpha_rad); here standard NACA 0015 is symmetric
        y_mid = 0.5 * (np.max(y_raw) + np.min(y_raw))
        upper_mask = y_raw >= y_mid
        lower_mask = ~upper_mask

        xc_u, g_u = xc[upper_mask], gamma_vals[upper_mask]
        xc_l, g_l = xc[lower_mask], gamma_vals[lower_mask]

        ord_u = np.argsort(xc_u)
        ord_l = np.argsort(xc_l)

        xc_tr_u = estimate_transition_xc(xc_u, g_u, TRANSITION_THRESHOLD)
        xc_tr_l = estimate_transition_xc(xc_l, g_l, TRANSITION_THRESHOLD)

        ax.plot(xc_u[ord_u], g_u[ord_u], "-", linewidth=1.8, label="Upper surface")
        ax.plot(xc_l[ord_l], g_l[ord_l], "--", linewidth=1.8, label="Lower surface")
        ax.axhline(TRANSITION_THRESHOLD, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)

        if xc_tr_u is not None:
            ax.axvline(xc_tr_u, linestyle="-.", linewidth=1.1, alpha=0.75)
        if xc_tr_l is not None:
            ax.axvline(xc_tr_l, linestyle=":", linewidth=1.1, alpha=0.75)

        u_str = f"{xc_tr_u:.3f}" if xc_tr_u is not None else "none"
        l_str = f"{xc_tr_l:.3f}" if xc_tr_l is not None else "none"
        ax.set_title(f"α = {a:.0f}° (t={t_val:g}, {field_name}) | tr x/c: U={u_str}, L={l_str}")
        ax.set_xlabel("Normalized Chord, x/c")
        ax.set_ylabel(field_name)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)
        plotted_any = True

        summary_rows.append({
            "alpha_deg": a,
            "case": case_dir.name,
            "latest_time": t_val,
            "field": field_name,
            "n_faces_total": int(centers.shape[0]),
            "xc_trans_upper": xc_tr_u if xc_tr_u is not None else "",
            "xc_trans_lower": xc_tr_l if xc_tr_l is not None else "",
            "gamma_mean_upper": float(np.mean(g_u)) if g_u.size else "",
            "gamma_mean_lower": float(np.mean(g_l)) if g_l.size else "",
        })

    if not plotted_any:
        raise RuntimeError(f"No time directories with intermittency fields found under {sstlm_dir}")

    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_png = root / "sstlm_surface_intermittency_4angle.png"
    fig.savefig(out_png)
    print(f"Saved plot to {out_png}")

    csv_path = root / "sstlm_surface_intermittency_4angle.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved summary CSV to {csv_path}")

    for r in summary_rows:
        print(
            f"alpha={r['alpha_deg']:4.1f}° | t={str(r['latest_time']):>6s} | "
            f"x/c_tr(upper)={str(r['xc_trans_upper']):>6s} | x/c_tr(lower)={str(r['xc_trans_lower']):>6s}"
        )


if __name__ == "__main__":
    main()
