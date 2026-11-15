import re, statistics as st, os

def summary(path):
    rows = []
    for line in open(path):
        if line.startswith("#"):
            continue
        rows.append([float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", line)])
    last = rows[-500:]
    cl = [r[4] for r in last]; cd = [r[1] for r in last]
    return int(rows[-1][0]), st.mean(cl), st.pstdev(cl), st.mean(cd), st.mean(cd[:250]), st.mean(cd[250:])

def ncells(d):
    try:
        for line in open(f"{d}/log.checkMesh"):
            m = re.match(r"\s+cells:\s+(\d+)", line)
            if m:
                return int(m.group(1))
    except OSError:
        pass
    return None

base = {0: "naca0015_cgrid_case", 4: "sweep/alpha_4", 12: "sweep/alpha_12"}
variants = [("r0p70", "coarse (refine 0.7)"), ("r1p00", "baseline (refine 1.0)"),
            ("r1p50", "fine (refine 1.5)"), ("y15", "baseline, first cell 1.5e-5")]

for a in (0, 4, 12):
    print(f"\n=== alpha = {a} deg ===")
    print(f"{'mesh':30s} {'cells':>7s} {'iters':>6s} {'Cl':>9s} {'Cl_std':>7s} {'Cd':>8s} {'drift%':>7s}")
    ref = None
    for key, label in variants:
        d = base[a] if key == "r1p00" else f"meshstudy/{key}_a{a}"
        p = f"{d}/postProcessing/forceCoeffs/0/coefficient.dat"
        if not os.path.exists(p):
            print(f"{label:30s}  missing"); continue
        n, cl, sd, cd, c1, c2 = summary(p)
        cells = 34500 if key == "r1p00" else ncells(d)
        drift = 100 * (c2 - c1) / cd
        flag = "" if n >= 3000 else "  (unfinished)"
        print(f"{label:30s} {str(cells):>7s} {n:6d} {cl:+9.4f} {sd:7.4f} {cd:8.5f} {drift:+7.2f}{flag}")
        if key == "r1p00":
            ref = (cl, cd)
        elif ref:
            dcl = f"{cl - ref[0]:+.4f} abs" if a == 0 else f"{100 * (cl - ref[0]) / abs(ref[0]):+.2f}%"
            print(f"{'   change vs baseline':30s} Cl {dcl}, Cd {100 * (cd - ref[1]) / ref[1]:+.2f}%")
