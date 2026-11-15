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
first = {"r0p70": {0: "meshstudy/r0p70_a0", 4: "meshstudy/r0p70_a4"},
         "r1p00": {0: "naca0015_cgrid_case", 4: "sweep/alpha_4"},
         "r1p50": {0: "meshstudy/r1p50_a0", 4: "meshstudy/r1p50_a4"}}
cells = {"r0p70": 18200, "r1p00": 34500, "r1p50": 72750}
for a in (0, 4):
    print(f"\n=== alpha = {a} deg ===")
    print(f"{'mesh':8s} {'cells':>6s} | {'Cl (1st)':>9s} {'Cd (1st)':>9s} | {'Cl (2nd)':>9s} {'Cl_std':>7s} {'Cd (2nd)':>9s} {'drift%':>7s}")
    prev = None
    for m in ("r0p70", "r1p00", "r1p50"):
        try:
            _, cl1, _, cd1, _, _ = summary(f"{first[m][a]}/postProcessing/forceCoeffs/0/coefficient.dat")
            n, cl2, sd2, cd2, c1, c2 = summary(f"schemestudy/{m}_a{a}/postProcessing/forceCoeffs/0/coefficient.dat")
        except Exception as e:
            print(f"{m:8s} not readable ({e})"); continue
        ch = f"   Cd change vs previous mesh {100*(cd2-prev)/prev:+.2f}%" if prev else ""
        print(f"{m:8s} {cells[m]:6d} | {cl1:+9.4f} {cd1:9.5f} | {cl2:+9.4f} {sd2:7.4f} {cd2:9.5f} {100*(c2-c1)/cd2:+7.2f}{ch}")
        prev = cd2
