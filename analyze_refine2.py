import re, statistics as st
meshes = [("baseline", 34500, {0: "naca0015_cgrid_case", 4: "sweep/alpha_4"}),
          ("fine", 72750, {0: "schemestudy/r1p50_a0", 4: "schemestudy/r1p50_a4"}),
          ("refine2.0", 124000, {0: "schemestudy/r2p00_a0", 4: "schemestudy/r2p00_a4"})]
# baseline directories hold FIRST-ORDER runs, so use the second-order copies instead
meshes[0] = ("baseline", 34500, {0: "schemestudy/r1p00_a0", 4: "schemestudy/r1p00_a4"})
def rows(d):
    return [[float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", l)]
            for l in open(f"{d}/postProcessing/forceCoeffs/0/coefficient.dat") if not l.startswith("#")]
for a in (0, 4):
    print(f"\n=== alpha = {a} deg (second-order schemes) ===")
    print(f"{'mesh':10s} {'cells':>7s} {'iters':>6s} {'Cl':>9s} {'Cl_std':>7s} {'Cd':>9s} {'Cd_std':>8s}")
    prev = None
    for name, n, dirs in meshes:
        r = rows(dirs[a])[-500:]
        cl = [x[4] for x in r]; cd = [x[1] for x in r]
        ch = ""
        if prev:
            ch = f"   step: Cd {100*(st.mean(cd)-prev[1])/prev[1]:+.2f}%"
            if a: ch += f", Cl {100*(st.mean(cl)-prev[0])/abs(prev[0]):+.2f}%"
        print(f"{name:10s} {n:7d} {int(r[-1][0]):6d} {st.mean(cl):+9.4f} {st.pstdev(cl):7.4f} {st.mean(cd):9.5f} {st.pstdev(cd):8.5f}{ch}")
        prev = (st.mean(cl), st.mean(cd))
