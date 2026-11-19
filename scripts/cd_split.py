import sys, re, glob
CH = 0.15; U = 15.0
def span(case):
    t = open(f"{case}/constant/polyMesh/points").read()
    z = [float(m) for m in re.findall(r"\(\s*[-\d.e+]+\s+[-\d.e+]+\s+([-\d.e+]+)\s*\)", t)]
    return max(z) - min(z)
for case in sys.argv[1:]:
    fl = sorted(glob.glob(f"{case}/postProcessing/**/force.dat", recursive=True))
    if not fl:
        print(case, "no force.dat found"); continue
    f = fl[-1]
    line = [l for l in open(f) if not l.startswith("#") and l.strip()][-1]
    nums = [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", line.replace("(", " ").replace(")", " "))]
    fp, fv = nums[4], nums[7]   # time, total xyz, pressure xyz, viscous xyz
    A = CH * span(case); q = 0.5 * 1.225 * U * U * A
    print(f"{case}: file={f}  span={span(case):.4f}  Cd_p={fp/q:.5f}  Cd_v={fv/q:.5f}  Cd={(fp+fv)/q:.5f}")
