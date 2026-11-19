import sys, re
CH = 0.15; U = 15.0; Q = 0.5*U*U*CH
bins = [0, .02, .05, .10, .20, .50, 1.0001]
for f in sys.argv[1:]:
    rows = []
    for l in open(f):
        v = re.findall(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?", l)
        if len(v) == 4 and not l.lstrip().startswith("#"):
            rows.append(tuple(map(float, v)))
    up = sorted((x, abs(y), p) for x, y, z, p in rows)
    # each surface treated identically via |y| (symmetric foil, alpha=0)
    pts = [(x, y, p) for x, y, p in up]
    # merge upper/lower: sort puts both at similar x, so split by sign instead
    up = sorted((x, y, p) for x, y, z, p in rows if y > 0)
    n = len(up); acc = [0.0]*(len(bins)-1)
    for i, (x, y, p) in enumerate(up):
        if i == 0:       dy = (y + up[1][1]) / 2
        elif i == n-1:   dy = -(up[-2][1] + y) / 2
        else:            dy = (up[i+1][1] - up[i-1][1]) / 2
        xc = x / CH
        for k in range(len(acc)):
            if bins[k] <= xc < bins[k+1]:
                acc[k] += 2 * p * dy / Q; break
    print(f"\n{f}\n  faces on upper surface: {n}   Cd_p total = {sum(acc):.5f}")
    for k in range(len(acc)):
        print(f"  x/c {bins[k]:.2f}-{min(bins[k+1],1):.2f}  Cd_p = {acc[k]:+.5f}")
