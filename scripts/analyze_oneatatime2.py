import re
import statistics as st

def stats(case):
    path = f"{case}/postProcessing/forceCoeffs/0/coefficient.dat"
    with open(path) as f:
        rows = [
            [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", line)]
            for line in f if not line.startswith("#")
        ]

    rows = rows[-500:]
    if len(rows) < 500:
        raise ValueError(f"Only {len(rows)} samples found")

    cl = [row[4] for row in rows]
    cd = [row[1] for row in rows]

    return (
        rows[-1][0],
        st.mean(cl), st.pstdev(cl),
        st.mean(cd), st.pstdev(cd)
    )

def cells(case):
    with open(f"{case}/log.checkMesh") as f:
        for line in f:
            match = re.match(r"\s+cells:\s+(\d+)", line)
            if match:
                return int(match.group(1))
    raise ValueError("Cell count not found in log.checkMesh")

rows = [
    ("baseline (150, bump 0.12)", "schemestudy/r1p00_a{a}", 34500),
    ("airfoil cells x2 (300)", "oneatatime/kaf2_a{a}", None),
    ("airfoil cells x3 (450)", "oneatatime2/kaf3_a{a}", None),
    ("airfoil cells x4 (600)", "oneatatime2/kaf4_a{a}", None),
    ("bump 0.06, 150 points", "oneatatime2/bump006_a{a}", None),
    ("bump 0.25, 150 points", "oneatatime2/bump025_a{a}", None),
]

for alpha in (0, 4):
    print(f"\n=== alpha = {alpha} deg, second-order ===")
    print(
        f"{'variant':26s} {'cells':>7s} {'endTime':>8s} "
        f"{'Cl':>9s} {'Cl_std':>8s} {'Cd':>9s} {'Cd_std':>8s}  change"
    )

    baseline = previous = None

    for label, pattern, known_cells in rows:
        case = pattern.format(a=alpha)

        try:
            end_time, cl, cl_std, cd, cd_std = stats(case)
            cell_count = known_cells or cells(case)
        except (OSError, ValueError, IndexError) as error:
            print(f"{label:26s} not readable ({error})")
            continue

        note = ""
        if baseline is None:
            baseline = (cl, cd)
        else:
            note = f"Cd {100 * (cd - baseline[1]) / baseline[1]:+.2f}%"
            if alpha:
                note += f"  Cl {100 * (cl - baseline[0]) / abs(baseline[0]):+.2f}%"

        if "cells x" in label and previous is not None:
            note += f"   step Cd {100 * (cd - previous) / previous:+.2f}%"

        if "cells x" in label or "baseline" in label:
            previous = cd

        print(
            f"{label:26s} {cell_count:7d} {end_time:8.0f} "
            f"{cl:+9.4f} {cl_std:8.5f} {cd:9.5f} {cd_std:8.5f}  {note}"
        )

print("\nStatistics use the final 500 samples only.")
print("They do not establish stationarity or convergence.")
