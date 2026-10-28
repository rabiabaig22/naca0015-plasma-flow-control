import numpy as np
import matplotlib.pyplot as plt

# Airfoil parameters
chord = 0.15       # metres
thickness = 0.15   # 15% of chord
n = 201            # points along each surface distribution

# Cosine-spaced x coordinates, including both endpoints
theta = np.linspace(0.0, np.pi, n)
x = 0.5 * chord * (1.0 - np.cos(theta))
xc = x / chord

# Standard NACA 00xx thickness distribution.
# The coefficient -0.1036 gives a closed trailing edge.
yt = 5.0 * thickness * chord * (
    0.2969 * np.sqrt(xc)
    - 0.1260 * xc
    - 0.3516 * xc**2
    + 0.2843 * xc**3
    - 0.1036 * xc**4
)

# Write upper surface from leading edge to trailing edge,
# followed by lower surface from trailing edge to leading edge.
upper = np.column_stack((x, yt))
lower = np.column_stack((x[::-1], -yt[::-1]))
coordinates = np.vstack((upper, lower[1:]))

np.savetxt(
    "naca0015_coordinates.csv",
    coordinates,
    delimiter=",",
    header="x_m,y_m",
    comments="",
    fmt="%.10f"
)

# Plot for visual inspection
plt.figure(figsize=(10, 4))
plt.plot(x, yt, label="Upper surface")
plt.plot(x, -yt, label="Lower surface")
plt.axis("equal")
plt.xlabel("x (m)")
plt.ylabel("y (m)")
plt.title("NACA 0015, chord = 0.15 m")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("naca0015_geometry.png", dpi=200)
plt.show()

print(f"Chord: {chord:.4f} m")
print(f"Maximum thickness: {2 * np.max(yt):.6f} m")
print(f"Maximum thickness ratio: {2 * np.max(yt) / chord:.2%}")
print(f"Coordinate rows: {len(coordinates)}")
print("Saved naca0015_coordinates.csv")
print("Saved naca0015_geometry.png")
