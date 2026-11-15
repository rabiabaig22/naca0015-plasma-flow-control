// NACA 0015 external-flow domain
// Units: metres

SetFactory("OpenCASCADE");

// Farfield boundaries relative to the leading edge
chord = 0.15;
xMin = -20 * chord;
xMax = 26 * chord;
yMin = -20 * chord;
yMax = 20 * chord;

// Load all 401 airfoil point definitions
Merge "airfoil_points.geo";

// Connect points in their existing order.
// The last point coincides with the first, so use the first
// 400 points for the closed spline to avoid a duplicate endpoint.
airfoilPts[] = {};
For i In {1:400}
    airfoilPts[] += {i};
EndFor

Spline(1) = {airfoilPts[] , 1};
Curve Loop(1) = {1};

// Outer farfield boundary
Point(1001) = {xMin, yMin, 0, 0.05};
Point(1002) = {xMax, yMin, 0, 0.05};
Point(1003) = {xMax, yMax, 0, 0.05};
Point(1004) = {xMin, yMax, 0, 0.05};

Line(1001) = {1001, 1002};
Line(1002) = {1002, 1003};
Line(1003) = {1003, 1004};
Line(1004) = {1004, 1001};

Curve Loop(2) = {1001, 1002, 1003, 1004};

// Fluid surface with airfoil excluded
Plane Surface(1) = {2, 1};

Mesh.CharacteristicLengthMin = 0.0002;
Mesh.CharacteristicLengthMax = 0.05;
Mesh.Algorithm = 6;
xxxx
