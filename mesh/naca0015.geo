// NACA 0015 baseline geometry for Gmsh
// Units: metres

SetFactory("OpenCASCADE");

chord = 0.15;
xMin = -20 * chord;
xMax = 26 * chord;
yMin = -20 * chord;
yMax = 20 * chord;

// Read the existing airfoil coordinates
Merge "naca0015_coordinates.csv";

// Outer rectangular flow domain
Rectangle(1000) = {xMin, yMin, 0, xMax - xMin, yMax - yMin};
// Initial mesh-size settings
Mesh.CharacteristicLengthMin = 0.0005;
Mesh.CharacteristicLengthMax = 0.05;
Mesh.Algorithm = 6;
