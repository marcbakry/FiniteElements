// The mesh of tutorial 9 with Gmsh: a lens in the unit square, surrounded by perfectly matched layers.
//
//     gmsh -2 pml_lens.geo -o pml_lens.msh
//
// The layers are made of quadrangles in regular rows, and the square of triangles, smaller in the lens.

// ---- The data, with the same values as in the C++ program ----
nu = 1.5;             // the refractive index of the lens
flat = 0.1;           // the abscissa of the flat side
edge = 0.2;           // the abscissa of the curved side at the two ends of the lens
half_height = 0.4;
focus = 0.75;         // the abscissa of the focus, at mid-height
wavelength = 0.1;

width = wavelength;       // the width of the layers
rows = 2;                 // the number of rows of cells across a layer
n = 20;                   // the number of cells along a side of the square
h_air = wavelength / 2;   // the size of the triangles in the air
h_glass = h_air / nu;     // and in the glass, where the wavelength is nu times shorter

// ---- The square and its layers: 3 x 3 blocks ----
// The lines x = 0, x = 1, y = 0 and y = 1 cross the whole domain, so that the absorption is a
// polynomial in each cell.
//
//     13--14-------15--16      The points 1 to 16 are on the crossings of these lines and of the
//      | 7 |   8   | 9 |       outer boundary. The blocks have the numbers 1 to 9, and the block 5
//      9--10-------11--12      is the square.
//      | 4 |   5   | 6 |
//      5---6-------7---8
//      | 1 |   2   | 3 |
//      1---2-------3---4
c() = {-width, 0, 1, 1 + width};
For j In {0:3}
  For i In {0:3}
    Point(1 + i + 4 * j) = {c(i), c(j), 0, h_air};
  EndFor
EndFor

// The horizontal lines, 100 + i + 3 j, from the point (i, j) to (i + 1, j). "Transfinite Curve" gives
// the number of nodes on a line: n cells along the square, and `rows` cells across a layer.
For j In {0:3}
  For i In {0:2}
    Line(100 + i + 3 * j) = {1 + i + 4 * j, 2 + i + 4 * j};
    Transfinite Curve {100 + i + 3 * j} = (i == 1 ? n : rows) + 1;
  EndFor
EndFor
// The vertical lines, 200 + i + 4 j, from the point (i, j) to (i, j + 1)
For j In {0:2}
  For i In {0:3}
    Line(200 + i + 4 * j) = {1 + i + 4 * j, 5 + i + 4 * j};
    Transfinite Curve {200 + i + 4 * j} = (j == 1 ? n : rows) + 1;
  EndFor
EndFor

// The loop around each block, counterclockwise: a minus sign means that the line is followed backwards.
// The eight blocks of the layers are cut into regular rows ("Transfinite Surface") of quadrangles
// ("Recombine Surface").
blocks() = {};
For j In {0:2}
  For i In {0:2}
    b = 1 + i + 3 * j;
    Curve Loop(b) = {100 + i + 3 * j, 201 + i + 4 * j, -(103 + i + 3 * j), -(200 + i + 4 * j)};
    If (b != 5)
      Plane Surface(b) = {b};
      Transfinite Surface {b};
      Recombine Surface {b};
      blocks() += {b};
    EndIf
  EndFor
EndFor

// ---- The lens ----
// The curved side is a spline through points of the hyperbola, from the lower end of the lens to the
// upper one. They are many enough for the spline to be far closer to the hyperbola than the elements
// are to the solution.
D = focus - edge;
R = Sqrt(D^2 + half_height^2);
m = nu^2 - 1;
q = nu * R - D;
intervals = 80;
For i In {0:intervals}
  t = half_height * (2 * i / intervals - 1);  // the height from the axis
  Point(1000 + i) = {edge + (q - Sqrt(q^2 - m * (half_height^2 - t^2))) / m, 0.5 + t, 0, h_glass};
EndFor
Point(20) = {flat, 0.5 - half_height, 0, h_glass};
Point(21) = {flat, 0.5 + half_height, 0, h_glass};
Spline(300) = {1000:1000 + intervals};  // the curved side
Line(301) = {1000 + intervals, 21};     // the top
Line(302) = {21, 20};                   // the flat side
Line(303) = {20, 1000};                 // the bottom
Curve Loop(10) = {300, 301, 302, 303};
Plane Surface(10) = {10};

// ---- The air: the square without the lens ----
Plane Surface(5) = {5, 10};  // the second loop is a hole
// The focus becomes a vertex of the mesh, where the program reads the field
Point(22) = {focus, 0.5, 0, h_air};
Point{22} In Surface {5};

// ---- The colours ----
// The numbers are those of the constants air, glass and layer of the program. Only the cells of these
// groups are written to the file.
Physical Surface("air", 1) = {5};
Physical Surface("glass", 2) = {10};
Physical Surface("layer", 3) = {blocks()};

// ---- The options ----
Mesh.ElementOrder = 4;  // curved cells of order 4, whose edges follow the spline
