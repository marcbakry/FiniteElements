// The unit cube, with entities embedded in its bottom face and in its volume. generate.py writes it with gmsh 5 in the
// versions 4.1 and 4.2 of the format: 4.2 lists the embedded entities after the bounding ones.
h = 0.5;
Point(1) = {0, 0, 0, h}; Point(2) = {1, 0, 0, h}; Point(3) = {1, 1, 0, h}; Point(4) = {0, 1, 0, h};
Line(1) = {1, 2}; Line(2) = {2, 3}; Line(3) = {3, 4}; Line(4) = {4, 1};
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};
out() = Extrude {0, 0, 1} { Surface{1}; };
// Embedded in the bottom face: a point and a curve
Point(101) = {0.3, 0.7, 0, h}; Point(102) = {0.2, 0.2, 0, h}; Point(103) = {0.7, 0.3, 0, h};
Line(101) = {102, 103};
Point{101} In Surface{1};
Curve{101} In Surface{1};
// Embedded in the volume: a point, a curve and a surface
Point(111) = {0.2, 0.8, 0.7, h}; Point(112) = {0.3, 0.3, 0.3, h}; Point(113) = {0.7, 0.3, 0.3, h};
Point(114) = {0.7, 0.7, 0.3, h}; Point(115) = {0.3, 0.3, 0.7, h}; Point(116) = {0.7, 0.4, 0.75, h};
Line(112) = {112, 113}; Line(113) = {113, 114}; Line(114) = {114, 112}; Line(115) = {115, 116};
Curve Loop(112) = {112, 113, 114};
Plane Surface(112) = {112};
Point{111} In Volume{1};
Curve{115} In Volume{1};
Surface{112} In Volume{1};
Physical Volume("cube", 10) = {1};
Physical Surface("bottom", 1) = {1};
Physical Surface("inner face", 2) = {112};
Physical Curve("inner curve", 3) = {101, 115};
Physical Point("inner point", 4) = {101, 111};
