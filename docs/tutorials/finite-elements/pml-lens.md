# Tutorial 9: A lens and perfectly matched layers

A plane wave travels along $e_x$ and meets a lens of glass, which concentrates it at one point. The domain of computation is the unit square, and the focus is at three quarters of its width and at half its height, the point $(0.75, 0.5)$. The waves leave the square through its four sides. Perfectly matched layers, or PMLs, surround the square and absorb them without sending them back.

The tutorial has two parts. The first one solves the scalar Helmholtz equation, whose operator is the Laplacian, with Lagrange elements. The second one solves the same problem with the curl-curl operator, for a vector field, with the edge elements of Nédélec. The two parts share the lens, the mesh, the layers and the solver. The blocks of C++ code of this page, put one after the other, are a complete program.

The time convention is $e^{-i \omega t}$, so $e^{i k x}$ travels towards the increasing $x$. The wavenumber outside the lens is $k = 2 \pi / \lambda$, with the wavelength $\lambda = 0.1$: the square is ten wavelengths wide. The refractive index is written $\nu$, because $n$ is the normal in this guide. It is 1.5 in the lens and 1 outside.

```cpp
#include <fe/fe.hpp>

#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using C = std::complex<double>;
const double pi = 3.14159265358979323846;
```

## The shape of the lens

The wave meets the flat side of the lens first. This side is perpendicular to the direction of the wave, so the rays enter the glass without turning. They turn only when they leave it, through the curved side, and the shape of this side decides where they go.

By the principle of Fermat, the rays meet at the focus in phase if the optical path, the integral of $\nu$ along the ray, is the same for all of them. Consider a ray at the height $y = 1/2 + t$, and let $b(t)$ be the thickness of glass that it crosses beyond the plane $x = x_e$ of the two ends of the curved side. Let $D$ be the distance from this plane to the focus, and $a$ the half-height of the lens. At the ends, $t = \pm a$ and $b = 0$, so the path from the plane to the focus is $R = \sqrt{D^2 + a^2}$. The shape of the curved side is therefore given by

$$
\nu \, b + \sqrt{(D - b)^2 + t^2} = R.
$$

Isolating the root and squaring gives an equation of the second degree for $b$,

$$
(\nu^2 - 1) \, b^2 - 2 \, (\nu R - D) \, b + a^2 - t^2 = 0,
$$

whose smaller root vanishes at $t = \pm a$:

$$
b(t) = \frac{q - \sqrt{q^2 - (\nu^2 - 1)(a^2 - t^2)}}{\nu^2 - 1}, \qquad q = \nu R - D.
$$

The curved side is an arc of a hyperbola, with the focus of the lens as one of its foci. The flat side is at $x = 0.1$, the ends of the curved side are at $x_e = 0.2$, and $a = 0.4$. The lens is then 0.36 thick at its middle.

```cpp
/// The lens: flat on the side of the incident wave, and curved on the other side so that the rays meet at the focus.
struct Lens {
  double index = 1.5;       // the refractive index nu
  double flat = 0.1;        // the abscissa of the flat side
  double edge = 0.2;        // the abscissa of the curved side at the two ends of the lens
  double half_height = 0.4;
  double focus = 0.75;      // the abscissa of the focus, at mid-height

  /// The abscissa of the curved side at the height y, and `edge` above and below the lens.
  double surface(double y) const {
    const double t = y - 0.5;
    if (std::abs(t) >= half_height) return edge;
    const double D = focus - edge, R = std::hypot(D, half_height), m = index * index - 1, q = index * R - D;
    return edge + (q - std::sqrt(q * q - m * (half_height * half_height - t * t))) / m;
  }
};
```

This construction is that of geometrical optics, which holds when the wavelength is small. Here, the wave is diffracted by a lens of 8 wavelengths, so the focus is a spot and not a point, and its brightest place can be slightly off the point aimed at. The simulation measures both effects.

## The scattered field

The incident wave fills the whole plane, so it does not decay away from the lens, and the layers must not absorb it. The unknown is therefore the scattered field $u_s$, the difference between the total field $u$ and the incident wave:

$$
u = u_{\text{inc}} + u_s, \qquad u_{\text{inc}} = e^{i k x}.
$$

The total field satisfies $-\Delta u - k^2 \nu^2 u = 0$, and the incident wave satisfies the same equation with $\nu = 1$. The difference of the two equations is

$$
-\Delta u_s - k^2 \nu^2 u_s = k^2 (\nu^2 - 1) \, u_{\text{inc}}.
$$

The right side vanishes outside the lens. The incident wave is thus a source in the glass only, and the field $u_s$ that this source radiates only leaves the lens. This is exactly the kind of field that the layers absorb.

## Perfectly matched layers

### Stretching a coordinate

The idea appears in one dimension ([Berenger](../../getting-started/references.md#waves), and [Chew and Weedon](../../getting-started/references.md#waves) for the form used here). A wave that leaves the square through the side $x = 1$ is $e^{i k x}$. This function is defined for a complex $x$ as well, and it decays when the imaginary part of $x$ increases. The layer uses this: it follows the wave along a path that leaves the real axis,

$$
\tilde x(x) = x + \frac{i}{k} \int_0^x \sigma(r) \, \mathrm{d}r,
\qquad \text{where } \sigma = 0 \text{ in the square and } \sigma > 0 \text{ in the layer}.
$$

On this path, the wave is

$$
e^{i k \tilde x} = e^{i k x} \, \exp \Big( -\int_0^x \sigma \Big).
$$

In the square, $\tilde x = x$, so the wave is unchanged. In the layer, it decays exponentially. Nothing is reflected where the layer begins, whatever $\sigma$ is, because $e^{i k \tilde x}$ is one solution of one equation on both sides. The factor $1/k$ makes the decay the same at every frequency.

The sign of the imaginary part depends on the time convention. With $e^{i \omega t}$, the outgoing wave would be $e^{-i k x}$, and the stretching would need $-i$. With the wrong sign, the layer amplifies the waves.

In the variable $\tilde x$, the equation is that of the plane. The real variable $x$ comes back with the chain rule,

$$
\frac{\partial}{\partial \tilde x} = \frac{1}{s(x)} \frac{\partial}{\partial x},
\qquad s(x) = \frac{\mathrm{d} \tilde x}{\mathrm{d} x} = 1 + \frac{i}{k} \, \sigma(x).
$$

In two dimensions, each coordinate has its own stretching, $s_x = s(x)$ and $s_y = s(y)$. The layers on the left and on the right stretch $x$, those below and above stretch $y$, and the corners stretch both. They need no special treatment.

### Choosing the absorption

The layer has a finite width $\delta$, and the field is set to 0 on its outer boundary. This boundary reflects the little that reaches it, and the reflected wave crosses the layer once more. For a plane wave that makes the angle $\theta$ with the normal of the side, the amplitude that comes back into the square is

$$
\exp \Big( -2 \cos \theta \int_0^\delta \sigma \Big) = R^{\cos \theta},
\qquad R = \exp \Big( -2 \int_0^\delta \sigma \Big).
$$

$R$ is the reflection at normal incidence. The layer is less efficient for the waves that travel almost along it, and $\cos \theta$ measures this loss: with $R = 10^{-4}$, a wave at 60 degrees comes back with the amplitude $10^{-2}$.

For the exact equation, only the integral of $\sigma$ counts. For the discrete one, $\sigma$ must also be smooth enough for the mesh of the layer, because a jump or a decay that the elements do not follow reflects the wave. The usual choice is a parabola, which starts with a zero value and a zero slope. With $d$ the depth in the layer,

$$
\sigma = \sigma_0 \left( \frac{d}{\delta} \right)^2, \qquad
\int_0^\delta \sigma = \frac{\sigma_0 \, \delta}{3}, \qquad
\sigma_0 = -\frac{3 \ln R}{2 \delta}.
$$

The program chooses $R = 10^{-4}$ and $\delta = \lambda$, so $\sigma_0 = 138$, and $s$ goes from 1 to $1 + 2.2 \, i$ across the layer.

```cpp
/// The stretching of the layers of the given width around the unit square.
struct Pml {
  double k;       // the wavenumber
  double width;   // the width of the layers
  double sigma0;  // the absorption at the outer boundary

  /// s(x) = 1 + i sigma(x) / k, with sigma = 0 for 0 <= x <= 1 and a parabola in the layers.
  C stretch(double x) const {
    const double depth = std::max({0.0, -x, x - 1}) / width;  // from 0 to 1 across a layer
    return C(1, sigma0 * depth * depth / k);
  }
};
```

## The mesh

The coefficient $\nu$ jumps across the surface of the lens, and the solution is not smooth there. High-order elements keep their accuracy only if this surface is made of edges of cells. The mesh starts from a regular grid of $20 \times 20$ squares, with two more rows of squares on each side for the layers, whose width is then one wavelength. Its nodes then move along $x$, so that the line $x = 0.3$ of the grid follows the curved side of the lens, and the line $x = 0.2$ above and below it. The nodes between $x = 0.1$ and the line, and between the line and $x = 0.75$, move in proportion. The flat side, the top and the bottom of the lens, the focus and the sides of the square are already on lines of the grid.

The cells have the order 4: each one has 25 nodes, at the points of the Lagrange element of order 4, and its edges follow the hyperbola closely. A colour tells the cells of the air, of the glass and of the layers apart.

The function has four steps. It takes the nodes of the reference cell, it describes the grid and the way its points slide, it fills the table of the nodes and that of the cells, and it gives both to the mesh ([Building a mesh](../../mesh/building.md)). The numbering of the nodes is the important point: two cells are neighbours because they use the same numbers for the nodes of their common edge.

```cpp
const int air = 1, glass = 2, layer = 3;  // the colours of the cells

/// The mesh of the problem: the unit square cut into n x n cells, with `layers` rows of cells around it
/// for the PMLs. The cells are quadrangles of the given order, and their edges follow the surface of
/// the lens.
///
///     y = 1 + width  +-----+-----------------+-----+
///                    |  L  |        L        |  L  |     L: the cells of colour `layer`
///     y = 1          +-----+-----------------+-----+
///                    |     |    +--.         |     |
///                    |  L  |    |glass)  air |  L  |     width = layers / n
///                    |     |    +--'         |     |
///     y = 0          +-----+-----------------+-----+
///                    |  L  |        L        |  L  |
///                    +-----+-----------------+-----+
///                        x = 0             x = 1
///
/// The function starts from a regular grid of squares of side h = 1 / n. Every line of the geometry is
/// already a line of this grid, except the curved side of the lens. The nodes near the lens then slide
/// along x, until the line x = `column` of the grid lies on the curved side, and on x = edge above and
/// below the lens. The cells keep their neighbours and their numbers: only the coordinates of the nodes
/// change. The position of this line in the grid chooses how many columns of cells the glass gets.
fe::Mesh<double, 2> lens_mesh(const Lens& lens, int n, int layers, int order,
                              double column = 0.3) {
  // ---- 1. The reference cell ----
  // The key names the element that gives the cells their shape: Q_order on the quadrangle. A cell of
  // order 4 has 5 x 5 = 25 nodes, and the polynomials of degree 4 through these nodes bend its edges.
  const fe::ElementKey key{fe::Family::Lagrange, fe::Shape::quadrangle, order, {}};
  const fe::ScalarElement<double, 2> element(key);
  // The points of the nodes in the reference square [0, 1]^2, one column per node: the corners (0, 0),
  // (1, 0), (1, 1) and (0, 1), then the nodes of the edges, then those inside. The nodes of every cell
  // must be given in this order.
  const fe::PointMatrix<double, 2>& xi = element.dof_points();

  // ---- 2. The grid ----
  const double h = 1.0 / n;           // the side of a square of the grid
  const int size = n + 2 * layers;    // the number of cells along a side, with the layers on both sides
  const int line = size * order + 1;  // the number of nodes along a side: `order` per cell, plus one

  // The abscissa in the mesh of the point (x, y) of the grid. The line x = `column` goes to the curved
  // side. The flat side and the focus do not move, and the points between them move in proportion, so
  // that no cell is turned over.
  const auto slide = [&](double x, double y) {
    if (x <= lens.flat || x >= lens.focus) return x;  // before the lens, and after the focus
    const double side = lens.surface(y);              // where the curved side is at this height
    if (x <= column)                                  // the glass: from [flat, column] to [flat, side]
      return lens.flat + (x - lens.flat) * (side - lens.flat) / (column - lens.flat);
    // behind the lens: from [column, focus] to [side, focus]
    return lens.focus - (lens.focus - x) * (lens.focus - side) / (lens.focus - column);
  };

  // ---- 3. The nodes and the cells ----
  fe::PointMatrix<double, 2> nodes(2, line * line);  // one column per node: its coordinates
  fe::IndexMatrix cells(xi.cols(), size * size);     // one column per cell: the numbers of its nodes
  std::vector<int> colors(static_cast<std::size_t>(size * size));  // one colour per cell

  for (int j = 0; j < size; ++j)      // the rows of cells, from the bottom
    for (int i = 0; i < size; ++i) {  // the cells of the row, from the left
      const int cell = i + size * j;

      for (Eigen::Index a = 0; a < xi.cols(); ++a) {  // the nodes of the cell, in the order of the element
        // The position of the node in the grid. The cell (i, j) starts at h (i - layers, j - layers),
        // because the first `layers` columns and rows are outside the square, at negative coordinates.
        const double x = h * (i - layers + xi(0, a));
        const double y = h * (j - layers + xi(1, a));

        // The number of the node. The nodes of the whole mesh form a lattice of line x line points,
        // numbered from left to right and then from bottom to top. The node is in the column order * i
        // + order * xi(0, a) of this lattice, rounded because xi is a floating-point number. Two
        // neighbouring cells find the same number for a node of their common edge, and this is what
        // connects them. For example, two cells of order 2:
        //
        //     10--11--12--13--14
        //      |       |       |
        //      5   6   7   8   9        line = 5: the nodes 2, 7 and 12 belong to both cells
        //      |       |       |
        //      0---1---2---3---4
        const int lattice_column = order * i + static_cast<int>(std::lround(order * xi(0, a)));
        const int lattice_row = order * j + static_cast<int>(std::lround(order * xi(1, a)));
        const int node = lattice_column + line * lattice_row;

        // A node shared by several cells is written by each of them, with the same coordinates
        nodes.col(node) << slide(x, y), y;
        cells(a, cell) = node;
      }

      // The colour of the cell, from the position of its centre in the grid, before the nodes slide:
      // there, the lens is the rectangle between the flat side and the line x = `column`
      const double x = h * (i - layers + 0.5), y = h * (j - layers + 0.5);
      int color = air;
      if (x > lens.flat && x < column && std::abs(y - 0.5) < lens.half_height) color = glass;
      if (x < 0 || x > 1 || y < 0 || y > 1) color = layer;
      colors[static_cast<std::size_t>(cell)] = color;
    }

  // ---- 4. The mesh ----
  // The mesh takes the nodes without copying them, then receives the cells and their colours. The edges
  // and their neighbours are found from the numbers of the nodes.
  fe::Mesh<double, 2> mesh(std::move(nodes));
  mesh.add_cells(key, cells, colors);
  mesh.color_names() = {{air, "air"}, {glass, "glass"}, {layer, "layer"}};  // optional: names for the files
  return mesh;
}
```

### A mesh of the same lens with Gmsh

This construction works because the geometry is close to a grid. For another shape of lens, a mesh generator is easier. The following script makes a mesh of the same problem with [Gmsh](https://gmsh.info). It is the file `examples/pml_lens.geo`:

```c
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
```

The eight blocks of the layers keep their regular rows of quadrangles, which follow the direction of the decay. The square is filled with triangles, whose size is a half of the local wavelength: 0.05 in the air and 0.033 in the glass. Gmsh chooses the sizes in between. The mesh thus has two shapes of cells, and the spaces stay conforming, because the functions of $P_p$ on the triangles and of $Q_p$ on the quadrangles have the same traces on a common edge. The same is true of the family `N1`.

The following command writes the mesh in a file:

```text
gmsh -2 pml_lens.geo -o pml_lens.msh
```

In the program, the function `read_mesh` then replaces the function `lens_mesh` ([Files](../../mesh/files.md)). The physical groups of the script become the colours of the cells, with the same numbers as the constants `air`, `glass` and `layer`, so nothing else changes:

```text
const fe::Mesh<double, 2> mesh = fe::read_mesh<double, 2>("pml_lens.msh");
```

The program below does this when the name of a mesh file is given on its command line.

## Part one: the Helmholtz equation

### The equation in the layers

In the stretched coordinates, the scattered field satisfies the Helmholtz equation of the section [The scattered field](#the-scattered-field). In the real coordinates, it is

$$
-\frac{1}{s_x} \frac{\partial}{\partial x} \left( \frac{1}{s_x} \frac{\partial u_s}{\partial x} \right)
-\frac{1}{s_y} \frac{\partial}{\partial y} \left( \frac{1}{s_y} \frac{\partial u_s}{\partial y} \right)
- k^2 \nu^2 u_s = k^2 (\nu^2 - 1) \, u_{\text{inc}}.
$$

This form does not have a symmetric weak form. Multiplying it by $s_x s_y$ gives one, since $s_y$ does not depend on $x$, nor $s_x$ on $y$:

$$
-\operatorname{div}(D \, \nabla u_s) - k^2 \nu^2 s_x s_y \, u_s = k^2 (\nu^2 - 1) \, u_{\text{inc}},
\qquad
D = \begin{pmatrix} s_y / s_x & 0 \\ 0 & s_x / s_y \end{pmatrix}.
$$

The right side has no factor, because $s_x = s_y = 1$ in the lens. The layers have become a material: an equation with ordinary derivatives, whose coefficients are complex and anisotropic. A finite element code needs nothing else to handle them than the [matrix-valued coefficients](poisson.md#a-variable-matrix-valued-coefficient) of tutorial 3.

The same result comes from a change of variables in the integrals, which is the point of view that extends to the curl. The map from $x$ to $\tilde x$ has the Jacobian $J = \operatorname{diag}(s_x, s_y)$. Gradients become $J^{-1} \nabla$, areas are multiplied by $\det J$, and $D = \det J \; J^{-1} J^{-T}$. This is the computation that finite elements make between the reference element and a cell, here with a complex map.

### The weak form

The function $u_s$ vanishes on the outer boundary of the layers, and

$$
\int (D \, \nabla u_s) \cdot \nabla v
- k^2 \int s_x s_y \, u_s \, v
- k^2 (\nu^2 - 1) \int_{\text{glass}} u_s \, v
= k^2 (\nu^2 - 1) \int_{\text{glass}} u_{\text{inc}} \, v
$$

for every $v$ that vanishes there. The first two integrals cover the square and the layers, with $s_x = s_y = 1$ in the square. The third one adds what the glass changes, so the lens and the layers are separate terms. No factor is conjugated, and the matrix is complex symmetric. It is not Hermitian, so it needs an LU decomposition and not that of Cholesky.

Both parts use the same function to solve their system. The homogeneous version of `constrain_trace`, without colours, sets the unknowns of the whole outer boundary to zero ([Constraints from a function space](../../constraints/function-space.md)):

```cpp
/// Assembles and solves a(u, v) = l(v) with u = 0, or u x n = 0 in H(curl), on the outer boundary.
template <class BilinearForm, class LinearForm>
fe::Vector<C> solve(const fe::FunctionSpace<double, 2>& V, const BilinearForm& a, const LinearForm& l) {
  fe::AffineConstraints<C> constraints(V.num_dofs());
  fe::constrain_trace(constraints, V);
  constraints.close();
  Eigen::SparseMatrix<C> A;
  fe::Matrix<C> B;
  fe::assemble(a, l, constraints, fe::ConstraintMethod::reduction, A, B);
  const Eigen::SparseLU<Eigen::SparseMatrix<C>> lu(A);  // complex symmetric, not Hermitian
  return fe::expand(constraints, lu.solve(B));
}
```

The coefficients are functions of the point, and `fe::tensor` marks the one that writes the full matrix $D$ ([Materials](../../assembly/materials.md)). The entries that a function does not write are zero. The terms of the lens are restricted to the cells of the colour `glass`:

```cpp
/// The scalar problem: the scattered field in Q_order.
fe::Vector<C> solve_helmholtz(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pml& pml) {
  const fe::Mesh<double, 2>& mesh = V.mesh();
  const double k = pml.k, contrast = k * k * (lens.index * lens.index - 1);  // k^2 (nu^2 - 1)
  // The matrix D = diag(s_y / s_x, s_x / s_y), column by column
  const auto stiffness = [pml](fe::PointsIn<double, 2> x, fe::MatrixOut<C> d) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const C sx = pml.stretch(x(0, q)), sy = pml.stretch(x(1, q));
      d(0, q) = sy / sx;
      d(3, q) = sx / sy;
    }
  };
  const auto mass = [pml, k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
    for (fe::Index q = 0; q < x.cols(); ++q) m(0, q) = -k * k * pml.stretch(x(0, q)) * pml.stretch(x(1, q));
  };
  const auto source = [k, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<C> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(0, q) = contrast * std::polar(1.0, k * x(0, q));
  };

  const int degree = 2 * V.orders()[0] + 2;
  auto a = fe::bilinear_form<C>(V, V, degree);
  a.add(fe::Operator::grad, fe::Operator::grad, mesh, fe::tensor(stiffness))
      .add(fe::Operator::value, fe::Operator::value, mesh, mass)
      .add(fe::Operator::value, fe::Operator::value, mesh, C(-contrast), {glass});
  auto l = fe::linear_form<C>(V, degree);
  l.add(fe::Operator::value, mesh, source, {glass});
  return solve(V, a, l);
}
```

## Part two: the curl-curl equation

### The model

The unknown is now the electric field $E = (E_x, E_y)$, a vector in the plane. Maxwell's equations at a fixed frequency, in a medium of index $\nu$ that is not magnetic, reduce to

$$
\operatorname{curl} (\operatorname{curl} E) - k^2 \nu^2 E = 0.
$$

In 2D, the curl of a vector is the scalar $\operatorname{curl} E = \partial E_y / \partial x - \partial E_x / \partial y$, proportional to the magnetic field, which is perpendicular to the plane. The curl of a scalar $w$ is the vector $(\partial w / \partial y, -\partial w / \partial x)$. The incident wave travels along $e_x$, and its electric field is perpendicular to this direction:

$$
E_{\text{inc}} = e_y \, e^{i k x}.
$$

It satisfies $\operatorname{curl} (\operatorname{curl} E_{\text{inc}}) = k^2 E_{\text{inc}}$, so the scattered field $E_s = E - E_{\text{inc}}$ satisfies the same kind of equation as before:

$$
\operatorname{curl} (\operatorname{curl} E_s) - k^2 \nu^2 E_s = k^2 (\nu^2 - 1) \, E_{\text{inc}}.
$$

The two parts of this tutorial are the two polarisations of one physical problem. When the electric field is perpendicular to the plane, $E = u \, e_z$, Maxwell's equations reduce to the Helmholtz equation of part one for $u$. When it is in the plane, they reduce to the curl-curl equation of part two.

### The layers for the curl

The change of variables is that of part one, but a vector field must be transformed too. Let $\tilde E$ be the field in the stretched coordinates. The unknown in the real coordinates is

$$
E = J^T \tilde E, \qquad \text{that is} \qquad E_x = s_x \tilde E_x, \quad E_y = s_y \tilde E_y.
$$

This is the covariant transformation, the one that maps the functions of $H(\mathrm{curl})$ from the reference element to a cell ([Mapping to a physical cell](../../elements/vector-elements/mapping.md)). It is chosen because the curl follows it. Since $s_y$ does not depend on $x$, nor $s_x$ on $y$,

$$
\operatorname{curl} E
= s_y \frac{\partial \tilde E_y}{\partial x} - s_x \frac{\partial \tilde E_x}{\partial y}
= s_x s_y \left( \frac{\partial \tilde E_y}{\partial \tilde x} - \frac{\partial \tilde E_x}{\partial \tilde y} \right).
$$

The curl in the stretched coordinates is therefore $\operatorname{curl} E / (s_x s_y)$. With the area $s_x s_y \, \mathrm{d}x \, \mathrm{d}y$, the product of two curls keeps one factor $1 / (s_x s_y)$. The product of two fields gives $s_x s_y \, (J^{-T} E) \cdot (J^{-T} V) = (D E) \cdot V$, with the same matrix $D$ as in part one.

The tangential component of $E$ is continuous where the layers begin. On the side $x = 1$, it is $E_y = s_y \tilde E_y$, and $s_y$ does not jump across this side. The unknown is thus a field of $H(\mathrm{curl})$ over the square and the layers together. In the layers, it is $J^T \tilde E$ and not a physical field, but only the square matters.

### The weak form

The tangential component of $E_s$ vanishes on the outer boundary of the layers, and

$$
\int \frac{1}{s_x s_y} \operatorname{curl} E_s \, \operatorname{curl} V
- k^2 \int (D E_s) \cdot V
- k^2 (\nu^2 - 1) \int_{\text{glass}} E_s \cdot V
= k^2 (\nu^2 - 1) \int_{\text{glass}} E_{\text{inc}} \cdot V
$$

for every $V$ whose tangential component vanishes there. The two coefficients of the layers have exchanged their places. In part one, the matrix $D$ is with the derivatives and the determinant is with the values. In part two, the determinant, now in the denominator, is with the derivatives, and $D$ is with the values.

### Why edge elements

The divergence of the equation for the total field gives $\operatorname{div}(\nu^2 E) = 0$. Across the surface of the lens, the normal component of $\nu^2 E$ is continuous, so that of $E$ jumps by the factor $\nu^2 = 2.25$, while its tangential component is continuous. The functions of the family `N1` have exactly this continuity. Two Lagrange functions, one per component, would be continuous in both directions, and could not follow the jump. Moreover, the curl-curl operator has a kernel, the gradients, which edge elements represent correctly and which nodal elements turn into spurious solutions.

The program has the same structure as that of part one, with the two coefficients exchanged and `curl` in the place of `grad`:

```cpp
/// The vector problem: the scattered field in N1.
fe::Vector<C> solve_curl_curl(const fe::FunctionSpace<double, 2>& V, const Lens& lens, const Pml& pml) {
  const fe::Mesh<double, 2>& mesh = V.mesh();
  const double k = pml.k, contrast = k * k * (lens.index * lens.index - 1);  // k^2 (nu^2 - 1)
  const auto stiffness = [pml](fe::PointsIn<double, 2> x, fe::MatrixOut<C> d) {
    for (fe::Index q = 0; q < x.cols(); ++q) d(0, q) = 1.0 / (pml.stretch(x(0, q)) * pml.stretch(x(1, q)));
  };
  // -k^2 D, with the matrix D = diag(s_y / s_x, s_x / s_y) of the scalar problem
  const auto mass = [pml, k](fe::PointsIn<double, 2> x, fe::MatrixOut<C> m) {
    for (fe::Index q = 0; q < x.cols(); ++q) {
      const C sx = pml.stretch(x(0, q)), sy = pml.stretch(x(1, q));
      m(0, q) = -k * k * sy / sx;
      m(3, q) = -k * k * sx / sy;
    }
  };
  const auto source = [k, contrast](fe::PointsIn<double, 2> x, fe::MatrixOut<C> f) {
    for (fe::Index q = 0; q < x.cols(); ++q) f(1, q) = contrast * std::polar(1.0, k * x(0, q));  // along e_y
  };

  const int degree = 2 * V.orders()[0] + 4;
  auto a = fe::bilinear_form<C>(V, V, degree);
  a.add(fe::Operator::curl, fe::Operator::curl, mesh, stiffness)
      .add(fe::Operator::value, fe::Operator::value, mesh, fe::tensor(mass))
      .add(fe::Operator::value, fe::Operator::value, mesh, C(-contrast), {glass});
  auto l = fe::linear_form<C>(V, degree);
  l.add(fe::Operator::value, mesh, source, {glass});
  return solve(V, a, l);
}
```

## The program

The system gives the scattered field, and the interesting one is the total field. The function `total_field` evaluates the solution at the nodes of the mesh, and adds the incident wave to the last component: $u$ in part one, and $E_y$ in part two. The spaces are real, so the function `fe::node_values` is called once for the real part and once for the imaginary part ([Visualisation](../../space/operations/visualisation.md)). The function `find_focus` then compares the modulus at the point aimed at with the largest one behind the lens, for $x > 0.5$.

```cpp
/// The total field at the nodes of the mesh, one column per node: the scattered field x plus the incident wave.
fe::Matrix<C> total_field(const fe::FunctionSpace<double, 2>& V, const fe::Vector<C>& x, double k) {
  const fe::PointMatrix<double, 2>& nodes = V.mesh().nodes();
  fe::Matrix<C> u(V.value_size(), nodes.cols());
  u.real() = fe::node_values(V, x.real());
  u.imag() = fe::node_values(V, x.imag());
  for (fe::Index j = 0; j < nodes.cols(); ++j) u(u.rows() - 1, j) += std::polar(1.0, k * nodes(0, j));
  return u;
}

/// What the lens does: the modulus of the field at the point aimed at, and its largest value behind the lens.
struct Focus {
  double aimed = 0, peak = 0;
  Eigen::Vector2d position = Eigen::Vector2d::Zero();
};

Focus find_focus(const fe::Mesh<double, 2>& mesh, const Lens& lens, const fe::Matrix<C>& u) {
  Focus result;
  for (fe::Index j = 0; j < u.cols(); ++j) {
    const Eigen::Vector2d x = mesh.nodes().col(j);
    const double modulus = u.col(j).norm();
    if ((x - Eigen::Vector2d(lens.focus, 0.5)).norm() < 1e-9) result.aimed = modulus;  // a node of the mesh
    if (x.x() > 0.5 && x.x() < 1 && x.y() > 0 && x.y() < 1 && modulus > result.peak) {
      result.peak = modulus;
      result.position = x;
    }
  }
  return result;
}

void write(const fe::Mesh<double, 2>& mesh, const std::string& file, const fe::Matrix<C>& u) {
  const fe::Matrix<double> real = u.real(), modulus = u.colwise().norm();
  fe::write_mesh(mesh, file, {{"real part", real}, {"modulus", modulus}});
}
```

The program solves part one with the orders 4, 6 and 8, then changes the layers, and solves part two. The space `N1` of order $p$ contains the polynomials of degree $p$, and its functions have the degree $p + 1$ in one direction, so its orders 3 and 5 compare with the orders 4 and 6 of Lagrange.

```cpp
int main(int argc, char** argv) {
  const double wavelength = 0.1, k = 2 * pi / wavelength;
  const Lens lens;
  const int n = 20, order = 4;  // 20 x 20 cells of order 4 in the square

  // `rows` rows of cells in the layers, with the absorption that gives the reflection R at normal incidence
  const auto make_pml = [&](int rows, double R) {
    const double width = double(rows) / n;
    return Pml{k, width, -3 * std::log(R) / (2 * width)};
  };
  // The mesh of the function above, or that of a file given on the command line, such as the mesh made by Gmsh. Both
  // have layers of one wavelength, made of 2 rows of cells.
  const fe::Mesh<double, 2> mesh = argc > 1 ? fe::read_mesh<double, 2>(argv[1]) : lens_mesh(lens, n, 2, order);
  const Pml pml = make_pml(2, 1e-4);

  std::printf("Helmholtz\n");
  for (const int p : {4, 6, 8}) {
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, p);
    const fe::Matrix<C> u = total_field(V, solve_helmholtz(V, lens, pml), k);
    const Focus focus = find_focus(mesh, lens, u);
    std::printf("order %d, %lld DOFs: |u| = %.3f at (0.75, 0.5), largest %.3f at (%.3f, %.3f)\n", p,
                static_cast<long long>(V.num_dofs()), focus.aimed, focus.peak, focus.position.x(), focus.position.y());
    if (p == 8) write(mesh, "guide_lens_helmholtz.vtu", u);
  }

  std::printf("Helmholtz at order 6, with other layers\n");
  for (const auto& [rows, R] : {std::pair(2, 1.0), std::pair(1, 1e-4), std::pair(2, 1e-4), std::pair(4, 1e-4)}) {
    const fe::Mesh<double, 2> other = lens_mesh(lens, n, rows, order);
    const fe::FunctionSpace<double, 2> V(other, fe::Family::Lagrange, 6);
    const Focus focus = find_focus(other, lens, total_field(V, solve_helmholtz(V, lens, make_pml(rows, R)), k));
    std::printf("rows of cells: %d, R = %g: |u| = %.4f at (0.75, 0.5)\n", rows, R, focus.aimed);
  }

  std::printf("curl-curl\n");
  for (const int p : {3, 5, 6}) {
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::N1, p);
    const fe::Matrix<C> E = total_field(V, solve_curl_curl(V, lens, pml), k);
    const Focus focus = find_focus(mesh, lens, E);
    std::printf("order %d, %lld DOFs: |E| = %.3f at (0.75, 0.5), largest %.3f at (%.3f, %.3f)\n", p,
                static_cast<long long>(V.num_dofs()), focus.aimed, focus.peak, focus.position.x(), focus.position.y());
    if (p == 6) write(mesh, "guide_lens_curl_curl.vtu", E);
  }
  return 0;
}
```

Without argument, the program uses the mesh of the function `lens_mesh`. It prints the following lines, in about ten seconds in Release:

```text
Helmholtz
order 4, 9409 DOFs: |u| = 2.158 at (0.75, 0.5), largest 2.676 at (0.900, 0.500)
order 6, 21025 DOFs: |u| = 2.833 at (0.75, 0.5), largest 2.836 at (0.742, 0.500)
order 8, 37249 DOFs: |u| = 2.839 at (0.75, 0.5), largest 2.848 at (0.734, 0.500)
Helmholtz at order 6, with other layers
rows of cells: 2, R = 1: |u| = 6.7186 at (0.75, 0.5)
rows of cells: 1, R = 0.0001: |u| = 2.8336 at (0.75, 0.5)
rows of cells: 2, R = 0.0001: |u| = 2.8326 at (0.75, 0.5)
rows of cells: 4, R = 0.0001: |u| = 2.8325 at (0.75, 0.5)
curl-curl
order 3, 18624 DOFs: |E| = 2.084 at (0.75, 0.5), largest 2.528 at (0.900, 0.500)
order 5, 41760 DOFs: |E| = 2.690 at (0.75, 0.5), largest 2.698 at (0.734, 0.500)
order 6, 56784 DOFs: |E| = 2.694 at (0.75, 0.5), largest 2.709 at (0.726, 0.500)
```

## The results

<figure markdown="span">
  ![The total field in the two parts of the tutorial](images/pml-lens-fields.png){ width="100%" }
  <figcaption markdown="span">The total field, at order 8 for part one (top) and at order 6 for part two (bottom). The solid line is the lens, the dashed line is the square, with the layers outside, and the cross is the point $(0.75, 0.5)$.</figcaption>
</figure>

### The focus

The lens works. At the point aimed at, the amplitude is 2.84 times that of the incident wave for the Helmholtz equation, and 2.69 times for the curl-curl equation, so the intensity, its square, is multiplied by 8.1 and 7.3. The largest values behind the lens are on the axis, at $x = 0.734$ and $x = 0.726$. This is closer to the lens than the point aimed at, by a quarter of a wavelength at most. Geometrical optics does not predict this shift, which comes from diffraction.

The two polarisations do not give the same amplitude. In part one, the fields of all the rays are parallel, and they add up at the focus. In part two, the field of each ray is perpendicular to the ray, so the rays that come from the ends of the lens bring fields that are not parallel to $e_y$, and only a part of them adds up. The figure shows another difference, inside the lens. The waves reflected by the curved side draw a strong pattern of interferences in part one, and a much weaker one in part two. This is the Brewster effect: a surface reflects less of the wave when the electric field is in the plane of incidence.

### The order of the elements

With the order 4, the amplitude at the focus is wrong by a quarter, and the largest value is at $x = 0.9$. The wavelength in the glass is $\lambda / \nu = 0.067$, and the cells at the middle of the lens are 0.09 wide, so the order 4 gives only 3 unknowns per wavelength in this direction. The discrete wave then travels at a slightly wrong speed, its phase error grows along the path through the glass, and the rays no longer meet in phase at the focus. The orders 6 and 8 give 4.4 and 5.9 unknowns per wavelength, and their amplitudes at the focus differ by 0.2 %. For waves, raising the order on a coarse mesh is an efficient way to reduce this error.

### The results on the Gmsh mesh

With the file `pml_lens.msh` as its argument, the program prints the following lines for the two equations:

```text
Helmholtz
order 4, 15057 DOFs: |u| = 2.832 at (0.75, 0.5), largest 2.848 at (0.727, 0.501)
order 6, 33733 DOFs: |u| = 2.840 at (0.75, 0.5), largest 2.847 at (0.739, 0.501)
order 8, 59841 DOFs: |u| = 2.840 at (0.75, 0.5), largest 2.847 at (0.739, 0.501)
curl-curl
order 3, 32932 DOFs: |E| = 2.683 at (0.75, 0.5), largest 2.712 at (0.727, 0.501)
order 5, 71694 DOFs: |E| = 2.694 at (0.75, 0.5), largest 2.709 at (0.727, 0.501)
order 6, 96649 DOFs: |E| = 2.694 at (0.75, 0.5), largest 2.708 at (0.727, 0.501)
```

The amplitudes at the focus are the same as on the first mesh, 2.84 and 2.69, although the two meshes have nothing in common but the geometry. They are reached sooner: at the lowest order of each equation, the error is at most 0.4 %, against a quarter on the first mesh. The cells of the first mesh are stretched to 0.09 in the thick part of the lens, while Gmsh keeps the triangles small everywhere in the glass, where the wave needs them. The largest values are not exactly on the axis, because the program looks for them at the nodes, which are not symmetric on this mesh. This run takes about 45 seconds, most of them in the LU decomposition of the largest system.

### The effect of the layers

With $R = 1$, the absorption is zero, and the outer boundary is a mirror. The scattered field stays in the domain, and the amplitude at the focus becomes 6.72, which has no physical meaning. With the absorption, one row of cells, half a wavelength, is enough to get the amplitude within 0.04 % of that of four rows, two wavelengths. Two rows bring the difference down to 0.0001. The error of the layers is then far below that of the elements of order 6, and wider layers would only cost more unknowns.

### Looking at the fields

The files `guide_lens_helmholtz.vtu` and `guide_lens_curl_curl.vtu` hold the fields of the figure, the real part and the modulus of the total field, and the colours of the cells. In ParaView, the real part shows the wavefronts, flat before the lens and curved towards the focus after it, and the modulus shows the focus. A threshold on the array `color`, from 1 to 2, hides the layers, where the field is not physical. The cells have the order 4: raise the property "Nonlinear Subdivision Level" of ParaView to see the curved edges and the waves inside each cell.
