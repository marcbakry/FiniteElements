#pragma once
/// \file
/// The lens of tutorials 9 and 10 of the guide (docs/tutorials/finite-elements/pml-lens.md and pml-time-domain.md) and
/// its mesh. The pages show this code: when it changes, change them too.
#include <fe/fe.hpp>

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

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
inline fe::Mesh<double, 2> lens_mesh(const Lens& lens, int n, int layers, int order,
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
