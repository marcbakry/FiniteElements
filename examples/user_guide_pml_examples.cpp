// Tutorial 9 of the guide (docs/tutorials/finite-elements/pml-lens.md), compiled and run: a plane wave through a lens,
// with perfectly matched layers (PMLs), for the Helmholtz equation and then for the curl-curl equation. The printed
// values are those quoted in the guide, and they are also checked, so that the ctest run fails if one changes. Built as
// the target fe_user_guide_pml_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_ASSEMBLY) and run by ctest as
// UserGuidePmlExamples. The blocks of the page, put together, are this program without its checks: when one changes,
// change the other too. The script pml_lens.geo makes a mesh of the same lens with Gmsh: the program takes the name of
// the mesh file as an optional argument. ctest runs it without argument, so that it does not need Gmsh.
#include <fe/fe.hpp>

#include <Eigen/SparseLU>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using C = std::complex<double>;
const double pi = 3.14159265358979323846;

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
/// change.
fe::Mesh<double, 2> lens_mesh(const Lens& lens, int n, int layers, int order) {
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
  const double column = 0.3;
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

/// Stops the program if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (ok) return;
  std::cerr << "user guide example failed: " << what << "\n";
  std::exit(1);
}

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
    check(p == 4 || (std::abs(focus.aimed - 2.84) < 0.01 && std::abs(focus.position.x() - 0.75) < 0.03), "Helmholtz");
  }

  std::printf("Helmholtz at order 6, with other layers\n");
  for (const auto& [rows, R] : {std::pair(2, 1.0), std::pair(1, 1e-4), std::pair(2, 1e-4), std::pair(4, 1e-4)}) {
    const fe::Mesh<double, 2> other = lens_mesh(lens, n, rows, order);
    const fe::FunctionSpace<double, 2> V(other, fe::Family::Lagrange, 6);
    const Focus focus = find_focus(other, lens, total_field(V, solve_helmholtz(V, lens, make_pml(rows, R)), k));
    std::printf("rows of cells: %d, R = %g: |u| = %.4f at (0.75, 0.5)\n", rows, R, focus.aimed);
    check((std::abs(focus.aimed - 2.8325) < 0.002) == (R < 1), "the layers");
  }

  std::printf("curl-curl\n");
  for (const int p : {3, 5, 6}) {
    const fe::FunctionSpace<double, 2> V(mesh, fe::Family::N1, p);
    const fe::Matrix<C> E = total_field(V, solve_curl_curl(V, lens, pml), k);
    const Focus focus = find_focus(mesh, lens, E);
    std::printf("order %d, %lld DOFs: |E| = %.3f at (0.75, 0.5), largest %.3f at (%.3f, %.3f)\n", p,
                static_cast<long long>(V.num_dofs()), focus.aimed, focus.peak, focus.position.x(), focus.position.y());
    if (p == 6) write(mesh, "guide_lens_curl_curl.vtu", E);
    check(p == 3 || (std::abs(focus.aimed - 2.69) < 0.01 && std::abs(focus.position.x() - 0.75) < 0.03), "curl-curl");
  }
  return 0;
}
