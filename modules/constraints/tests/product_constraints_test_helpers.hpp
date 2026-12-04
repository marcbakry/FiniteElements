#pragma once
// Helpers of the tests of the constraints of a product (module 4, project 5 phase 3): meshes that follow circles (an
// annular grid and a fan of sectors of the disc), the violation of closed constraints by a vector, and the comparison
// of two sets of constraints whose unknowns are numbered differently.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <utility>
#include <vector>

#include "fe/space/product_space.hpp"
#include "space_constraints_test_helpers.hpp"

namespace fe::test {

constexpr double pi = 3.14159265358979323846;

/// The unit square cut into k x k quadrangles of order p (triangles if `triangles`), its sides coloured 1 (x = 0),
/// 2 (x = 1), 3 (y = 0) and 4 (y = 1).
template <class T>
Mesh<T, 2> unit_square(int k, int p, bool triangles = false) {
  Mesh<T, 2> mesh = triangles ? triangle_grid<T>(k, k, p) : quad_grid<T>(k, k, p);
  mesh.nodes() /= T(k);
  colour_box<T>(mesh, {T(1), T(1)});
  return mesh;
}

/// The grid of quad_grid(nr, nt, p) (triangle_grid if `triangles`) bent into the part r0 <= r <= r1,
/// theta0 <= theta <= theta1 of an annulus: node (a, b) of the lattice goes to the radius r0 + (r1 - r0) a / nr and
/// the angle theta0 + (theta1 - theta0) b / nt, so that the cells of order p follow the arcs. Colours: 1 on the inner
/// arc, 2 on the outer arc, 3 on the side theta0, 4 on the side theta1.
template <class T>
Mesh<T, 2> polar_grid(int nr, int nt, int p, double r0, double r1, double theta0, double theta1,
                      bool triangles = false) {
  Mesh<T, 2> mesh = triangles ? triangle_grid<T>(nr, nt, p) : quad_grid<T>(nr, nt, p);
  colour_box<T>(mesh, {T(nr), T(nt)});
  for (Index k = 0; k < mesh.num_nodes(); ++k) {
    const double r = r0 + (r1 - r0) * double(mesh.nodes()(0, k)) / nr;
    const double t = theta0 + (theta1 - theta0) * double(mesh.nodes()(1, k)) / nt;
    mesh.nodes()(0, k) = T(r * std::cos(t));
    mesh.nodes()(1, k) = T(r * std::sin(t));
  }
  return mesh;
}

/// `sectors` of the 8 sectors of the unit disc (alpha = pi / 4 each), from the angle 0, each cut into n^2 triangles of
/// order p. Node (a, b) of the polar lattice, 0 <= a <= p n and 0 <= b <= sectors a, lies at the radius a / (p n) and
/// the angle alpha b / a, so that the cells follow the circle and those at the centre are not degenerate. With 8
/// sectors, b runs modulo 8 a and the mesh is the whole disc, invariant under the rotation by alpha. Colours of the
/// boundary facets: 1 on the side theta = 0, 2 on the side theta = sectors alpha, 3 on the circle.
template <class T>
Mesh<T, 2> fan(int n, int sectors, int p = 2) {
  const int m = p * n;
  const bool whole = sectors == 8;
  std::vector<Index> start(static_cast<std::size_t>(m + 2));  // the first node of each row a
  start[0] = 0;
  start[1] = 1;
  for (int a = 1; a <= m; ++a)
    start[static_cast<std::size_t>(a + 1)] = start[static_cast<std::size_t>(a)] + (whole ? 8 * a : sectors * a + 1);
  const auto node = [&](long a, long b) -> Index {
    if (a == 0) return 0;
    if (whole) b %= 8 * a;
    return start[static_cast<std::size_t>(a)] + b;
  };
  const double alpha = pi / 4;
  PointMatrix<T, 2> nodes(2, start[static_cast<std::size_t>(m + 1)]);
  nodes.col(0).setZero();
  for (int a = 1; a <= m; ++a)
    for (Index b = 0; b < start[static_cast<std::size_t>(a + 1)] - start[static_cast<std::size_t>(a)]; ++b) {
      const double r = double(a) / m, t = alpha * double(b) / a;
      nodes.col(start[static_cast<std::size_t>(a)] + b) << T(r * std::cos(t)), T(r * std::sin(t));
    }
  Mesh<T, 2> mesh(std::move(nodes));
  const ScalarElement<T, 2> element(Family::Lagrange, Shape::triangle, p);
  const PointMatrix<T, 2>& xi = element.dof_points();
  IndexMatrix cells(element.size(), sectors * n * n);
  Index c = 0;
  using Vertex = std::array<long, 2>;
  for (int k = 0; k < sectors; ++k)
    for (long i = 0; i < n; ++i)
      for (long j = 0; j <= i; ++j)
        for (int upper = 0; upper < (j < i ? 2 : 1); ++upper) {
          // The triangle (a, b) = (i, j), (i + 1, j), (i + 1, j + 1), or (i, j), (i + 1, j + 1), (i, j + 1) above it:
          // both counterclockwise.
          const std::array<Vertex, 3> v = upper ? std::array<Vertex, 3>{{{i, j}, {i + 1, j + 1}, {i, j + 1}}}
                                                : std::array<Vertex, 3>{{{i, j}, {i + 1, j}, {i + 1, j + 1}}};
          for (int l = 0; l < element.size(); ++l) {
            const long s = std::lround(p * xi(0, l)), t = std::lround(p * xi(1, l));
            const long a = p * v[0][0] + s * (v[1][0] - v[0][0]) + t * (v[2][0] - v[0][0]);
            const long b = p * v[0][1] + s * (v[1][1] - v[0][1]) + t * (v[2][1] - v[0][1]);
            cells(l, c) = node(a, k * a + b);
          }
          ++c;
        }
  mesh.add_cells({Family::Lagrange, Shape::triangle, p, {}}, cells);

  const double beta = alpha * sectors;
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(1);
  for (Index f = 0; f < mesh.num_entities(1); ++f) {
    if (mesh.entity_cells(1, f).size() != 1) continue;
    const Span<Index> vertices = mesh.entity_vertices(1, f);
    bool first_side = !whole, last_side = !whole, circle = true;
    for (Index q = 0; q < vertices.size(); ++q) {
      const double x = double(mesh.nodes()(0, vertices[q])), y = double(mesh.nodes()(1, vertices[q]));
      first_side = first_side && std::abs(y) < 1e-4;
      last_side = last_side && std::abs(x * std::sin(beta) - y * std::cos(beta)) < 1e-4;
      circle = circle && std::abs(std::hypot(x, y) - 1) < 1e-4;
    }
    if (circle) colors(f) = 3;
    else if (first_side) colors(f) = 1;
    else if (last_side) colors(f) = 2;
  }
  return mesh;
}

/// The rotation by angle t in the plane.
template <class T>
Matrix<T> rotation_2d(double t) {
  Matrix<T> r(2, 2);
  r << T(std::cos(t)), T(-std::sin(t)), T(std::sin(t)), T(std::cos(t));
  return r;
}

/// The linear map x -> r x, as a batch transform.
template <class T, int SpaceDim>
auto linear_map(const Matrix<T>& r) {
  return [r](PointsIn<T, SpaceDim> x, MatrixOut<T> y) { y = r * x; };
}

/// The translation by (dx, dy), as a batch transform.
template <class T>
auto shift(T dx, T dy) {
  return [dx, dy](PointsIn<T, 2> x, MatrixOut<T> y) {
    y.row(0) = x.row(0).array() + dx;
    y.row(1) = x.row(1).array() + dy;
  };
}

/// The imaginary unit for a complex scalar, 1/2 for a real one: data of the form a + unit b are then complex where the
/// constraints are.
template <class S>
S unit() {
  if constexpr (is_complex<S>)
    return S(0, 1);
  else
    return S(0.5);
}

/// The largest violation of closed constraints by x (num_dofs entries), relative to the size of x: x minus the
/// expansion of its free entries.
template <class S>
RealOf<S> violation(const AffineConstraints<S>& constraints, const Vector<S>& x) {
  using R = RealOf<S>;
  const std::vector<Index>& free = constraints.free_dofs();
  Matrix<S> reduced(static_cast<Index>(free.size()), 1);
  for (std::size_t k = 0; k < free.size(); ++k) reduced(static_cast<Index>(k), 0) = x(free[k]);
  const Matrix<S> y = expand(constraints, reduced);
  return (y.col(0) - x).cwiseAbs().maxCoeff() / std::max(R(1), R(x.cwiseAbs().maxCoeff()));
}

/// Expects that closed constraints a and b on the same number of unknowns describe the same affine set, unknown i of b
/// being unknown position[i] of a: the same unknowns are constrained, and random free values of b give the same values
/// as the corresponding free values of a.
template <class S>
void expect_same_constraints(const AffineConstraints<S>& a, const AffineConstraints<S>& b,
                             const std::vector<Index>& position, RealOf<S> tol) {
  const Index n = b.num_dofs();
  ASSERT_EQ(a.num_dofs(), n);
  ASSERT_EQ(static_cast<Index>(position.size()), n);
  for (Index i = 0; i < n; ++i)
    EXPECT_EQ(a.is_constrained(position[static_cast<std::size_t>(i)]), b.is_constrained(i)) << "unknown " << i;
  const Matrix<S> xb = expand(b, random_matrix<S>(static_cast<Index>(b.free_dofs().size()), 1, 3));
  std::vector<Index> inverse(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) inverse[static_cast<std::size_t>(position[static_cast<std::size_t>(i)])] = i;
  const std::vector<Index>& free = a.free_dofs();
  Matrix<S> free_a(static_cast<Index>(free.size()), 1);
  for (std::size_t k = 0; k < free.size(); ++k)
    free_a(static_cast<Index>(k), 0) = xb(inverse[static_cast<std::size_t>(free[k])], 0);
  const Matrix<S> xa = expand(a, free_a);
  for (Index i = 0; i < n; ++i)
    EXPECT_LE(std::abs(xa(position[static_cast<std::size_t>(i)], 0) - xb(i, 0)), tol) << "unknown " << i;
}

/// The positions in the product `to` of the unknowns of the product `from` (same fields, any numbering), the product
/// starting at unknown `first` of a system of n unknowns: identity outside the product.
template <class T, int Dim, int SpaceDim>
std::vector<Index> positions(const ProductSpace<T, Dim, SpaceDim>& from, const ProductSpace<T, Dim, SpaceDim>& to,
                             Index first, Index n) {
  std::vector<Index> position(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) position[static_cast<std::size_t>(i)] = i;
  for (int f = 0; f < from.num_fields(); ++f)
    for (int c = 0; c < from.copies(f); ++c)
      for (Index j = 0; j < from.space(f).num_dofs(); ++j)
        position[static_cast<std::size_t>(first + from.dof(f, c, j))] = first + to.dof(f, c, j);
  return position;
}

}  // namespace fe::test
