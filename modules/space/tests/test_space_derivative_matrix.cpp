// Tests of the global derivative matrices (module 3, phase 5): D a against the derivatives of CellValues for every pair
// of families on curved, mixed, reversed, rotated and surface meshes; the exact sequences; the commuting diagrams with
// the interpolation; the loop functions of a closed surface; the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <utility>

#include "fe/space/operations.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::error_of;
using test::hex_grid;
using test::kuhn_cube;
using test::lift;
using test::mixed_mesh;
using test::octahedron;
using test::quad_grid;
using test::rotated;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceDerivativeMatrix : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceDerivativeMatrix, test::Scalars);

// --- meshes, options, functions ---

template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> bent(Mesh<T, Dim, SpaceDim> mesh) {
  bend(mesh);
  return mesh;
}

template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> half_reversed(Mesh<T, Dim, SpaceDim> mesh) {
  for (Index c = 0; c < mesh.num_cells(); c += 2) mesh.reverse_orientation(c);
  return mesh;
}

SpaceOptions l2_piola() {
  SpaceOptions options;
  options.l2_piola = true;
  return options;
}

SpaceOptions broken_space() {
  SpaceOptions options;
  options.broken = true;
  return options;
}

/// Coefficients in [-1, 1].
template <class T>
Vector<T> random_vector(Index n, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> uniform(-1, 1);
  Vector<T> a(n);
  for (Index i = 0; i < n; ++i) a(i) = T(uniform(generator));
  return a;
}

/// Entries of the rows of a CellValues in a global vector.
template <class T, int Dim, int SpaceDim>
Vector<T> local_of(const CellValues<T, Dim, SpaceDim>& values, const Vector<T>& a) {
  Vector<T> local(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = a(values.dofs()[i]);
  return local;
}

/// Values of sum_i b_i chi_i at the points of a CellValues: components x points.
template <class T, int Dim, int SpaceDim>
Matrix<T> values_of(const CellValues<T, Dim, SpaceDim>& values, const Vector<T>& b) {
  const Vector<T> local = local_of(values, b);
  const auto bf = values.bf();
  Matrix<T> out(bf.cols(), values.num_points());
  for (int q = 0; q < values.num_points(); ++q) out.col(q) = bf[q].transpose() * local;
  return out;
}

/// The derivative that derivative_matrix computes towards a space of family `to`, of sum_j a_j psi_j at the points of
/// a CellValues of `from`, from the derivatives of CellValues: components x points.
template <class T, int Dim, int SpaceDim>
Matrix<T> derivative_of(const CellValues<T, Dim, SpaceDim>& values, Family to, const Vector<T>& a) {
  const Family from = values.space().family();
  const Vector<T> local = local_of(values, a);
  const int n = values.num_points();
  if (detail::is_h1(from)) {
    const auto grad = values.grad_bf();
    Matrix<T> g(SpaceDim, n);
    for (int q = 0; q < n; ++q) g.col(q) = grad[q].transpose() * local;
    if (detail::is_hcurl(to)) return g;
    // H(div): (du / dy, -du / dx) in the plane, grad u x n on a surface.
    Matrix<T> r(SpaceDim, n);
    if constexpr (SpaceDim == 2) {
      r.row(0) = g.row(1);
      r.row(1) = -g.row(0);
    } else if constexpr (SpaceDim == 3) {
      const MatrixView<T> normals = values.normals();
      for (int q = 0; q < n; ++q) {
        const Eigen::Matrix<T, 3, 1> gradient = g.col(q), normal = normals.col(q);
        r.col(q) = gradient.cross(normal);
      }
    }
    return r;
  }
  if (detail::is_hcurl(from)) {
    const auto curl = values.curl_bf();
    Matrix<T> c(curl.cols(), n);
    for (int q = 0; q < n; ++q) c.col(q) = curl[q].transpose() * local;
    return c;
  }
  const auto div = values.div_bf();
  Matrix<T> d(1, n);
  for (int q = 0; q < n; ++q) d.col(q) = div[q].transpose() * local;
  return d;
}

/// Largest difference, relative to the size of the derivative, between d(sum_j a_j psi_j) from CellValues and
/// sum_i (D a)_i chi_i at the points of a rule in every cell, for random coefficients a.
template <class T, int Dim, int SpaceDim>
T derivative_error(const FunctionSpace<T, Dim, SpaceDim>& from, const FunctionSpace<T, Dim, SpaceDim>& to) {
  const Eigen::SparseMatrix<T> D = derivative_matrix(from, to);
  EXPECT_EQ(D.rows(), to.num_dofs());
  EXPECT_EQ(D.cols(), from.num_dofs());
  const Vector<T> a = random_vector<T>(from.num_dofs(), 7);
  const Vector<T> b = D * a;
  CellValues<T, Dim, SpaceDim> u(from), v(to);
  T error = 0, scale = 1;
  for (Index c = 0; c < from.mesh().num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(from.mesh().cell_shape(c), 4);
    u.reinit(c, rule);
    v.reinit(c, rule);
    const Matrix<T> expected = derivative_of(u, to.family(), a);
    scale = std::max(scale, expected.cwiseAbs().maxCoeff());
    error = std::max(error, (expected - values_of(v, b)).cwiseAbs().maxCoeff());
  }
  return error / scale;
}

/// derivative_error for the spaces (from_family, from_order) and (to_family, to_order) on a mesh.
template <class T, int Dim, int SpaceDim>
void expect_derivative(const Mesh<T, Dim, SpaceDim>& mesh, Family from_family, int from_order, Family to_family,
                       int to_order, const std::string& where) {
  const FunctionSpace<T, Dim, SpaceDim> from(mesh, from_family, from_order);
  const FunctionSpace<T, Dim, SpaceDim> to(mesh, to_family, to_order,
                                           detail::is_dg_family(to_family) ? l2_piola() : SpaceOptions{});
  EXPECT_LE(derivative_error(from, to), value_tolerance<T>())
      << where << ": " << detail::name(from_family) << " " << from_order << " -> " << detail::name(to_family) << " "
      << to_order;
}

/// Largest entry of a sparse matrix in absolute value.
template <class T>
T max_abs(const Eigen::SparseMatrix<T>& m) {
  T result = 0;
  for (Eigen::Index k = 0; k < m.outerSize(); ++k)
    for (typename Eigen::SparseMatrix<T>::InnerIterator it(m, k); it; ++it) result = std::max(result, std::abs(it.value()));
  return result;
}

/// Number of entries of each row.
template <class T>
std::vector<int> row_counts(const Eigen::SparseMatrix<T>& m) {
  std::vector<int> counts(static_cast<std::size_t>(m.rows()), 0);
  for (Eigen::Index k = 0; k < m.outerSize(); ++k)
    for (typename Eigen::SparseMatrix<T>::InnerIterator it(m, k); it; ++it) ++counts[static_cast<std::size_t>(it.row())];
  return counts;
}

// --- derivatives against CellValues ---

TYPED_TEST(SpaceDerivativeMatrix, Plane) {
  using T = TypeParam;
  const Mesh<T, 2> curved = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  const Mesh<T, 2> turned_triangles = rotated(triangle_grid<T>(3, 2), 4);
  const Mesh<T, 2> turned_quads = rotated(quad_grid<T>(3, 2), 5);
  for (const Mesh<T, 2>* mesh : {&curved, &turned_triangles, &turned_quads}) {
    const std::string where = mesh == &curved ? "curved mixed" : mesh == &turned_triangles ? "rotated triangles" : "rotated quadrangles";
    // grad: H1 -> H(curl)
    expect_derivative(*mesh, Family::Lagrange, 1, Family::N1, 0, where);
    expect_derivative(*mesh, Family::Lagrange, 3, Family::N1, 2, where);
    expect_derivative(*mesh, Family::Lagrange, 2, Family::N1_points, 1, where);
    expect_derivative(*mesh, Family::Serendipity, 2, Family::N2, 1, where);
    // (du / dy, -du / dx): H1 -> H(div)
    expect_derivative(*mesh, Family::Lagrange, 1, Family::RT, 0, where);
    expect_derivative(*mesh, Family::Lagrange, 3, Family::RT, 2, where);
    expect_derivative(*mesh, Family::Serendipity, 3, Family::BDM, 2, where);
    // scalar curl: H(curl) -> L2
    expect_derivative(*mesh, Family::N1, 0, Family::DG, 0, where);
    expect_derivative(*mesh, Family::N1, 2, Family::DG, 2, where);
    expect_derivative(*mesh, Family::N1_points, 1, Family::DG_points, 1, where);
    expect_derivative(*mesh, Family::N2, 2, Family::DG, 1, where);
    // div: H(div) -> L2
    expect_derivative(*mesh, Family::RT, 0, Family::DG, 0, where);
    expect_derivative(*mesh, Family::RT, 2, Family::DG, 2, where);
    expect_derivative(*mesh, Family::RT_points, 1, Family::DG_points, 1, where);
    expect_derivative(*mesh, Family::BDM, 2, Family::DG, 1, where);
  }
}

TYPED_TEST(SpaceDerivativeMatrix, Volume) {
  using T = TypeParam;
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(bent(kuhn_cube<T>())), 9);
  const Mesh<T, 3> turned_hexahedra = rotated(hex_grid<T>(2), 6);
  const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), 7);
  for (const Mesh<T, 3>* mesh : {&hexahedra, &tetrahedra, &turned_hexahedra, &turned_tetrahedra}) {
    const std::string where = mesh == &hexahedra ? "curved hexahedra" : mesh == &tetrahedra ? "tetrahedra"
                              : mesh == &turned_hexahedra                                 ? "rotated hexahedra"
                                                                                          : "rotated tetrahedra";
    // grad: H1 -> H(curl)
    expect_derivative(*mesh, Family::Lagrange, 1, Family::N1, 0, where);
    expect_derivative(*mesh, Family::Lagrange, 3, Family::N1, 2, where);
    expect_derivative(*mesh, Family::Serendipity, 2, Family::N2, 1, where);
    // curl: H(curl) -> H(div)
    expect_derivative(*mesh, Family::N1, 0, Family::RT, 0, where);
    expect_derivative(*mesh, Family::N1, 2, Family::RT, 2, where);
    expect_derivative(*mesh, Family::N1_points, 1, Family::RT_points, 1, where);
    expect_derivative(*mesh, Family::N2, 2, Family::BDM, 1, where);
    // div: H(div) -> L2
    expect_derivative(*mesh, Family::RT, 0, Family::DG, 0, where);
    expect_derivative(*mesh, Family::RT, 2, Family::DG, 2, where);
    expect_derivative(*mesh, Family::BDM, 2, Family::DG, 1, where);
  }
  // Dense blocks with closure corrections: serendipity 5 on the faces of rotated hexahedra, N2_points 2 on the faces of
  // rotated tetrahedra.
  expect_derivative(turned_hexahedra, Family::Serendipity, 5, Family::N2, 4, "rotated hexahedra");
  expect_derivative(turned_tetrahedra, Family::Lagrange, 3, Family::N2_points, 2, "rotated tetrahedra");
  expect_derivative(turned_tetrahedra, Family::N2_points, 2, Family::BDM_points, 1, "rotated tetrahedra");
  expect_derivative(turned_tetrahedra, Family::N2_points, 3, Family::BDM_points, 2, "rotated tetrahedra");
}

TYPED_TEST(SpaceDerivativeMatrix, Surface) {
  using T = TypeParam;
  const Mesh<T, 2, 3> curved = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  for (const Mesh<T, 2, 3>* mesh : {&curved, &sphere}) {
    const std::string where = mesh == &curved ? "curved surface" : "octahedron";
    expect_derivative(*mesh, Family::Lagrange, 1, Family::N1, 0, where);    // tangential gradient
    expect_derivative(*mesh, Family::Lagrange, 2, Family::N1, 1, where);
    expect_derivative(*mesh, Family::Lagrange, 1, Family::RT, 0, where);    // grad u x n: the loop functions
    expect_derivative(*mesh, Family::Lagrange, 3, Family::RT, 2, where);
    expect_derivative(*mesh, Family::N1, 1, Family::DG, 1, where);          // n . curl
    expect_derivative(*mesh, Family::RT, 1, Family::DG, 1, where);          // surface divergence
    expect_derivative(*mesh, Family::BDM, 2, Family::DG, 1, where);
  }
}

TYPED_TEST(SpaceDerivativeMatrix, BrokenSpaces) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  const FunctionSpace<T, 2> broken_p2(mesh, Family::Lagrange, 2, broken_space());
  const FunctionSpace<T, 2> broken_n1(mesh, Family::N1, 1, broken_space());
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 1, l2_piola());
  EXPECT_LE(derivative_error(broken_p2, broken_n1), value_tolerance<T>());  // per cell
  EXPECT_LE(derivative_error(p2, broken_n1), value_tolerance<T>());         // into a broken space
  EXPECT_LE(derivative_error(broken_n1, dg), value_tolerance<T>());         // into L2
}

// --- structure ---

TYPED_TEST(SpaceDerivativeMatrix, ExactSequences) {
  using T = TypeParam;
  const T tolerance = value_tolerance<T>();
  {
    const Mesh<T, 3> mesh = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
    const FunctionSpace<T, 3> h1(mesh, Family::Lagrange, 2), hcurl(mesh, Family::N1, 1), hdiv(mesh, Family::RT, 1),
        l2(mesh, Family::DG, 1, l2_piola());
    const Eigen::SparseMatrix<T> G = derivative_matrix(h1, hcurl), C = derivative_matrix(hcurl, hdiv),
                                 D = derivative_matrix(hdiv, l2);
    const Eigen::SparseMatrix<T> CG = C * G, DC = D * C;
    EXPECT_LE(max_abs(CG), tolerance * max_abs(C) * max_abs(G)) << "curl grad";
    EXPECT_LE(max_abs(DC), tolerance * max_abs(D) * max_abs(C)) << "div curl";
    EXPECT_LE((G * Vector<T>::Ones(h1.num_dofs())).cwiseAbs().maxCoeff(), tolerance * max_abs(G)) << "grad 1";
  }
  {
    const Mesh<T, 2> mesh = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
    const FunctionSpace<T, 2> h1(mesh, Family::Lagrange, 2), hcurl(mesh, Family::N1, 1), hdiv(mesh, Family::RT, 1),
        l2(mesh, Family::DG, 1, l2_piola());
    const Eigen::SparseMatrix<T> curl_grad = derivative_matrix(hcurl, l2) * derivative_matrix(h1, hcurl);
    const Eigen::SparseMatrix<T> div_rot = derivative_matrix(hdiv, l2) * derivative_matrix(h1, hdiv);
    EXPECT_LE(max_abs(curl_grad), tolerance * 10) << "plane: curl grad";
    EXPECT_LE(max_abs(div_rot), tolerance * 10) << "plane: div (dy, -dx)";
  }
  {
    const Mesh<T, 2, 3> mesh = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
    const FunctionSpace<T, 2, 3> h1(mesh, Family::Lagrange, 2), hcurl(mesh, Family::N1, 1),
        hdiv(mesh, Family::RT, 1), l2(mesh, Family::DG, 1, l2_piola());
    const Eigen::SparseMatrix<T> curl_grad = derivative_matrix(hcurl, l2) * derivative_matrix(h1, hcurl);
    const Eigen::SparseMatrix<T> div_rot = derivative_matrix(hdiv, l2) * derivative_matrix(h1, hdiv);
    EXPECT_LE(max_abs(curl_grad), tolerance * 10) << "surface: curl grad";
    EXPECT_LE(max_abs(div_rot), tolerance * 10) << "surface: div (grad x n)";
  }
}

TYPED_TEST(SpaceDerivativeMatrix, Loops) {
  using T = TypeParam;
  // The loop functions of RWG on a closed surface: the rows are the edges, two vertices each, and grad x n of a constant
  // is zero.
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  const FunctionSpace<T, 2, 3> p1(sphere, Family::Lagrange, 1), rwg(sphere, Family::RT, 0),
      p0(sphere, Family::DG, 0, l2_piola());
  const Eigen::SparseMatrix<T> loops = derivative_matrix(p1, rwg);
  EXPECT_EQ(loops.rows(), 12);
  EXPECT_EQ(loops.cols(), 6);
  for (const int count : row_counts(loops)) EXPECT_EQ(count, 2);
  const Matrix<T> dense(loops);
  for (Eigen::Index e = 0; e < dense.rows(); ++e) {
    EXPECT_NEAR(dense.row(e).sum(), T(0), value_tolerance<T>()) << "edge " << e;
    EXPECT_GT(dense.row(e).cwiseAbs().maxCoeff(), T(0.1)) << "edge " << e;
  }
  const Eigen::SparseMatrix<T> div_loops = derivative_matrix(rwg, p0) * loops;
  EXPECT_LE(max_abs(div_loops), value_tolerance<T>());
  // The same pattern for the gradients of P1 in N1 on a plane mesh: two entries per edge.
  const Mesh<T, 2> plane = rotated(triangle_grid<T>(3, 2), 4);
  const FunctionSpace<T, 2> q1(plane, Family::Lagrange, 1), n1(plane, Family::N1, 0);
  for (const int count : row_counts(derivative_matrix(q1, n1))) EXPECT_EQ(count, 2);
}

// --- commuting diagrams on straight cells ---

TYPED_TEST(SpaceDerivativeMatrix, CommutingDiagrams) {
  using T = TypeParam;
  const T tolerance = value_tolerance<T>();
  // u = 1 + x - 2 y + 3 z + x y - z^2 + 0.5 x z: P2; w = (y + z, 2 x - z, x + y + 1) + x (1, 0, 0): P1^3;
  // v = (x, 2 y - z, x + z): P1^3.
  const auto u = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T a = x(0, q), b = x(1, q), c = x(2, q);
      f(0, q) = 1 + a - 2 * b + 3 * c + a * b - c * c + T(0.5) * a * c;
    }
  };
  const auto grad_u = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T a = x(0, q), b = x(1, q), c = x(2, q);
      f.col(q) << 1 + b + T(0.5) * c, -2 + a, 3 - 2 * c + T(0.5) * a;
    }
  };
  const auto w = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T a = x(0, q), b = x(1, q), c = x(2, q);
      f.col(q) << b + c + a, 2 * a - c, a + b + 1;
    }
  };
  const auto curl_w = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f.col(q) << T(1) - T(-1), T(1) - T(1), T(2) - T(1);
  };
  const auto v = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f.col(q) << x(0, q), 2 * x(1, q) - x(2, q), x(0, q) + x(2, q);
  };
  const auto div_v = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f(0, q) = T(4);
  };
  const Mesh<T, 3> tetrahedra = rotated(kuhn_cube<T>(), 7);
  const Mesh<T, 3> hexahedra = rotated(hex_grid<T>(2), 6);
  for (const Mesh<T, 3>* mesh : {&tetrahedra, &hexahedra}) {
    const std::string where = mesh == &tetrahedra ? "tetrahedra" : "hexahedra";
    const FunctionSpace<T, 3> h1(*mesh, Family::Lagrange, 2), hcurl(*mesh, Family::N1, 1),
        hdiv(*mesh, Family::RT, 1), l2(*mesh, Family::DG, 1, l2_piola());
    const Vector<T> grad = derivative_matrix(h1, hcurl) * interpolate(h1, u);
    EXPECT_LE((grad - interpolate(hcurl, grad_u)).cwiseAbs().maxCoeff(), tolerance * 10) << where << ": grad";
    const Vector<T> curl = derivative_matrix(hcurl, hdiv) * interpolate(hcurl, w);
    EXPECT_LE((curl - interpolate(hdiv, curl_w)).cwiseAbs().maxCoeff(), tolerance * 10) << where << ": curl";
    const Vector<T> div = derivative_matrix(hdiv, l2) * interpolate(hdiv, v);
    EXPECT_LE((div - interpolate(l2, div_v)).cwiseAbs().maxCoeff(), tolerance * 10) << where << ": div";
  }
  // The plane: u = x^2 - x y + 2 y, (du / dy, -du / dx) = (-x + 2, -2 x + y) in RT 1.
  const auto u2 = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f(0, q) = x(0, q) * x(0, q) - x(0, q) * x(1, q) + 2 * x(1, q);
  };
  const auto rot_u2 = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f.col(q) << -x(0, q) + 2, -2 * x(0, q) + x(1, q);
  };
  const Mesh<T, 2> plane = rotated(triangle_grid<T>(3, 2), 4);
  const FunctionSpace<T, 2> p2(plane, Family::Lagrange, 2), rt(plane, Family::RT, 1);
  const Vector<T> rot = derivative_matrix(p2, rt) * interpolate(p2, u2);
  EXPECT_LE((rot - interpolate(rt, rot_u2)).cwiseAbs().maxCoeff(), tolerance * 10) << "plane: (dy, -dx)";
}

// --- errors ---

TYPED_TEST(SpaceDerivativeMatrix, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 1), other = triangle_grid<T>(2, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1), p3(mesh, Family::Lagrange, 3), n1(mesh, Family::N1, 0),
      rt(mesh, Family::RT, 0), dg(mesh, Family::DG, 0), dg_piola(mesh, Family::DG, 0, l2_piola()),
      broken(mesh, Family::Lagrange, 1, broken_space()), elsewhere(other, Family::N1, 0);
  EXPECT_EQ(error_of([&] { derivative_matrix(p1, elsewhere); }),
            "fe: derivative_matrix: the two spaces are not on the same mesh");
  EXPECT_TRUE(contains(error_of([&] { derivative_matrix(p1, dg_piola); }),
                       "derivative_matrix: no derivative from Lagrange to DG on cells of dimension 2"));
  EXPECT_TRUE(contains(error_of([&] { derivative_matrix(rt, n1); }), "no derivative from RT to N1"));
  EXPECT_TRUE(contains(error_of([&] { derivative_matrix(p3, n1); }), "not contained"));
  EXPECT_EQ(error_of([&] { derivative_matrix(rt, dg); }),
            "fe: derivative_matrix: the derivative is in DG with the l2_piola map only (SpaceOptions::l2_piola)");
  EXPECT_EQ(error_of([&] { derivative_matrix(broken, n1); }),
            "fe: derivative_matrix: the derivative of a broken space is not in a space with shared DOFs: make the N1 "
            "space broken");
  const Mesh<T, 1, 2> line = wire<T, 2>(4);
  const FunctionSpace<T, 1, 2> q1(line, Family::Lagrange, 1), q0(line, Family::DG, 0, l2_piola());
  EXPECT_TRUE(contains(error_of([&] { derivative_matrix(q1, q0); }),
                       "no derivative from Lagrange to DG on cells of dimension 1"));
}

}  // namespace
}  // namespace fe
