// Tests of CellValues for the H1 families, Lagrange and Serendipity (module 3, phase 2).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/space/cell_values.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::continuity_error;
using test::difference;
using test::difference_tolerance;
using test::error_of;
using test::hex_grid;
using test::inner_point;
using test::kuhn_cube;
using test::lift;
using test::mixed_mesh;
using test::octahedron;
using test::one_cell;
using test::quad_grid;
using test::scale_of;
using test::rotated;
using test::shuffled;
using test::stencil;
using test::step;
using test::triangle_grid;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceValuesH1 : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceValuesH1, test::Scalars);

// --- meshes ---

/// The mesh bent by test::bend: curved cells if their order is at least 2, general quadrangles and hexahedra if 1.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> bent(Mesh<T, Dim, SpaceDim> mesh) {
  bend(mesh);
  return mesh;
}

/// The mesh with every other cell reversed: negative Jacobian determinants on plane and volume meshes.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> half_reversed(Mesh<T, Dim, SpaceDim> mesh) {
  for (Index c = 0; c < mesh.num_cells(); c += 2) mesh.reverse_orientation(c);
  return mesh;
}

// --- checks ---

/// max |A B - E|, relative to the size of the terms of the products, max (|A| |B|).
template <class T>
T product_error(const Matrix<T>& A, const Matrix<T>& B, const Matrix<T>& E) {
  const Matrix<T> terms = A.cwiseAbs() * B.cwiseAbs();
  return (A * B - E).cwiseAbs().maxCoeff() / std::max(T(1), terms.maxCoeff());
}

/// Points, Jacobians, weights and normals of every cell against those of the mesh.
template <class T, int Dim, int SpaceDim>
void expect_geometry(const Mesh<T, Dim, SpaceDim>& mesh, const char* name) {
  SCOPED_TRACE(name);
  const FunctionSpace<T, Dim, SpaceDim> space(mesh, Family::Lagrange, 1);
  CellValues values(space);
  const T tolerance = value_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), 8);
    values.reinit(c, rule);
    ASSERT_EQ(values.cell(), c);
    EXPECT_EQ(&values.space(), &space);
    EXPECT_EQ(values.num_points(), rule.size());
    EXPECT_EQ(values.size(), space.element(c).size());
    EXPECT_EQ(values.dofs().begin(), space.cell_dofs(c).begin());
    EXPECT_EQ(values.dofs().size(), space.cell_dofs(c).size());
    const Matrix<T> x = mesh.map(c, rule);
    EXPECT_LE((values.points() - x).norm(), tolerance * scale_of(x));
    const std::vector<Jacobian<T, SpaceDim, Dim>> J = mesh.jacobians(c, rule);
    ASSERT_EQ(values.jacobians().size(), J.size());
    for (std::size_t q = 0; q < J.size(); ++q)
      EXPECT_LE((values.jacobians()[q] - J[q]).norm(), tolerance * scale_of(J[q]));
    // sqrt(det(J^T J)) is not a polynomial: on surfaces and wires, two rules give slightly different measures.
    const T measure = mesh.measure(c);
    EXPECT_NEAR(values.weights().sum(), measure, (Dim == SpaceDim ? tolerance : T(1e-4)) * measure) << "cell " << c;
    EXPECT_GT(values.weights().minCoeff(), T(0));
    if constexpr (Dim + 1 == SpaceDim) {
      const auto [points, normals] = mesh.normals(c, rule);
      EXPECT_LE((values.normals() - normals).norm(), tolerance * scale_of(normals));
    } else {
      EXPECT_TRUE(contains(error_of([&] { values.normals(); }), "only lines in the plane and surfaces in space"));
    }
  }
}

/// Partition of unity, reproduction of the coordinates, gradients of the coordinates (the identity on plane and volume
/// meshes, the projection onto the tangent space on surfaces and wires), and on plane and volume meshes zero Hessians
/// and Laplacians of the coordinates and of the constant: on curved cells, this needs the second derivatives of the
/// map. The space must contain the coordinates (order at least that of the geometry).
template <class T, int Dim, int SpaceDim>
void expect_reproduction(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  const T tolerance = value_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 4));
    const int n = values.num_points();
    const Matrix<T> X = mesh.map(c, space.element(c).dof_points());
    const Matrix<T> ones = Matrix<T>::Ones(1, values.size());
    const auto bf = values.bf();
    EXPECT_LE(product_error<T>(ones, bf.matrix(), Matrix<T>::Ones(1, n)), tolerance) << "cell " << c;
    EXPECT_LE(product_error<T>(X, bf.matrix(), values.points()), tolerance) << "cell " << c;
    const auto grad = values.grad_bf();
    for (int q = 0; q < n; ++q) {
      const Jacobian<T, SpaceDim, Dim>& J = values.jacobians()[static_cast<std::size_t>(q)];
      const Matrix<T> projector = J * (J.transpose() * J).inverse() * J.transpose();  // the identity if Dim = SpaceDim
      EXPECT_LE(product_error<T>(X, grad[q], projector), tolerance) << "cell " << c << ", point " << q;
      EXPECT_LE(product_error<T>(ones, grad[q], Matrix<T>::Zero(1, SpaceDim)), tolerance);
    }
    if constexpr (Dim == SpaceDim) {
      const auto hessian = values.hessian_bf();
      const auto laplacian = values.laplacian_bf();
      for (int q = 0; q < n; ++q) {
        EXPECT_LE(product_error<T>(X, hessian[q], Matrix<T>::Zero(SpaceDim, SpaceDim * SpaceDim)), tolerance)
            << "cell " << c << ", point " << q;
        EXPECT_LE(product_error<T>(ones, hessian[q], Matrix<T>::Zero(1, SpaceDim * SpaceDim)), tolerance);
        EXPECT_LE(product_error<T>(X, laplacian[q], Matrix<T>::Zero(SpaceDim, 1)), tolerance);
      }
    }
  }
}

/// On straight cells (affine maps), a quadratic f = x^T A x / 2 + b^T x of the space: the gradients, Hessians and
/// Laplacians of the interpolant are those of f.
template <class T, int Dim>
void expect_quadratics(const FunctionSpace<T, Dim, Dim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, Dim>& mesh = space.mesh();
  Eigen::Matrix<T, Dim, Dim> A;
  Eigen::Matrix<T, Dim, 1> b;
  for (int r = 0; r < Dim; ++r) {
    b(r) = T(1) - T(1.5) * T(r);
    for (int s = 0; s < Dim; ++s) A(r, s) = r == s ? T(2 + r) : T(0.5) + T(0.25) * T(r + s);
  }
  const Matrix<T> hessian_of_f = Eigen::Map<const Matrix<T>>(A.data(), 1, Dim * Dim);  // symmetric: any order
  CellValues values(space);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 3));
    const Matrix<T> X = mesh.map(c, space.element(c).dof_points());
    Matrix<T> F(1, X.cols());
    for (Eigen::Index i = 0; i < X.cols(); ++i)
      F(0, i) = T(0.5) * X.col(i).dot(A * X.col(i)) + b.dot(X.col(i).template head<Dim>());
    const auto grad = values.grad_bf();
    const auto hessian = values.hessian_bf();
    const auto laplacian = values.laplacian_bf();
    for (int q = 0; q < values.num_points(); ++q) {
      const Eigen::Matrix<T, Dim, 1> x = values.points().col(q);
      EXPECT_LE(product_error<T>(F, grad[q], (A * x + b).transpose()), value_tolerance<T>()) << "cell " << c;
      EXPECT_LE(product_error<T>(F, hessian[q], hessian_of_f), value_tolerance<T>()) << "cell " << c;
      EXPECT_LE(product_error<T>(F, laplacian[q], Matrix<T>::Constant(1, 1, A.trace())), value_tolerance<T>());
    }
  }
}

/// Gradients against central differences of the values along the reference directions (d phi / d xi_a = grad phi .
/// J e_a, also for the tangential gradients of surfaces and wires); on plane and volume cells, Hessians against
/// differences of the gradients and Laplacians against the traces of the Hessians.
template <class T, int Dim, int SpaceDim>
void expect_derivatives(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  const T h = step<T>(), tolerance = difference_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, stencil<T, Dim>(inner_point<T, Dim>(mesh.cell_shape(c)), h));
    const auto bf = values.bf();
    const auto grad = values.grad_bf();
    const Jacobian<T, SpaceDim, Dim> J = values.jacobians()[0];
    const Matrix<T> gradient = grad[0];
    for (int a = 0; a < Dim; ++a) {
      const Matrix<T> exact = gradient * J.col(a);
      const Matrix<T> approximate = difference<T>([&](int k) { return bf[k]; }, a, h);
      EXPECT_LE((approximate - exact).cwiseAbs().maxCoeff(), tolerance * scale_of(exact))
          << "cell " << c << ", direction " << a;
    }
    if constexpr (Dim == SpaceDim) {
      const Matrix<T> hessian = values.hessian_bf()[0];
      for (int a = 0; a < Dim; ++a) {
        Matrix<T> exact = Matrix<T>::Zero(values.size(), SpaceDim);
        for (int r = 0; r < SpaceDim; ++r)
          for (int s = 0; s < SpaceDim; ++s) exact.col(r) += hessian.col(SpaceDim * r + s) * J(s, a);
        const Matrix<T> approximate = difference<T>([&](int k) { return grad[k]; }, a, h);
        EXPECT_LE((approximate - exact).cwiseAbs().maxCoeff(), tolerance * scale_of(exact))
            << "cell " << c << ", direction " << a;
      }
      Vector<T> trace = Vector<T>::Zero(values.size());
      for (int r = 0; r < SpaceDim; ++r) trace += hessian.col(SpaceDim * r + r);
      const Matrix<T> laplacian = values.laplacian_bf()[0];
      EXPECT_LE((laplacian - trace).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(trace)) << "cell " << c;
    }
  }
}

template <class T, int Dim, int SpaceDim>
void expect_continuous(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  int facets = 0;
  EXPECT_LE(continuity_error(space, facets), value_tolerance<T>()) << name;
  EXPECT_GT(facets, 0) << name;
}

// --- tests ---

TYPED_TEST(SpaceValuesH1, Geometry) {
  using T = TypeParam;
  expect_geometry(bent(triangle_grid<T>(2, 2, 2)), "curved triangles");
  expect_geometry(bent(quad_grid<T>(2, 2, 2)), "curved quadrangles");
  expect_geometry(bent(quad_grid<T>(2, 2)), "general quadrangles");
  expect_geometry(half_reversed(bent(mixed_mesh<T>(2))), "reversed curved mixed cells");
  expect_geometry(kuhn_cube<T>(), "tetrahedra");
  expect_geometry(half_reversed(bent(hex_grid<T>(2, 2))), "reversed curved hexahedra");
  expect_geometry(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), "curved tetrahedron");
  expect_geometry(octahedron<T>(), "octahedron");
  expect_geometry(bent(lift<3>(triangle_grid<T>(2, 2, 2))), "curved surface");
  expect_geometry(bent(lift<3>(quad_grid<T>(2, 1, 2))), "curved surface of quadrangles");
  expect_geometry(wire<T, 1>(3), "wire on a line");
  expect_geometry(wire<T, 2>(5, true), "wire in the plane");
  expect_geometry(wire<T, 3>(4), "wire in space");
}

TYPED_TEST(SpaceValuesH1, Reproduction) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2);
  expect_reproduction(FunctionSpace(triangles, Family::Lagrange, 1), "P1");
  const Mesh<T, 2> curved_triangles = half_reversed(bent(triangle_grid<T>(2, 2, 2)));
  expect_reproduction(FunctionSpace(curved_triangles, Family::Lagrange, 2), "P2 on curved P2 triangles");
  expect_reproduction(FunctionSpace(curved_triangles, Family::Lagrange, 3), "P3 on curved P2 triangles");
  const Mesh<T, 2> quads = half_reversed(bent(quad_grid<T>(2, 2)));
  expect_reproduction(FunctionSpace(quads, Family::Lagrange, 1), "Q1 on general quadrangles");
  expect_reproduction(FunctionSpace(quads, Family::Lagrange, 2), "Q2 on general quadrangles");
  expect_reproduction(FunctionSpace(quads, Family::Serendipity, 3), "serendipity 3 on general quadrangles");
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  expect_reproduction(FunctionSpace(quads, Family::Lagrange, 3, lobatto), "Gauss-Lobatto Q3");
  const Mesh<T, 2> curved_quads = bent(quad_grid<T>(2, 2, 2));
  expect_reproduction(FunctionSpace(curved_quads, Family::Lagrange, 3), "Q3 on curved Q2 quadrangles");
  const Mesh<T, 2> mixed = bent(mixed_mesh<T>(2));
  expect_reproduction(FunctionSpace(mixed, Family::Lagrange, 2), "P2 and Q2 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}});
  expect_reproduction(FunctionSpace(tetrahedron, Family::Lagrange, 3), "P3 on a curved tetrahedron");
  const Mesh<T, 3> hexahedra = half_reversed(bent(hex_grid<T>(2, 2)));
  expect_reproduction(FunctionSpace(hexahedra, Family::Lagrange, 2), "Q2 on curved hexahedra");
  const Mesh<T, 3> general_hexahedra = bent(hex_grid<T>(2));
  expect_reproduction(FunctionSpace(general_hexahedra, Family::Serendipity, 2), "serendipity 2 on hexahedra");
  const Mesh<T, 2, 3> surface = bent(lift<3>(mixed_mesh<T>(2)));
  expect_reproduction(FunctionSpace(surface, Family::Lagrange, 2), "P2 and Q2 on a curved surface");
  const Mesh<T, 2, 3> sphere = octahedron<T>();
  expect_reproduction(FunctionSpace(sphere, Family::Lagrange, 1), "P1 on the octahedron");
  const Mesh<T, 1> line = wire<T, 1>(3);
  expect_reproduction(FunctionSpace(line, Family::Lagrange, 3), "P3 on a line");
  const Mesh<T, 1, 2> circle = wire<T, 2>(5, true);
  expect_reproduction(FunctionSpace(circle, Family::Lagrange, 2), "P2 on a wire in the plane");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_reproduction(FunctionSpace(helix, Family::Lagrange, 1), "P1 on a wire in space");
}

TYPED_TEST(SpaceValuesH1, QuadraticHessians) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = half_reversed(triangle_grid<T>(2, 2));
  expect_quadratics(FunctionSpace(triangles, Family::Lagrange, 2), "P2");
  expect_quadratics(FunctionSpace(triangles, Family::Lagrange, 3), "P3");
  const Mesh<T, 2> mixed = mixed_mesh<T>();
  expect_quadratics(FunctionSpace(mixed, Family::Lagrange, 2), "P2 and Q2");
  expect_quadratics(FunctionSpace(mixed, Family::Serendipity, 2), "serendipity 2 and P2");
  const Mesh<T, 3> tetrahedra = shuffled(kuhn_cube<T>());
  expect_quadratics(FunctionSpace(tetrahedra, Family::Lagrange, 2), "P2 on tetrahedra");
  const Mesh<T, 3> hexahedra = half_reversed(hex_grid<T>(2));
  expect_quadratics(FunctionSpace(hexahedra, Family::Lagrange, 2), "Q2 on hexahedra");
  const Mesh<T, 1> line = wire<T, 1>(3);
  expect_quadratics(FunctionSpace(line, Family::Lagrange, 2), "P2 on a line");
}

TYPED_TEST(SpaceValuesH1, Continuity) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = shuffled(half_reversed(bent(triangle_grid<T>(3, 2, 2))));
  expect_continuous(FunctionSpace(triangles, Family::Lagrange, 3), "P3 on curved triangles");
  const Mesh<T, 2> mixed = shuffled(bent(mixed_mesh<T>(2)), 3);
  expect_continuous(FunctionSpace(mixed, Family::Lagrange, 4), "P4 and Q4 on a curved mixed mesh");
  expect_continuous(FunctionSpace(mixed, Family::Serendipity, 3), "serendipity 3 and P3");
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  const Mesh<T, 2> quads = shuffled(half_reversed(quad_grid<T>(3, 2)));
  expect_continuous(FunctionSpace(quads, Family::Lagrange, 4, lobatto), "Gauss-Lobatto Q4");
  const Mesh<T, 3> tetrahedra = shuffled(kuhn_cube<T>(), 5);
  expect_continuous(FunctionSpace(tetrahedra, Family::Lagrange, 4), "P4 on tetrahedra");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2))), 7);
  expect_continuous(FunctionSpace(hexahedra, Family::Lagrange, 3), "Q3 on hexahedra");
  // Faces of serendipity hexahedra from order 5 are recombined by dense blocks.
  expect_continuous(FunctionSpace(hexahedra, Family::Serendipity, 5), "serendipity 5 on hexahedra");
  // Cells that see their shared faces in different orientations: the closure corrections of the dense blocks.
  for (unsigned seed = 1; seed <= 2; ++seed) {
    const Mesh<T, 3> turned = bent(rotated(hex_grid<T>(2), seed));
    expect_continuous(FunctionSpace(turned, Family::Serendipity, 5), "serendipity 5 on rotated hexahedra");
    expect_continuous(FunctionSpace(turned, Family::Serendipity, 6), "serendipity 6 on rotated hexahedra");
    expect_continuous(FunctionSpace(turned, Family::Lagrange, 3), "Q3 on rotated hexahedra");
    const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), seed);
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::Lagrange, 4), "P4 on rotated tetrahedra");
  }
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 2);
  expect_continuous(FunctionSpace(sphere, Family::Lagrange, 3), "P3 on the octahedron");
  const Mesh<T, 1, 3> helix = shuffled(wire<T, 3>(4));
  expect_continuous(FunctionSpace(helix, Family::Lagrange, 2), "P2 on a wire");
}

TYPED_TEST(SpaceValuesH1, FiniteDifferences) {
  using T = TypeParam;
  const Mesh<T, 2> triangle = shuffled(one_cell<T, 2>({Family::Lagrange, Shape::triangle, 2, {}}));
  expect_derivatives(FunctionSpace(triangle, Family::Lagrange, 3), "P3 on a curved triangle");
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))));
  expect_derivatives(FunctionSpace(mixed, Family::Lagrange, 2), "P2 and Q2 on a curved mixed mesh");
  expect_derivatives(FunctionSpace(mixed, Family::Serendipity, 4), "serendipity 4 and P4");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}));
  expect_derivatives(FunctionSpace(tetrahedron, Family::Lagrange, 3), "P3 on a curved tetrahedron");
  const Mesh<T, 3> hexahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::hexahedron, 2, {}}));
  expect_derivatives(FunctionSpace(hexahedron, Family::Lagrange, 2), "Q2 on a curved hexahedron");
  expect_derivatives(FunctionSpace(hexahedron, Family::Serendipity, 5), "serendipity 5 on a curved hexahedron");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))));
  expect_derivatives(FunctionSpace(surface, Family::Lagrange, 3), "P3 and Q3 on a curved surface");
  const Mesh<T, 1, 2> circle = wire<T, 2>(5, true);
  expect_derivatives(FunctionSpace(circle, Family::Lagrange, 3), "P3 on a wire in the plane");
  const Mesh<T, 1> line = half_reversed(wire<T, 1>(3));
  expect_derivatives(FunctionSpace(line, Family::Lagrange, 3), "P3 on a line");
}

TYPED_TEST(SpaceValuesH1, RulesAndPoints) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = bent(mixed_mesh<T>(2));
  const FunctionSpace space(mesh, Family::Lagrange, 2);
  CellValues on_rule(space), at_points(space), other(space);
  const T tolerance = value_tolerance<T>();
  const auto expect_equal = [tolerance](const auto& a, const auto& b) {
    EXPECT_LE((a.matrix() - b.matrix()).norm(), tolerance * scale_of(a.matrix()));
  };
  // The cells alternate between quadrangles and triangles.
  for (Index c : {0, 5, 1, 6, 2, 7, 3, 4}) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(mesh.cell_shape(c), 3);
    on_rule.reinit(c, rule);
    at_points.reinit(c, rule.points());
    EXPECT_EQ(at_points.num_points(), rule.size());
    expect_equal(on_rule.bf(), at_points.bf());
    expect_equal(on_rule.grad_bf(), at_points.grad_bf());
    expect_equal(on_rule.hessian_bf(), at_points.hessian_bf());
    expect_equal(on_rule.laplacian_bf(), at_points.laplacian_bf());
    EXPECT_LE((on_rule.points() - at_points.points()).norm(), tolerance * scale_of(on_rule.points()));
    const Vector<T> weights = rule.weights().cwiseProduct(at_points.weights());
    EXPECT_LE((on_rule.weights() - weights).norm(), tolerance * scale_of(weights));
    // The values at the points of a rule are a table of the space, shared by every CellValues: no copy.
    other.reinit(c, rule);
    EXPECT_EQ(on_rule.bf().matrix().data(), other.bf().matrix().data());
    EXPECT_NE(on_rule.grad_bf().matrix().data(), other.grad_bf().matrix().data());
    // Each quantity is computed once per reinit.
    EXPECT_EQ(on_rule.grad_bf().matrix().data(), on_rule.grad_bf().matrix().data());
    EXPECT_EQ(on_rule.weights().data(), on_rule.weights().data());
    // A fresh object gives the same values.
    CellValues fresh(space);
    fresh.reinit(c, rule);
    expect_equal(fresh.hessian_bf(), on_rule.hessian_bf());
  }
}

TYPED_TEST(SpaceValuesH1, PointValues) {
  using T = TypeParam;
  const Mesh<T, 3> mesh = bent(hex_grid<T>(1, 2));
  const FunctionSpace space(mesh, Family::Lagrange, 2);
  CellValues values(space);
  static_assert(std::is_same_v<decltype(values), CellValues<T, 3, 3>>, "deduction");
  values.reinit(0, quadrature<T, 3>(Shape::hexahedron, 3));
  const int n = values.num_points();
  const PointValues<T, 3> grad = values.grad_bf();
  static_assert(PointValues<T, 3>::Point::ColsAtCompileTime == 3, "fixed columns");
  static_assert(std::is_same_v<decltype(values.hessian_bf()), PointValues<T, 9>>, "Hessians");
  static_assert(std::is_same_v<decltype(values.laplacian_bf()), PointValues<T, 1>>, "Laplacians");
  static_assert(std::is_same_v<decltype(values.curl_bf()), PointValues<T, 3>>, "curls");
  static_assert(std::is_same_v<decltype(values.bf()), PointValues<T, Eigen::Dynamic>>, "values");
  EXPECT_EQ(grad.size(), n);
  EXPECT_EQ(grad.cols(), 3);
  EXPECT_EQ(grad.matrix().rows(), values.size());
  EXPECT_EQ(grad.matrix().cols(), 3 * n);
  EXPECT_EQ(values.bf().cols(), 1);
  int q = 0;
  for (const auto point : grad) {
    EXPECT_EQ(point.data(), grad[q].data());
    EXPECT_EQ(point.data(), grad.matrix().data() + 3 * values.size() * q);
    EXPECT_EQ(point.rows(), values.size());
    ++q;
  }
  EXPECT_EQ(q, n);
  // Stiffness matrix point by point and with the whole block.
  const VectorView<T> w = values.weights();
  Matrix<T> K = Matrix<T>::Zero(values.size(), values.size());
  for (int k = 0; k < n; ++k) K.noalias() += w(k) * grad[k] * grad[k].transpose();
  Matrix<T> scaled(values.size(), 3 * n);
  for (int k = 0; k < n; ++k) scaled.middleCols(3 * k, 3) = w(k) * grad[k];
  const Matrix<T> block = scaled * grad.matrix().transpose();
  EXPECT_LE((K - block).norm(), value_tolerance<T>() * scale_of(K));
  EXPECT_LE((K * Vector<T>::Ones(values.size())).norm(), value_tolerance<T>() * scale_of(K));  // grad 1 = 0
  // Moving a CellValues moves its buffers.
  const T* data = grad.matrix().data();
  const CellValues<T, 3> moved(std::move(values));
  EXPECT_EQ(moved.grad_bf().matrix().data(), data);
  EXPECT_EQ(moved.cell(), 0);
}

TYPED_TEST(SpaceValuesH1, Errors) {
  using T = TypeParam;
  static_assert(!std::is_constructible_v<CellValues<T, 2>, FunctionSpace<T, 2>&&>, "temporary space");
  static_assert(!std::is_copy_constructible_v<CellValues<T, 2>>, "copy");
  static_assert(std::is_nothrow_move_constructible_v<CellValues<T, 2>>, "move");

  const Mesh<T, 2> mesh = mixed_mesh<T>();
  const FunctionSpace space(mesh, Family::Lagrange, 2);
  CellValues values(space);
  EXPECT_EQ(values.cell(), -1);
  EXPECT_EQ(values.size(), 0);
  EXPECT_EQ(values.num_points(), 0);
  EXPECT_EQ(values.dofs().size(), 0);
  const std::string first = "call reinit first";
  EXPECT_TRUE(contains(error_of([&] { values.points(); }), "CellValues::points: no cell yet (" + first));
  EXPECT_TRUE(contains(error_of([&] { values.weights(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.jacobians(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.normals(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.bf(); }), "CellValues::bf: no cell yet"));
  EXPECT_TRUE(contains(error_of([&] { values.grad_bf(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.hessian_bf(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.laplacian_bf(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.div_bf(); }), first));
  EXPECT_TRUE(contains(error_of([&] { values.curl_bf(); }), first));

  // Cell 0 is a quadrangle, cell 4 a triangle.
  const QuadratureRule<T, 2>& quadrangle = quadrature<T, 2>(Shape::quadrangle, 2);
  const QuadratureRule<T, 2>& triangle = quadrature<T, 2>(Shape::triangle, 2);
  EXPECT_TRUE(contains(error_of([&] { values.reinit(-1, quadrangle); }), "CellValues::reinit: no cell -1 (12 cells)"));
  EXPECT_TRUE(contains(error_of([&] { values.reinit(12, quadrangle); }), "no cell 12"));
  EXPECT_TRUE(contains(error_of([&] { values.reinit(12, triangle.points()); }), "no cell 12"));
  values.reinit(4, triangle);
  EXPECT_TRUE(contains(error_of([&] { values.reinit(0, triangle); }),
                       "CellValues::reinit: the rule is on a triangle and cell 0 is a quadrangle"));
  EXPECT_EQ(values.cell(), 4);  // unchanged by the failed reinit
  EXPECT_EQ(values.num_points(), triangle.size());
  EXPECT_TRUE(contains(error_of([&] { values.div_bf(); }), "CellValues::div_bf: the space is Lagrange, not an H(div)"));
  EXPECT_TRUE(contains(error_of([&] { values.curl_bf(); }), "the space is Lagrange, not an H(curl) family"));
  EXPECT_TRUE(contains(error_of([&] { values.normals(); }), "CellValues::normals: after a cell reinit, only lines"));
  EXPECT_EQ(error_of([&] { values.hessian_bf(); }), "");

  // No second derivatives on surfaces and wires.
  const Mesh<T, 2, 3> sphere = octahedron<T>();
  const FunctionSpace on_sphere(sphere, Family::Lagrange, 2);
  CellValues surface(on_sphere);
  surface.reinit(0, triangle);
  EXPECT_TRUE(contains(error_of([&] { surface.hessian_bf(); }), "CellValues::hessian_bf: second derivatives are for"));
  EXPECT_TRUE(contains(error_of([&] { surface.laplacian_bf(); }), "not for surfaces and wires"));
  EXPECT_EQ(error_of([&] { surface.grad_bf(); }), "");
  const Mesh<T, 1, 2> circle = wire<T, 2>(4, true);
  const FunctionSpace on_circle(circle, Family::Lagrange, 2);
  CellValues line(on_circle);
  line.reinit(1, quadrature<T, 1>(Shape::line, 2));
  EXPECT_TRUE(contains(error_of([&] { line.hessian_bf(); }), "not for surfaces and wires"));
  EXPECT_EQ(error_of([&] { line.normals(); }), "");
}

}  // namespace
}  // namespace fe
