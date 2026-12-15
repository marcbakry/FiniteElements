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
#include "fe/space/operations.hpp"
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
using test::mixed_3d;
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

/// Surface curls against central differences of the values, without grad_bf and normals(): on a surface, curlS phi =
/// (d phi / d xi_1 J e_0 - d phi / d xi_0 J e_1) / sqrt(g), sqrt(g) = |J e_0 x J e_1|, a tangent vector; on a line in
/// the plane, curlS phi = -(d phi / d xi_0) / |J e_0| = -d phi / ds.
template <class T, int Dim, int SpaceDim>
void expect_surface_curls(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  const T h = step<T>(), tolerance = difference_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, stencil<T, Dim>(inner_point<T, Dim>(mesh.cell_shape(c)), h));
    const auto bf = values.bf();
    const auto derivative = [&](int a) { return difference<T>([&](int k) { return bf[k]; }, a, h); };
    const Jacobian<T, SpaceDim, Dim> J = values.jacobians()[0];
    const Matrix<T> curl = values.curlS_bf()[0];
    Matrix<T> exact, approximate;
    if constexpr (SpaceDim == 3) {
      const Eigen::Matrix<T, 3, 1> J0 = J.col(0), J1 = J.col(1);
      exact = curl * J0.cross(J1).norm();
      approximate = derivative(1) * J0.transpose() - derivative(0) * J1.transpose();
      const Matrix<T> normal = values.normals().col(0);
      EXPECT_LE((curl * normal).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(curl)) << "cell " << c;
    } else {
      exact = curl * J.col(0).norm();
      approximate = -derivative(0);
    }
    EXPECT_LE((approximate - exact).cwiseAbs().maxCoeff(), tolerance * scale_of(exact)) << "cell " << c;
  }
}

/// On a closed surface or curve, the surface curl of every basis function has a zero integral: on each cell, curlS phi
/// dS = (d phi / d xi_1 J e_0 - d phi / d xi_0 J e_1) d xi is a polynomial whose integral is that of -phi dx along the
/// boundary of the cell, and the cells of an oriented closed mesh traverse their common edges in opposite directions.
template <class T, int Dim, int SpaceDim>
void expect_zero_integrals(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  Matrix<T> integrals = Matrix<T>::Zero(space.num_dofs(), SpaceDim == 3 ? 3 : 1);
  T scale = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 8));
    const auto curl = values.curlS_bf();
    const VectorView<T> w = values.weights();
    Matrix<T> local = Matrix<T>::Zero(values.size(), integrals.cols());
    for (int q = 0; q < values.num_points(); ++q) local += w(q) * curl[q];
    for (int i = 0; i < values.size(); ++i) integrals.row(values.dofs()[i]) += local.row(i);
    scale = std::max(scale, local.cwiseAbs().maxCoeff());
  }
  EXPECT_GT(scale, T(1e-3));
  EXPECT_LE(integrals.cwiseAbs().maxCoeff(), value_tolerance<T>() * scale);
}

/// On a surface, the surface curls of an H1 basis are the combinations of an H(div) basis given by derivative_matrix
/// (grad u x n, the loop functions).
template <class T>
void expect_loop_functions(const FunctionSpace<T, 2, 3>& from, const FunctionSpace<T, 2, 3>& to, const char* name) {
  SCOPED_TRACE(name);
  const Matrix<T> D = derivative_matrix(from, to).toDense();
  CellValues u(from), v(to);
  for (Index c = 0; c < from.mesh().num_cells(); ++c) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(from.mesh().cell_shape(c), 4);
    u.reinit(c, rule);
    v.reinit(c, rule);
    Matrix<T> local(v.size(), u.size());  // the block of D of the cell
    for (int j = 0; j < v.size(); ++j)
      for (int i = 0; i < u.size(); ++i) local(j, i) = D(v.dofs()[j], u.dofs()[i]);
    const auto curl = u.curlS_bf();
    const auto chi = v.bf();
    for (int q = 0; q < u.num_points(); ++q)
      EXPECT_LE((curl[q] - local.transpose() * chi[q]).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(curl[q]))
          << "cell " << c << ", point " << q;
  }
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

TYPED_TEST(SpaceValuesH1, SurfaceCurls) {
  using T = TypeParam;
  static_assert(std::is_same_v<decltype(std::declval<const CellValues<T, 2, 3>&>().curlS_bf()), PointValues<T, 3>>,
                "tangent vectors on surfaces");
  static_assert(std::is_same_v<decltype(std::declval<const CellValues<T, 1, 2>&>().curlS_bf()), PointValues<T, 1>>,
                "scalars on lines in the plane");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))));
  expect_surface_curls(FunctionSpace(surface, Family::Lagrange, 3), "P3 and Q3 on a curved surface");
  expect_surface_curls(FunctionSpace(surface, Family::Serendipity, 3), "serendipity 3 and P3 on a curved surface");
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 2);
  expect_surface_curls(FunctionSpace(sphere, Family::Lagrange, 2), "P2 on the octahedron");
  const Mesh<T, 2, 3> turned = rotated(octahedron<T>(), 3);  // reflected cells: their normals point inwards
  expect_surface_curls(FunctionSpace(turned, Family::Lagrange, 4), "P4 on a rotated octahedron");
  const Mesh<T, 1, 2> circle = wire<T, 2>(5, true);
  expect_surface_curls(FunctionSpace(circle, Family::Lagrange, 3), "P3 on a wire in the plane");
  // Closed meshes oriented outwards.
  const Mesh<T, 2, 3> box = boundary(bent(hex_grid<T>(2, 2))).mesh;
  const Mesh<T, 1, 2> curve = boundary(half_reversed(bent(mixed_mesh<T>(2)))).mesh;
  expect_surface_curls(FunctionSpace(box, Family::Lagrange, 2), "Q2 on the curved boundary of hexahedra");
  expect_surface_curls(FunctionSpace(curve, Family::Lagrange, 2), "P2 on a closed curve");
  expect_zero_integrals(FunctionSpace(sphere, Family::Lagrange, 3), "P3 on the octahedron");
  expect_zero_integrals(FunctionSpace(box, Family::Lagrange, 3), "Q3 on the curved boundary of hexahedra");
  expect_zero_integrals(FunctionSpace(box, Family::Serendipity, 2), "serendipity 2 on the curved boundary");
  expect_zero_integrals(FunctionSpace(curve, Family::Lagrange, 3), "P3 on a closed curve");
  expect_zero_integrals(FunctionSpace(circle, Family::Lagrange, 1), "P1 on a polygon");
  // H1 -> H(div) on surfaces.
  const FunctionSpace p3(surface, Family::Lagrange, 3);
  expect_loop_functions(p3, FunctionSpace(surface, Family::RT, 2), "P3 and Q3 -> RT 2");
  expect_loop_functions(FunctionSpace(sphere, Family::Lagrange, 1), FunctionSpace(sphere, Family::RT, 0),
                        "P1 -> RT 0 on the octahedron");
  expect_loop_functions(FunctionSpace(box, Family::Serendipity, 3), FunctionSpace(box, Family::BDM, 2),
                        "serendipity 3 -> BDM 2");
  // Computed once per reinit.
  CellValues values(p3), fresh(p3);
  values.reinit(0, quadrature<T, 2>(surface.cell_shape(0), 2));
  EXPECT_EQ(values.curlS_bf().matrix().data(), values.curlS_bf().matrix().data());
  const QuadratureRule<T, 2>& rule = quadrature<T, 2>(surface.cell_shape(1), 2);
  values.reinit(1, rule);
  fresh.reinit(1, rule);
  const MatrixView<T> expected = fresh.curlS_bf().matrix();
  EXPECT_LE((values.curlS_bf().matrix() - expected).norm(), value_tolerance<T>() * scale_of(expected));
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

// Kept points, the internal entry point of module bem: the values at arbitrary points, with the bases and the geometry
// tabulated once per element and id, and shared by every CellValues of the space.
TYPED_TEST(SpaceValuesH1, KeptPoints) {
  using T = TypeParam;
  const T tolerance = value_tolerance<T>();
  const auto expect_equal = [tolerance](const auto& a, const auto& b) {
    EXPECT_LE((a - b).norm(), tolerance * scale_of(a));
  };
  // Two sets of points per shape, under the ids 1 to 4.
  std::vector<PointMatrix<T, 2>> sets;
  for (const Shape shape : {Shape::triangle, Shape::quadrangle})
    for (const int order : {2, 3}) sets.push_back(quadrature<T, 2>(shape, order).points());
  const auto set_of = [](Shape shape, int k) { return (shape == Shape::triangle ? 0 : 2) + k; };
  const auto kept_points = [&](int s) { return detail::KeptPoints<T, 2>{std::uint64_t(s + 1), &sets[std::size_t(s)]}; };

  // Curved quadrangles and triangles in the plane: the second derivatives need those of the map. The cells alternate
  // between the shapes and the sets.
  const Mesh<T, 2> mesh = bent(mixed_mesh<T>(2));
  const FunctionSpace space(mesh, Family::Lagrange, 2);
  CellValues kept(space), at_points(space), other(space);
  for (const int k : {0, 1, 0})
    for (const Index c : {0, 5, 1, 6, 2, 7, 3, 4}) {
      const int s = set_of(mesh.cell_shape(c), k);
      kept.reinit(c, kept_points(s));
      at_points.reinit(c, sets[std::size_t(s)]);
      EXPECT_EQ(kept.num_points(), sets[std::size_t(s)].cols());
      expect_equal(kept.bf().matrix(), at_points.bf().matrix());
      expect_equal(kept.grad_bf().matrix(), at_points.grad_bf().matrix());
      expect_equal(kept.hessian_bf().matrix(), at_points.hessian_bf().matrix());
      expect_equal(kept.laplacian_bf().matrix(), at_points.laplacian_bf().matrix());
      expect_equal(kept.points(), at_points.points());
      expect_equal(kept.weights(), at_points.weights());
      // The values are a table of the space, shared by every CellValues: no copy.
      other.reinit(c, kept_points(s));
      EXPECT_EQ(kept.bf().matrix().data(), other.bf().matrix().data());
      // Arbitrary points after kept points.
      const PointMatrix<T, 2>& others = sets[std::size_t(set_of(mesh.cell_shape(c), 1 - k))];
      other.reinit(c, others);
      at_points.reinit(c, others);
      expect_equal(other.grad_bf().matrix(), at_points.grad_bf().matrix());
    }

  // A curved surface: the normals and the surface curls come from the tabulated Jacobians.
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))));
  const FunctionSpace p3(surface, Family::Lagrange, 3);
  CellValues on_surface(p3), surface_points(p3);
  for (Index c = 0; c < surface.num_cells(); ++c) {
    const int s = set_of(surface.cell_shape(c), int(c % 2));
    on_surface.reinit(c, kept_points(s));
    surface_points.reinit(c, sets[std::size_t(s)]);
    expect_equal(on_surface.curlS_bf().matrix(), surface_points.curlS_bf().matrix());
    expect_equal(on_surface.normals(), surface_points.normals());
    expect_equal(on_surface.weights(), surface_points.weights());
    expect_equal(on_surface.points(), surface_points.points());
  }

  // Triangles of two geometric orders in one mesh: the tables of the geometry follow the cell.
  const ScalarElement<T, 2> quadratic(ElementKey{Family::Lagrange, Shape::triangle, 2, {}});
  const PointMatrix<T, 2> nodes_of = quadratic.dof_points();
  PointMatrix<T, 3> nodes(3, 3 + nodes_of.cols());
  nodes.leftCols(3) = Eigen::Matrix<T, 3, 3>::Identity();
  for (Index k = 0; k < nodes_of.cols(); ++k) {
    const T a = nodes_of(0, k), b = nodes_of(1, k);
    nodes.col(3 + k) = Eigen::Matrix<T, 3, 1>(2 + a, b, a * b);  // a curved triangle
  }
  Mesh<T, 2, 3> orders(std::move(nodes));
  IndexMatrix linear(3, 1), curved(nodes_of.cols(), 1);
  linear << 0, 1, 2;
  for (Index k = 0; k < nodes_of.cols(); ++k) curved(k, 0) = 3 + k;
  orders.add_cells(ElementKey{Family::Lagrange, Shape::triangle, 1, {}}, linear);
  orders.add_cells(ElementKey{Family::Lagrange, Shape::triangle, 2, {}}, curved);
  const FunctionSpace on_orders(orders, Family::Lagrange, 1);
  CellValues kept_orders(on_orders), orders_points(on_orders);
  for (const Index c : {0, 1, 0, 1}) {
    kept_orders.reinit(c, kept_points(1));
    orders_points.reinit(c, sets[1]);
    expect_equal(kept_orders.points(), orders_points.points());
    expect_equal(kept_orders.weights(), orders_points.weights());
  }

  EXPECT_TRUE(contains(error_of([&] { kept.reinit(0, detail::KeptPoints<T, 2>{0, &sets[0]}); }),
                       "CellValues::reinit: kept points need an id other than 0"));
  EXPECT_TRUE(contains(error_of([&] { kept.reinit(0, detail::KeptPoints<T, 2>{1, nullptr}); }), "an id other than 0"));
  EXPECT_TRUE(contains(error_of([&] { kept.reinit(mesh.num_cells(), kept_points(0)); }), "no cell"));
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

TYPED_TEST(SpaceValuesH1, PrismsAndPyramids) {
  using T = TypeParam;
  // Straight cells of the four shapes, and curved prisms and hexahedra (triangles and quadrangles of order 2 extruded
  // in two layers).
  const Mesh<T, 3> mixed = shuffled(mixed_3d<T>(), 4);
  const Mesh<T, 3> extruded =
      shuffled(half_reversed(bent(extrude<3>(mixed_mesh<T>(2), Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2, 2))), 2);
  const Mesh<T, 3> prism = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::prism, 2, {}}));
  const Mesh<T, 3> pyramid = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::pyramid, 2, {}}));
  expect_geometry(half_reversed(mixed_3d<T>()), "mixed cells, half reversed");
  expect_geometry(extruded, "curved prisms and hexahedra, half reversed");
  expect_geometry(prism, "curved prism");
  expect_geometry(pyramid, "curved pyramid");
  expect_reproduction(FunctionSpace(mixed, Family::Lagrange, 1), "Lagrange 1 on mixed cells");
  expect_reproduction(FunctionSpace(extruded, Family::Lagrange, 2), "Lagrange 2 on curved prisms and hexahedra");
  expect_reproduction(FunctionSpace(prism, Family::Lagrange, 3), "Lagrange 3 on a curved prism");
  expect_reproduction(FunctionSpace(pyramid, Family::Lagrange, 2), "Lagrange 2 on a curved pyramid");
  expect_reproduction(FunctionSpace(pyramid, Family::Lagrange, 3), "Lagrange 3 on a curved pyramid");
  expect_quadratics(FunctionSpace(mixed, Family::Lagrange, 2), "Lagrange 2 on mixed cells");
  expect_quadratics(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on mixed cells");
  expect_continuous(FunctionSpace(mixed, Family::Lagrange, 4), "Lagrange 4 on mixed cells");
  expect_continuous(FunctionSpace(extruded, Family::Lagrange, 3), "Lagrange 3 on curved prisms and hexahedra");
  for (unsigned seed = 1; seed <= 3; ++seed) {
    const Mesh<T, 3> turned = rotated(mixed_3d<T>(), seed);
    expect_continuous(FunctionSpace(turned, Family::Lagrange, 3), "Lagrange 3 on turned mixed cells");
    expect_continuous(FunctionSpace(turned, Family::Lagrange, 4), "Lagrange 4 on turned mixed cells");
  }
  expect_derivatives(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on mixed cells");
  expect_derivatives(FunctionSpace(prism, Family::Lagrange, 3), "Lagrange 3 on a curved prism");
  expect_derivatives(FunctionSpace(pyramid, Family::Lagrange, 3), "Lagrange 3 on a curved pyramid");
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
  EXPECT_TRUE(contains(error_of([&] { values.curlS_bf(); }), first));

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

  // Surface curls: cells of dimension SpaceDim - 1, the scalar families without l2_piola, after a cell reinit.
  const std::string cells = "CellValues::curlS_bf: the surface curl is for surfaces in space and lines in the plane";
  EXPECT_TRUE(contains(error_of([&] { values.curlS_bf(); }), cells));
  const Mesh<T, 3> cube = kuhn_cube<T>();
  const FunctionSpace in_cube(cube, Family::Lagrange, 1);
  CellValues volume(in_cube);
  volume.reinit(0, quadrature<T, 3>(Shape::tetrahedron, 2));
  EXPECT_TRUE(contains(error_of([&] { volume.curlS_bf(); }), cells));
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  const FunctionSpace on_helix(helix, Family::Lagrange, 1);
  CellValues wire_in_space(on_helix);
  wire_in_space.reinit(0, quadrature<T, 1>(Shape::line, 2));
  EXPECT_TRUE(contains(error_of([&] { wire_in_space.curlS_bf(); }), cells));
  EXPECT_EQ(error_of([&] { surface.curlS_bf(); }), "");
  EXPECT_EQ(error_of([&] { line.curlS_bf(); }), "");
  surface.reinit(0, 1, quadrature<T, 1>(Shape::line, 2));
  EXPECT_TRUE(contains(error_of([&] { surface.curlS_bf(); }), "CellValues::curlS_bf: after a cell reinit only"));
  line.reinit(1, 0, quadrature<T, 0>(Shape::point, 1));
  EXPECT_TRUE(contains(error_of([&] { line.curlS_bf(); }), "after a cell reinit only"));
  const FunctionSpace rt(sphere, Family::RT, 1);
  CellValues hdiv(rt);
  hdiv.reinit(0, triangle);
  EXPECT_TRUE(contains(error_of([&] { hdiv.curlS_bf(); }), "the space is RT, and the surface curl is for the scalar"));
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace l2(sphere, Family::DG, 1, piola);
  CellValues mapped(l2);
  mapped.reinit(0, triangle);
  EXPECT_TRUE(contains(error_of([&] { mapped.curlS_bf(); }), "CellValues::curlS_bf: no derivative with the l2_piola"));
}

}  // namespace
}  // namespace fe
