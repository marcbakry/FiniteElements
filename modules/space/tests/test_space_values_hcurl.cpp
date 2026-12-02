// Tests of CellValues for the H(curl) families, N1, N1_points, N2 and N2_points (module 3, phase 2).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fe/space/cell_values.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::affine_cell;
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
using test::scale_of;
using test::rotated;
using test::shuffled;
using test::some_matrix;
using test::stencil;
using test::step;
using test::triangle_grid;
using test::value_tolerance;

template <class T>
class SpaceValuesHcurl : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceValuesHcurl, test::Scalars);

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

// --- checks ---

/// On a straight cell x = A xi + b whose sub-entities are all in orientation 0, u = A^-T u_ref, and the curl is
/// A curl_ref u_ref / det A (3D) or curl_ref u_ref / det A (2D), with the values of module 1.
template <class T, int Dim>
void expect_piola(Family family, Shape shape, int order, bool reflection) {
  SCOPED_TRACE(std::string(detail::name(family)) + " " + std::to_string(order) + " on a " + detail::name(shape) +
               (reflection ? ", reflected" : ""));
  constexpr int C = Dim == 2 ? 1 : 3;
  const Eigen::Matrix<T, Dim, Dim> A = some_matrix<T, Dim>(reflection);
  const Mesh<T, Dim> mesh = affine_cell<T, Dim>(shape, A, Eigen::Matrix<T, Dim, 1>::Constant(T(-0.5)));
  const FunctionSpace space(mesh, family, order);
  for (int d = 1; d < Dim; ++d)
    for (const std::uint8_t o : mesh.cell_entity_orientations(0, d)) ASSERT_EQ(o, 0) << "dimension " << d;
  const HcurlElement<T, Dim> element(space.element(0).key());
  const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(shape, 3);
  const Matrix<T> u = element.bf(rule.points());
  const Matrix<T> curl = element.curl_bf(rule.points());
  CellValues values(space);
  values.reinit(0, rule);
  const auto bf = values.bf();
  const auto curls = values.curl_bf();
  ASSERT_EQ(bf.cols(), Dim);
  ASSERT_EQ(curls.cols(), C);
  const Eigen::Matrix<T, Dim, Dim> inverse = A.inverse();
  const T det = A.determinant();
  for (int q = 0; q < rule.size(); ++q) {
    const Matrix<T> expected = u.middleCols(Dim * q, Dim) * inverse;  // rows: (A^-T u_ref)^T = u_ref^T A^-1
    EXPECT_LE((bf[q] - expected).norm(), value_tolerance<T>() * scale_of(expected)) << "point " << q;
    Matrix<T> expected_curl = curl.middleCols(C * q, C) / det;
    if constexpr (Dim == 3) expected_curl = expected_curl * A.transpose();
    EXPECT_LE((curls[q] - expected_curl).norm(), value_tolerance<T>() * scale_of(expected_curl)) << "point " << q;
  }
}

/// Curls against central differences of the values. On plane and volume cells, grad u = (du/dxi) J^-1 gives the curl
/// (the scalar curl d u_y / dx - d u_x / dy in 2D). On surfaces, the scalar curl is
/// (d(u . J_1)/dxi_0 - d(u . J_0)/dxi_1) / sqrt(det(J^T J)), u . J_a being the covariant components.
template <class T, int Dim, int SpaceDim>
void expect_curls(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  const T h = step<T>(), tolerance = difference_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, stencil<T, Dim>(inner_point<T, Dim>(mesh.cell_shape(c)), h));
    const auto bf = values.bf();
    const std::vector<Jacobian<T, SpaceDim, Dim>>& J = values.jacobians();
    const int size = values.size();
    Matrix<T> approximate(size, Dim == 2 ? 1 : 3);
    if constexpr (Dim == SpaceDim) {
      std::vector<Matrix<T>> du;  // du[a]: size x SpaceDim
      for (int a = 0; a < Dim; ++a) du.push_back(difference<T>([&](int k) { return bf[k]; }, a, h));
      const Eigen::Matrix<T, Dim, Dim> inverse = J[0].inverse();
      for (int i = 0; i < size; ++i) {
        Eigen::Matrix<T, SpaceDim, Dim> dxi;
        for (int a = 0; a < Dim; ++a) dxi.col(a) = du[static_cast<std::size_t>(a)].row(i).transpose();
        const Eigen::Matrix<T, SpaceDim, SpaceDim> g = dxi * inverse;  // g(k, l) = d u_k / d x_l
        if constexpr (Dim == 2)
          approximate(i, 0) = g(1, 0) - g(0, 1);
        else
          approximate.row(i) << g(2, 1) - g(1, 2), g(0, 2) - g(2, 0), g(1, 0) - g(0, 1);
      }
    } else {
      const auto covariant = [&](int k) { return Matrix<T>(bf[k] * J[static_cast<std::size_t>(k)]); };
      const Matrix<T> d0 = difference<T>(covariant, 0, h), d1 = difference<T>(covariant, 1, h);
      const T g = J[0].col(0).cross(J[0].col(1)).norm();
      approximate = (d0.col(1) - d1.col(0)) / g;
    }
    const Matrix<T> exact = values.curl_bf()[0];
    const T scale = std::max(scale_of(exact), scale_of(Matrix<T>(bf[0])));
    EXPECT_LE((approximate - exact).cwiseAbs().maxCoeff(), tolerance * scale) << "cell " << c;
  }
}

template <class T, int Dim, int SpaceDim>
void expect_continuous(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  int facets = 0;
  EXPECT_LE(continuity_error(space, facets), value_tolerance<T>()) << name;
  EXPECT_GT(facets, 0) << name;
}

// --- tests ---

TYPED_TEST(SpaceValuesHcurl, AffineCells) {
  using T = TypeParam;
  for (bool reflection : {false, true}) {
    expect_piola<T, 2>(Family::N1, Shape::triangle, 1, reflection);
    expect_piola<T, 2>(Family::N2_points, Shape::quadrangle, 2, reflection);
    expect_piola<T, 3>(Family::N1, Shape::tetrahedron, 1, reflection);
    expect_piola<T, 3>(Family::N1_points, Shape::hexahedron, 1, reflection);
    expect_piola<T, 3>(Family::N2, Shape::tetrahedron, 2, reflection);
  }
}

TYPED_TEST(SpaceValuesHcurl, TangentialContinuity) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = shuffled(half_reversed(bent(triangle_grid<T>(2, 2, 2))));
  const Mesh<T, 2> mixed = shuffled(bent(mixed_mesh<T>(2)), 4);
  for (int k = 0; k <= 2; ++k) {
    expect_continuous(FunctionSpace(triangles, Family::N1, k), "N1 on curved triangles");
    expect_continuous(FunctionSpace(triangles, Family::N1_points, k), "N1_points on curved triangles");
    expect_continuous(FunctionSpace(mixed, Family::N1, k), "N1 on a curved mixed mesh");
  }
  expect_continuous(FunctionSpace(triangles, Family::N2, 2), "N2 2 on curved triangles");
  // Faces of tetrahedra: dense blocks for N1 from k = 1, N1_points k = 1, N2 and N2_points from k = 2.
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  for (int k = 0; k <= 2; ++k) {
    expect_continuous(FunctionSpace(tetrahedra, Family::N1, k), "N1 on tetrahedra");
    expect_continuous(FunctionSpace(tetrahedra, Family::N1_points, k), "N1_points on tetrahedra");
  }
  for (int k = 1; k <= 3; ++k) {
    expect_continuous(FunctionSpace(tetrahedra, Family::N2, k), "N2 on tetrahedra");
    expect_continuous(FunctionSpace(tetrahedra, Family::N2_points, k), "N2_points on tetrahedra");
  }
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2))), 10);
  expect_continuous(FunctionSpace(hexahedra, Family::N1, 1), "N1 1 on hexahedra");
  expect_continuous(FunctionSpace(hexahedra, Family::N1_points, 2), "N1_points 2 on hexahedra");
  // Padua points on the faces of hexahedra: dense blocks for N2_points k = 3.
  expect_continuous(FunctionSpace(hexahedra, Family::N2_points, 3), "N2_points 3 on hexahedra");
  // Cells that see their shared faces in different orientations: the closure corrections of N2_points.
  for (unsigned seed = 1; seed <= 2; ++seed) {
    const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), seed);
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::N1, 2), "N1 2 on rotated tetrahedra");
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::N1_points, 1), "N1_points 1 on rotated tetrahedra");
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::N2, 2), "N2 2 on rotated tetrahedra");
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::N2_points, 2), "N2_points 2 on rotated tetrahedra");
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::N2_points, 3), "N2_points 3 on rotated tetrahedra");
    const Mesh<T, 3> turned = bent(rotated(hex_grid<T>(2), seed));
    expect_continuous(FunctionSpace(turned, Family::N1_points, 2), "N1_points 2 on rotated hexahedra");
    expect_continuous(FunctionSpace(turned, Family::N2_points, 3), "N2_points 3 on rotated hexahedra");
  }
}

TYPED_TEST(SpaceValuesHcurl, Surfaces) {
  using T = TypeParam;
  // H(curl) needs no consistent orientation: the tangential components do not depend on the normal.
  const Mesh<T, 2, 3> sphere = shuffled(half_reversed(octahedron<T>()), 3);
  expect_continuous(FunctionSpace(sphere, Family::N1, 0), "N1 0 on the octahedron");
  expect_continuous(FunctionSpace(sphere, Family::N2_points, 2), "N2_points 2 on the octahedron");
  const Mesh<T, 2, 3> surface = shuffled(half_reversed(bent(lift<3>(mixed_mesh<T>(2)))), 5);
  expect_continuous(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  expect_continuous(FunctionSpace(surface, Family::N1_points, 2), "N1_points 2 on a curved surface");
  expect_curls(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  expect_curls(FunctionSpace(surface, Family::N2, 2), "N2 2 on a curved surface");
}

TYPED_TEST(SpaceValuesHcurl, Curl) {
  using T = TypeParam;
  const Mesh<T, 2> triangle = shuffled(one_cell<T, 2>({Family::Lagrange, Shape::triangle, 2, {}}));
  expect_curls(FunctionSpace(triangle, Family::N1, 2), "N1 2 on a curved triangle");
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))));
  expect_curls(FunctionSpace(mixed, Family::N1_points, 1), "N1_points 1 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), 4);
  expect_curls(FunctionSpace(tetrahedron, Family::N1, 1), "N1 1 on a curved tetrahedron");
  expect_curls(FunctionSpace(tetrahedron, Family::N2_points, 2), "N2_points 2 on a curved tetrahedron");
  const Mesh<T, 3> hexahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::hexahedron, 2, {}}), 5);
  expect_curls(FunctionSpace(hexahedron, Family::N1, 1), "N1 1 on a curved hexahedron");
  const Mesh<T, 3> hexahedra = half_reversed(bent(hex_grid<T>(2)));
  expect_curls(FunctionSpace(hexahedra, Family::N2, 1), "N2 1 on reversed hexahedra");
}

TYPED_TEST(SpaceValuesHcurl, Errors) {
  using T = TypeParam;
  const Mesh<T, 3> mesh = kuhn_cube<T>();
  const FunctionSpace space(mesh, Family::N1, 0);
  CellValues values(space);
  values.reinit(2, quadrature<T, 3>(Shape::tetrahedron, 2));
  EXPECT_EQ(values.bf().cols(), 3);
  EXPECT_EQ(values.curl_bf().cols(), 3);
  EXPECT_TRUE(contains(error_of([&] { values.grad_bf(); }), "the space is N1, and gradients are for the scalar"));
  EXPECT_TRUE(contains(error_of([&] { values.hessian_bf(); }), "CellValues::hessian_bf: the space is N1"));
  EXPECT_TRUE(contains(error_of([&] { values.div_bf(); }), "CellValues::div_bf: the space is N1, not an H(div)"));
}

}  // namespace
}  // namespace fe
