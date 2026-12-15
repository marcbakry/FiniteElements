// Tests of CellValues for the H(div) families, RT, RT_points, BDM and BDM_points (module 3, phase 2).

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
using test::quad_grid;
using test::scale_of;
using test::rotated;
using test::shuffled;
using test::some_matrix;
using test::stencil;
using test::step;
using test::triangle_grid;
using test::value_tolerance;

template <class T>
class SpaceValuesHdiv : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceValuesHdiv, test::Scalars);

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

/// On a straight cell x = A xi + b whose sub-entities are all in orientation 0, u = A u_ref / det A and
/// div u = div_ref u_ref / det A, with the values of module 1.
template <class T, int Dim>
void expect_piola(Family family, Shape shape, int order, bool reflection) {
  SCOPED_TRACE(std::string(detail::name(family)) + " " + std::to_string(order) + " on a " + detail::name(shape) +
               (reflection ? ", reflected" : ""));
  const Eigen::Matrix<T, Dim, Dim> A = some_matrix<T, Dim>(reflection);
  const Mesh<T, Dim> mesh = affine_cell<T, Dim>(shape, A, Eigen::Matrix<T, Dim, 1>::Constant(T(0.5)));
  const FunctionSpace space(mesh, family, order);
  for (int d = 1; d < Dim; ++d)
    for (const std::uint8_t o : mesh.cell_entity_orientations(0, d)) ASSERT_EQ(o, 0) << "dimension " << d;
  const HdivElement<T, Dim> element(space.element(0).key());
  const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(shape, 3);
  const Matrix<T> u = element.bf(rule.points());
  const Matrix<T> div = element.div_bf(rule.points());
  CellValues values(space);
  values.reinit(0, rule);
  const auto bf = values.bf();
  ASSERT_EQ(bf.cols(), Dim);
  const T det = A.determinant();
  for (int q = 0; q < rule.size(); ++q) {
    const Matrix<T> expected = u.middleCols(Dim * q, Dim) * A.transpose() / det;
    EXPECT_LE((bf[q] - expected).norm(), value_tolerance<T>() * scale_of(expected)) << "point " << q;
  }
  const Matrix<T> expected = div / det;
  EXPECT_LE((values.div_bf().matrix() - expected).norm(), value_tolerance<T>() * scale_of(expected));
}

/// Divergences against central differences of the values: div u = sum_ab (G^-1)_ab J_b . du/dxi_a with G = J^T J,
/// the divergence on plane and volume cells, the surface divergence on surfaces.
template <class T, int Dim, int SpaceDim>
void expect_divergences(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues values(space);
  const T h = step<T>(), tolerance = difference_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, stencil<T, Dim>(inner_point<T, Dim>(mesh.cell_shape(c)), h));
    const auto bf = values.bf();
    const Jacobian<T, SpaceDim, Dim> J = values.jacobians()[0];
    const Eigen::Matrix<T, Dim, Dim> metric_inverse = (J.transpose() * J).inverse();
    Vector<T> approximate = Vector<T>::Zero(values.size());
    for (int a = 0; a < Dim; ++a) {
      const Matrix<T> du = difference<T>([&](int k) { return bf[k]; }, a, h);
      for (int b = 0; b < Dim; ++b) approximate += metric_inverse(a, b) * (du * J.col(b));
    }
    const Matrix<T> exact = values.div_bf()[0];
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

TYPED_TEST(SpaceValuesHdiv, AffineCells) {
  using T = TypeParam;
  for (bool reflection : {false, true}) {
    expect_piola<T, 2>(Family::RT, Shape::triangle, 1, reflection);
    expect_piola<T, 2>(Family::BDM_points, Shape::triangle, 2, reflection);
    expect_piola<T, 2>(Family::RT_points, Shape::quadrangle, 1, reflection);
    expect_piola<T, 3>(Family::RT, Shape::tetrahedron, 1, reflection);
    expect_piola<T, 3>(Family::BDM, Shape::hexahedron, 1, reflection);
  }
}

TYPED_TEST(SpaceValuesHdiv, NormalContinuity) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = shuffled(half_reversed(bent(triangle_grid<T>(2, 2, 2))));
  const Mesh<T, 2> mixed = shuffled(bent(mixed_mesh<T>(2)), 4);
  for (int k = 0; k <= 2; ++k) {
    expect_continuous(FunctionSpace(triangles, Family::RT, k), "RT on curved triangles");
    expect_continuous(FunctionSpace(triangles, Family::RT_points, k), "RT_points on curved triangles");
    expect_continuous(FunctionSpace(mixed, Family::RT, k), "RT on a curved mixed mesh");
  }
  for (int k = 1; k <= 2; ++k) {
    expect_continuous(FunctionSpace(triangles, Family::BDM, k), "BDM on curved triangles");
    expect_continuous(FunctionSpace(triangles, Family::BDM_points, k), "BDM_points on curved triangles");
  }
  // Faces of tetrahedra: dense blocks for the integral versions from k = 1.
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 6);
  for (int k = 0; k <= 2; ++k) {
    expect_continuous(FunctionSpace(tetrahedra, Family::RT, k), "RT on tetrahedra");
    expect_continuous(FunctionSpace(tetrahedra, Family::RT_points, k), "RT_points on tetrahedra");
  }
  expect_continuous(FunctionSpace(tetrahedra, Family::BDM, 2), "BDM 2 on tetrahedra");
  expect_continuous(FunctionSpace(tetrahedra, Family::BDM_points, 2), "BDM_points 2 on tetrahedra");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2))), 8);
  expect_continuous(FunctionSpace(hexahedra, Family::RT, 1), "RT 1 on hexahedra");
  expect_continuous(FunctionSpace(hexahedra, Family::BDM_points, 2), "BDM_points 2 on hexahedra");
  // Cells that see their shared faces in different orientations.
  for (unsigned seed = 1; seed <= 2; ++seed) {
    const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), seed);
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::RT, 2), "RT 2 on rotated tetrahedra");
    expect_continuous(FunctionSpace(turned_tetrahedra, Family::BDM_points, 3), "BDM_points 3 on rotated tetrahedra");
    const Mesh<T, 3> turned = bent(rotated(hex_grid<T>(2), seed));
    expect_continuous(FunctionSpace(turned, Family::RT, 2), "RT 2 on rotated hexahedra");
    expect_continuous(FunctionSpace(turned, Family::BDM_points, 3), "BDM_points 3 on rotated hexahedra");
  }
}

TYPED_TEST(SpaceValuesHdiv, SurfaceFluxes) {
  using T = TypeParam;
  // The outward conormal fluxes of the two cells of an edge cancel, also where the surface has a kink.
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 3);
  expect_continuous(FunctionSpace(sphere, Family::RT, 0), "RWG on the octahedron");
  expect_continuous(FunctionSpace(sphere, Family::RT, 1), "RT 1 on the octahedron");
  expect_continuous(FunctionSpace(sphere, Family::BDM_points, 2), "BDM_points 2 on the octahedron");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 5);
  expect_continuous(FunctionSpace(surface, Family::RT, 1), "RT 1 on a curved surface");
  expect_continuous(FunctionSpace(surface, Family::RT_points, 2), "RT_points 2 on a curved surface");
  const FunctionSpace rwg(sphere, Family::RT, 0);
  CellValues values(rwg);
  values.reinit(0, quadrature<T, 2>(Shape::triangle, 2));
  EXPECT_EQ(values.bf().cols(), 3);
  EXPECT_EQ(values.size(), 3);
}

// Kept points (the internal entry point of module bem): the Piola map from the tabulated Jacobians gives the values at
// arbitrary points.
TYPED_TEST(SpaceValuesHdiv, KeptPoints) {
  using T = TypeParam;
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 5);
  const FunctionSpace rt(surface, Family::RT, 1);
  const PointMatrix<T, 2> sets[] = {quadrature<T, 2>(Shape::triangle, 3).points(),
                                    quadrature<T, 2>(Shape::quadrangle, 3).points()};
  CellValues kept(rt), at_points(rt);
  for (Index c = 0; c < surface.num_cells(); ++c) {
    const int s = surface.cell_shape(c) == Shape::triangle ? 0 : 1;
    kept.reinit(c, detail::KeptPoints<T, 2>{std::uint64_t(s + 1), &sets[s]});
    at_points.reinit(c, sets[s]);
    const MatrixView<T> values = at_points.bf().matrix(), divergences = at_points.div_bf().matrix();
    EXPECT_LE((kept.bf().matrix() - values).norm(), value_tolerance<T>() * scale_of(values)) << "cell " << c;
    EXPECT_LE((kept.div_bf().matrix() - divergences).norm(), value_tolerance<T>() * scale_of(divergences)) << "cell " << c;
  }
}

TYPED_TEST(SpaceValuesHdiv, Divergence) {
  using T = TypeParam;
  const Mesh<T, 2> triangle = shuffled(one_cell<T, 2>({Family::Lagrange, Shape::triangle, 2, {}}));
  expect_divergences(FunctionSpace(triangle, Family::RT, 1), "RT 1 on a curved triangle");
  expect_divergences(FunctionSpace(triangle, Family::BDM_points, 2), "BDM_points 2 on a curved triangle");
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))));
  expect_divergences(FunctionSpace(mixed, Family::RT, 2), "RT 2 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), 2);
  expect_divergences(FunctionSpace(tetrahedron, Family::RT, 1), "RT 1 on a curved tetrahedron");
  expect_divergences(FunctionSpace(tetrahedron, Family::BDM, 2), "BDM 2 on a curved tetrahedron");
  const Mesh<T, 3> hexahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::hexahedron, 2, {}}), 3);
  expect_divergences(FunctionSpace(hexahedron, Family::RT_points, 1), "RT_points 1 on a curved hexahedron");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))));
  expect_divergences(FunctionSpace(surface, Family::RT, 1), "RT 1 on a curved surface");
  expect_divergences(FunctionSpace(surface, Family::BDM, 1), "BDM 1 on a curved surface");
}

TYPED_TEST(SpaceValuesHdiv, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace space(mesh, Family::RT, 1);
  CellValues values(space);
  values.reinit(1, quadrature<T, 2>(Shape::triangle, 2));
  EXPECT_EQ(values.bf().cols(), 2);
  EXPECT_EQ(error_of([&] { values.div_bf(); }), "");
  EXPECT_TRUE(contains(error_of([&] { values.grad_bf(); }),
                       "CellValues::grad_bf: the space is RT, and gradients are for the scalar families"));
  EXPECT_TRUE(contains(error_of([&] { values.hessian_bf(); }), "second derivatives are for the scalar families"));
  EXPECT_TRUE(contains(error_of([&] { values.laplacian_bf(); }), "CellValues::laplacian_bf: the space is RT"));
  EXPECT_TRUE(contains(error_of([&] { values.curl_bf(); }), "CellValues::curl_bf: the space is RT, not an H(curl)"));
}

}  // namespace
}  // namespace fe
