// Tests of CellValues for the L2 families (DG, DG_points), the l2_piola map and the broken spaces (module 3, phase 2).

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "fe/elements/derivative_matrix.hpp"
#include "fe/space/cell_values.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::error_of;
using test::hex_grid;
using test::kuhn_cube;
using test::lift;
using test::mixed_3d;
using test::mixed_mesh;
using test::octahedron;
using test::one_cell;
using test::scale_of;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceValuesL2 : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceValuesL2, test::Scalars);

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

SpaceOptions broken_space() {
  SpaceOptions options;
  options.broken = true;
  return options;
}

SpaceOptions l2_piola() {
  SpaceOptions options;
  options.l2_piola = true;
  return options;
}

/// Values of the element of module 1 of a key at reference points: size x (value columns x points).
template <class T, int Dim>
Matrix<T> reference_values(const ElementKey& key, PointsIn<T, Dim> xi) {
  if constexpr (Dim == 2 || Dim == 3) {
    if (detail::is_hdiv(key.family)) return HdivElement<T, Dim>(key).bf(xi);
    if (detail::is_hcurl(key.family)) return HcurlElement<T, Dim>(key).bf(xi);
  }
  return ScalarElement<T, Dim>(key).bf(xi);
}

// --- checks ---

/// The values on every cell, at the points of a rule of order 3, against those of module 1 mapped by hand: u_ref
/// (identity), u_ref / g (l2_piola), J u_ref / g (contravariant Piola) or J^+T u_ref (covariant Piola), g being det J,
/// or sqrt(det(J^T J)) on surfaces and wires. No sign and no block: DG and broken spaces share no DOF. With the identity
/// map, the gradients too: J^+T grad_ref.
template <class T, int Dim, int SpaceDim>
void expect_mapped(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const MapType map = space.map_type();
  const bool scalar = detail::is_scalar(space.family());
  const int width = scalar ? 1 : Dim;  // columns of a point in the values of module 1
  CellValues values(space);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), 3);
    values.reinit(c, rule);
    const std::vector<Jacobian<T, SpaceDim, Dim>> J = mesh.jacobians(c, rule);
    const std::vector<Jacobian<T, SpaceDim, Dim>> K = inverse_transposes(J);
    const Vector<T> g = determinants(J);
    const ElementKey& key = space.element(c).key();
    const Matrix<T> u = reference_values<T, Dim>(key, rule.points());
    const auto bf = values.bf();
    ASSERT_EQ(bf.cols(), space.value_size());
    for (int q = 0; q < rule.size(); ++q) {
      const std::size_t p = static_cast<std::size_t>(q);
      const Matrix<T> uq = u.middleCols(width * q, width);
      Matrix<T> expected;
      if (map == MapType::identity)
        expected = uq;
      else if (map == MapType::l2_piola)
        expected = uq / g(q);
      else if (map == MapType::contravariant_piola)
        expected = uq * J[p].transpose() / g(q);
      else
        expected = uq * K[p].transpose();
      EXPECT_LE((bf[q] - expected).norm(), value_tolerance<T>() * scale_of(expected)) << "cell " << c << ", point " << q;
    }
    if (map != MapType::identity || !scalar) continue;
    const Matrix<T> gradients = ScalarElement<T, Dim>(key).grad_bf(rule.points());
    const auto grad = values.grad_bf();
    for (int q = 0; q < rule.size(); ++q) {
      const Matrix<T> expected = gradients.middleCols(Dim * q, Dim) * K[static_cast<std::size_t>(q)].transpose();
      EXPECT_LE((grad[q] - expected).norm(), value_tolerance<T>() * scale_of(expected)) << "cell " << c << ", point " << q;
    }
  }
}

/// A broken space as above, and the conforming space of the same family on the same mesh: the latter differs on some
/// cell, where it applies signs or dense blocks, so that the comparison is not empty.
template <class T, int Dim, int SpaceDim>
void expect_broken(const Mesh<T, Dim, SpaceDim>& mesh, Family family, int order, const char* name) {
  const FunctionSpace broken(mesh, family, order, broken_space());
  expect_mapped(broken, name);
  const FunctionSpace conforming(mesh, family, order);
  CellValues a(broken), b(conforming);
  T difference = T(0);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), 3);
    a.reinit(c, rule);
    b.reinit(c, rule);
    difference = std::max(difference, (a.bf().matrix() - b.bf().matrix()).cwiseAbs().maxCoeff());
  }
  EXPECT_GT(difference, T(0.01)) << name << ": the conforming space applies no sign and no block on this mesh";
}

/// With l2_piola, DG_points 0 is 1 / g: its integral over a cell is the measure of the reference cell, with the sign of
/// det J on plane and volume cells.
template <class T, int Dim, int SpaceDim>
void expect_integrals(const Mesh<T, Dim, SpaceDim>& mesh, const char* name) {
  SCOPED_TRACE(name);
  const FunctionSpace space(mesh, Family::DG_points, 0, l2_piola());
  CellValues values(space);
  int negative = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), 2);
    values.reinit(c, rule);
    T sign = T(1);
    if constexpr (Dim == SpaceDim) sign = values.jacobians()[0].determinant() < T(0) ? T(-1) : T(1);
    negative += sign < T(0) ? 1 : 0;
    const T integral = values.bf().matrix().row(0).transpose().dot(values.weights());
    EXPECT_NEAR(integral, sign * rule.weights().sum(), value_tolerance<T>()) << "cell " << c;
  }
  if constexpr (Dim == SpaceDim) {
    EXPECT_GT(negative, 0);
  }
}

/// A broken H(div) space and DG with l2_piola on the same mesh: div u_j = sum_i D(i, j) psi_i at every point, D being
/// the derivative matrix of module 1, because both sides are divided by the same g.
template <class T, int Dim, int SpaceDim>
void expect_commuting(const Mesh<T, Dim, SpaceDim>& mesh, Family family, int k, int p, const char* name) {
  SCOPED_TRACE(name);
  const FunctionSpace hdiv(mesh, family, k, broken_space());
  const FunctionSpace l2(mesh, Family::DG, p, l2_piola());
  CellValues u(hdiv), psi(l2);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), 3);
    u.reinit(c, rule);
    psi.reinit(c, rule);
    const Matrix<T> D =
        derivative_matrix(HdivElement<T, Dim>(hdiv.element(c).key()), ScalarElement<T, Dim>(l2.element(c).key()));
    const Matrix<T> expected = D.transpose() * psi.bf().matrix();
    EXPECT_LE((u.div_bf().matrix() - expected).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(expected))
        << "cell " << c;
  }
}

// --- tests ---

TYPED_TEST(SpaceValuesL2, Dg) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))));
  expect_mapped(FunctionSpace(mixed, Family::DG, 2), "DG 2 on a curved mixed mesh");
  expect_mapped(FunctionSpace(mixed, Family::DG_points, 2), "DG_points 2 on a curved mixed mesh");
  SpaceOptions total;
  total.element.space = PolynomialSpace::total_degree;
  expect_mapped(FunctionSpace(mixed, Family::DG, 2, total), "DG 2 (P_2 on the quadrangles) on a curved mixed mesh");
  const Mesh<T, 3> tetrahedra = shuffled(kuhn_cube<T>(), 2);
  expect_mapped(FunctionSpace(tetrahedra, Family::DG_points, 3), "DG_points 3 on tetrahedra");
  const Mesh<T, 3> hexahedra = bent(hex_grid<T>(2, 2));
  expect_mapped(FunctionSpace(hexahedra, Family::DG, 1), "DG 1 on curved hexahedra");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))));
  expect_mapped(FunctionSpace(surface, Family::DG, 1), "DG 1 on a curved surface");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_mapped(FunctionSpace(helix, Family::DG_points, 2), "DG_points 2 on a helix");
}

TYPED_TEST(SpaceValuesL2, PrismsAndPyramids) {
  using T = TypeParam;
  const Mesh<T, 3> mixed = shuffled(half_reversed(mixed_3d<T>()), 3);
  const Mesh<T, 3> extruded =
      shuffled(half_reversed(bent(extrude<3>(mixed_mesh<T>(2), Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2, 2))), 4);
  const Mesh<T, 3> pyramid = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::pyramid, 2, {}}), 5);
  SpaceOptions total;
  total.element.space = PolynomialSpace::total_degree;
  expect_mapped(FunctionSpace(mixed, Family::DG, 2), "DG 2 on mixed cells");
  expect_mapped(FunctionSpace(mixed, Family::DG_points, 3), "DG_points 3 on mixed cells");
  expect_mapped(FunctionSpace(mixed, Family::DG, 2, total), "DG 2 (P_2 on every cell) on mixed cells");
  expect_mapped(FunctionSpace(extruded, Family::DG_points, 2, l2_piola()), "DG_points 2 with l2_piola on prisms");
  expect_mapped(FunctionSpace(pyramid, Family::DG, 2), "DG 2 on a curved pyramid");
  expect_integrals(mixed, "DG_points 0 on mixed cells");
  expect_integrals(extruded, "DG_points 0 on curved prisms and hexahedra");
}

TYPED_TEST(SpaceValuesL2, BrokenSpaces) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 5);
  expect_mapped(FunctionSpace(mixed, Family::Lagrange, 3, broken_space()), "broken Lagrange 3 on a curved mixed mesh");
  expect_broken(mixed, Family::N1, 1, "N1 1 on a curved mixed mesh");
  const Mesh<T, 2> triangles = shuffled(half_reversed(bent(triangle_grid<T>(2, 2, 2))));
  expect_broken(triangles, Family::RT_points, 1, "RT_points 1 on curved triangles");
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 7);
  expect_broken(tetrahedra, Family::RT, 1, "RT 1 on tetrahedra");
  expect_broken(tetrahedra, Family::N1, 1, "N1 1 on tetrahedra");
  const Mesh<T, 3> hexahedra = shuffled(bent(hex_grid<T>(2)), 3);
  expect_broken(hexahedra, Family::N2_points, 2, "N2_points 2 on curved hexahedra");
  // Not consistently oriented: refused by the conforming H(div) space, accepted when broken.
  const Mesh<T, 2, 3> sphere = half_reversed(shuffled(octahedron<T>(), 4));
  expect_mapped(FunctionSpace(sphere, Family::RT, 1, broken_space()), "broken RT 1 on a reoriented octahedron");
}

TYPED_TEST(SpaceValuesL2, L2Piola) {
  using T = TypeParam;
  // Half of the cells have a negative det J.
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 6);
  expect_mapped(FunctionSpace(mixed, Family::DG, 2, l2_piola()), "DG 2 on a curved mixed mesh");
  expect_mapped(FunctionSpace(mixed, Family::DG_points, 1, l2_piola()), "DG_points 1 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedra = half_reversed(kuhn_cube<T>());
  expect_mapped(FunctionSpace(tetrahedra, Family::DG, 1, l2_piola()), "DG 1 on tetrahedra");
  const Mesh<T, 3> hexahedra = half_reversed(bent(hex_grid<T>(2, 2)));
  expect_mapped(FunctionSpace(hexahedra, Family::DG_points, 1, l2_piola()), "DG_points 1 on curved hexahedra");
  const Mesh<T, 2, 3> surface = half_reversed(bent(lift<3>(mixed_mesh<T>(2))));
  expect_mapped(FunctionSpace(surface, Family::DG, 2, l2_piola()), "DG 2 on a curved surface");
  const Mesh<T, 1, 2> circle = wire<T, 2>(5, true);
  expect_mapped(FunctionSpace(circle, Family::DG_points, 1, l2_piola()), "DG_points 1 on a closed wire");
  expect_integrals(mixed, "DG_points 0 on a curved mixed mesh");
  expect_integrals(hexahedra, "DG_points 0 on curved hexahedra");
  expect_integrals(surface, "DG_points 0 on a curved surface");
  expect_integrals(circle, "DG_points 0 on a closed wire");
}

TYPED_TEST(SpaceValuesL2, CommutingDivergence) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 7);
  expect_commuting(mixed, Family::RT, 0, 0, "RT 0 and DG 0 on a curved mixed mesh");
  expect_commuting(mixed, Family::RT, 2, 2, "RT 2 and DG 2 on a curved mixed mesh");
  expect_commuting(mixed, Family::BDM_points, 2, 1, "BDM_points 2 and DG 1 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), 8);
  expect_commuting(tetrahedron, Family::RT, 2, 2, "RT 2 and DG 2 on a curved tetrahedron");
  expect_commuting(tetrahedron, Family::BDM, 2, 1, "BDM 2 and DG 1 on a curved tetrahedron");
  const Mesh<T, 3> hexahedra = half_reversed(bent(hex_grid<T>(2, 2)));
  expect_commuting(hexahedra, Family::RT_points, 1, 1, "RT_points 1 and DG 1 on curved hexahedra");
  const Mesh<T, 2, 3> surface = half_reversed(bent(lift<3>(mixed_mesh<T>(2))));
  expect_commuting(surface, Family::RT, 1, 1, "RT 1 and DG 1 on a curved surface");
}

TYPED_TEST(SpaceValuesL2, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace space(mesh, Family::DG, 1, l2_piola());
  CellValues values(space);
  values.reinit(1, quadrature<T, 2>(Shape::triangle, 2));
  EXPECT_EQ(values.bf().cols(), 1);
  EXPECT_EQ(error_of([&] { values.bf(); }), "");
  const std::string reason = ": no derivative with the l2_piola map";
  EXPECT_TRUE(contains(error_of([&] { values.grad_bf(); }), "CellValues::grad_bf" + reason));
  EXPECT_TRUE(contains(error_of([&] { values.hessian_bf(); }), "CellValues::hessian_bf" + reason));
  EXPECT_TRUE(contains(error_of([&] { values.laplacian_bf(); }), "CellValues::laplacian_bf" + reason));
  EXPECT_TRUE(contains(error_of([&] { values.div_bf(); }), "CellValues::div_bf: the space is DG, not an H(div)"));
  EXPECT_TRUE(contains(error_of([&] { values.curl_bf(); }), "CellValues::curl_bf: the space is DG, not an H(curl)"));
}

}  // namespace
}  // namespace fe
