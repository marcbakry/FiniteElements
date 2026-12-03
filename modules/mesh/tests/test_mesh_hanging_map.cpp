// Tests of Mesh::hanging_map: the map of a fine facet into the reference element of the coarse cell across a hanging
// facet, on curved plane meshes, surfaces, hexahedra and tetrahedra, at depths 1 and 2, and the errors.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_hanging.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;

template <class T>
class MeshHangingMap : public ::testing::Test {};
TYPED_TEST_SUITE(MeshHangingMap, fe::test::Scalars);

/// Points inside the reference line, or inside both the reference triangle and the reference square.
template <class T, int F>
fe::PointMatrix<T, F> facet_points() {
  fe::PointMatrix<T, F> eta(F, 3);
  if constexpr (F == 1)
    eta << T(0.2), T(0.5), T(0.9);
  else
    eta << T(0.2), T(0.1), T(0.6), T(0.1), T(0.3), T(0.3);
  return eta;
}

/// Checks every facet of a mesh without junctions: from a fine side (one cell across, through another facet), the
/// map takes the points of the facet to the same physical points in the coarse cell, on its facet; elsewhere it
/// throws. Returns the number of fine sides.
template <class T, int Dim, int SpaceDim>
int check_hanging_maps(const fe::Mesh<T, Dim, SpaceDim>& mesh) {
  constexpr int F = Dim - 1;
  const T tol = fe::test::tolerance<T>(2000);
  const fe::PointMatrix<T, F> eta = facet_points<T, F>();
  int fine_sides = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const fe::Span<Index> facets = mesh.cell_entities(c, F);
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
      const fe::Span<fe::CellEntity> across = mesh.neighbours(c, f);
      const bool fine_side =
          across.size() == 1 && mesh.cell_entities(across[0].cell, F)[across[0].entity] != facets[f];
      if (!fine_side) {
        EXPECT_THROW(mesh.hanging_map(c, f), std::invalid_argument) << "cell " << c << " facet " << f;
        continue;
      }
      ++fine_sides;
      const fe::AffineMap<T, Dim, F> map = mesh.hanging_map(c, f);
      const fe::ReferenceElement<T, Dim>& fine = fe::reference_element<T, Dim>(mesh.cell_shape(c));
      const fe::AffineMap<T, Dim, F>& own = fine.template entity_map<F>(f);
      const fe::PointMatrix<T, Dim> xi_fine = (own.jacobian * eta).colwise() + own.origin;
      const fe::PointMatrix<T, Dim> xi_coarse = (map.jacobian * eta).colwise() + map.origin;
      EXPECT_LE((mesh.map(c, xi_fine) - mesh.map(across[0].cell, xi_coarse)).norm(), tol)
          << "cell " << c << " facet " << f;
      // On the facet of the coarse cell, inside its reference element
      const fe::ReferenceElement<T, Dim>& coarse = fe::reference_element<T, Dim>(mesh.cell_shape(across[0].cell));
      const fe::AffineMap<T, Dim, F>& theirs = coarse.template entity_map<F>(across[0].entity);
      for (Index q = 0; q < xi_coarse.cols(); ++q) {
        const Eigen::Matrix<T, Dim, 1> point = xi_coarse.col(q);
        EXPECT_TRUE(coarse.contains(point, tol));
        EXPECT_NEAR(coarse.outward_normal(across[0].entity).dot(point - theirs.origin), T(0), tol);
      }
    }
  }
  return fine_sides;
}

TYPED_TEST(MeshHangingMap, PlaneMeshesAndSurfaces) {
  using T = TypeParam;
  // Curved squares of order 2, square 0 refined: its 2 inner edges covered by 2 fine edges each
  auto squares = fe::test::quad_grid<T>(2, 2, 2);
  fe::test::bend(squares);
  EXPECT_EQ(check_hanging_maps(fe::refine(squares, {0}, fe::Conformity::non_conforming).mesh), 4);
  // Triangles of order 2, triangles 0 and 7 refined (2 inner edges each)
  auto triangles = fe::test::triangle_grid<T>(2, 2, 2);
  fe::test::bend(triangles);
  EXPECT_EQ(check_hanging_maps(fe::refine(triangles, {0, 7}, fe::Conformity::non_conforming).mesh), 8);
  // A bent surface of triangles in space
  auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(2, 2));
  fe::test::bend(surface);
  EXPECT_EQ(check_hanging_maps(fe::refine(surface, {0}, fe::Conformity::non_conforming).mesh), 4);
}

TYPED_TEST(MeshHangingMap, Volumes) {
  using T = TypeParam;
  // Cube 0 of a curved 2 x 2 x 2 grid of order 2 refined: 3 coarse faces covered by 4 fine faces each
  auto cubes = fe::test::hex_grid<T>(2, 2);
  fe::test::bend(cubes);
  EXPECT_EQ(check_hanging_maps(fe::refine(cubes, {0}, fe::Conformity::non_conforming).mesh), 12);
  // Tetrahedron 0 of the Kuhn cube refined: its 2 inner faces covered by 4 fine faces each
  EXPECT_EQ(check_hanging_maps(fe::refine(fe::test::kuhn_cube<T>(), {0}, fe::Conformity::non_conforming).mesh), 8);
}

TYPED_TEST(MeshHangingMap, Depths) {
  using T = TypeParam;
  // Square 0 refined, then its child [0.5, 1] x [0, 0.5] without limit: the left edge of square 1 is covered by two
  // quarters (depth 2) and one half (depth 1), and the edges of that child shared with its sisters by two halves each
  const auto row = fe::test::quad_grid<T>(2, 1);
  const auto deep = fe::refine(fe::refine(row, {0}, fe::Conformity::non_conforming).mesh, {1},
                               fe::Conformity::non_conforming, -1).mesh;
  ASSERT_EQ(fe::test::max_depth(deep), 2);
  EXPECT_EQ(check_hanging_maps(deep), 7);
  int quarters = 0;
  for (Index c = 0; c < deep.num_cells(); ++c)
    for (int f = 0; f < 4; ++f) {
      const fe::Span<fe::CellEntity> across = deep.neighbours(c, f);
      if (across.size() == 1 && deep.cell_entities(across[0].cell, 1)[across[0].entity] != deep.cell_entities(c, 1)[f])
        quarters += std::abs(deep.hanging_map(c, f).jacobian.norm() - T(0.25)) < fe::test::tolerance<T>(100) ? 1 : 0;
    }
  EXPECT_EQ(quarters, 2);
}

TYPED_TEST(MeshHangingMap, Errors) {
  using T = TypeParam;
  const auto mesh = fe::refine(fe::test::quad_grid<T>(2, 1), {0}, fe::Conformity::non_conforming).mesh;
  EXPECT_THROW(mesh.hanging_map(mesh.num_cells(), 0), std::invalid_argument);
  EXPECT_THROW(mesh.hanging_map(-1, 0), std::invalid_argument);
  EXPECT_THROW(mesh.hanging_map(0, 4), std::invalid_argument);
  EXPECT_THROW(mesh.hanging_map(4, 0), std::invalid_argument);  // the coarse square: no fine side
  const auto conforming = fe::test::quad_grid<T>(2, 1);
  EXPECT_THROW(conforming.hanging_map(0, 1), std::invalid_argument);
  // Lines and points have no hanging facets
  const auto lines = fe::boundary(conforming);
  EXPECT_THROW(lines.mesh.hanging_map(0, 0), std::invalid_argument);
  const auto points = fe::entities<0>(conforming);
  EXPECT_THROW(points.mesh.hanging_map(0, 0), std::invalid_argument);
}

}  // namespace
