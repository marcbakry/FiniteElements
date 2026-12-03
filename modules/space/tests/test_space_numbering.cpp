// Tests of the numbering of the DOFs of FunctionSpace (module 3, phase 1).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/mesh/refinement.hpp"
#include "fe/space/function_space.hpp"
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
using test::quad_grid;
using test::rotated;
using test::shuffled;
using test::triangle_grid;
using test::wire;
using test::WithMesh;

template <class T>
class SpaceNumbering : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceNumbering, test::Scalars);

// --- meshes ---

/// Three triangles in space sharing the edge (0, 0, 0)-(1, 0, 0): a junction of BEM panels.
template <class T>
Mesh<T, 2, 3> junction() {
  PointMatrix<T, 3> nodes(3, 5);
  nodes << T(0), T(1), T(0.5), T(0.5), T(0.5),  //
      T(0), T(0), T(1), T(-1), T(0),             //
      T(0), T(0), T(0), T(0), T(1);
  Mesh<T, 2, 3> mesh(std::move(nodes));
  IndexMatrix cells(3, 3);
  cells << 0, 1, 0,  //
      1, 0, 1,       //
      2, 3, 4;
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, cells);
  return mesh;
}

// --- checks ---

/// Physical point of each global DOF (the image of the point of its element DOF), the same from every cell that has
/// the DOF: `mismatches` counts the cells that disagree.
template <class T, int Dim, int SpaceDim>
PointMatrix<T, SpaceDim> dof_locations(const FunctionSpace<T, Dim, SpaceDim>& space, int& mismatches) {
  const T tolerance = test::tolerance<T>(2000);
  PointMatrix<T, SpaceDim> x(SpaceDim, space.num_dofs());
  std::vector<bool> seen(static_cast<std::size_t>(space.num_dofs()), false);
  mismatches = 0;
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    const Matrix<T> points = space.mesh().map(c, space.element(c).dof_points());
    const Span<Index> dofs = space.cell_dofs(c);
    for (Index l = 0; l < dofs.size(); ++l) {
      const Index g = dofs[l];
      if (!seen[static_cast<std::size_t>(g)]) {
        x.col(g) = points.col(l);
        seen[static_cast<std::size_t>(g)] = true;
      } else if ((x.col(g) - points.col(l)).norm() > tolerance) {
        ++mismatches;
      }
    }
  }
  return x;
}

/// Number of DOFs whose point differs between two cells.
template <class T, int Dim, int SpaceDim>
int location_mismatches(const FunctionSpace<T, Dim, SpaceDim>& space) {
  int mismatches = 0;
  dof_locations(space, mismatches);
  return mismatches;
}

/// The entity ranges follow the dimensions and the entities, cover [0, num_dofs()), and every cell that contains an
/// entity has exactly the entity's DOFs on it.
template <class T, int Dim, int SpaceDim>
void expect_consistent(const FunctionSpace<T, Dim, SpaceDim>& space) {
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const auto dofs_on = [&space](Index cell, int d, int local) {
    const Span<Index> dofs = space.cell_dofs(cell);
    std::vector<Index> result;
    for (int l : space.element(cell).entity_dofs(d, local)) result.push_back(dofs[l]);
    std::sort(result.begin(), result.end());
    return result;
  };
  const auto range_of = [](const DofRange& range) {
    std::vector<Index> result(static_cast<std::size_t>(range.size));
    std::iota(result.begin(), result.end(), range.first);
    return result;
  };
  Index next = 0;
  for (int d = 0; d <= Dim; ++d)
    for (Index e = 0; e < mesh.num_entities(d); ++e) {
      const DofRange range = space.entity_dofs(d, e);
      ASSERT_EQ(range.first, next) << "entity " << e << " of dimension " << d;
      next += range.size;
      if (d == Dim) {
        EXPECT_EQ(dofs_on(e, d, 0), range_of(range));
      } else {
        for (const CellEntity& side : mesh.entity_cells(d, e))
          EXPECT_EQ(dofs_on(side.cell, d, side.entity), range_of(range)) << "entity " << e << " of dimension " << d;
      }
    }
  EXPECT_EQ(next, space.num_dofs());
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> dofs = space.cell_dofs(c);
    EXPECT_EQ(dofs.size(), space.element(c).size());
    const std::set<Index> distinct(dofs.begin(), dofs.end());
    EXPECT_EQ(static_cast<Index>(distinct.size()), dofs.size());
  }
}

/// Vertices (node numbers) of entity (d, e) in its reference orientation (orientation 0 of module 0): increasing
/// numbers for edges and triangles; for a quadrangle, the smallest number, its smaller neighbour, the opposite vertex
/// and the other neighbour (Mesh::entity_vertices gives the sorted numbers, which do not go round a quadrangle).
template <class T, int Dim, int SpaceDim>
std::vector<Index> reference_vertices(const Mesh<T, Dim, SpaceDim>& mesh, int d, Index e) {
  const Span<Index> sorted = mesh.entity_vertices(d, e);
  if (sorted.size() != 4) return std::vector<Index>(sorted.begin(), sorted.end());
  const CellEntity side = mesh.entity_cells(d, e)[0];
  const Indices local = reference_element<T, Dim>(mesh.cell_shape(side.cell)).entity_vertices(d, side.entity);
  const Span<Index> cell_vertices = mesh.cell_entities(side.cell, 0);
  std::array<Index, 4> cycle{};
  for (int k = 0; k < 4; ++k) cycle[static_cast<std::size_t>(k)] = mesh.vertex_node(cell_vertices[local[k]]);
  const auto r = static_cast<std::size_t>(std::min_element(cycle.begin(), cycle.end()) - cycle.begin());
  const Index next = cycle[(r + 1) % 4], previous = cycle[(r + 3) % 4];
  return {cycle[r], std::min(next, previous), cycle[(r + 2) % 4], std::max(next, previous)};
}

/// Physical points of the DOFs owned by entity (EDim, e) of a Lagrange space, computed from the vertices of the entity
/// in its reference orientation and from its trace element (straight cells only).
template <int EDim, class T, int Dim, int SpaceDim>
Matrix<T> entity_points(const FunctionSpace<T, Dim, SpaceDim>& space, Index e) {
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const CellEntity side = mesh.entity_cells(EDim, e)[0];
  const ElementKey& key = space.element(side.cell).trace(EDim, side.entity).element;
  const ScalarElement<T, EDim> trace(key);
  const ScalarElement<T, EDim> linear(Family::Lagrange, key.shape, 1);
  const Indices owned = trace.entity_dofs(EDim, 0);
  PointMatrix<T, EDim> xi(EDim, owned.size());
  for (int a = 0; a < owned.size(); ++a) xi.col(a) = trace.dof_points().col(owned[a]);
  const Matrix<T> weights = linear.bf(xi);
  const std::vector<Index> vertices = reference_vertices(mesh, EDim, e);
  Matrix<T> x = Matrix<T>::Zero(SpaceDim, owned.size());
  for (std::size_t k = 0; k < vertices.size(); ++k)
    x += mesh.nodes().col(vertices[k]) * weights.row(static_cast<Eigen::Index>(k));
  return x;
}

/// The DOFs of every edge (and face) are in the order of the trace element in the reference orientation of the entity.
template <int EDim, class T, int Dim, int SpaceDim>
void expect_reference_order(const FunctionSpace<T, Dim, SpaceDim>& space) {
  int mismatches = 0;
  const PointMatrix<T, SpaceDim> x = dof_locations(space, mismatches);
  ASSERT_EQ(mismatches, 0);
  int checked = 0;
  for (Index e = 0; e < space.mesh().num_entities(EDim); ++e) {
    const DofRange range = space.entity_dofs(EDim, e);
    if (range.size == 0) continue;
    const Matrix<T> expected = entity_points<EDim>(space, e);
    for (int a = 0; a < range.size; ++a, ++checked)
      EXPECT_LE((x.col(range.first + a) - expected.col(a)).norm(), test::tolerance<T>(2000))
          << "DOF " << a << " of entity " << e << " of dimension " << EDim;
  }
  EXPECT_GT(checked, 0);
}

/// DOFs whose point is on the boundary of the box [0, size]^SpaceDim.
template <class T, int SpaceDim>
std::vector<Index> on_box_boundary(const PointMatrix<T, SpaceDim>& x, T size) {
  std::vector<Index> result;
  const T tolerance = test::tolerance<T>(2000);
  for (Index g = 0; g < x.cols(); ++g)
    for (int a = 0; a < SpaceDim; ++a)
      if (std::abs(x(a, g)) <= tolerance || std::abs(x(a, g) - size) <= tolerance) {
        result.push_back(g);
        break;
      }
  return result;
}

/// DOFs whose point has coordinate `axis` equal to `value`.
template <class T, int SpaceDim>
std::vector<Index> on_plane(const PointMatrix<T, SpaceDim>& x, int axis, T value) {
  std::vector<Index> result;
  for (Index g = 0; g < x.cols(); ++g)
    if (std::abs(x(axis, g) - value) <= test::tolerance<T>(2000)) result.push_back(g);
  return result;
}

// --- tests ---

TYPED_TEST(SpaceNumbering, DescriptionAndOwnership) {
  using T = TypeParam;
  static_assert(!std::is_constructible_v<FunctionSpace<T, 2>, Mesh<T, 2>&&, Family, Orders>, "temporary mesh");
  static_assert(!std::is_copy_constructible_v<FunctionSpace<T, 2>>, "copy");
  static_assert(std::is_nothrow_move_constructible_v<FunctionSpace<T, 2>>, "move");

  const Mesh<T, 2> mesh = quad_grid<T>(2, 1);
  FunctionSpace space(mesh, Family::Lagrange, 2);  // template arguments deduced from the mesh
  static_assert(std::is_same_v<decltype(space), FunctionSpace<T, 2, 2>>, "deduction");
  EXPECT_EQ(&space.mesh(), &mesh);
  EXPECT_EQ(space.family(), Family::Lagrange);
  EXPECT_EQ(space.orders(), Orders(2));
  EXPECT_EQ(space.map_type(), MapType::identity);
  EXPECT_EQ(space.value_size(), 1);
  EXPECT_EQ(space.element(1).key(), normalize({Family::Lagrange, Shape::quadrangle, 2, {}}));
  EXPECT_EQ(space.num_dofs(), 15);

  const Index dofs = space.num_dofs();
  const Index* first = space.cell_dofs(0).begin();
  const FunctionSpace<T, 2> moved(std::move(space));
  EXPECT_EQ(&moved.mesh(), &mesh);
  EXPECT_EQ(moved.num_dofs(), dofs);
  EXPECT_EQ(moved.cell_dofs(0).begin(), first);  // the storage moved, it was not copied

  const Mesh<T, 2, 3> surface = octahedron<T>();
  const FunctionSpace rt(surface, Family::RT, 0);
  EXPECT_EQ(rt.map_type(), MapType::contravariant_piola);
  EXPECT_EQ(rt.value_size(), 3);
  const FunctionSpace n1(surface, Family::N1, 0);
  EXPECT_EQ(n1.map_type(), MapType::covariant_piola);
  EXPECT_EQ(n1.value_size(), 3);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace dg(surface, Family::DG, 0, piola);
  EXPECT_EQ(dg.map_type(), MapType::l2_piola);
  EXPECT_EQ(dg.options().l2_piola, true);

  // Serendipity is Lagrange on the triangles of a mixed mesh.
  const Mesh<T, 2> mixed = mixed_mesh<T>();
  const FunctionSpace serendipity(mixed, Family::Serendipity, 2);
  for (Index c = 0; c < mixed.num_cells(); ++c)
    EXPECT_EQ(serendipity.element(c).family(),
              mixed.cell_shape(c) == Shape::quadrangle ? Family::Serendipity : Family::Lagrange);
  EXPECT_EQ(serendipity.family(), Family::Serendipity);
}

TYPED_TEST(SpaceNumbering, LagrangeCounts) {
  using T = TypeParam;
  for (int p = 1; p <= 4; ++p) {
    const Mesh<T, 2> triangles = triangle_grid<T>(3, 2);
    EXPECT_EQ(FunctionSpace(triangles, Family::Lagrange, p).num_dofs(), (3 * p + 1) * (2 * p + 1)) << "P" << p;
    const Mesh<T, 2> quads = quad_grid<T>(3, 2);
    EXPECT_EQ(FunctionSpace(quads, Family::Lagrange, p).num_dofs(), (3 * p + 1) * (2 * p + 1)) << "Q" << p;
    // Serendipity: no interior DOF up to order 3, then the dimension of P_{p-4}.
    const Index serendipity = quads.num_entities(0) + (p - 1) * quads.num_entities(1) +
                              ((p + 1) * (p + 2) / 2 + (p >= 2 ? 2 : 1) - 4 * p) * quads.num_cells();
    EXPECT_EQ(FunctionSpace(quads, Family::Serendipity, p).num_dofs(), serendipity) << "S" << p;
    const Mesh<T, 3> tetrahedra = kuhn_cube<T>();
    const Index tet = tetrahedra.num_entities(0) + (p - 1) * tetrahedra.num_entities(1) +
                      (p - 1) * (p - 2) / 2 * tetrahedra.num_entities(2) +
                      (p - 1) * (p - 2) * (p - 3) / 6 * tetrahedra.num_cells();
    EXPECT_EQ(FunctionSpace(tetrahedra, Family::Lagrange, p).num_dofs(), tet) << "P" << p;
  }
  for (int p = 1; p <= 3; ++p) {
    const Mesh<T, 3> hexahedra = hex_grid<T>(2);
    EXPECT_EQ(FunctionSpace(hexahedra, Family::Lagrange, p).num_dofs(), (2 * p + 1) * (2 * p + 1) * (2 * p + 1));
  }
  // Anisotropic orders on a structured grid: the lattice of steps 1/2 and 1/3.
  const Mesh<T, 2> quads = quad_grid<T>(2, 2);
  EXPECT_EQ(FunctionSpace(quads, Family::Lagrange, Orders{2, 3}).num_dofs(), 5 * 7);
  // A wire: vertices and p - 1 DOFs per segment.
  const Mesh<T, 1, 3> helix = wire<T, 3>(5);
  EXPECT_EQ(FunctionSpace(helix, Family::Lagrange, 3).num_dofs(), 6 + 2 * 5);
  const Mesh<T, 1, 2> loop = wire<T, 2>(5, true);
  EXPECT_EQ(FunctionSpace(loop, Family::Lagrange, 3).num_dofs(), 5 + 2 * 5);
}

TYPED_TEST(SpaceNumbering, VectorCounts) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2);
  const Mesh<T, 2> quads = quad_grid<T>(2, 2);
  const Mesh<T, 3> tetrahedra = kuhn_cube<T>();
  const Mesh<T, 3> hexahedra = hex_grid<T>(2);
  const Index E2 = triangles.num_entities(1), T2 = triangles.num_cells();
  const Index Eq = quads.num_entities(1), Q2 = quads.num_cells();
  const Index E3 = tetrahedra.num_entities(1), F3 = tetrahedra.num_entities(2), T3 = tetrahedra.num_cells();
  const Index Eh = hexahedra.num_entities(1), Fh = hexahedra.num_entities(2), H3 = hexahedra.num_cells();
  for (int k = 0; k <= 2; ++k) {
    for (Family family : {Family::RT, Family::RT_points, Family::N1, Family::N1_points}) {
      EXPECT_EQ(FunctionSpace(triangles, family, k).num_dofs(), (k + 1) * E2 + k * (k + 1) * T2);
      EXPECT_EQ(FunctionSpace(quads, family, k).num_dofs(), (k + 1) * Eq + 2 * k * (k + 1) * Q2);
    }
    for (Family family : {Family::RT, Family::RT_points}) {
      EXPECT_EQ(FunctionSpace(tetrahedra, family, k).num_dofs(),
                (k + 1) * (k + 2) / 2 * F3 + k * (k + 1) * (k + 2) / 2 * T3);
      EXPECT_EQ(FunctionSpace(hexahedra, family, k).num_dofs(), (k + 1) * (k + 1) * Fh + 3 * k * (k + 1) * (k + 1) * H3);
    }
    for (Family family : {Family::N1, Family::N1_points}) {
      EXPECT_EQ(FunctionSpace(tetrahedra, family, k).num_dofs(),
                (k + 1) * E3 + k * (k + 1) * F3 + (k - 1) * k * (k + 1) / 2 * T3);
      EXPECT_EQ(FunctionSpace(hexahedra, family, k).num_dofs(),
                (k + 1) * Eh + 2 * k * (k + 1) * Fh + 3 * k * k * (k + 1) * H3);
    }
  }
  for (int k = 1; k <= 3; ++k)
    for (Family family : {Family::BDM, Family::BDM_points, Family::N2, Family::N2_points})
      EXPECT_EQ(FunctionSpace(triangles, family, k).num_dofs(), (k + 1) * E2 + (k - 1) * (k + 1) * T2);
}

TYPED_TEST(SpaceNumbering, DiscontinuousSpaces) {
  using T = TypeParam;
  const Mesh<T, 2> triangles = triangle_grid<T>(2, 2);
  const auto expect_cellwise = [](const auto& space, Index per_cell) {
    EXPECT_EQ(space.num_dofs(), per_cell * space.mesh().num_cells());
    for (Index c = 0; c < space.mesh().num_cells(); ++c) {
      const DofRange range = space.entity_dofs(2, c);
      EXPECT_EQ(range.first, per_cell * c);
      EXPECT_EQ(range.size, per_cell);
      const Span<Index> dofs = space.cell_dofs(c);
      for (Index l = 0; l < dofs.size(); ++l) EXPECT_EQ(dofs[l], range.first + l);
    }
    for (int d = 0; d < 2; ++d) EXPECT_EQ(space.entity_dofs(d, 0).size, 0);
  };
  expect_cellwise(FunctionSpace(triangles, Family::DG, 2), 6);
  expect_cellwise(FunctionSpace(triangles, Family::DG_points, 3), 10);
  SpaceOptions broken;
  broken.broken = true;
  expect_cellwise(FunctionSpace(triangles, Family::Lagrange, 2, broken), 6);
  expect_cellwise(FunctionSpace(triangles, Family::RT, 1, broken), 8);
  const Mesh<T, 2> quads = quad_grid<T>(2, 2);
  SpaceOptions total;
  total.element.space = PolynomialSpace::total_degree;
  expect_cellwise(FunctionSpace(quads, Family::DG, 2, total), 6);
  expect_cellwise(FunctionSpace(quads, Family::DG, 2), 9);

  // Discontinuous spaces work on meshes with hanging facets.
  const Mesh<T, 2> hanging = refine(quad_grid<T>(2, 1), {0}, Conformity::non_conforming).mesh;
  ASSERT_FALSE(hanging.conforming());
  EXPECT_EQ(FunctionSpace(hanging, Family::DG, 1).num_dofs(), 5 * 4);
  EXPECT_EQ(FunctionSpace(hanging, Family::Lagrange, 1, broken).num_dofs(), 5 * 4);
}

TYPED_TEST(SpaceNumbering, ConsistentRanges) {
  using T = TypeParam;
  expect_consistent(*WithMesh(shuffled(triangle_grid<T>(3, 2)), Family::Lagrange, 4));
  expect_consistent(*WithMesh(shuffled(quad_grid<T>(3, 2)), Family::Lagrange, 3));
  expect_consistent(*WithMesh(shuffled(kuhn_cube<T>()), Family::Lagrange, 4));
  expect_consistent(*WithMesh(shuffled(hex_grid<T>(2)), Family::Lagrange, 3));
  expect_consistent(*WithMesh(shuffled(mixed_mesh<T>()), Family::Serendipity, 3));
  expect_consistent(*WithMesh(shuffled(triangle_grid<T>(3, 2)), Family::RT, 2));
  expect_consistent(*WithMesh(shuffled(quad_grid<T>(3, 2)), Family::N1_points, 2));
  expect_consistent(*WithMesh(shuffled(kuhn_cube<T>()), Family::N1, 2));
  expect_consistent(*WithMesh(shuffled(kuhn_cube<T>()), Family::RT_points, 2));
  expect_consistent(*WithMesh(shuffled(hex_grid<T>(2)), Family::N1, 1));
  expect_consistent(*WithMesh(shuffled(hex_grid<T>(2)), Family::RT_points, 1));
  expect_consistent(*WithMesh(octahedron<T>(), Family::N2, 2));
  expect_consistent(*WithMesh(wire<T, 2>(4), Family::Lagrange, 3));
}

TYPED_TEST(SpaceNumbering, SharedDofsAtTheSamePoint) {
  using T = TypeParam;
  // Random orientations of the shared edges and faces.
  for (unsigned seed : {1u, 2u, 3u}) {
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(triangle_grid<T>(3, 2), seed), Family::Lagrange, 4)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(quad_grid<T>(3, 2), seed), Family::Lagrange, 4)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(quad_grid<T>(3, 2), seed), Family::Lagrange, Orders{2, 4})), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(kuhn_cube<T>(), seed), Family::Lagrange, 4)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(hex_grid<T>(2), seed), Family::Lagrange, 3)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(mixed_mesh<T>(), seed), Family::Lagrange, 4)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(triangle_grid<T>(3, 2), seed), Family::RT_points, 2)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(quad_grid<T>(3, 2), seed), Family::N1_points, 2)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(triangle_grid<T>(3, 2), seed), Family::BDM_points, 3)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(kuhn_cube<T>(), seed), Family::RT_points, 2)), 0);
    // Signed permutations on the faces of tetrahedra for N1_points k = 2; N2_points k = 1 has edge DOFs only. (Where a
    // transformation is dense, as for N1_points k = 1 and N2_points k >= 2 on these faces, the DOF points of the element
    // do not follow the global DOFs: the rows are combinations, applied to the values.)
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(kuhn_cube<T>(), seed), Family::N1_points, 2)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(kuhn_cube<T>(), seed), Family::N2_points, 1)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(hex_grid<T>(2), seed), Family::RT_points, 2)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(hex_grid<T>(2), seed), Family::N1_points, 2)), 0);
  }
  // Gauss-Lobatto points; serendipity.
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  EXPECT_EQ(location_mismatches(*WithMesh(shuffled(quad_grid<T>(3, 2)), Family::Lagrange, 4, lobatto)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(shuffled(hex_grid<T>(2)), Family::Lagrange, 3, lobatto)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(shuffled(quad_grid<T>(3, 2)), Family::Serendipity, 5)), 0);
  // Curved cells of order 2, reversed cells.
  Mesh<T, 2> curved = shuffled(triangle_grid<T>(3, 2, 2));
  bend(curved);
  curved.reverse_orientation(1);
  curved.reverse_orientation(4);
  EXPECT_EQ(location_mismatches(FunctionSpace(curved, Family::Lagrange, 3)), 0);
  Mesh<T, 3> curved_hexahedra = shuffled(hex_grid<T>(2, 2));
  bend(curved_hexahedra);
  curved_hexahedra.reverse_orientation(3);
  EXPECT_EQ(location_mismatches(FunctionSpace(curved_hexahedra, Family::Lagrange, 3)), 0);
  // Surfaces and wires.
  Mesh<T, 2, 3> surface = lift<3>(shuffled(mixed_mesh<T>(2)));
  bend(surface);
  EXPECT_EQ(location_mismatches(FunctionSpace(surface, Family::Lagrange, 3)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(octahedron<T>(), Family::Lagrange, 4)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(octahedron<T>(), Family::N1_points, 2)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(wire<T, 3>(5), Family::Lagrange, 4)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(wire<T, 2>(5, true), Family::Lagrange, 4)), 0);
  EXPECT_EQ(location_mismatches(*WithMesh(wire<T, 1>(5), Family::Lagrange, 4)), 0);
}

TYPED_TEST(SpaceNumbering, EntityDofsInReferenceOrder) {
  using T = TypeParam;
  expect_reference_order<1>(*WithMesh(shuffled(triangle_grid<T>(3, 2)), Family::Lagrange, 4));
  expect_reference_order<1>(*WithMesh(shuffled(quad_grid<T>(3, 2)), Family::Lagrange, 4));
  expect_reference_order<1>(*WithMesh(shuffled(kuhn_cube<T>()), Family::Lagrange, 4));
  expect_reference_order<2>(*WithMesh(shuffled(kuhn_cube<T>()), Family::Lagrange, 4));
  expect_reference_order<1>(*WithMesh(shuffled(hex_grid<T>(2)), Family::Lagrange, 3));
  expect_reference_order<2>(*WithMesh(shuffled(hex_grid<T>(2)), Family::Lagrange, 3));
}

TYPED_TEST(SpaceNumbering, BoundaryDofs) {
  using T = TypeParam;
  int mismatches = 0;

  // Lagrange: the DOFs on the boundary of [0, 2]^2, then on coloured sides.
  Mesh<T, 2> quads = shuffled(quad_grid<T>(2, 2));
  for (Index e = 0; e < quads.num_entities(1); ++e) {
    const Span<Index> vertices = quads.entity_vertices(1, e);
    const T x0 = quads.nodes()(0, vertices[0]), x1 = quads.nodes()(0, vertices[1]);
    if (x0 == T(0) && x1 == T(0)) quads.colors(1)(e) = 7;  // left side
    if (x0 == T(1) && x1 == T(1)) quads.colors(1)(e) = 9;  // interior line x = 1
  }
  {
    const FunctionSpace space(quads, Family::Lagrange, 2);
    const PointMatrix<T, 2> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(2)));
    EXPECT_EQ(space.boundary_dofs().size(), 16u);
    EXPECT_EQ(space.boundary_dofs({7}), on_plane<T>(x, 0, T(0)));
    EXPECT_EQ(space.boundary_dofs({9}), on_plane<T>(x, 0, T(1)));
    EXPECT_EQ(space.boundary_dofs({7, 9}).size(), 10u);
    EXPECT_TRUE(space.boundary_dofs({3}).empty());
  }
  {
    const WithMesh held(shuffled(kuhn_cube<T>()), Family::Lagrange, 3);
    const auto& space = *held;
    const PointMatrix<T, 3> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(1)));
  }
  // H(div) and H(curl): the DOFs of the boundary facets, located at their centroids or at their points.
  {
    const WithMesh held(shuffled(triangle_grid<T>(2, 2)), Family::RT, 0);
    const auto& space = *held;
    const PointMatrix<T, 2> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(2)));
    EXPECT_EQ(space.boundary_dofs().size(), 8u);
  }
  {
    const WithMesh held(shuffled(hex_grid<T>(2)), Family::RT_points, 1);
    const auto& space = *held;
    const PointMatrix<T, 3> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(2)));
  }
  {
    const WithMesh held(shuffled(hex_grid<T>(2)), Family::N1, 1);
    const auto& space = *held;
    const PointMatrix<T, 3> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(2)));
  }
  {
    const WithMesh held(shuffled(kuhn_cube<T>()), Family::N1_points, 2);
    const auto& space = *held;
    const PointMatrix<T, 3> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(1)));
  }
  // No trace for DG; broken spaces: the DOFs of the cells on the boundary facets.
  EXPECT_TRUE(FunctionSpace(quads, Family::DG, 2).boundary_dofs().empty());
  EXPECT_TRUE(FunctionSpace(quads, Family::DG_points, 2).boundary_dofs({7}).empty());
  SpaceOptions broken;
  broken.broken = true;
  {
    const WithMesh held(shuffled(quad_grid<T>(3, 3)), Family::Lagrange, 1, broken);
    const auto& space = *held;
    const PointMatrix<T, 2> x = dof_locations(space, mismatches);
    EXPECT_EQ(space.boundary_dofs(), on_box_boundary<T>(x, T(3)));
    EXPECT_EQ(space.boundary_dofs().size(), 4u * 3u + 4u * 2u);  // corner cells: 3, side cells: 2
  }
  // Wires: the end vertices, or the coloured nodes.
  Mesh<T, 1, 2> open = wire<T, 2>(4);
  open.colors(0)(0) = 5;
  const FunctionSpace line(open, Family::Lagrange, 2);
  std::vector<Index> ends{line.cell_dofs(0)[0], line.cell_dofs(3)[1]};
  std::sort(ends.begin(), ends.end());
  EXPECT_EQ(line.boundary_dofs(), ends);
  EXPECT_EQ(line.boundary_dofs({5}), (std::vector<Index>{line.cell_dofs(0)[0]}));
  EXPECT_TRUE((*WithMesh(wire<T, 2>(4, true), Family::Lagrange, 2)).boundary_dofs().empty());
}

TYPED_TEST(SpaceNumbering, MixedMeshPoints) {
  using T = TypeParam;
  // Gauss-Lobatto points apply to the quadrangles only: the traces agree up to order 2, not beyond.
  const Mesh<T, 2> mixed = shuffled(mixed_mesh<T>());
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  for (int p = 1; p <= 2; ++p) {
    const FunctionSpace space(mixed, Family::Lagrange, p, lobatto);
    EXPECT_EQ(location_mismatches(space), 0);
    for (Index c = 0; c < mixed.num_cells(); ++c)
      EXPECT_EQ(space.element(c).key().options.nodes,
                mixed.cell_shape(c) == Shape::quadrangle ? NodeFamily::gauss_lobatto : NodeFamily::equispaced);
  }
  const std::string error = error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 3, lobatto); });
  EXPECT_TRUE(contains(error, "different traces")) << error;
  // RT_points with Gauss points on the quadrangles: one point per edge (the midpoint) agrees, two do not.
  SpaceOptions gauss;
  gauss.element.nodes = NodeFamily::gauss;
  EXPECT_EQ(location_mismatches(FunctionSpace<T, 2>(mixed, Family::RT_points, 0, gauss)), 0);
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(mixed, Family::RT_points, 1, gauss); }), "different traces"));
}

TYPED_TEST(SpaceNumbering, PrismsAndPyramids) {
  using T = TypeParam;
  // Six pyramids, a hexahedron, a prism and a tetrahedron: Lagrange is continuous across all their shared faces.
  const Mesh<T, 3> mesh = mixed_3d<T>();
  Index triangles = 0, quadrangles = 0;
  for (Index f = 0; f < mesh.num_entities(2); ++f) ++(mesh.entity_vertices(2, f).size() == 3 ? triangles : quadrangles);
  for (int p = 1; p <= 4; ++p) {
    // Interior DOFs: those of a cell of order p - 2 (hexahedron, prism) or p - 3 (tetrahedron, pyramid).
    Index interior = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      switch (mesh.cell_shape(c)) {
        case Shape::tetrahedron:
          interior += (p - 1) * (p - 2) * (p - 3) / 6;
          break;
        case Shape::hexahedron:
          interior += (p - 1) * (p - 1) * (p - 1);
          break;
        case Shape::prism:
          interior += (p - 1) * (p - 2) / 2 * (p - 1);
          break;
        default:
          interior += (p - 1) * (p - 2) * (2 * p - 3) / 6;
      }
    }
    const Index expected = mesh.num_entities(0) + (p - 1) * mesh.num_entities(1) +
                           (p - 1) * (p - 2) / 2 * triangles + (p - 1) * (p - 1) * quadrangles + interior;
    const FunctionSpace space(mesh, Family::Lagrange, p);
    EXPECT_EQ(space.num_dofs(), expected) << "order " << p;
    expect_consistent(space);
    // DG: the dimension of the space of each cell.
    const Index prism = (p + 1) * (p + 1) * (p + 2) / 2, pyramid = (p + 1) * (p + 2) * (2 * p + 3) / 6;
    const Index dg = 6 * pyramid + (p + 1) * (p + 1) * (p + 1) + prism + (p + 1) * (p + 2) * (p + 3) / 6;
    EXPECT_EQ(FunctionSpace(mesh, Family::DG, p).num_dofs(), dg) << "order " << p;
    EXPECT_EQ(FunctionSpace(mesh, Family::DG_points, p).num_dofs(), dg) << "order " << p;
  }
  // Every orientation of the shared edges and faces, including those of cells turned by a symmetry.
  for (unsigned seed : {1u, 2u, 3u}) {
    EXPECT_EQ(location_mismatches(*WithMesh(shuffled(mixed_3d<T>(), seed), Family::Lagrange, 4)), 0);
    EXPECT_EQ(location_mismatches(*WithMesh(rotated(mixed_3d<T>(), seed), Family::Lagrange, 4)), 0);
  }
  expect_reference_order<1>(*WithMesh(shuffled(mixed_3d<T>()), Family::Lagrange, 4));
  expect_reference_order<2>(*WithMesh(shuffled(mixed_3d<T>()), Family::Lagrange, 4));
  // Curved prisms and hexahedra: triangles and quadrangles of order 2 extruded in two layers.
  Mesh<T, 3> extruded = shuffled(extrude<3>(mixed_mesh<T>(2), Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2, 2));
  bend(extruded);
  EXPECT_EQ(location_mismatches(FunctionSpace(extruded, Family::Lagrange, 3)), 0);
  // Gauss-Lobatto points apply to the hexahedron only: the traces agree up to order 2, not beyond.
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  EXPECT_EQ(location_mismatches(FunctionSpace(mesh, Family::Lagrange, 2, lobatto)), 0);
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 3>(mesh, Family::Lagrange, 3, lobatto); }), "different traces"));
  // Serendipity is Lagrange on the pyramids, whose bases have more DOFs than the faces of a serendipity hexahedron
  // from order 2.
  EXPECT_EQ(FunctionSpace(mesh, Family::Serendipity, 1).num_dofs(), FunctionSpace(mesh, Family::Lagrange, 1).num_dofs());
  const std::string serendipity = error_of([&] { FunctionSpace<T, 3>(mesh, Family::Serendipity, 2); });
  EXPECT_TRUE(contains(serendipity, "give 0 and 1 DOFs to their shared face") ||
              contains(serendipity, "give 1 and 0 DOFs to their shared face"))
      << serendipity;
  // No vector family on these cells.
  for (Family family : {Family::RT, Family::N1, Family::BDM_points})
    EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 3>(mesh, family, 1); }), "not available on prisms and pyramids"))
        << detail::name(family);
}

TYPED_TEST(SpaceNumbering, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> quads = quad_grid<T>(2, 2);
  SpaceOptions options;

  // Families, orders and options.
  const Mesh<T, 1, 2> line = wire<T, 2>(3);
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 1, 2>(line, Family::RT, 0); }), "dimension 2 or 3"));
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(quads, Family::Lagrange, 0); }), "fe: FunctionSpace: "));
  options.l2_piola = true;
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(quads, Family::Lagrange, 1, options); }), "l2_piola"));
  EXPECT_NO_THROW((FunctionSpace<T, 2>(quads, Family::DG_points, 1, options)));
  options = {};
  options.conversion = NodeFamily::equispaced;
  EXPECT_NO_THROW((FunctionSpace<T, 2>(quads, Family::Lagrange, 1, options)));  // nothing to convert
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(quads, Family::RT, 0, options); }), "conversion"));

  // Hanging facets: conforming spaces accept them (phase 7, test_space_hanging.cpp).
  const Mesh<T, 2> hanging = refine(quad_grid<T>(2, 1), {0}, Conformity::non_conforming).mesh;
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 2>(hanging, Family::Lagrange, 1); }), "");
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 2>(hanging, Family::RT, 0); }), "");

  // Anisotropic orders that disagree on a shared edge: the second square has its axes turned.
  PointMatrix<T, 2> nodes(2, 6);
  nodes << 0, 1, 2, 0, 1, 2,  //
      0, 0, 0, 1, 1, 1;
  Mesh<T, 2> turned(std::move(nodes));
  IndexMatrix cells(4, 2);
  cells << 0, 2,  //
      1, 5,       //
      4, 4,       //
      3, 1;
  turned.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, cells);
  EXPECT_NO_THROW((FunctionSpace<T, 2>(turned, Family::Lagrange, 2)));
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(turned, Family::Lagrange, Orders{2, 3}); }), "shared edge"));

  // H(div): junctions and inconsistent orientations; H1 and H(curl) accept both.
  const Mesh<T, 2, 3> three = junction<T>();
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2, 3>(three, Family::RT, 0); }), "junction"));
  EXPECT_EQ(FunctionSpace(three, Family::Lagrange, 1).num_dofs(), 5);
  EXPECT_EQ(FunctionSpace(three, Family::N1, 0).num_dofs(), 7);
  options = {};
  options.broken = true;
  EXPECT_EQ(FunctionSpace(three, Family::RT, 0, options).num_dofs(), 9);
  Mesh<T, 2, 3> surface = lift<3>(triangle_grid<T>(2, 2));
  EXPECT_NO_THROW((FunctionSpace<T, 2, 3>(surface, Family::RT, 0)));
  surface.reverse_orientation(3);
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2, 3>(surface, Family::BDM, 1); }), "Mesh::orient"));
  EXPECT_NO_THROW((FunctionSpace<T, 2, 3>(surface, Family::N1, 0)));
  surface.orient();
  EXPECT_NO_THROW((FunctionSpace<T, 2, 3>(surface, Family::BDM, 1)));
  // In the plane and in volumes, the orientation of the cells does not matter.
  Mesh<T, 2> reversed = triangle_grid<T>(2, 2);
  reversed.reverse_orientation(3);
  EXPECT_NO_THROW((FunctionSpace<T, 2>(reversed, Family::RT, 1)));

  // Indices out of range.
  const FunctionSpace space(quads, Family::Lagrange, 1);
  EXPECT_THROW(space.element(-1), std::invalid_argument);
  EXPECT_THROW(space.cell_dofs(4), std::invalid_argument);
  EXPECT_THROW(space.entity_dofs(3, 0), std::invalid_argument);
  EXPECT_THROW(space.entity_dofs(1, quads.num_entities(1)), std::invalid_argument);
  EXPECT_THROW(space.entity_dofs(0, -1), std::invalid_argument);
  EXPECT_EQ(space.entity_dofs(1, 0).size, 0);
  EXPECT_EQ(space.entity_dofs(1, 0).first, 9);

  // An empty mesh gives an empty space.
  const Mesh<T, 2> empty;
  const FunctionSpace nothing(empty, Family::Lagrange, 2);
  EXPECT_EQ(nothing.num_dofs(), 0);
  EXPECT_TRUE(nothing.boundary_dofs().empty());
  EXPECT_THROW(nothing.cell_dofs(0), std::invalid_argument);
}

}  // namespace
}  // namespace fe
