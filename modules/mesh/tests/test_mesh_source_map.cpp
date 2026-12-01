// Tests of fe::source_map and fe::source_points: the reference points of a cell of boundary() or entities() in a cell
// of the source mesh, for the faces of volumes, the lines of surfaces and plane meshes, edges and points, both sides of
// interior faces, reversed cells, chained meshes, the coarse side of hanging facets, and the errors.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe_test_helpers.hpp"
#include "test_files.hpp"
#include "test_meshes.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class MeshSourceMap : public ::testing::Test {};
TYPED_TEST_SUITE(MeshSourceMap, fe::test::Scalars);

/// Reference points inside every shape of dimension Dim (inside the triangle and the square for Dim = 2).
template <class T, int Dim>
fe::PointMatrix<T, Dim> inner_points() {
  if constexpr (Dim == 0) {
    return fe::PointMatrix<T, 0>(0, 1);
  } else {
    fe::PointMatrix<T, Dim> xi(Dim, 3);
    if constexpr (Dim == 1)
      xi << T(0.2), T(0.5), T(0.9);
    else
      xi << T(0.2), T(0.1), T(0.3), T(0.1), T(0.6), T(0.3);
    return xi;
  }
}

/// Checks every cell of a mesh made from `source`, in its source cell (or in every cell of `source` that contains it):
/// both cells map the points to the same place, the points lie in the reference element of the source cell, and the
/// two versions of source_points agree.
template <class T, int Dim, int EDim, int SpaceDim>
void check_cells(const fe::Mesh<T, Dim, SpaceDim>& source, const fe::DerivedMesh<T, EDim, SpaceDim>& derived,
                 bool every_side = false) {
  const T tol = fe::test::tolerance<T>(2000);
  const fe::PointMatrix<T, EDim> eta = inner_points<T, EDim>();
  ASSERT_GT(derived.mesh.num_cells(), 0);
  for (Index i = 0; i < derived.mesh.num_cells(); ++i) {
    std::vector<Index> cells{derived.link.cell[static_cast<std::size_t>(i)]};
    if (every_side) {
      cells.clear();
      for (const fe::CellEntity& owner : source.entity_cells(EDim, i)) cells.push_back(owner.cell);
    }
    for (Index c : cells) {
      const fe::PointMatrix<T, Dim> xi = fe::source_points(source, derived, i, eta, c);
      EXPECT_LE((source.map(c, xi) - derived.mesh.map(i, eta)).norm(), tol) << "cell " << i << " in cell " << c;
      const auto& reference = fe::reference_element<T, Dim>(source.cell_shape(c));
      for (Eigen::Index q = 0; q < xi.cols(); ++q) EXPECT_TRUE(reference.contains(xi.col(q), tol)) << "cell " << i;
      fe::Matrix<T> written(Dim, eta.cols());
      fe::source_points(source, derived, i, eta, written, c);
      EXPECT_TRUE(written == xi);
    }
  }
}

/// The facets of a non-conforming mesh across hanging facets: a fine facet maps into the coarse cell to the same points,
/// a coarse facet is not in a fine cell. Returns the number of fine facets checked.
template <class T, int Dim, int SpaceDim, int F>
int check_hanging(const fe::Mesh<T, Dim, SpaceDim>& mesh, const fe::DerivedMesh<T, F, SpaceDim>& facets) {
  const fe::PointMatrix<T, F> eta = inner_points<T, F>();
  int fine = 0;
  for (Index e = 0; e < facets.mesh.num_cells(); ++e) {
    const fe::CellEntity owner = mesh.entity_cells(F, e)[0];
    for (const fe::CellEntity& other : mesh.neighbours(owner.cell, owner.entity)) {
      const Index across = mesh.cell_entities(other.cell, F)[other.entity];
      if (across == e) continue;  // shared, not hanging
      if (facets.mesh.measure(e) < facets.mesh.measure(across)) {
        const fe::PointMatrix<T, Dim> xi = fe::source_points(mesh, facets, e, eta, other.cell);
        EXPECT_LE((mesh.map(other.cell, xi) - facets.mesh.map(e, eta)).norm(), fe::test::tolerance<T>(2000));
        ++fine;
      } else {
        EXPECT_THROW(fe::source_points(mesh, facets, e, eta, other.cell), std::invalid_argument);
      }
    }
  }
  return fine;
}

TYPED_TEST(MeshSourceMap, FacesOfVolumes) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto hexahedra = fe::test::hex_grid<T>(p == 3 ? 1 : 2, p);
    fe::test::bend(hexahedra);
    hexahedra.reverse_orientation(0);  // a negative cell: its boundary faces are turned the other way
    check_cells(hexahedra, fe::boundary(hexahedra));
    check_cells(hexahedra, fe::entities<2>(hexahedra), true);
    const auto tetrahedron = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, p));
    check_cells(tetrahedron, fe::boundary(tetrahedron));
  }
  const auto cube = fe::test::kuhn_cube<T>();
  check_cells(cube, fe::boundary(cube));
  check_cells(cube, fe::entities<2>(cube), true);
  // The maps of the faces of a tetrahedron: their image is the face, whose area is the length of facet_normal
  const auto tetrahedron = fe::submesh(cube, {0}).mesh;
  const auto skin = fe::boundary(tetrahedron);
  const auto& reference = fe::reference_element<T, 3>(Shape::tetrahedron);
  for (Index i = 0; i < skin.mesh.num_cells(); ++i) {
    const fe::AffineMap<T, 3, 2> map = fe::source_map(tetrahedron, skin, i);
    const int facet = skin.link.entity[static_cast<std::size_t>(i)];
    const T triangle = fe::reference_element<T, 2>(Shape::triangle).measure();
    const T area = map.jacobian.col(0).cross(map.jacobian.col(1)).norm() * triangle;
    EXPECT_NEAR(area, reference.facet_normal(facet).norm(), fe::test::tolerance<T>());
    for (int a = 0; a < 2; ++a) EXPECT_NEAR(map.jacobian.col(a).dot(reference.outward_normal(facet)), T(0), fe::test::tolerance<T>());
  }
}

TYPED_TEST(MeshSourceMap, LinesOfSurfacesAndPlaneMeshes) {
  using T = TypeParam;
  for (int p = 1; p <= 3; ++p) {
    SCOPED_TRACE("order " + std::to_string(p));
    auto surface = fe::test::lift<3>(fe::test::triangle_grid<T>(2, 1, p));
    fe::test::bend(surface);
    check_cells(surface, fe::boundary(surface));
    check_cells(surface, fe::entities<1>(surface), true);
    auto plane = fe::test::quad_grid<T>(2, 2, p);
    fe::test::bend(plane);
    check_cells(plane, fe::boundary(plane));
    check_cells(plane, fe::entities<1>(plane), true);
  }
  // Triangles and quadrangles together
  fe::PointMatrix<T, 2> nodes(2, 5);
  nodes << 0, 1, 1, 0, 2, 0, 0, 1, 1, T(0.5);
  fe::Mesh<T, 2> mixed(nodes);
  fe::IndexMatrix triangle(3, 1), quadrangle(4, 1);
  triangle << 1, 4, 2;
  quadrangle << 0, 1, 2, 3;
  mixed.add_cells(fe::test::lagrange(Shape::quadrangle, 1), quadrangle);
  mixed.add_cells(fe::test::lagrange(Shape::triangle, 1), triangle);
  check_cells(mixed, fe::entities<1>(mixed), true);
}

TYPED_TEST(MeshSourceMap, EdgesAndPoints) {
  using T = TypeParam;
  auto hexahedra = fe::test::hex_grid<T>(2, 2);
  fe::test::bend(hexahedra);
  check_cells(hexahedra, fe::entities<1>(hexahedra), true);
  check_cells(hexahedra, fe::entities<0>(hexahedra), true);
  // Every node of a tetrahedron of order 3, high-order nodes included: the points of their element
  const auto tetrahedron = fe::test::one_cell<T, 3>(fe::test::lagrange(Shape::tetrahedron, 3));
  const auto nodes = fe::entities<0>(tetrahedron, true);
  check_cells(tetrahedron, nodes);
  const auto& element = tetrahedron.cell_element(0);
  for (Index i = 0; i < nodes.mesh.num_cells(); ++i) {
    const fe::PointMatrix<T, 3> xi = fe::source_points(tetrahedron, nodes, i, fe::PointMatrix<T, 0>(0, 1));
    EXPECT_TRUE(xi == element.dof_points().col(nodes.link.entity[static_cast<std::size_t>(i)]));
  }
  // The boundary of lines: points
  fe::PointMatrix<T, 2> corners(2, 3);
  corners << 0, 1, 2, 0, 1, 0;
  fe::Mesh<T, 1, 2> wire(corners);
  fe::IndexMatrix lines(2, 2);
  lines << 0, 1, 1, 2;
  wire.add_cells(fe::test::lagrange(Shape::line, 1), lines);
  check_cells(wire, fe::boundary(wire));
}

TYPED_TEST(MeshSourceMap, ReversedCellsAndChainedMeshes) {
  using T = TypeParam;
  auto volume = fe::test::hex_grid<T>(2, 2);
  fe::test::bend(volume);
  fe::DerivedMesh<T, 2, 3> skin = fe::boundary(volume);
  // The new cells reversed afterwards: the map follows their nodes
  fe::DerivedMesh<T, 2, 3> reversed{skin.mesh.clone(), skin.link};
  reversed.mesh.reverse_orientation();
  check_cells(volume, reversed);
  // A part of the boundary: through the link of the part, then that of the boundary
  const auto part = fe::submesh(skin.mesh, {3, 7, 11});
  const fe::PointMatrix<T, 2> eta = inner_points<T, 2>();
  for (Index j = 0; j < part.mesh.num_cells(); ++j) {
    const Index i = part.link.cell[static_cast<std::size_t>(j)];
    const fe::PointMatrix<T, 3> xi = fe::source_points(volume, skin, i, eta);
    EXPECT_LE((volume.map(skin.link.cell[static_cast<std::size_t>(i)], xi) - part.mesh.map(j, eta)).norm(),
              fe::test::tolerance<T>(2000));
  }
}

TYPED_TEST(MeshSourceMap, CoarseSideOfHangingFacets) {
  using T = TypeParam;
  // Curved squares of order 2, one of them refined: the nodes on the hanging edges are placed by the coarse geometry
  auto squares = fe::test::quad_grid<T>(2, 2, 2);
  fe::test::bend(squares);
  const auto plane = fe::refine(squares, {0}, fe::Conformity::non_conforming).mesh;
  EXPECT_EQ(check_hanging(plane, fe::entities<1>(plane)), 4);
  // Cube 0 of a 2 x 2 x 2 grid refined: 3 coarse faces covered by 4 fine faces each
  const auto cubes = fe::refine(fe::test::hex_grid<T>(2), {0}, fe::Conformity::non_conforming).mesh;
  EXPECT_EQ(check_hanging(cubes, fe::entities<2>(cubes)), 12);
  // An edge of a fine face on the face x = 1 of cell 8 (cube [1, 2] x [0, 1] x [0, 1]) with a hanging node: an edge
  // is not a facet, so it throws
  const auto edges = fe::entities<1>(cubes);
  int thrown = 0;
  for (Index e = 0; e < edges.mesh.num_cells(); ++e) {
    const fe::Span<Index> ends = cubes.entity_vertices(1, e);
    const auto x = [&](int k) { return cubes.nodes().col(ends[k]); };
    const bool on_face = x(0)(0) == T(1) && x(1)(0) == T(1);
    const bool hanging = x(0)(1) == T(0.5) || x(0)(2) == T(0.5) || x(1)(1) == T(0.5) || x(1)(2) == T(0.5);
    if (!on_face || !hanging || x(0)(1) > T(1) || x(1)(1) > T(1) || x(0)(2) > T(1) || x(1)(2) > T(1)) continue;
    EXPECT_THROW(fe::source_map(cubes, edges, e, 8), std::invalid_argument);
    ++thrown;
  }
  EXPECT_GT(thrown, 0);
}

TYPED_TEST(MeshSourceMap, Errors) {
  using T = TypeParam;
  const auto volume = fe::test::hex_grid<T>(2);
  const auto skin = fe::boundary(volume);
  const fe::PointMatrix<T, 2> eta = inner_points<T, 2>();
  EXPECT_THROW(fe::source_points(volume, skin, skin.mesh.num_cells(), eta), std::invalid_argument);
  EXPECT_THROW(fe::source_points(volume, skin, 0, eta, 8), std::invalid_argument);
  EXPECT_THROW(fe::source_points(volume, skin, 0, eta, 7), std::invalid_argument);  // cell 7 does not touch face 0
  const fe::DerivedMesh<T, 2, 3> unlinked{skin.mesh.clone(), {}};
  EXPECT_THROW(fe::source_map(volume, unlinked, 0), std::invalid_argument);
  EXPECT_THROW(fe::source_map(volume, unlinked, 0, 0), std::invalid_argument);
}

}  // namespace
