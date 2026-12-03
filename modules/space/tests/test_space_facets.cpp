// Tests of CellValues on facets (module 3, phase 3): the points shared by the two cells of a facet, the facet rules
// against the cell reinit at the same points, the weights and normals (divergence and Stokes theorems on each cell,
// boundary meshes of module 2), continuity with the facet reinit, the shared tables and the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "fe/mesh/operations.hpp"
#include "fe/space/cell_values.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::continuity_error;
using test::error_of;
using test::facet_points;
using test::facet_tangents;
using test::hex_grid;
using test::kuhn_cube;
using test::lift;
using test::mixed_3d;
using test::mixed_mesh;
using test::octahedron;
using test::one_cell;
using test::scale_of;
using test::rotated;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceFacets : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceFacets, test::Scalars);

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

template <class T, int Dim, int SpaceDim>
int num_facets(const Mesh<T, Dim, SpaceDim>& mesh, Index cell) {
  return reference_element<T, Dim>(mesh.cell_shape(cell)).num_entities(Dim - 1);
}

template <class T, int Dim, int SpaceDim>
Shape facet_shape(const Mesh<T, Dim, SpaceDim>& mesh, Index cell, int facet) {
  return reference_element<T, Dim>(mesh.cell_shape(cell)).entity_shape(Dim - 1, facet);
}

/// Largest difference between two arrays of the same size, relative to their size.
template <class T, class A, class B>
T relative(const A& a, const B& b) {
  const Matrix<T> x = a, y = b;
  return x.size() == 0 ? T(0) : (x - y).cwiseAbs().maxCoeff() / std::max(scale_of(x), scale_of(y));
}

// --- checks ---

/// Both cells of every interior facet get the same points in the same order and the same weights, and the points are
/// those of the cell reinit at the points of facet_points. The normals are unit vectors orthogonal to the facet,
/// opposite on plane and volume meshes, and in the tangent space of the cell on surfaces and wires.
template <class T, int Dim, int SpaceDim>
void expect_shared(const Mesh<T, Dim, SpaceDim>& mesh, const char* name) {
  SCOPED_TRACE(name);
  const FunctionSpace space(mesh, Family::DG, 0);  // only the geometry is used
  CellValues<T, Dim, SpaceDim> a(space), b(space), c(space);
  const T tolerance = value_tolerance<T>();
  int facets = 0;
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, f);
    if (cells.size() != 2) continue;
    const CellEntity sa = cells[0], sb = cells[1];
    const QuadratureRule<T, Dim - 1>& rule = quadrature<T, Dim - 1>(facet_shape(mesh, sa.cell, sa.entity), 3);
    a.reinit(sa.cell, sa.entity, rule);
    b.reinit(sb.cell, sb.entity, rule);
    c.reinit(sa.cell, facet_points(mesh, sa, rule.points()));
    EXPECT_LE(relative<T>(a.points(), b.points()), tolerance) << "facet " << f;
    EXPECT_LE(relative<T>(a.points(), c.points()), tolerance) << "facet " << f;
    EXPECT_LE(relative<T>(a.weights(), b.weights()), tolerance) << "facet " << f;
    const MatrixView<T> na = a.normals(), nb = b.normals();
    Matrix<T> tangents;
    if constexpr (Dim > 1) tangents = facet_tangents(a, sa.entity);
    for (int q = 0; q < a.num_points(); ++q) {
      const Eigen::Matrix<T, SpaceDim, 1> n = na.col(q);
      EXPECT_NEAR(n.norm(), T(1), tolerance) << "facet " << f;
      if constexpr (Dim == SpaceDim) {
        EXPECT_LE((n + nb.col(q)).norm(), tolerance) << "facet " << f;
      } else {
        const Jacobian<T, SpaceDim, Dim>& J = a.jacobians()[static_cast<std::size_t>(q)];
        const Eigen::Matrix<T, Dim, 1> y = (J.transpose() * J).inverse() * (J.transpose() * n);
        EXPECT_LE((J * y - n).norm(), tolerance) << "facet " << f;
      }
      if constexpr (Dim > 1) {
        const Matrix<T> t = tangents.middleCols((Dim - 1) * q, Dim - 1);
        EXPECT_LE((t.transpose() * n).norm(), tolerance * scale_of(t)) << "facet " << f;
      }
    }
    ++facets;
  }
  EXPECT_GT(facets, 0);
}

/// On every facet of every cell, each quantity after the facet reinit with a rule equals the same quantity after the
/// cell reinit at the same reference points (facet_points) and after the facet reinit at the points of the rule; the
/// weights of the former are those of the latter times the weights of the rule, and their normals are the same.
template <class T, int Dim, int SpaceDim>
void expect_same_values(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const Family family = space.family();
  const bool scalar = detail::is_scalar(family);
  const bool second = scalar && Dim == SpaceDim && !space.options().l2_piola;
  CellValues<T, Dim, SpaceDim> facet(space), cell(space), points(space);
  const T tolerance = value_tolerance<T>();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    for (int f = 0; f < num_facets(mesh, c); ++f) {
      const QuadratureRule<T, Dim - 1>& rule = quadrature<T, Dim - 1>(facet_shape(mesh, c, f), 4);
      facet.reinit(c, f, rule);
      cell.reinit(c, facet_points(mesh, CellEntity{c, f}, rule.points()));
      points.reinit(c, f, rule.points());
      const auto expect_equal = [&](const auto& x, const auto& y, const char* what) {
        EXPECT_LE(relative<T>(x, y), tolerance) << what << ", cell " << c << ", facet " << f;
      };
      expect_equal(facet.points(), cell.points(), "points");
      expect_equal(points.points(), cell.points(), "points at arbitrary points");
      for (std::size_t q = 0; q < static_cast<std::size_t>(rule.size()); ++q)
        expect_equal(facet.jacobians()[q], cell.jacobians()[q], "jacobians");
      expect_equal(facet.bf().matrix(), cell.bf().matrix(), "bf");
      expect_equal(points.bf().matrix(), cell.bf().matrix(), "bf at arbitrary points");
      expect_equal(facet.normals(), points.normals(), "normals");
      expect_equal(Vector<T>(facet.weights()), Vector<T>(points.weights().cwiseProduct(rule.weights())), "weights");
      if (scalar) expect_equal(facet.grad_bf().matrix(), cell.grad_bf().matrix(), "grad_bf");
      if (second) {
        expect_equal(facet.hessian_bf().matrix(), cell.hessian_bf().matrix(), "hessian_bf");
        expect_equal(facet.laplacian_bf().matrix(), cell.laplacian_bf().matrix(), "laplacian_bf");
      }
      if (detail::is_hdiv(family)) expect_equal(facet.div_bf().matrix(), cell.div_bf().matrix(), "div_bf");
      if (detail::is_hcurl(family)) expect_equal(facet.curl_bf().matrix(), cell.curl_bf().matrix(), "curl_bf");
    }
  }
}

/// Per cell and basis function, the integral of a derivative over the cell against an integral over its boundary,
/// with rules of order 8, exact here (after the maps, both integrands are polynomials of the reference coordinates):
/// - scalar families on plane and volume cells: int grad phi dx = int phi n ds;
/// - H(div): int div u dx = int u . n ds (on surfaces, n is the outward conormal);
/// - H(curl): int curl u dx = int n x u ds in 3D, int (n_x u_y - n_y u_x) ds in 2D, and on a surface
///   int u . (N x n) ds, N being the normal of the cell.
template <class T, int Dim, int SpaceDim>
void expect_theorem(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const bool hdiv = detail::is_hdiv(space.family());
  const bool hcurl = detail::is_hcurl(space.family());
  ASSERT_TRUE(hdiv || hcurl || Dim == SpaceDim);
  const int width = hdiv ? 1 : (hcurl ? (Dim == 3 ? 3 : 1) : SpaceDim);
  CellValues<T, Dim, SpaceDim> values(space);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 8));
    const int size = values.size();
    const VectorView<T> w = values.weights();
    Matrix<T> volume = Matrix<T>::Zero(size, width);
    for (int q = 0; q < values.num_points(); ++q) {
      if (hdiv)
        volume += w(q) * values.div_bf()[q];
      else if (hcurl)
        volume += w(q) * values.curl_bf()[q];
      else
        volume += w(q) * values.grad_bf()[q];
    }
    Matrix<T> boundary = Matrix<T>::Zero(size, width);
    for (int f = 0; f < num_facets(mesh, c); ++f) {
      values.reinit(c, f, quadrature<T, Dim - 1>(facet_shape(mesh, c, f), 8));
      const auto bf = values.bf();
      const MatrixView<T> normals = values.normals();
      const VectorView<T> ws = values.weights();
      for (int q = 0; q < values.num_points(); ++q) {
        const auto u = bf[q];  // size x value size
        const Eigen::Matrix<T, SpaceDim, 1> n = normals.col(q);
        if (hdiv) {
          boundary += ws(q) * (u * n);
        } else if (hcurl) {
          if constexpr (Dim == 3) {
            Matrix<T> cross(size, 3);
            for (int i = 0; i < size; ++i)
              cross.row(i) = n.cross(Eigen::Matrix<T, 3, 1>(u.row(i).transpose())).transpose();
            boundary += ws(q) * cross;
          } else if constexpr (Dim == 2 && SpaceDim == 2) {
            boundary += ws(q) * (n(0) * u.col(1) - n(1) * u.col(0));
          } else if constexpr (Dim == 2 && SpaceDim == 3) {
            const Jacobian<T, 3, 2>& J = values.jacobians()[static_cast<std::size_t>(q)];
            const Eigen::Matrix<T, 3, 1> N = J.col(0).cross(J.col(1)).normalized();
            boundary += ws(q) * (u * N.cross(n));
          }
        } else {
          boundary += ws(q) * (u * n.transpose());
        }
      }
    }
    EXPECT_LE(relative<T>(volume, boundary), value_tolerance<T>()) << "cell " << c;
  }
}

/// On every boundary facet, the facet reinit against the cell of boundary() that is that facet, evaluated by a cell
/// reinit on the boundary mesh: the same measure, the same integral of x and, with Dim = SpaceDim, the same integral of
/// the outward normal (boundary() orients its cells outwards). The rules are symmetric, and the two parametrizations
/// of a facet differ by a symmetry of its reference element, so the sums agree up to rounding, curved facets included.
template <class T, int Dim, int SpaceDim>
void expect_boundary(const Mesh<T, Dim, SpaceDim>& mesh, const char* name) {
  SCOPED_TRACE(name);
  const DerivedMesh<T, Dim - 1, SpaceDim> boundary = fe::boundary(mesh);
  ASSERT_GT(boundary.mesh.num_cells(), 0);
  const FunctionSpace volume_space(mesh, Family::DG, 0);
  const FunctionSpace facet_space(boundary.mesh, Family::DG, 0);
  CellValues<T, Dim, SpaceDim> facet(volume_space);
  CellValues<T, Dim - 1, SpaceDim> cell(facet_space);
  const T tolerance = value_tolerance<T>();
  for (Index b = 0; b < boundary.mesh.num_cells(); ++b) {
    const Index c = boundary.link.cell[static_cast<std::size_t>(b)];
    const int f = boundary.link.entity[static_cast<std::size_t>(b)];
    facet.reinit(c, f, quadrature<T, Dim - 1>(facet_shape(mesh, c, f), 6));
    cell.reinit(b, quadrature<T, Dim - 1>(boundary.mesh.cell_shape(b), 6));
    const Vector<T> wa = facet.weights(), wb = cell.weights();
    EXPECT_NEAR(wa.sum(), wb.sum(), tolerance * wb.sum()) << "boundary cell " << b;
    const Matrix<T> xa = facet.points() * wa, xb = cell.points() * wb;
    EXPECT_LE(relative<T>(xa, xb), tolerance) << "boundary cell " << b;
    if constexpr (Dim == SpaceDim) {
      const Matrix<T> na = facet.normals() * wa, nb = cell.normals() * wb;
      EXPECT_LE(relative<T>(na, nb), tolerance) << "boundary cell " << b;
    }
  }
}

template <class T, int Dim, int SpaceDim>
void expect_continuous(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  int facets = 0;
  EXPECT_LE(continuity_error(space, facets, true), value_tolerance<T>()) << name;
  EXPECT_GT(facets, 0) << name;
}

// --- tests ---

TYPED_TEST(SpaceFacets, SharedPoints) {
  using T = TypeParam;
  expect_shared(shuffled(half_reversed(bent(triangle_grid<T>(2, 2, 2)))), "curved triangles, half reversed");
  expect_shared(shuffled(bent(mixed_mesh<T>(2)), 4), "curved mixed mesh");
  expect_shared(shuffled(half_reversed(kuhn_cube<T>()), 6), "tetrahedra, half reversed");
  expect_shared(shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 8), "curved hexahedra, half reversed");
  expect_shared(shuffled(half_reversed(bent(lift<3>(mixed_mesh<T>(2)))), 5), "curved surface, half reversed");
  expect_shared(shuffled(octahedron<T>(), 3), "octahedron");
  expect_shared(wire<T, 1>(4), "segments");
  expect_shared(wire<T, 2>(6, true), "closed wire in the plane");
  expect_shared(wire<T, 3>(5), "helix");
}

TYPED_TEST(SpaceFacets, FacetRules) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 7);
  expect_same_values(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on a curved mixed mesh");
  expect_same_values(FunctionSpace(mixed, Family::RT, 1), "RT 1 on a curved mixed mesh");
  expect_same_values(FunctionSpace(mixed, Family::N1, 1), "N1 1 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), 2);
  expect_same_values(FunctionSpace(tetrahedron, Family::Lagrange, 3), "Lagrange 3 on a curved tetrahedron");
  expect_same_values(FunctionSpace(tetrahedron, Family::RT, 1), "RT 1 on a curved tetrahedron");
  expect_same_values(FunctionSpace(tetrahedron, Family::N1, 1), "N1 1 on a curved tetrahedron");
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  expect_same_values(FunctionSpace(tetrahedra, Family::N2_points, 2), "N2_points 2 on tetrahedra (dense blocks)");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  expect_same_values(FunctionSpace(hexahedra, Family::Lagrange, 2), "Lagrange 2 on curved hexahedra");
  expect_same_values(FunctionSpace(hexahedra, Family::RT_points, 1), "RT_points 1 on curved hexahedra");
  const Mesh<T, 2, 3> surface = shuffled(half_reversed(bent(lift<3>(mixed_mesh<T>(2)))), 5);
  expect_same_values(FunctionSpace(surface, Family::Lagrange, 2), "Lagrange 2 on a curved surface");
  expect_same_values(FunctionSpace(surface, Family::RT, 1, broken_space()), "broken RT 1 on a curved surface");
  expect_same_values(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_same_values(FunctionSpace(helix, Family::Lagrange, 2), "Lagrange 2 on a helix");
  const Mesh<T, 1> line = one_cell<T, 1>({Family::Lagrange, Shape::line, 3, {}});
  expect_same_values(FunctionSpace(line, Family::Lagrange, 4), "Lagrange 4 on a curved line");
}

TYPED_TEST(SpaceFacets, DivergenceTheorem) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 7);
  expect_theorem(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on a curved mixed mesh");
  expect_theorem(FunctionSpace(mixed, Family::RT, 2), "RT 2 on a curved mixed mesh");
  expect_theorem(FunctionSpace(mixed, Family::BDM, 2), "BDM 2 on a curved mixed mesh");
  expect_theorem(FunctionSpace(mixed, Family::N1, 1), "N1 1 on a curved mixed mesh");
  expect_theorem(FunctionSpace(mixed, Family::N2_points, 2), "N2_points 2 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedron = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), 2);
  expect_theorem(FunctionSpace(tetrahedron, Family::Lagrange, 2), "Lagrange 2 on a curved tetrahedron");
  expect_theorem(FunctionSpace(tetrahedron, Family::RT, 1), "RT 1 on a curved tetrahedron");
  expect_theorem(FunctionSpace(tetrahedron, Family::N1, 1), "N1 1 on a curved tetrahedron");
  expect_theorem(FunctionSpace(tetrahedron, Family::N2, 2), "N2 2 on a curved tetrahedron");
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  expect_theorem(FunctionSpace(tetrahedra, Family::RT, 2), "RT 2 on tetrahedra (dense blocks)");
  expect_theorem(FunctionSpace(tetrahedra, Family::N1, 2), "N1 2 on tetrahedra (dense blocks)");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  expect_theorem(FunctionSpace(hexahedra, Family::Lagrange, 2), "Lagrange 2 on curved hexahedra");
  expect_theorem(FunctionSpace(hexahedra, Family::RT, 1), "RT 1 on curved hexahedra");
  expect_theorem(FunctionSpace(hexahedra, Family::N1, 1), "N1 1 on curved hexahedra");
  const Mesh<T, 2, 3> surface = shuffled(half_reversed(bent(lift<3>(mixed_mesh<T>(2)))), 5);
  expect_theorem(FunctionSpace(surface, Family::RT, 1, broken_space()), "broken RT 1 on a curved surface");
  expect_theorem(FunctionSpace(surface, Family::BDM_points, 2, broken_space()), "broken BDM_points 2 on a surface");
  expect_theorem(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 3);
  expect_theorem(FunctionSpace(sphere, Family::RT, 0), "RWG on the octahedron");
  const Mesh<T, 1> line = one_cell<T, 1>({Family::Lagrange, Shape::line, 3, {}});
  expect_theorem(FunctionSpace(line, Family::Lagrange, 4), "Lagrange 4 on a curved line");
}

TYPED_TEST(SpaceFacets, Boundary) {
  using T = TypeParam;
  expect_boundary(shuffled(half_reversed(bent(mixed_mesh<T>(2))), 7), "curved mixed mesh, half reversed");
  expect_boundary(shuffled(half_reversed(kuhn_cube<T>()), 9), "tetrahedra, half reversed");
  expect_boundary(one_cell<T, 3>({Family::Lagrange, Shape::tetrahedron, 2, {}}), "curved tetrahedron");
  expect_boundary(shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10), "curved hexahedra, half reversed");
  expect_boundary(shuffled(bent(lift<3>(mixed_mesh<T>(2))), 5), "curved surface");
}

TYPED_TEST(SpaceFacets, Continuity) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 7);
  expect_continuous(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on a curved mixed mesh");
  expect_continuous(FunctionSpace(mixed, Family::RT, 1), "RT 1 on a curved mixed mesh");
  expect_continuous(FunctionSpace(mixed, Family::N1, 2), "N1 2 on a curved mixed mesh");
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  expect_continuous(FunctionSpace(tetrahedra, Family::Lagrange, 4), "Lagrange 4 on tetrahedra");
  expect_continuous(FunctionSpace(tetrahedra, Family::RT, 2), "RT 2 on tetrahedra (dense blocks)");
  expect_continuous(FunctionSpace(tetrahedra, Family::N2, 2), "N2 2 on tetrahedra (dense blocks)");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2))), 10);
  expect_continuous(FunctionSpace(hexahedra, Family::Serendipity, 5), "serendipity 5 on hexahedra (dense blocks)");
  expect_continuous(FunctionSpace(hexahedra, Family::BDM_points, 3), "BDM_points 3 on hexahedra (dense blocks)");
  // Cells that see their shared faces in different orientations: the closure corrections, by the facet reinit.
  const Mesh<T, 3> turned = bent(rotated(hex_grid<T>(2), 3));
  expect_continuous(FunctionSpace(turned, Family::Serendipity, 5), "serendipity 5 on rotated hexahedra");
  expect_continuous(FunctionSpace(turned, Family::N2_points, 3), "N2_points 3 on rotated hexahedra");
  const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), 3);
  expect_continuous(FunctionSpace(turned_tetrahedra, Family::N2_points, 2), "N2_points 2 on rotated tetrahedra");
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 3);
  expect_continuous(FunctionSpace(sphere, Family::RT, 1), "RT 1 on the octahedron");
  const Mesh<T, 2, 3> surface = shuffled(half_reversed(bent(lift<3>(mixed_mesh<T>(2)))), 5);
  expect_continuous(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  const Mesh<T, 1, 2> circle = wire<T, 2>(6, true);
  expect_continuous(FunctionSpace(circle, Family::Lagrange, 2), "Lagrange 2 on a closed wire");
}

TYPED_TEST(SpaceFacets, SharedTables) {
  using T = TypeParam;
  // Lagrange needs no sign and no block: bf() is the table of the space, shared by every CellValues and kept per
  // facet and orientation across reinits.
  const Mesh<T, 2> mesh = shuffled(bent(mixed_mesh<T>(2)), 2);
  const FunctionSpace space(mesh, Family::Lagrange, 2);
  CellValues a(space), b(space);
  const QuadratureRule<T, 1>& line = quadrature<T, 1>(Shape::line, 4);
  const QuadratureRule<T, 1>& other = quadrature<T, 1>(Shape::line, 7);
  ASSERT_NE(other.size(), line.size());
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    for (int f = 0; f < num_facets(mesh, c); ++f) {
      a.reinit(c, f, line);
      b.reinit(c, f, line);
      const T* table = a.bf().matrix().data();
      EXPECT_EQ(b.bf().matrix().data(), table);
      // Another rule on the same facet has its own table; the first one is found again after a cell reinit.
      a.reinit(c, f, other);
      b.reinit(c, f, other);
      EXPECT_EQ(a.num_points(), other.size());
      EXPECT_EQ(a.bf().matrix().data(), b.bf().matrix().data());
      EXPECT_NE(a.bf().matrix().data(), table);
      a.reinit(c, quadrature<T, 2>(mesh.cell_shape(c), 2));
      a.reinit(c, f, line);
      EXPECT_EQ(a.bf().matrix().data(), table);
      EXPECT_EQ(a.num_points(), line.size());
    }
  }
}

TYPED_TEST(SpaceFacets, PrismsAndPyramids) {
  using T = TypeParam;
  // The facet reinits take a triangle or a quadrangle rule from the shape of each facet.
  const Mesh<T, 3> mixed = shuffled(half_reversed(mixed_3d<T>()), 11);
  const Mesh<T, 3> extruded =
      shuffled(half_reversed(bent(extrude<3>(mixed_mesh<T>(2), Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2, 2))), 12);
  const Mesh<T, 3> pyramid = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::pyramid, 2, {}}), 3);
  expect_shared(mixed, "mixed cells, half reversed");
  expect_shared(extruded, "curved prisms and hexahedra, half reversed");
  expect_same_values(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on mixed cells");
  expect_same_values(FunctionSpace(extruded, Family::Lagrange, 2), "Lagrange 2 on curved prisms and hexahedra");
  expect_same_values(FunctionSpace(pyramid, Family::DG, 2), "DG 2 on a curved pyramid");
  expect_theorem(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on mixed cells");
  expect_theorem(FunctionSpace(mixed, Family::DG_points, 2), "DG_points 2 on mixed cells");
  expect_theorem(FunctionSpace(extruded, Family::Lagrange, 2), "Lagrange 2 on curved prisms and hexahedra");
  expect_boundary(mixed, "mixed cells, half reversed");
  expect_boundary(extruded, "curved prisms and hexahedra, half reversed");
  expect_boundary(pyramid, "curved pyramid");
  expect_continuous(FunctionSpace(mixed, Family::Lagrange, 4), "Lagrange 4 on mixed cells");
  const Mesh<T, 3> turned = rotated(mixed_3d<T>(), 4);
  expect_continuous(FunctionSpace(turned, Family::Lagrange, 4), "Lagrange 4 on turned mixed cells");
  // A rule on another shape than the facet.
  const FunctionSpace space(mixed, Family::Lagrange, 1);
  CellValues values(space);
  Index prism = 0;
  while (mixed.cell_shape(prism) != Shape::prism) ++prism;
  EXPECT_EQ(error_of([&] { values.reinit(prism, 0, quadrature<T, 2>(Shape::quadrangle, 2)); }),
            "fe: CellValues::reinit: the rule is on a quadrangle and facet 0 of cell " + std::to_string(prism) +
                " is a triangle");
  EXPECT_EQ(error_of([&] { values.reinit(prism, 2, quadrature<T, 2>(Shape::triangle, 2)); }),
            "fe: CellValues::reinit: the rule is on a triangle and facet 2 of cell " + std::to_string(prism) +
                " is a quadrangle");
}

TYPED_TEST(SpaceFacets, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace space(mesh, Family::Lagrange, 1);
  CellValues values(space);
  const QuadratureRule<T, 1>& line = quadrature<T, 1>(Shape::line, 2);
  EXPECT_EQ(error_of([&] { values.reinit(0, 3, line); }),
            "fe: CellValues::reinit: cell 0 (a triangle) has no facet 3 (3 facets)");
  EXPECT_EQ(error_of([&] { values.reinit(1, -1, line.points()); }),
            "fe: CellValues::reinit: cell 1 (a triangle) has no facet -1 (3 facets)");
  EXPECT_TRUE(contains(error_of([&] { values.reinit(2, 0, line); }), "CellValues::reinit: no cell 2 (2 cells)"));
  EXPECT_EQ(values.cell(), -1);
  values.reinit(1, 2, line);
  EXPECT_EQ(error_of([&] { values.normals(); }), "");
  EXPECT_EQ(error_of([&] { values.reinit(1, 3, line); }),
            "fe: CellValues::reinit: cell 1 (a triangle) has no facet 3 (3 facets)");
  EXPECT_EQ(values.cell(), 1);
  EXPECT_EQ(values.num_points(), line.size());
  // After a cell reinit, a plane cell has no normal.
  values.reinit(0, quadrature<T, 2>(Shape::triangle, 2));
  EXPECT_TRUE(contains(error_of([&] { values.normals(); }), "after a cell reinit, only lines in the plane"));
  // A rule on another shape than the facet.
  const Mesh<T, 3> tetrahedra = kuhn_cube<T>();
  const FunctionSpace p1(tetrahedra, Family::Lagrange, 1);
  CellValues volume(p1);
  EXPECT_EQ(error_of([&] { volume.reinit(0, 1, quadrature<T, 2>(Shape::quadrangle, 2)); }),
            "fe: CellValues::reinit: the rule is on a quadrangle and facet 1 of cell 0 is a triangle");
}

}  // namespace
}  // namespace fe
