// Tests of the trace matrices (module 3, phase 5): R a against the traces of CellValues on the source cells (values,
// normal components out of link.cell, tangential components) on boundary() and entities() of curved, mixed, reversed,
// rotated and surface meshes; broken and DG spaces; the interpolation of traces on straight cells; the errors.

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

template <class T>
class SpaceTraceMatrix : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceTraceMatrix, test::Scalars);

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

/// Values of sum_i b_i chi_i at the points of a CellValues: components x points.
template <class T, int Dim, int SpaceDim>
Matrix<T> values_of(const CellValues<T, Dim, SpaceDim>& values, const Vector<T>& b) {
  Vector<T> local(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = b(values.dofs()[i]);
  const auto bf = values.bf();
  Matrix<T> out(bf.cols(), values.num_points());
  for (int q = 0; q < values.num_points(); ++q) out.col(q) = bf[q].transpose() * local;
  return out;
}

/// Largest difference, relative to the size of the trace, between the trace of sum_j a_j psi_j computed by CellValues
/// on the source cells (the values; v . m with m the outward conormal of link.cell[c] at its facet link.entity[c];
/// u - (u . n) n on faces; u . t on edges, t the unit tangent of the cell of the trace) and sum_i (R a)_i chi_i on the
/// cells of `derived`, at the points of a rule, for random coefficients a. Checks also that both cells put the points
/// at the same place.
template <class T, int Dim, int EDim, int SpaceDim>
T trace_error(const FunctionSpace<T, Dim, SpaceDim>& space, const FunctionSpace<T, EDim, SpaceDim>& trace,
              const DerivedMesh<T, EDim, SpaceDim>& derived) {
  const Eigen::SparseMatrix<T> R = trace_matrix(space, trace, derived);
  EXPECT_EQ(R.rows(), trace.num_dofs());
  EXPECT_EQ(R.cols(), space.num_dofs());
  const Vector<T> a = random_vector<T>(space.num_dofs(), 7);
  const Vector<T> b = R * a;
  CellValues<T, Dim, SpaceDim> u(space);
  CellValues<T, EDim, SpaceDim> v(trace);
  const bool hdiv = detail::is_hdiv(space.family()), hcurl = detail::is_hcurl(space.family());
  T error = 0, scale = 1, distance = 0;
  for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
    const QuadratureRule<T, EDim>& rule = quadrature<T, EDim>(derived.mesh.cell_shape(c), 4);
    v.reinit(c, rule);
    const auto k = static_cast<std::size_t>(c);
    u.reinit(derived.link.cell[k], source_points(space.mesh(), derived, c, rule.points()));
    distance = std::max(distance, (u.points() - v.points()).cwiseAbs().maxCoeff());
    const Matrix<T> values = values_of(u, a);
    const int n = rule.size();
    Matrix<T> expected;
    if (hdiv) {
      const Matrix<T> m = test::outward_conormals(u, derived.link.entity[k]);
      expected = (values.array() * m.array()).colwise().sum();
    } else if (hcurl) {
      if constexpr (EDim == 2 && SpaceDim == 3) {
        expected.resize(SpaceDim, n);
        for (int q = 0; q < n; ++q) {
          const Jacobian<T, SpaceDim, EDim>& t = v.jacobians()[static_cast<std::size_t>(q)];
          const Eigen::Matrix<T, 3, 1> normal = t.col(0).cross(t.col(1)).normalized();
          expected.col(q) = values.col(q) - values.col(q).dot(normal) * normal;
        }
      } else {
        expected.resize(1, n);
        for (int q = 0; q < n; ++q)
          expected(0, q) = values.col(q).dot(v.jacobians()[static_cast<std::size_t>(q)].col(0).normalized());
      }
    } else {
      expected = values;
    }
    scale = std::max(scale, expected.cwiseAbs().maxCoeff());
    error = std::max(error, (expected - values_of(v, b)).cwiseAbs().maxCoeff());
  }
  EXPECT_LE(distance, value_tolerance<T>()) << "the cells of the trace are not on their source cells";
  return error / scale;
}

/// One family of a space, for the lists of the tests.
struct Choice {
  Family family;
  int order;
  SpaceOptions options = {};
};

/// trace_error for the spaces `from` on mesh and `to` on derived.mesh.
template <class T, int Dim, int EDim, int SpaceDim>
void expect_trace(const Mesh<T, Dim, SpaceDim>& mesh, const DerivedMesh<T, EDim, SpaceDim>& derived,
                  const Choice& from, const Choice& to, const std::string& where) {
  const FunctionSpace<T, Dim, SpaceDim> space(mesh, from.family, from.order, from.options);
  const FunctionSpace<T, EDim, SpaceDim> trace(derived.mesh, to.family, to.order, to.options);
  EXPECT_LE(trace_error(space, trace, derived), value_tolerance<T>())
      << where << ": " << detail::name(from.family) << " " << from.order << (from.options.broken ? " broken" : "")
      << " -> " << detail::name(to.family) << " " << to.order;
}

/// The unit outward normal of the box of the nodes of a mesh at a point of its boundary (away from its edges).
template <class T, int SpaceDim>
Eigen::Matrix<T, SpaceDim, 1> box_normal(const PointMatrix<T, SpaceDim>& nodes, const Eigen::Matrix<T, SpaceDim, 1>& x) {
  Eigen::Matrix<T, SpaceDim, 1> m = Eigen::Matrix<T, SpaceDim, 1>::Zero();
  for (int a = 0; a < SpaceDim; ++a) {
    if (std::abs(x(a) - nodes.row(a).minCoeff()) < T(1e-3)) m(a) = -1;
    if (std::abs(x(a) - nodes.row(a).maxCoeff()) < T(1e-3)) m(a) = 1;
  }
  return m;
}

// --- traces against CellValues ---

TYPED_TEST(SpaceTraceMatrix, Plane) {
  using T = TypeParam;
  const Mesh<T, 2> curved = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  const Mesh<T, 2> turned_triangles = rotated(triangle_grid<T>(3, 2), 4);
  const Mesh<T, 2> turned_quads = rotated(quad_grid<T>(3, 2), 5);
  for (const Mesh<T, 2>* mesh : {&curved, &turned_triangles, &turned_quads}) {
    const DerivedMesh<T, 1, 2> skin = boundary(*mesh), edges = entities<1>(*mesh);
    for (const DerivedMesh<T, 1, 2>* derived : {&skin, &edges}) {
      const std::string where = std::string(mesh == &curved ? "curved mixed" : mesh == &turned_triangles
                                                                                   ? "rotated triangles"
                                                                                   : "rotated quadrangles") +
                                (derived == &skin ? ", boundary" : ", edges");
      // values
      expect_trace(*mesh, *derived, {Family::Lagrange, 2}, {Family::Lagrange, 2}, where);
      expect_trace(*mesh, *derived, {Family::Lagrange, 3}, {Family::Lagrange, 3}, where);
      expect_trace(*mesh, *derived, {Family::Lagrange, 1}, {Family::Lagrange, 2}, where);
      expect_trace(*mesh, *derived, {Family::Serendipity, 3}, {Family::Lagrange, 3}, where);
      expect_trace(*mesh, *derived, {Family::Lagrange, 2}, {Family::DG, 2}, where);
      // normal components out of link.cell
      expect_trace(*mesh, *derived, {Family::RT, 0}, {Family::DG, 0, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::RT, 2}, {Family::DG, 2, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::RT_points, 1}, {Family::DG_points, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::BDM, 2}, {Family::DG, 2, l2_piola()}, where);
      // tangential components along the cells of the trace
      expect_trace(*mesh, *derived, {Family::N1, 0}, {Family::DG, 0, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::N1, 2}, {Family::DG, 2, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::N1_points, 1}, {Family::DG_points, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::N2, 2}, {Family::DG, 2, l2_piola()}, where);
      // broken and DG spaces: the side of link.cell
      expect_trace(*mesh, *derived, {Family::Lagrange, 2, broken_space()}, {Family::DG, 2}, where);
      expect_trace(*mesh, *derived, {Family::DG, 2}, {Family::DG, 2}, where);
      expect_trace(*mesh, *derived, {Family::RT, 1, broken_space()}, {Family::DG, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::N1, 1, broken_space()}, {Family::DG, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::Lagrange, 2}, {Family::Lagrange, 2, broken_space()}, where);
    }
  }
}

TYPED_TEST(SpaceTraceMatrix, Volume) {
  using T = TypeParam;
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(bent(kuhn_cube<T>())), 9);
  const Mesh<T, 3> turned_hexahedra = rotated(hex_grid<T>(2), 6);
  const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), 7);
  for (const Mesh<T, 3>* mesh : {&hexahedra, &tetrahedra, &turned_hexahedra, &turned_tetrahedra}) {
    const std::string name = mesh == &hexahedra ? "curved hexahedra" : mesh == &tetrahedra ? "tetrahedra"
                             : mesh == &turned_hexahedra                                 ? "rotated hexahedra"
                                                                                         : "rotated tetrahedra";
    const DerivedMesh<T, 2, 3> skin = boundary(*mesh), faces = entities<2>(*mesh);
    for (const DerivedMesh<T, 2, 3>* derived : {&skin, &faces}) {
      const std::string where = name + (derived == &skin ? ", boundary" : ", faces");
      expect_trace(*mesh, *derived, {Family::Lagrange, 2}, {Family::Lagrange, 2}, where);
      expect_trace(*mesh, *derived, {Family::Serendipity, 2}, {Family::Serendipity, 2}, where);
      expect_trace(*mesh, *derived, {Family::RT, 1}, {Family::DG, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::BDM, 1}, {Family::DG, 1, l2_piola()}, where);
      expect_trace(*mesh, *derived, {Family::N1, 0}, {Family::N1, 0}, where);
      expect_trace(*mesh, *derived, {Family::N1, 1}, {Family::N1, 1}, where);
      expect_trace(*mesh, *derived, {Family::N1_points, 1}, {Family::N1_points, 1}, where);
      expect_trace(*mesh, *derived, {Family::DG, 1}, {Family::DG, 1}, where);
    }
    // The edges: values and the tangential component.
    const DerivedMesh<T, 1, 3> edges = entities<1>(*mesh);
    expect_trace(*mesh, edges, {Family::Lagrange, 2}, {Family::Lagrange, 2}, name + ", edges");
    expect_trace(*mesh, edges, {Family::N1, 1}, {Family::DG, 1, l2_piola()}, name + ", edges");
    expect_trace(*mesh, edges, {Family::N1_points, 2}, {Family::DG_points, 2, l2_piola()}, name + ", edges");
  }
  // Dense blocks with closure corrections: serendipity 5 on the faces of rotated hexahedra, N2_points 2 on the faces of
  // rotated tetrahedra.
  const DerivedMesh<T, 2, 3> skin = boundary(turned_hexahedra), faces = entities<2>(turned_tetrahedra);
  expect_trace(turned_hexahedra, skin, {Family::Serendipity, 5}, {Family::Serendipity, 5}, "rotated hexahedra");
  expect_trace(turned_tetrahedra, faces, {Family::N2_points, 2}, {Family::N2_points, 2}, "rotated tetrahedra");
  expect_trace(turned_tetrahedra, faces, {Family::Lagrange, 4}, {Family::Lagrange, 4}, "rotated tetrahedra");
}

TYPED_TEST(SpaceTraceMatrix, Surface) {
  using T = TypeParam;
  const Mesh<T, 2, 3> curved = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  const DerivedMesh<T, 1, 3> rim = boundary(curved), curved_edges = entities<1>(curved), sphere_edges = entities<1>(sphere);
  const std::pair<const Mesh<T, 2, 3>*, const DerivedMesh<T, 1, 3>*> cases[] = {
      {&curved, &rim}, {&curved, &curved_edges}, {&sphere, &sphere_edges}};
  for (const auto& [mesh, derived] : cases) {
    const std::string where = derived == &rim ? "curved surface, boundary" : derived == &curved_edges
                                                                                 ? "curved surface, edges"
                                                                                 : "octahedron, edges";
    expect_trace(*mesh, *derived, {Family::Lagrange, 2}, {Family::Lagrange, 2}, where);
    expect_trace(*mesh, *derived, {Family::RT, 0}, {Family::DG, 0, l2_piola()}, where);  // conormal components
    expect_trace(*mesh, *derived, {Family::RT, 1}, {Family::DG, 1, l2_piola()}, where);
    expect_trace(*mesh, *derived, {Family::N1, 1}, {Family::DG, 1, l2_piola()}, where);  // tangential component
    expect_trace(*mesh, *derived, {Family::RT, 1, broken_space()}, {Family::DG, 1, l2_piola()}, where);
  }
}

// --- interpolation of traces on straight cells ---

TYPED_TEST(SpaceTraceMatrix, Interpolation) {
  using T = TypeParam;
  const T tolerance = value_tolerance<T>() * 10;
  // The unit cube: u in P2, v and w in P1^3; m the outward normal of the cube.
  const Mesh<T, 3> cube = rotated(kuhn_cube<T>(), 7);
  const DerivedMesh<T, 2, 3> skin = boundary(cube);
  const auto u = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      f(0, q) = 1 + x(0, q) - 2 * x(1, q) + x(0, q) * x(2, q) - x(1, q) * x(1, q);
  };
  const auto v = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f.col(q) << x(0, q) + 1, 2 * x(1, q) - x(2, q), x(0, q) - 3;
  };
  const auto v_m = [&](PointsIn<T, 3> x, MatrixOut<T> f) {
    Matrix<T> values(3, x.cols());
    v(x, values);
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      f(0, q) = values.col(q).dot(box_normal<T, 3>(cube.nodes(), x.col(q)));
  };
  const FunctionSpace<T, 3> p2(cube, Family::Lagrange, 2), rt(cube, Family::RT, 1), n1(cube, Family::N1, 1);
  const FunctionSpace<T, 2, 3> p2_skin(skin.mesh, Family::Lagrange, 2), dg_skin(skin.mesh, Family::DG, 1, l2_piola()),
      n1_skin(skin.mesh, Family::N1, 1);
  EXPECT_LE((trace_matrix(p2, p2_skin, skin) * interpolate(p2, u) - interpolate(p2_skin, u)).cwiseAbs().maxCoeff(),
            tolerance)
      << "values";
  EXPECT_LE((trace_matrix(rt, dg_skin, skin) * interpolate(rt, v) - interpolate(dg_skin, v_m)).cwiseAbs().maxCoeff(),
            tolerance)
      << "outward flux";
  // The covariant pull-back on the faces reads the tangential components of v only.
  EXPECT_LE((trace_matrix(n1, n1_skin, skin) * interpolate(n1, v) - interpolate(n1_skin, v)).cwiseAbs().maxCoeff(),
            tolerance)
      << "tangential components";

  // The rectangle [0, 3] x [0, 2]: on boundary(), the outward normal m and the tangent t = (-m_y, m_x) (the domain on
  // the left).
  const Mesh<T, 2> rectangle = rotated(triangle_grid<T>(3, 2), 4);
  const DerivedMesh<T, 1, 2> rim = boundary(rectangle);
  const auto w = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f.col(q) << 2 * x(1, q) - 1, x(0, q) + T(0.5) * x(1, q);
  };
  const auto w_dot = [&](PointsIn<T, 2> x, MatrixOut<T> f, bool tangent) {
    Matrix<T> values(2, x.cols());
    w(x, values);
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const Eigen::Matrix<T, 2, 1> m = box_normal<T, 2>(rectangle.nodes(), x.col(q));
      const Eigen::Matrix<T, 2, 1> direction = tangent ? Eigen::Matrix<T, 2, 1>(-m(1), m(0)) : m;
      f(0, q) = values.col(q).dot(direction);
    }
  };
  const FunctionSpace<T, 2> rt2(rectangle, Family::RT, 1), n12(rectangle, Family::N1, 1);
  const FunctionSpace<T, 1, 2> dg_rim(rim.mesh, Family::DG, 1, l2_piola());
  const Vector<T> flux = interpolate(dg_rim, [&](PointsIn<T, 2> x, MatrixOut<T> f) { w_dot(x, f, false); });
  const Vector<T> circulation = interpolate(dg_rim, [&](PointsIn<T, 2> x, MatrixOut<T> f) { w_dot(x, f, true); });
  EXPECT_LE((trace_matrix(rt2, dg_rim, rim) * interpolate(rt2, w) - flux).cwiseAbs().maxCoeff(), tolerance)
      << "plane: outward flux";
  EXPECT_LE((trace_matrix(n12, dg_rim, rim) * interpolate(n12, w) - circulation).cwiseAbs().maxCoeff(), tolerance)
      << "plane: tangential component, domain on the left";
}

// --- errors ---

TYPED_TEST(SpaceTraceMatrix, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 1), larger = triangle_grid<T>(4, 2);
  const DerivedMesh<T, 1, 2> skin = boundary(mesh), other = boundary(mesh), far = boundary(larger);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1), p2(mesh, Family::Lagrange, 2), rt(mesh, Family::RT, 0),
      n1(mesh, Family::N1, 0), dg(mesh, Family::DG, 0), dg_piola(mesh, Family::DG, 0, l2_piola());
  const FunctionSpace<T, 1, 2> q1(skin.mesh, Family::Lagrange, 1), q0(skin.mesh, Family::DG, 0),
      q0_piola(skin.mesh, Family::DG, 0, l2_piola()), elsewhere(other.mesh, Family::Lagrange, 1),
      q1_far(far.mesh, Family::Lagrange, 1);
  EXPECT_EQ(error_of([&] { trace_matrix(p1, elsewhere, skin); }),
            "fe: trace_matrix: the trace space is not on the mesh of `derived` (derived.mesh)");
  EXPECT_TRUE(contains(error_of([&] { trace_matrix(p1, q1_far, far); }), "source_map"));
  EXPECT_TRUE(contains(error_of([&] { trace_matrix(p2, q1, skin); }), "is not contained in Lagrange"));
  EXPECT_EQ(error_of([&] { trace_matrix(p1, q0_piola, skin); }),
            "fe: trace_matrix: the trace of Lagrange is in DG without the l2_piola map");
  EXPECT_EQ(error_of([&] { trace_matrix(dg_piola, q0, skin); }), "fe: trace_matrix: no trace of DG with the l2_piola map");
  EXPECT_EQ(error_of([&] { trace_matrix(rt, q1, skin); }),
            "fe: trace_matrix: the normal component of RT is in L2 (DG or DG_points with SpaceOptions::l2_piola), not "
            "in Lagrange");
  EXPECT_EQ(error_of([&] { trace_matrix(rt, q0, skin); }),
            "fe: trace_matrix: the normal component of RT is in L2 (DG or DG_points with SpaceOptions::l2_piola), not "
            "in DG without l2_piola");
  EXPECT_EQ(error_of([&] { trace_matrix(n1, q1, skin); }),
            "fe: trace_matrix: the tangential component of N1 on edges is in L2 (DG or DG_points with "
            "SpaceOptions::l2_piola), not in Lagrange");
  EXPECT_EQ(error_of([&] { trace_matrix(dg, q1, skin); }),
            "fe: trace_matrix: the trace of a broken or DG space is not continuous: make the Lagrange space broken");
  const Mesh<T, 3> cube = kuhn_cube<T>();
  const DerivedMesh<T, 1, 3> edges = entities<1>(cube);
  const FunctionSpace<T, 3> rt3(cube, Family::RT, 0);
  const FunctionSpace<T, 1, 3> e0(edges.mesh, Family::DG, 0, l2_piola());
  EXPECT_EQ(error_of([&] { trace_matrix(rt3, e0, edges); }),
            "fe: trace_matrix: the normal component of RT is a trace on the facets (EDim = Dim - 1) only");
}

}  // namespace
}  // namespace fe
