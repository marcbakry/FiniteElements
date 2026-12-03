// Tests of the spaces on meshes with hanging facets (module 3, phase 7): the numbers of DOFs against closed formulas,
// the rows of the cells along hanging facets, the continuity across every facet with CellValues::reinit_across, the
// interpolation of polynomials and of discrete functions, the boundary DOFs, the derivative and trace matrices, on
// curved, mixed, rotated, surface and volume meshes refined with max_level_difference 1, 2 and -1; the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/refinement.hpp"
#include "fe/space/operations.hpp"
#include "space_test_helpers.hpp"
#include "test_hanging.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::error_of;
using test::hex_grid;
using test::kuhn_cube;
using test::lift;
using test::mixed_mesh;
using test::quad_grid;
using test::rotated;
using test::scale_of;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;

template <class T>
class SpaceHanging : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceHanging, test::Scalars);

// --- meshes, options, functions ---

/// The listed cells refined, the facets of their neighbours left hanging. Shuffle, rotate or bend before: the
/// hanging facets are records of the refinement, which a mesh rebuilt from its cells loses.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> refined(const Mesh<T, Dim, SpaceDim>& mesh, const std::vector<Index>& cells, int levels = 1) {
  return refine(mesh, cells, Conformity::non_conforming, levels).mesh;
}

template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> bent(Mesh<T, Dim, SpaceDim> mesh) {
  bend(mesh);
  return mesh;
}

SpaceOptions l2_piola() {
  SpaceOptions options;
  options.l2_piola = true;
  return options;
}

SpaceOptions with_points(NodeFamily nodes, NodeFamily target) {
  SpaceOptions options;
  options.element.nodes = nodes;
  options.conversion = target;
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

/// Number of facets of the cells seen from a fine side: one cell across, through another facet.
template <class T, int Dim, int SpaceDim>
int fine_sides(const Mesh<T, Dim, SpaceDim>& mesh) {
  int count = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> facets = mesh.cell_entities(c, Dim - 1);
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
      const Span<CellEntity> across = mesh.neighbours(c, f);
      if (across.size() == 1 && mesh.cell_entities(across[0].cell, Dim - 1)[across[0].entity] != facets[f]) ++count;
    }
  }
  return count;
}

// --- continuity across the facets ---

/// Largest mismatch, relative to the size of the traces, of the global functions of a space across every facet with
/// one cell across, seen by reinit(c, f, rule) and reinit_across(c, f, rule): the values (scalar families), the normal
/// components u . m with m the normals of each side (H(div): opposite traces), the tangential components along the
/// tangents of facet f of c (H(curl)). A function missing from a side counts as zero there. Checks also that both
/// sides give the same points and weights, and opposite normals in the plane and in volumes. `hanging` receives the
/// number of fine sides checked.
template <class T, int Dim, int SpaceDim>
T across_error(const FunctionSpace<T, Dim, SpaceDim>& space, int& hanging) {
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues<T, Dim, SpaceDim> a(space), b(space);
  const bool hdiv = detail::is_hdiv(space.family());
  const bool hcurl = detail::is_hcurl(space.family());
  const T tolerance = value_tolerance<T>() * scale_of(mesh.nodes());
  T error = 0;
  hanging = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> facets = mesh.cell_entities(c, Dim - 1);
    for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
      const Span<CellEntity> across = mesh.neighbours(c, f);
      if (across.size() != 1) continue;
      if (mesh.cell_entities(across[0].cell, Dim - 1)[across[0].entity] != facets[f]) ++hanging;
      const Shape shape = reference_element<T, Dim>(mesh.cell_shape(c)).entity_shape(Dim - 1, f);
      const QuadratureRule<T, Dim - 1>& rule = quadrature<T, Dim - 1>(shape, 4);
      a.reinit(c, f, rule);
      b.reinit_across(c, f, rule);
      EXPECT_EQ(b.cell(), across[0].cell);
      EXPECT_LE((a.points() - b.points()).cwiseAbs().maxCoeff(), tolerance) << "cell " << c << " facet " << f;
      EXPECT_LE((a.weights() - b.weights()).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(a.weights()))
          << "cell " << c << " facet " << f;
      if constexpr (Dim == SpaceDim)
        EXPECT_LE((a.normals() + b.normals()).cwiseAbs().maxCoeff(), value_tolerance<T>())
            << "cell " << c << " facet " << f;
      const int n = a.num_points();
      Matrix<T> tangents;
      if (hcurl) tangents = test::facet_tangents(a, f);
      const auto traces = [&](const CellValues<T, Dim, SpaceDim>& values) {
        const auto bf = values.bf();
        if (hdiv) {
          const MatrixView<T> m = values.normals();
          Matrix<T> t(values.size(), n);
          for (int q = 0; q < n; ++q) t.col(q) = bf[q] * m.col(q);
          return t;
        }
        if (hcurl) {
          Matrix<T> t(values.size(), (Dim - 1) * n);
          for (int q = 0; q < n; ++q)
            t.middleCols((Dim - 1) * q, Dim - 1) = bf[q] * tangents.middleCols((Dim - 1) * q, Dim - 1);
          return t;
        }
        return Matrix<T>(bf.matrix());
      };
      const Matrix<T> ta = traces(a), tb = traces(b);
      const T sign = hdiv ? T(-1) : T(1);  // trace_a = sign trace_b
      const std::map<Index, int> rows_a = test::rows_of(a), rows_b = test::rows_of(b);
      std::map<Index, bool> dofs;
      for (const auto& [g, row] : rows_a) dofs[g] = true;
      for (const auto& [g, row] : rows_b) dofs[g] = true;
      const T scale = std::max(scale_of(ta), scale_of(tb));
      for (const auto& [g, unused] : dofs) {
        const auto in_a = rows_a.find(g), in_b = rows_b.find(g);
        Vector<T> difference = Vector<T>::Zero(ta.cols());
        if (in_a != rows_a.end()) difference += ta.row(in_a->second).transpose();
        if (in_b != rows_b.end()) difference -= sign * tb.row(in_b->second).transpose();
        error = std::max(error, difference.cwiseAbs().maxCoeff() / scale);
      }
    }
  }
  return error;
}

/// across_error of a space on a mesh, which must have hanging facets.
template <class T, int Dim, int SpaceDim>
void expect_continuous(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders, const std::string& where,
                       const SpaceOptions& options = {}) {
  const FunctionSpace<T, Dim, SpaceDim> space(mesh, family, orders, options);
  int hanging = 0;
  EXPECT_LE(across_error(space, hanging), value_tolerance<T>()) << where << ": " << detail::name(family) << " "
                                                                 << orders[0];
  EXPECT_GT(hanging, 0) << where;
}

// --- interpolation ---

/// The discrete function sum_j u_j psi_j of a space, as a callable of interpolate, which calls it once per cell in the
/// order of the cells; the reference points come from Mesh::project (see test_space_interpolation.cpp).
template <class T, int Dim, int SpaceDim>
class Discrete {
 public:
  Discrete(const FunctionSpace<T, Dim, SpaceDim>& space, const Vector<T>& u) : space_(&space), u_(&u), values_(space) {}

  void operator()(PointsIn<T, SpaceDim> x, MatrixOut<T> f) {
    const Mesh<T, Dim, SpaceDim>& mesh = space_->mesh();
    const Index cell = next++;
    f.setZero();
    if (cell >= mesh.num_cells() || x.cols() == 0) return;
    const Projection<T> p = mesh.project(cell, x);
    failures += p.failures;
    values_.reinit(cell, p.xi);
    f = values_of(values_, *u_);
  }

  Index next = 0;
  int failures = 0;

 private:
  const FunctionSpace<T, Dim, SpaceDim>* space_;
  const Vector<T>* u_;
  CellValues<T, Dim, SpaceDim> values_;
};

/// Interpolating the discrete function of random DOFs gives them back.
template <class T, int Dim, int SpaceDim>
void expect_reproduction(const FunctionSpace<T, Dim, SpaceDim>& space, const std::string& where) {
  SCOPED_TRACE(where);
  const Vector<T> u0 = random_vector<T>(space.num_dofs(), 7);
  Discrete<T, Dim, SpaceDim> f(space, u0);
  const Vector<T> u = interpolate(space, f);
  EXPECT_EQ(f.failures, 0);
  EXPECT_LE((u - u0).cwiseAbs().maxCoeff(), value_tolerance<T>());
}

/// On straight cells, the interpolant of a polynomial of the space is that polynomial, also on the cells along the
/// hanging facets; and interpolate_boundary writes the same values into the boundary DOFs.
template <class T, int Dim, int SpaceDim, class F>
void expect_polynomial(const FunctionSpace<T, Dim, SpaceDim>& space, F f, const std::string& where) {
  SCOPED_TRACE(where);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const Vector<T> u = interpolate(space, f);
  CellValues<T, Dim, SpaceDim> values(space);
  T error = 0, scale = 1;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 4));
    Matrix<T> expected(space.value_size(), values.num_points());
    f(Matrix<T>(values.points()), expected);
    error = std::max(error, (values_of(values, u) - expected).cwiseAbs().maxCoeff());
    scale = std::max(scale, scale_of(expected));
  }
  EXPECT_LE(error / scale, value_tolerance<T>());
  Vector<T> boundary = Vector<T>::Constant(space.num_dofs(), std::numeric_limits<T>::quiet_NaN());
  interpolate_boundary(space, f, boundary);
  for (const Index j : space.boundary_dofs()) EXPECT_NEAR(boundary(j), u(j), value_tolerance<T>() * scale) << j;
}

// --- derivative and trace matrices ---

/// Largest difference, relative to the size of the derivative, between d(sum_j a_j psi_j) from CellValues and
/// sum_i (D a)_i chi_i at the points of a rule in every cell, for random coefficients a.
template <class T, int Dim, int SpaceDim>
T derivative_error(const FunctionSpace<T, Dim, SpaceDim>& from, const FunctionSpace<T, Dim, SpaceDim>& to) {
  const Eigen::SparseMatrix<T> D = derivative_matrix(from, to);
  const Vector<T> a = random_vector<T>(from.num_dofs(), 7);
  const Vector<T> b = D * a;
  CellValues<T, Dim, SpaceDim> u(from), v(to);
  T error = 0, scale = 1;
  for (Index c = 0; c < from.mesh().num_cells(); ++c) {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(from.mesh().cell_shape(c), 4);
    u.reinit(c, rule);
    v.reinit(c, rule);
    Vector<T> local(u.size());
    for (int i = 0; i < u.size(); ++i) local(i) = a(u.dofs()[i]);
    const int n = u.num_points();
    Matrix<T> expected;
    if (detail::is_h1(from.family())) {
      const auto grad = u.grad_bf();
      expected.resize(SpaceDim, n);
      for (int q = 0; q < n; ++q) expected.col(q) = grad[q].transpose() * local;
      if (detail::is_hdiv(to.family())) {  // (du / dy, -du / dx) in the plane
        const Matrix<T> g = expected;
        expected.row(0) = g.row(1);
        expected.row(1) = -g.row(0);
      }
    } else if (detail::is_hcurl(from.family())) {
      const auto curl = u.curl_bf();
      expected.resize(curl.cols(), n);
      for (int q = 0; q < n; ++q) expected.col(q) = curl[q].transpose() * local;
    } else {
      const auto div = u.div_bf();
      expected.resize(1, n);
      for (int q = 0; q < n; ++q) expected.col(q) = div[q].transpose() * local;
    }
    scale = std::max(scale, expected.cwiseAbs().maxCoeff());
    error = std::max(error, (expected - values_of(v, b)).cwiseAbs().maxCoeff());
  }
  return error / scale;
}

template <class T, int Dim, int SpaceDim>
void expect_derivative(const Mesh<T, Dim, SpaceDim>& mesh, Family from_family, int from_order, Family to_family,
                       int to_order, const std::string& where) {
  const FunctionSpace<T, Dim, SpaceDim> from(mesh, from_family, from_order);
  const FunctionSpace<T, Dim, SpaceDim> to(mesh, to_family, to_order,
                                           detail::is_dg_family(to_family) ? l2_piola() : SpaceOptions{});
  EXPECT_LE(derivative_error(from, to), value_tolerance<T>())
      << where << ": " << detail::name(from_family) << " " << from_order << " -> " << detail::name(to_family) << " "
      << to_order;
}

/// Largest difference, relative to the size of the trace, between the trace of sum_j a_j psi_j on the boundary
/// (values, normal components out of link.cell, tangential components u - (u . n) n on faces) and sum_i (R a)_i chi_i,
/// for random coefficients a.
template <class T, int Dim, int SpaceDim>
T trace_error(const FunctionSpace<T, Dim, SpaceDim>& space, const FunctionSpace<T, Dim - 1, SpaceDim>& trace,
              const DerivedMesh<T, Dim - 1, SpaceDim>& derived) {
  constexpr int EDim = Dim - 1;
  const Eigen::SparseMatrix<T> R = trace_matrix(space, trace, derived);
  const Vector<T> a = random_vector<T>(space.num_dofs(), 7);
  const Vector<T> b = R * a;
  CellValues<T, Dim, SpaceDim> u(space);
  CellValues<T, EDim, SpaceDim> v(trace);
  const bool hdiv = detail::is_hdiv(space.family()), hcurl = detail::is_hcurl(space.family());
  T error = 0, scale = 1;
  for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
    const QuadratureRule<T, EDim>& rule = quadrature<T, EDim>(derived.mesh.cell_shape(c), 4);
    v.reinit(c, rule);
    const auto k = static_cast<std::size_t>(c);
    u.reinit(derived.link.cell[k], source_points(space.mesh(), derived, c, rule.points()));
    EXPECT_LE((u.points() - v.points()).cwiseAbs().maxCoeff(), value_tolerance<T>());
    const Matrix<T> values = values_of(u, a);
    const int n = rule.size();
    Matrix<T> expected;
    if (hdiv) {
      const Matrix<T> m = test::outward_conormals(u, derived.link.entity[k]);
      expected = (values.array() * m.array()).colwise().sum();
    } else if (hcurl) {
      expected.resize(SpaceDim, n);
      if constexpr (SpaceDim == 3 && EDim == 2) {
        for (int q = 0; q < n; ++q) {
          const Jacobian<T, SpaceDim, EDim>& t = v.jacobians()[static_cast<std::size_t>(q)];
          const Eigen::Matrix<T, 3, 1> normal = t.col(0).cross(t.col(1)).normalized();
          expected.col(q) = values.col(q) - values.col(q).dot(normal) * normal;
        }
      }
    } else {
      expected = values;
    }
    scale = std::max(scale, expected.cwiseAbs().maxCoeff());
    error = std::max(error, (expected - values_of(v, b)).cwiseAbs().maxCoeff());
  }
  return error / scale;
}

template <class T, int Dim, int SpaceDim>
void expect_trace(const Mesh<T, Dim, SpaceDim>& mesh, const DerivedMesh<T, Dim - 1, SpaceDim>& derived, Family from,
                  int from_order, Family to, int to_order, const SpaceOptions& to_options, const std::string& where) {
  const FunctionSpace<T, Dim, SpaceDim> space(mesh, from, from_order);
  const FunctionSpace<T, Dim - 1, SpaceDim> trace(derived.mesh, to, to_order, to_options);
  EXPECT_LE(trace_error(space, trace, derived), value_tolerance<T>())
      << where << ": " << detail::name(from) << " " << from_order << " -> " << detail::name(to) << " " << to_order;
}

// --- numbering ---

TYPED_TEST(SpaceHanging, Counts) {
  using T = TypeParam;
  // Square 0 of [0, 2] x [0, 1] refined: 11 vertices, 1 hanging (1, 0.5); 16 edges, 2 hanging; 5 cells.
  const Mesh<T, 2> squares = refined(quad_grid<T>(2, 1), {0});
  for (int p = 1; p <= 3; ++p)
    EXPECT_EQ(FunctionSpace(squares, Family::Lagrange, p).num_dofs(), 10 + 14 * (p - 1) + 5 * (p - 1) * (p - 1)) << p;
  EXPECT_EQ(FunctionSpace(squares, Family::Serendipity, 3).num_dofs(), 10 + 2 * 14);
  EXPECT_EQ(FunctionSpace(squares, Family::RT, 0).num_dofs(), 14);
  EXPECT_EQ(FunctionSpace(squares, Family::RT, 1).num_dofs(), 2 * 14 + 4 * 5);
  EXPECT_EQ(FunctionSpace(squares, Family::N1, 0).num_dofs(), 14);
  // Triangle 0 of a 2 x 2 grid refined: 12 vertices, 2 hanging; 24 edges, 4 hanging; 11 cells.
  const Mesh<T, 2> triangles = refined(triangle_grid<T>(2, 2), {0});
  EXPECT_EQ(FunctionSpace(triangles, Family::Lagrange, 1).num_dofs(), 10);
  EXPECT_EQ(FunctionSpace(triangles, Family::Lagrange, 3).num_dofs(), 10 + 2 * 20 + 11);
  EXPECT_EQ(FunctionSpace(triangles, Family::RT, 0).num_dofs(), 20);
  // Cube 0 of a 2 x 2 x 2 grid refined: 46 vertices, 12 hanging (9 edge midpoints, 3 face centres); 105 edges, 30
  // hanging; 69 faces, 12 hanging; 15 cells.
  const Mesh<T, 3> cubes = refined(hex_grid<T>(2), {0});
  EXPECT_EQ(FunctionSpace(cubes, Family::Lagrange, 1).num_dofs(), 34);
  EXPECT_EQ(FunctionSpace(cubes, Family::Lagrange, 2).num_dofs(), 34 + 75 + 57 + 15);
  EXPECT_EQ(FunctionSpace(cubes, Family::RT, 0).num_dofs(), 57);
  EXPECT_EQ(FunctionSpace(cubes, Family::N1, 0).num_dofs(), 75);
  // Tetrahedron 0 of the Kuhn cube refined: 14 vertices, 5 hanging; 43 edges, 16 hanging; 40 faces, 8 hanging; 13 cells.
  const Mesh<T, 3> tetrahedra = refined(kuhn_cube<T>(), {0});
  EXPECT_EQ(FunctionSpace(tetrahedra, Family::Lagrange, 1).num_dofs(), 9);
  EXPECT_EQ(FunctionSpace(tetrahedra, Family::Lagrange, 3).num_dofs(), 9 + 2 * 27 + 32);
  EXPECT_EQ(FunctionSpace(tetrahedra, Family::RT, 0).num_dofs(), 32);
  EXPECT_EQ(FunctionSpace(tetrahedra, Family::N1, 0).num_dofs(), 27);
  // Discontinuous spaces: nothing hangs.
  EXPECT_EQ(FunctionSpace(cubes, Family::DG, 1).num_dofs(), 15 * 8);
}

TYPED_TEST(SpaceHanging, RowsOfTheFineCells) {
  using T = TypeParam;
  const Mesh<T, 2> squares = refined(quad_grid<T>(2, 1), {0});
  const FunctionSpace q2(squares, Family::Lagrange, 2);
  // The hanging vertex (1, 0.5) and the fine edges on x = 1 own no DOF.
  Index middle = -1;
  for (Index v = 0; v < squares.num_vertices(); ++v) {
    const auto x = squares.nodes().col(squares.vertex_node(v));
    if (std::abs(x(0) - T(1)) < T(1e-6) && std::abs(x(1) - T(0.5)) < T(1e-6)) middle = v;
  }
  ASSERT_GE(middle, 0);
  EXPECT_EQ(q2.entity_dofs(0, middle).size, 0);
  int fine_edges = 0;
  for (Index e = 0; e < squares.num_entities(1); ++e)
    if (q2.entity_dofs(1, e).size == 0) ++fine_edges;
  EXPECT_EQ(fine_edges, 2);
  // A fine cell along x = 1: its 7 own DOFs, then the far end of the coarse edge and the coarse edge, increasing (the
  // coarse vertex function vanishes at the hanging vertex, the middle of the coarse edge, but not on the fine edge).
  CellValues<T, 2> values(q2);
  const Span<Index> coarse = q2.cell_dofs(4);  // the square [1, 2] x [0, 1]
  int along = 0;
  for (Index c = 0; c < squares.num_cells(); ++c) {
    const Span<Index> dofs = q2.cell_dofs(c);
    std::vector<Index> sorted(dofs.begin(), dofs.end());
    std::sort(sorted.begin(), sorted.end());
    EXPECT_TRUE(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end()) << "cell " << c;
    EXPECT_EQ(dofs.size(), 9) << "cell " << c;
    values.reinit(c, quadrature<T, 2>(Shape::quadrangle, 2));
    EXPECT_EQ(values.size(), 9);
    bool fine = false;
    for (int f = 0; f < 4; ++f) {
      const Span<CellEntity> across = squares.neighbours(c, f);
      fine = fine || (across.size() == 1 && across[0].cell == 4);
    }
    if (!fine) continue;
    ++along;
    EXPECT_LT(dofs[7], dofs[8]) << "cell " << c;
    for (int i = 7; i < 9; ++i)
      EXPECT_NE(std::find(coarse.begin(), coarse.end(), dofs[i]), coarse.end()) << "cell " << c << " row " << i;
  }
  EXPECT_EQ(along, 2);
  EXPECT_EQ(fine_sides(squares), 2);
  // Partition of unity on every cell.
  const Vector<T> ones = Vector<T>::Ones(q2.num_dofs());
  for (Index c = 0; c < squares.num_cells(); ++c) {
    values.reinit(c, quadrature<T, 2>(Shape::quadrangle, 3));
    EXPECT_LE((values_of(values, ones).array() - T(1)).abs().maxCoeff(), value_tolerance<T>()) << "cell " << c;
  }
  // The DOF points: one per DOF.
  const PointMatrix<T, 2> points = q2.dof_points();
  EXPECT_EQ(points.cols(), q2.num_dofs());
  EXPECT_TRUE(points.allFinite());
}

// --- continuity ---

TYPED_TEST(SpaceHanging, ContinuityPlane) {
  using T = TypeParam;
  // Quadrangles 1 and 3 next to the triangles, and triangle 8, refined: hanging edges between quadrangles, between a
  // quadrangle and a triangle and between triangles.
  const Mesh<T, 2> curved = refined(shuffled(bent(mixed_mesh<T>(2)), 3), {1, 3, 8});
  const Mesh<T, 2> turned_quads = refined(rotated(quad_grid<T>(3, 2), 5), {0, 4});
  const Mesh<T, 2> turned_triangles = refined(rotated(triangle_grid<T>(3, 2), 4), {0, 7});
  // Depth 2: a child refined again with no limit, and with a limit of 2.
  const Mesh<T, 2> deep = refined(refined(quad_grid<T>(2, 1), {0}), {1}, -1);
  const Mesh<T, 2> deep_triangles = refined(refined(triangle_grid<T>(2, 2), {0}), {0}, 2);
  ASSERT_EQ(test::max_depth(deep), 2);
  ASSERT_EQ(test::max_depth(deep_triangles), 2);
  for (const Mesh<T, 2>* mesh : {&curved, &turned_quads, &turned_triangles, &deep, &deep_triangles}) {
    const std::string where = mesh == &curved             ? "curved mixed"
                              : mesh == &turned_quads     ? "rotated quadrangles"
                              : mesh == &turned_triangles ? "rotated triangles"
                              : mesh == &deep             ? "depth 2"
                                                          : "triangles at depth 2";
    for (int p = 1; p <= 4; ++p) expect_continuous(*mesh, Family::Lagrange, p, where);
    expect_continuous(*mesh, Family::Serendipity, 3, where);
    expect_continuous(*mesh, Family::RT, 0, where);
    expect_continuous(*mesh, Family::RT, 2, where);
    expect_continuous(*mesh, Family::RT_points, 1, where);
    expect_continuous(*mesh, Family::BDM, 2, where);
    expect_continuous(*mesh, Family::BDM_points, 2, where);
    expect_continuous(*mesh, Family::N1, 0, where);
    expect_continuous(*mesh, Family::N1, 2, where);
    expect_continuous(*mesh, Family::N1_points, 1, where);
    expect_continuous(*mesh, Family::N2, 2, where);
    expect_continuous(*mesh, Family::N2_points, 2, where);
  }
  // Conversion mode: the edges in the target points, hanging ones included.
  expect_continuous(curved, Family::Lagrange, 4, "curved mixed, conversion",
                    with_points(NodeFamily::gauss_lobatto, NodeFamily::equispaced));
  expect_continuous(curved, Family::RT_points, 2, "curved mixed, conversion",
                    with_points(NodeFamily::gauss, NodeFamily::equispaced_open));
  expect_continuous(curved, Family::N1_points, 2, "curved mixed, conversion",
                    with_points(NodeFamily::gauss, NodeFamily::gauss));
}

TYPED_TEST(SpaceHanging, ContinuitySurface) {
  using T = TypeParam;
  // A bent mixed surface, and the closed boundary of refined cubes, whose hanging edges follow the hanging faces.
  const Mesh<T, 2, 3> curved = refined(shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4), {1, 3, 8});
  const DerivedMesh<T, 2, 3> skin = boundary(refined(bent(hex_grid<T>(2)), {0}));
  for (const Mesh<T, 2, 3>* mesh : {&curved, &skin.mesh}) {
    const std::string where = mesh == &curved ? "curved surface" : "boundary of refined cubes";
    expect_continuous(*mesh, Family::Lagrange, 1, where);
    expect_continuous(*mesh, Family::Lagrange, 3, where);
    expect_continuous(*mesh, Family::RT, 0, where);
    expect_continuous(*mesh, Family::RT, 1, where);
    expect_continuous(*mesh, Family::BDM, 1, where);
    expect_continuous(*mesh, Family::N1, 0, where);
    expect_continuous(*mesh, Family::N1, 1, where);
    expect_continuous(*mesh, Family::N2, 1, where);
  }
}

TYPED_TEST(SpaceHanging, ContinuityVolume) {
  using T = TypeParam;
  const Mesh<T, 3> hexahedra = refined(shuffled(bent(hex_grid<T>(2, 2)), 10), {0});
  const Mesh<T, 3> turned_hexahedra = refined(rotated(hex_grid<T>(2), 6), {0, 7});
  const Mesh<T, 3> tetrahedra = refined(shuffled(bent(kuhn_cube<T>()), 9), {0});
  const Mesh<T, 3> turned_tetrahedra = refined(rotated(kuhn_cube<T>(), 7), {0, 3});
  const Mesh<T, 3> deep = refined(refined(hex_grid<T>(2), {0}), {7}, 2);
  ASSERT_EQ(test::max_depth(deep), 2);
  for (const Mesh<T, 3>* mesh : {&hexahedra, &turned_hexahedra, &tetrahedra, &turned_tetrahedra, &deep}) {
    const std::string where = mesh == &hexahedra           ? "curved hexahedra"
                              : mesh == &turned_hexahedra  ? "rotated hexahedra"
                              : mesh == &tetrahedra        ? "tetrahedra"
                              : mesh == &turned_tetrahedra ? "rotated tetrahedra"
                                                           : "hexahedra at depth 2";
    expect_continuous(*mesh, Family::Lagrange, 1, where);
    expect_continuous(*mesh, Family::Lagrange, 3, where);
    expect_continuous(*mesh, Family::RT, 0, where);
    expect_continuous(*mesh, Family::RT, 1, where);
    expect_continuous(*mesh, Family::BDM, 1, where);
    expect_continuous(*mesh, Family::N1, 0, where);
    expect_continuous(*mesh, Family::N1, 1, where);
    expect_continuous(*mesh, Family::N1_points, 1, where);
    expect_continuous(*mesh, Family::N2, 1, where);
  }
  // Dense blocks with closure corrections on the hanging faces: serendipity 5 on rotated hexahedra, N2_points 2 on
  // rotated tetrahedra.
  expect_continuous(turned_hexahedra, Family::Serendipity, 5, "rotated hexahedra");
  expect_continuous(turned_tetrahedra, Family::N2_points, 2, "rotated tetrahedra");
  expect_continuous(turned_tetrahedra, Family::Lagrange, 4, "rotated tetrahedra");
}

TYPED_TEST(SpaceHanging, ReinitAcrossConformingFacets) {
  using T = TypeParam;
  // Without hanging facets, reinit_across is the facet reinit of the cell across.
  const Mesh<T, 2> mesh = shuffled(bent(mixed_mesh<T>(2)), 3);
  const FunctionSpace p2(mesh, Family::Lagrange, 2);
  CellValues<T, 2> a(p2), b(p2), c(p2);
  int facets = 0;
  for (Index k = 0; k < mesh.num_cells(); ++k)
    for (int f = 0; f < static_cast<int>(mesh.cell_entities(k, 1).size()); ++f) {
      const Span<CellEntity> across = mesh.neighbours(k, f);
      if (across.size() != 1) continue;
      const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 3);
      a.reinit(k, f, rule);
      b.reinit_across(k, f, rule);
      c.reinit(across[0].cell, across[0].entity, rule);
      EXPECT_EQ(b.cell(), across[0].cell);
      EXPECT_LE((a.points() - b.points()).cwiseAbs().maxCoeff(), value_tolerance<T>());
      EXPECT_LE((a.weights() - b.weights()).cwiseAbs().maxCoeff(), value_tolerance<T>());
      EXPECT_LE((a.normals() + b.normals()).cwiseAbs().maxCoeff(), value_tolerance<T>());
      EXPECT_EQ(Matrix<T>(b.bf().matrix()), Matrix<T>(c.bf().matrix()));
      ++facets;
    }
  EXPECT_GT(facets, 0);
  int hanging = 0;
  EXPECT_LE(across_error(p2, hanging), value_tolerance<T>());
  EXPECT_EQ(hanging, 0);
  // Arbitrary points: the same as the rule's points.
  const Mesh<T, 2> squares = refined(quad_grid<T>(2, 1), {0});
  const FunctionSpace q3(squares, Family::Lagrange, 3);
  CellValues<T, 2> d(q3), e(q3);
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 5);
  for (Index k = 0; k < squares.num_cells(); ++k)
    for (int f = 0; f < 4; ++f) {
      if (squares.neighbours(k, f).size() != 1) continue;
      d.reinit_across(k, f, rule);
      e.reinit_across(k, f, PointMatrix<T, 1>(rule.points()));
      EXPECT_EQ(d.cell(), e.cell());
      EXPECT_LE((Matrix<T>(d.bf().matrix()) - Matrix<T>(e.bf().matrix())).cwiseAbs().maxCoeff(),
                value_tolerance<T>());
      EXPECT_LE((d.points() - e.points()).cwiseAbs().maxCoeff(), value_tolerance<T>());
    }
}

// --- interpolation ---

TYPED_TEST(SpaceHanging, Interpolation) {
  using T = TypeParam;
  const auto cubic = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q);
      f(0, q) = X * X * X - T(2) * X * Y * Y + Y + T(1);
    }
  };
  const auto linear_field = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q);
      f(0, q) = T(2) * X + Y - T(1);
      f(1, q) = X - T(3) * Y + T(2);
    }
  };
  const auto quadratic_field = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q);
      f(0, q) = X * X - X * Y + T(1);
      f(1, q) = T(2) * X * Y + Y * Y - X;
    }
  };
  const Mesh<T, 2> turned_quads = refined(rotated(quad_grid<T>(3, 2), 5), {0, 4});
  const Mesh<T, 2> turned_triangles = refined(rotated(triangle_grid<T>(3, 2), 4), {0, 7});
  const Mesh<T, 2> deep = refined(refined(quad_grid<T>(2, 1), {0}), {1}, -1);
  for (const Mesh<T, 2>* mesh : {&turned_quads, &turned_triangles, &deep}) {
    const std::string where = mesh == &turned_quads ? "rotated quadrangles" : mesh == &turned_triangles
                                                                                  ? "rotated triangles"
                                                                                  : "depth 2";
    expect_polynomial(FunctionSpace(*mesh, Family::Lagrange, 3), cubic, where + ": Lagrange 3");
    expect_polynomial(FunctionSpace(*mesh, Family::Serendipity, 3), cubic, where + ": serendipity 3");
    expect_polynomial(FunctionSpace(*mesh, Family::RT, 1), linear_field, where + ": RT 1");
    expect_polynomial(FunctionSpace(*mesh, Family::N1, 1), linear_field, where + ": N1 1");
    expect_polynomial(FunctionSpace(*mesh, Family::BDM, 2), quadratic_field, where + ": BDM 2");
    expect_polynomial(FunctionSpace(*mesh, Family::N2_points, 2), quadratic_field, where + ": N2_points 2");
  }

  const auto quadratic_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X - T(2) * Y * Z + Z + T(1);
    }
  };
  const auto quintic_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X * X * X * X - X * Y * Y * Z * Z + Z * Z * Z - T(2) * Y;
    }
  };
  const auto linear_field_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = T(2) * X + Y - Z;
      f(1, q) = X - T(3) * Y + T(2);
      f(2, q) = Z + X + T(1);
    }
  };
  const Mesh<T, 3> turned_hexahedra = refined(rotated(hex_grid<T>(2), 6), {0, 7});
  const Mesh<T, 3> turned_tetrahedra = refined(rotated(kuhn_cube<T>(), 7), {0, 3});
  for (const Mesh<T, 3>* mesh : {&turned_hexahedra, &turned_tetrahedra}) {
    const std::string where = mesh == &turned_hexahedra ? "rotated hexahedra" : "rotated tetrahedra";
    expect_polynomial(FunctionSpace(*mesh, Family::Lagrange, 2), quadratic_3d, where + ": Lagrange 2");
    expect_polynomial(FunctionSpace(*mesh, Family::RT, 1), linear_field_3d, where + ": RT 1");
    expect_polynomial(FunctionSpace(*mesh, Family::N1, 1), linear_field_3d, where + ": N1 1");
  }
  expect_polynomial(FunctionSpace(turned_hexahedra, Family::Serendipity, 5), quintic_3d,
                    "rotated hexahedra: serendipity 5");

  // Discrete functions on curved meshes.
  const Mesh<T, 2> curved = refined(shuffled(bent(mixed_mesh<T>(2)), 3), {1, 3, 8});
  expect_reproduction(FunctionSpace(curved, Family::Lagrange, 3), "curved mixed: Lagrange 3");
  expect_reproduction(FunctionSpace(curved, Family::RT, 1), "curved mixed: RT 1");
  expect_reproduction(FunctionSpace(curved, Family::N1, 1), "curved mixed: N1 1");
  expect_reproduction(FunctionSpace(curved, Family::Lagrange, 3, with_points(NodeFamily::gauss_lobatto,
                                                                             NodeFamily::equispaced)),
                      "curved mixed: Lagrange 3, conversion");
  const Mesh<T, 3> hexahedra = refined(shuffled(bent(hex_grid<T>(2, 2)), 10), {0});
  expect_reproduction(FunctionSpace(hexahedra, Family::Lagrange, 2), "curved hexahedra: Lagrange 2");
  expect_reproduction(FunctionSpace(hexahedra, Family::N1, 1), "curved hexahedra: N1 1");
}

TYPED_TEST(SpaceHanging, BoundaryOfVolumes) {
  using T = TypeParam;
  // The fine faces of cube 0 on z = 0 get colour 1, the other boundary faces colour 2. The hanging edges on x = 1 and
  // on y = 1 at z = 0 are on faces of colour 1, and the coarse edges they lie on are not: their DOFs must be set
  // from those coarse edges.
  Mesh<T, 3> cubes = refined(hex_grid<T>(2), {0});
  ASSERT_EQ(cubes.colors(2).size(), cubes.num_entities(2));
  for (Index f = 0; f < cubes.num_entities(2); ++f) {
    const Span<CellEntity> cells = cubes.entity_cells(2, f);
    if (cells.size() != 1) continue;
    const ReferenceElement<T, 3>& reference = reference_element<T, 3>(cubes.cell_shape(cells[0].cell));
    const AffineMap<T, 3, 2>& map = reference.template entity_map<2>(cells[0].entity);
    const Eigen::Matrix<T, 3, 1> xi = map.origin + map.jacobian * Eigen::Matrix<T, 2, 1>(T(0.5), T(0.5));
    const Matrix<T> x = cubes.map(cells[0].cell, PointMatrix<T, 3>(xi));
    cubes.colors(2)(f) = std::abs(x(2, 0)) < T(1e-6) && x(0, 0) < T(1) && x(1, 0) < T(1) ? 1 : 2;
  }
  const auto quadratic = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) f(0, q) = x(0, q) * x(0, q) - x(1, q) * x(2, q) + T(2) * x(1, q);
  };
  const FunctionSpace q2(cubes, Family::Lagrange, 2);
  const Vector<T> full = interpolate(q2, quadratic);
  const std::vector<Index> dofs = q2.boundary_dofs({1});
  Vector<T> u = Vector<T>::Constant(q2.num_dofs(), std::numeric_limits<T>::quiet_NaN());
  interpolate_boundary(q2, quadratic, u, {1});
  int set = 0;
  for (Index j = 0; j < u.size(); ++j) set += std::isnan(u(j)) ? 0 : 1;
  EXPECT_EQ(set, static_cast<int>(dofs.size()));
  for (const Index j : dofs) EXPECT_NEAR(u(j), full(j), value_tolerance<T>() * T(10)) << j;
  // The 5 x 5 nodes of the fine faces of colour 1 but the 6 that hang on x = 1 and y = 1, and the midpoints of the 2
  // coarse edges there.
  EXPECT_EQ(dofs.size(), 5u * 5u - 6u + 2u);
}

// --- derivative and trace matrices ---

TYPED_TEST(SpaceHanging, DerivativeMatrix) {
  using T = TypeParam;
  const Mesh<T, 2> curved = refined(shuffled(bent(mixed_mesh<T>(2)), 3), {1, 3, 8});
  const Mesh<T, 2> deep = refined(refined(quad_grid<T>(2, 1), {0}), {1}, -1);
  for (const Mesh<T, 2>* mesh : {&curved, &deep}) {
    const std::string where = mesh == &curved ? "curved mixed" : "depth 2";
    expect_derivative(*mesh, Family::Lagrange, 1, Family::N1, 0, where);
    expect_derivative(*mesh, Family::Lagrange, 3, Family::N1, 2, where);
    expect_derivative(*mesh, Family::Lagrange, 2, Family::RT, 1, where);
    expect_derivative(*mesh, Family::N1, 1, Family::DG, 1, where);
    expect_derivative(*mesh, Family::RT, 1, Family::DG, 1, where);
    expect_derivative(*mesh, Family::BDM, 2, Family::DG, 1, where);
  }
  const Mesh<T, 3> hexahedra = refined(shuffled(bent(hex_grid<T>(2, 2)), 10), {0});
  const Mesh<T, 3> turned_tetrahedra = refined(rotated(kuhn_cube<T>(), 7), {0, 3});
  for (const Mesh<T, 3>* mesh : {&hexahedra, &turned_tetrahedra}) {
    const std::string where = mesh == &hexahedra ? "curved hexahedra" : "rotated tetrahedra";
    expect_derivative(*mesh, Family::Lagrange, 2, Family::N1, 1, where);
    expect_derivative(*mesh, Family::N1, 1, Family::RT, 1, where);
    expect_derivative(*mesh, Family::N2, 2, Family::BDM, 1, where);
    expect_derivative(*mesh, Family::RT, 1, Family::DG, 1, where);
  }
  const DerivedMesh<T, 2, 3> skin = boundary(refined(bent(hex_grid<T>(2)), {0}));
  expect_derivative(skin.mesh, Family::Lagrange, 2, Family::N1, 1, "boundary of refined cubes");
  expect_derivative(skin.mesh, Family::RT, 1, Family::DG, 1, "boundary of refined cubes");
}

TYPED_TEST(SpaceHanging, TraceMatrix) {
  using T = TypeParam;
  const Mesh<T, 2> curved = refined(shuffled(bent(mixed_mesh<T>(2)), 3), {1, 3, 8});
  const DerivedMesh<T, 1, 2> rim = boundary(curved);
  expect_trace(curved, rim, Family::Lagrange, 3, Family::Lagrange, 3, {}, "curved mixed");
  expect_trace(curved, rim, Family::RT, 1, Family::DG, 1, l2_piola(), "curved mixed");
  // The boundary of refined cubes and tetrahedra has hanging edges: the trace space is constrained too.
  const Mesh<T, 3> hexahedra = refined(bent(hex_grid<T>(2, 2)), {0});
  const Mesh<T, 3> turned_tetrahedra = refined(rotated(kuhn_cube<T>(), 7), {0, 3});
  for (const Mesh<T, 3>* mesh : {&hexahedra, &turned_tetrahedra}) {
    const std::string where = mesh == &hexahedra ? "curved hexahedra" : "rotated tetrahedra";
    const DerivedMesh<T, 2, 3> skin = boundary(*mesh);
    ASSERT_GT(fine_sides(skin.mesh), 0) << where;
    expect_trace(*mesh, skin, Family::Lagrange, 2, Family::Lagrange, 2, {}, where);
    expect_trace(*mesh, skin, Family::Lagrange, 1, Family::Lagrange, 2, {}, where);
    expect_trace(*mesh, skin, Family::N1, 1, Family::N1, 1, {}, where);
    expect_trace(*mesh, skin, Family::RT, 1, Family::DG, 1, l2_piola(), where);
  }
}

// --- errors ---

TYPED_TEST(SpaceHanging, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> squares = refined(quad_grid<T>(2, 1), {0});
  const FunctionSpace q1(squares, Family::Lagrange, 1);
  CellValues<T, 2> values(q1);
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 2);
  // The coarse square 4 sees two cells across its edge on x = 1; its other edges are on the boundary.
  int coarse_side = 0, outside = 0;
  for (int f = 0; f < 4; ++f) {
    const std::string error = error_of([&] { values.reinit_across(4, f, rule); });
    coarse_side += contains(error, "cells across") ? 1 : 0;
    outside += contains(error, "boundary") ? 1 : 0;
  }
  EXPECT_EQ(coarse_side, 1);
  EXPECT_EQ(outside, 3);
  EXPECT_TRUE(contains(error_of([&] { values.reinit_across(0, 4, rule); }), "no facet"));
  EXPECT_TRUE(contains(error_of([&] { values.reinit_across(5, 0, rule); }), "cell"));

  // Different traces across a hanging edge: Gauss-Lobatto points of order 3 on the quadrangles, standard points on the
  // triangles, the quadrangles next to the triangles refined (no conforming edge between the shapes is left).
  SpaceOptions lobatto;
  lobatto.element.nodes = NodeFamily::gauss_lobatto;
  const Mesh<T, 2> mixed = refined(mixed_mesh<T>(1), {1, 3});
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 3, lobatto); }), "different traces"));
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 2, lobatto); }), "");

  // Anisotropic orders across a hanging edge: the second square has its axes turned.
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
  const Mesh<T, 2> turned_refined = refined(turned, {0});
  EXPECT_NO_THROW((FunctionSpace<T, 2>(turned_refined, Family::Lagrange, 2)));
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(turned_refined, Family::Lagrange, Orders{2, 3}); }),
                       "different traces"));

  // Anisotropic orders in exchanged directions on a hanging face: the second cube has its y and z axes exchanged,
  // (x, y, z) = (1 + xi, 1 - zeta, eta). Node x + 3 y + 6 z at (x, y, z).
  const PointMatrix<T, 3> V = reference_element<T, 3>(Shape::hexahedron).vertices();
  PointMatrix<T, 3> cube_nodes(3, 12);
  for (int k = 0; k < 12; ++k) cube_nodes.col(k) << T(k % 3), T((k / 3) % 2), T(k / 6);
  const auto node = [](T x, T y, T z) { return Index(std::lround(x) + 3 * std::lround(y) + 6 * std::lround(z)); };
  IndexMatrix cube_cells(8, 2);
  for (int k = 0; k < 8; ++k) {
    cube_cells(k, 0) = node(V(0, k), V(1, k), V(2, k));
    cube_cells(k, 1) = node(T(1) + V(0, k), T(1) - V(2, k), V(1, k));
  }
  Mesh<T, 3> two(std::move(cube_nodes));
  two.add_cells({Family::Lagrange, Shape::hexahedron, 1, {}}, cube_cells);
  ASSERT_EQ(two.num_entities(2), 11);  // the two cubes share a face
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 3>(two, Family::Lagrange, Orders{1, 2, 3}); }), "fe: "));
  const Mesh<T, 3> two_refined = refined(two, {0});
  EXPECT_NO_THROW((FunctionSpace<T, 3>(two_refined, Family::Lagrange, Orders{1, 2, 2})));
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 3>(two_refined, Family::Lagrange, Orders{1, 2, 3}); }),
                       "exchanged directions"));
}

}  // namespace
}  // namespace fe
