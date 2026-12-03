// Tests of constrain_trace (module 4, phase 3): the values of the constraints against interpolate_boundary of module 3
// for every family with a trace, on curved, mixed, rotated, non-conforming, surface and wire meshes; the scalar flux of
// H(div) spaces against the fields g n; a patch test; an interior wall in a system of three blocks; the flux through a
// curved side, exact with the normals of the mesh; a mixed Poisson problem with flux conditions, which converges at
// the expected rates; RWG functions on an open plate; the errors and warnings.

#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "constraints_test_helpers.hpp"
#include "fe/constraints/space_constraints.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/reference/warning.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::contains;
using test::error_of;

template <class T>
class ConstraintsTrace : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsTrace, test::Scalars);

// --- meshes and functions ---

/// Centre of facet f of a mesh: the mean of its vertices.
template <class T, int Dim, int SpaceDim>
Eigen::Matrix<T, SpaceDim, 1> facet_centre(const Mesh<T, Dim, SpaceDim>& mesh, Index f) {
  const Span<Index> vertices = mesh.entity_vertices(Dim - 1, f);
  Eigen::Matrix<T, SpaceDim, 1> centre = Eigen::Matrix<T, SpaceDim, 1>::Zero();
  for (Index k = 0; k < vertices.size(); ++k) centre += mesh.nodes().col(vertices[k]);
  return centre / T(vertices.size());
}

/// Colours the facets on the sides of the box [0, size(0)] x ... (the first Dim coordinates): 1 + 2a on the side
/// x_a = 0, 2 + 2a on the side x_a = size(a). With wall > 0, the interior facets on the plane x_0 = wall_x get the
/// colour `wall`. The other facets keep fe::no_color.
template <class T, int Dim, int SpaceDim>
void colour_box(Mesh<T, Dim, SpaceDim>& mesh, const std::array<T, Dim>& size, int wall = 0, T wall_x = 0) {
  const T eps = T(1e-3);
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(Dim - 1);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const Eigen::Matrix<T, SpaceDim, 1> centre = facet_centre(mesh, f);
    for (int a = 0; a < Dim; ++a) {
      if (std::abs(centre(a)) < eps) colors(f) = 1 + 2 * a;
      if (std::abs(centre(a) - size[static_cast<std::size_t>(a)]) < eps) colors(f) = 2 + 2 * a;
    }
    if (wall > 0 && std::abs(centre(0) - wall_x) < eps && mesh.entity_cells(Dim - 1, f).size() > 1) colors(f) = wall;
  }
}

/// Outward normal of the side of colour `color` of colour_box: -e_a for 1 + 2a, +e_a for 2 + 2a.
template <class T, int SpaceDim>
Eigen::Matrix<T, SpaceDim, 1> side_normal(int color) {
  Eigen::Matrix<T, SpaceDim, 1> n = Eigen::Matrix<T, SpaceDim, 1>::Zero();
  n((color - 1) / 2) = color % 2 == 1 ? T(-1) : T(1);
  return n;
}

/// A smooth function with as many components as `values` has rows: component k at x is
/// sin(0.3 (k + 1) + sum_a (0.7 + 0.2 a + 0.1 k) x_a). With one row, a scalar function or the flux of an H(div) space.
template <class T, int SpaceDim>
void smooth(PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
  for (Eigen::Index q = 0; q < x.cols(); ++q)
    for (Eigen::Index k = 0; k < values.rows(); ++k) {
      T s = T(0.3) * T(k + 1);
      for (int a = 0; a < SpaceDim; ++a) s += (T(0.7) + T(0.2) * T(a) + T(0.1) * T(k)) * x(a, q);
      values(k, q) = std::sin(s);
    }
}

/// The field g n of the flux g = smooth through the side of colour `color` of colour_box: interpolate_boundary of
/// module 3 gives with it the DOFs that the flux gives on that side, since the normals of a straight side are exact.
template <class T, int SpaceDim>
auto field_of_flux(int color) {
  return [color](PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
    Matrix<T> g(1, x.cols());
    smooth<T, SpaceDim>(x, g);
    const Eigen::Matrix<T, SpaceDim, 1> n = side_normal<T, SpaceDim>(color);
    for (Eigen::Index q = 0; q < x.cols(); ++q) values.col(q) = g(0, q) * n;
  };
}

/// The flux of a vector field through the side of colour `color` of colour_box.
template <class T, int SpaceDim, class Field>
auto flux_of(const Field& field, int color) {
  return [&field, color](PointsIn<T, SpaceDim> x, MatrixOut<T> g) {
    Matrix<T> v(SpaceDim, x.cols());
    field(x, v);
    g = side_normal<T, SpaceDim>(color).transpose() * v;
  };
}

// --- checks ---

/// The constrained unknowns of closed constraints made of Dirichlet lines, with their values.
template <class T>
std::map<Index, T> constrained_values(const AffineConstraints<T>& constraints) {
  const Matrix<T> g = expand(constraints, Matrix<T>::Zero(static_cast<Index>(constraints.free_dofs().size()), 1));
  std::map<Index, T> out;
  for (Index i = 0; i < constraints.num_dofs(); ++i)
    if (constraints.is_constrained(i)) out.emplace(i, g(i, 0));
  return out;
}

/// Expects the closed constraints to hold expected(j) on unknown first + j for each j of `dofs`, and nothing else.
template <class T>
void expect_constrained(const AffineConstraints<T>& constraints, const std::vector<Index>& dofs, Index first,
                        const Vector<T>& expected, T tol) {
  const std::map<Index, T> values = constrained_values(constraints);
  ASSERT_EQ(values.size(), dofs.size());
  const T scale = test::scale_of(expected);
  for (const Index j : dofs) {
    const auto found = values.find(first + j);
    ASSERT_NE(found, values.end()) << "unknown " << first + j;
    EXPECT_NEAR(found->second, expected(j), tol * scale) << "DOF " << j;
  }
}

/// constrain_trace of smooth on `colors`, the space starting at unknown 3 of a larger system, against
/// interpolate_boundary of module 3.
template <class T, int Dim, int SpaceDim>
void check_values(const FunctionSpace<T, Dim, SpaceDim>& space, const std::vector<int>& colors) {
  const Index first = 3;
  AffineConstraints<T> constraints(first + space.num_dofs() + 2);
  constrain_trace(constraints, space, smooth<T, SpaceDim>, colors, first);
  constraints.close();
  Vector<T> expected = Vector<T>::Zero(space.num_dofs());
  interpolate_boundary(space, smooth<T, SpaceDim>, expected, colors);
  const std::vector<Index> dofs = space.boundary_dofs(colors);
  EXPECT_FALSE(dofs.empty());
  expect_constrained(constraints, dofs, first, expected, test::tolerance<T>(10));
}

/// constrain_trace of an H(div) space with the flux smooth through each side of `sides`, one call per side (the normal
/// changes from side to side), against interpolate_boundary of the fields g n of the sides.
template <class T, int Dim, int SpaceDim>
void check_flux(const FunctionSpace<T, Dim, SpaceDim>& space, const std::vector<int>& sides) {
  const Index first = 2;
  AffineConstraints<T> constraints(first + space.num_dofs());
  Vector<T> expected = Vector<T>::Zero(space.num_dofs());
  for (const int side : sides) {
    constrain_trace(constraints, space, smooth<T, SpaceDim>, {side}, first);
    interpolate_boundary(space, field_of_flux<T, SpaceDim>(side), expected, {side});
  }
  constraints.close();
  const std::vector<Index> dofs = space.boundary_dofs(sides);
  EXPECT_FALSE(dofs.empty());
  expect_constrained(constraints, dofs, first, expected, test::tolerance<T>(100));
}

/// Mass matrix of a space and load vector of a function u (value_size() components), with a rule of order `order`.
template <class T, int Dim, int SpaceDim, class F>
std::pair<Matrix<T>, Vector<T>> mass_system(const FunctionSpace<T, Dim, SpaceDim>& space, const F& u, int order) {
  const Index n = space.num_dofs();
  std::pair<Matrix<T>, Vector<T>> system(Matrix<T>::Zero(n, n), Vector<T>::Zero(n));
  CellValues<T, Dim, SpaceDim> values(space);
  Matrix<T> u_q;
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(space.mesh().cell_shape(c), order));
    const Span<Index> dofs = values.dofs();
    const VectorView<T> w = values.weights();
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    u_q.resize(space.value_size(), values.num_points());
    u(values.points(), u_q);
    for (int q = 0; q < values.num_points(); ++q) {
      const auto psi = bf[q];
      for (int i = 0; i < values.size(); ++i) {
        system.second(dofs[i]) += w(q) * psi.row(i).dot(u_q.col(q));
        for (int j = 0; j < values.size(); ++j) system.first(dofs[i], dofs[j]) += w(q) * psi.row(i).dot(psi.row(j));
      }
    }
  }
  return system;
}

/// The solution of the mass system of u under the constraints (closed), by the reduction.
template <class T, int Dim, int SpaceDim, class F>
Matrix<T> projection(const AffineConstraints<T>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, const F& u,
                     int order) {
  const std::pair<Matrix<T>, Vector<T>> system = mass_system(space, u, order);
  const Matrix<T> reduced = reduce(constraints, system.first);
  const Matrix<T> rhs = reduce_rhs(constraints, system.first, system.second);
  const Matrix<T> solution = reduced.ldlt().solve(rhs);
  return expand(constraints, solution);
}

/// Expects sigma_h . n = flux(colour, x) at points of every boundary facet of a mesh of dimension 2, sigma_h being
/// sum_j u_j psi_j, n the unit normal of the mesh pointing out of the cell (the conormal on a surface) and colour that
/// of the facet. Returns the number of points checked.
template <class T, int SpaceDim, class Flux>
int expect_boundary_flux(const FunctionSpace<T, 2, SpaceDim>& space, const Matrix<T>& u, const Flux& flux, T tol) {
  const Mesh<T, 2, SpaceDim>& mesh = space.mesh();
  CellValues<T, 2, SpaceDim> values(space);
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 5);
  int checked = 0;
  for (Index f = 0; f < mesh.num_entities(1); ++f) {
    const Span<CellEntity> cells = mesh.entity_cells(1, f);
    if (cells.size() != 1) continue;
    values.reinit(cells[0].cell, cells[0].entity, rule);
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    const MatrixView<T> n = values.normals();
    const MatrixView<T> x = values.points();
    for (int q = 0; q < values.num_points(); ++q) {
      Eigen::Matrix<T, 1, SpaceDim> sigma = Eigen::Matrix<T, 1, SpaceDim>::Zero();
      for (int i = 0; i < values.size(); ++i) sigma += u(values.dofs()[i], 0) * bf[q].row(i);
      EXPECT_NEAR(sigma.dot(n.col(q).transpose()), flux(mesh.colors(1)[static_cast<std::size_t>(f)], x.col(q)), tol)
          << "facet " << f << ", point " << q;
      ++checked;
    }
  }
  return checked;
}

/// Captures the warnings while it lives, then restores a handler that prints them.
struct WarningCapture {
  std::vector<std::string> messages;
  WarningCapture() {
    set_warning_handler([this](std::string_view message) { messages.emplace_back(message); });
  }
  ~WarningCapture() {
    set_warning_handler([](std::string_view message) { std::cerr << "fe warning: " << message << '\n'; });
  }
  WarningCapture(const WarningCapture&) = delete;
  WarningCapture& operator=(const WarningCapture&) = delete;
};

// --- tests ---

TYPED_TEST(ConstraintsTrace, ValuesAreThoseOfInterpolateBoundary) {
  using T = TypeParam;
  // Triangles in every orientation, two sides.
  Mesh<T, 2> triangles = test::rotated(test::triangle_grid<T>(3, 2), 1);
  colour_box<T>(triangles, {T(3), T(2)});
  check_values(FunctionSpace<T, 2>(triangles, Family::Lagrange, 3), {1, 3});
  // Curved quadrangles, every boundary facet.
  Mesh<T, 2> curved = test::quad_grid<T>(2, 2, 2);
  test::bend(curved);
  check_values(FunctionSpace<T, 2>(curved, Family::Serendipity, 3), {});
  // A curved mixed mesh, H(curl).
  Mesh<T, 2> mixed = test::mixed_mesh<T>(2);
  colour_box<T>(mixed, {T(4), T(2)});
  test::bend(mixed);
  check_values(FunctionSpace<T, 2>(mixed, Family::N1, 1), {2, 4});
  // Hexahedra in shuffled orientations, H(curl) of the second kind at points.
  Mesh<T, 3> hexahedra = test::shuffled(test::hex_grid<T>(2), 2);
  colour_box<T>(hexahedra, {T(2), T(2), T(2)});
  check_values(FunctionSpace<T, 3>(hexahedra, Family::N2_points, 2), {1, 6});
  // A non-conforming mesh: the hanging vertices at the midpoints of the coarse edges lie on the boundary, so some
  // boundary DOFs are reached through hanging functions.
  Mesh<T, 3> hanging = refine(test::hex_grid<T>(2), {0}, Conformity::non_conforming).mesh;
  colour_box<T>(hanging, {T(2), T(2), T(2)});
  check_values(FunctionSpace<T, 3>(hanging, Family::Lagrange, 2), {});
  check_values(FunctionSpace<T, 3>(hanging, Family::N1, 1), {1, 3});
  // Pyramids, a hexahedron, a prism and a tetrahedron.
  const Mesh<T, 3> pyramids = test::mixed_3d<T>();
  check_values(FunctionSpace<T, 3>(pyramids, Family::Lagrange, 2), {});
  // An open surface and a wire.
  Mesh<T, 2, 3> plate = test::lift<3>(test::triangle_grid<T>(2, 2));
  colour_box<T>(plate, {T(2), T(2)});
  check_values(FunctionSpace<T, 2, 3>(plate, Family::N1, 1), {1, 4});
  const Mesh<T, 1, 2> polyline = test::wire<T, 2>(5);
  check_values(FunctionSpace<T, 1, 2>(polyline, Family::Lagrange, 2), {});
}

TYPED_TEST(ConstraintsTrace, FluxIsTheNormalComponent) {
  using T = TypeParam;
  Mesh<T, 2> triangles = test::rotated(test::triangle_grid<T>(3, 2), 2);
  colour_box<T>(triangles, {T(3), T(2)});
  check_flux(FunctionSpace<T, 2>(triangles, Family::RT, 1), {1, 2, 3, 4});
  // Point values, the vertices of the facets included: each facet has its own DOF there.
  check_flux(FunctionSpace<T, 2>(triangles, Family::BDM_points, 2), {1, 2, 3, 4});
  Mesh<T, 2> quadrangles = test::shuffled(test::quad_grid<T>(3, 2), 3);
  colour_box<T>(quadrangles, {T(3), T(2)});
  check_flux(FunctionSpace<T, 2>(quadrangles, Family::RT_points, 1), {1, 2, 3, 4});
  Mesh<T, 2> hanging = refine(test::quad_grid<T>(2, 1), {0}, Conformity::non_conforming).mesh;
  colour_box<T>(hanging, {T(2), T(1)});
  check_flux(FunctionSpace<T, 2>(hanging, Family::RT, 0), {1, 2, 3, 4});
  Mesh<T, 3> tetrahedra = test::rotated(test::kuhn_cube<T>(), 4);
  colour_box<T>(tetrahedra, {T(1), T(1), T(1)});
  check_flux(FunctionSpace<T, 3>(tetrahedra, Family::BDM, 1), {1, 2, 3, 4, 5, 6});
  Mesh<T, 3> hexahedra = refine(test::hex_grid<T>(2), {0}, Conformity::non_conforming).mesh;
  colour_box<T>(hexahedra, {T(2), T(2), T(2)});
  check_flux(FunctionSpace<T, 3>(hexahedra, Family::RT, 1), {1, 2, 3, 4, 5, 6});
  // An open surface: the flux through its free edges, along the conormals.
  Mesh<T, 2, 3> plate = test::lift<3>(test::triangle_grid<T>(3, 2));
  colour_box<T>(plate, {T(3), T(2)});
  check_flux(FunctionSpace<T, 2, 3>(plate, Family::RT, 1), {1, 2, 3, 4});
}

TYPED_TEST(ConstraintsTrace, PatchTest) {
  using T = TypeParam;
  const T tol = test::value_tolerance<T>();
  Mesh<T, 2> triangles = test::rotated(test::triangle_grid<T>(3, 2), 5);
  colour_box<T>(triangles, {T(3), T(2)});
  Mesh<T, 3> tetrahedra = test::rotated(test::kuhn_cube<T>(), 6);
  colour_box<T>(tetrahedra, {T(1), T(1), T(1)});
  // A quadratic function, a linear field in the plane and a linear field in space: each is in the space below, so the
  // projection with its own trace as constraints gives it back.
  const auto quadratic = [](PointsIn<T, 2> x, MatrixOut<T> v) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T a = x(0, q), b = x(1, q);
      v(0, q) = T(1) + a - T(2) * b + a * b - b * b;
    }
  };
  const auto plane = [](PointsIn<T, 2> x, MatrixOut<T> v) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      v.col(q) << T(1) + x(0, q) - x(1, q), T(2) - x(0, q) + T(0.5) * x(1, q);
  };
  const auto space_field = [](PointsIn<T, 3> x, MatrixOut<T> v) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      v.col(q) << T(1) + x(1, q) - x(2, q), T(2) - x(0, q) + T(0.5) * x(2, q), x(0, q) + x(1, q) - T(1);
  };
  {
    const FunctionSpace<T, 2> space(triangles, Family::Lagrange, 2);
    AffineConstraints<T> constraints(space.num_dofs());
    constrain_trace(constraints, space, quadratic);
    constraints.close();
    const Matrix<T> x = projection(constraints, space, quadratic, 4);
    EXPECT_LE((x.col(0) - interpolate(space, quadratic)).cwiseAbs().maxCoeff(), tol);
  }
  {
    const FunctionSpace<T, 2> space(triangles, Family::RT, 1);
    AffineConstraints<T> constraints(space.num_dofs());
    for (int side = 1; side <= 4; ++side) constrain_trace(constraints, space, flux_of<T, 2>(plane, side), {side});
    constraints.close();
    const Matrix<T> x = projection(constraints, space, plane, 4);
    EXPECT_LE((x.col(0) - interpolate(space, plane)).cwiseAbs().maxCoeff(), tol);
  }
  {
    const FunctionSpace<T, 3> space(tetrahedra, Family::N1, 1);
    AffineConstraints<T> constraints(space.num_dofs());
    constrain_trace(constraints, space, space_field);
    constraints.close();
    const Matrix<T> x = projection(constraints, space, space_field, 4);
    EXPECT_LE((x.col(0) - interpolate(space, space_field)).cwiseAbs().maxCoeff(), tol);
  }
  {
    const FunctionSpace<T, 3> space(tetrahedra, Family::BDM, 1);
    AffineConstraints<T> constraints(space.num_dofs());
    for (int side = 1; side <= 6; ++side) constrain_trace(constraints, space, flux_of<T, 3>(space_field, side), {side});
    constraints.close();
    const Matrix<T> x = projection(constraints, space, space_field, 4);
    EXPECT_LE((x.col(0) - interpolate(space, space_field)).cwiseAbs().maxCoeff(), tol);
  }
}

TYPED_TEST(ConstraintsTrace, InteriorWallAndBlocks) {
  using T = TypeParam;
  const T tol = test::tolerance<T>(100);
  // [0, 4] x [0, 2] with an interior wall on x = 2 (colour 5), and a system of three blocks plus one free unknown.
  Mesh<T, 2> mesh = test::quad_grid<T>(4, 2);
  colour_box<T>(mesh, {T(4), T(2)}, 5, T(2));
  const FunctionSpace<T, 2> h1(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> hcurl(mesh, Family::N1, 1);
  const FunctionSpace<T, 2> hdiv(mesh, Family::RT, 1);
  const Index n1 = h1.num_dofs(), n2 = hcurl.num_dofs(), n3 = hdiv.num_dofs();
  const Index n = n1 + n2 + n3 + 1;
  AffineConstraints<T> constraints(n);
  constrain_trace(constraints, h1, smooth<T, 2>, {5});                 // the wall alone
  constrain_trace(constraints, hcurl, smooth<T, 2>, {5, 1}, n1);       // the wall and the side x = 0
  constrain_trace(constraints, hdiv, {5}, n1 + n2);                    // nothing crosses the wall
  constrain_trace(constraints, hdiv, smooth<T, 2>, {3}, n1 + n2);      // the flux through y = 0
  constraints.close();

  Vector<T> expected = Vector<T>::Zero(n);
  std::vector<Index> dofs;
  const auto add = [&](const FunctionSpace<T, 2>& space, Index first, const auto& f, const std::vector<int>& colors) {
    Vector<T> u = Vector<T>::Zero(space.num_dofs());
    interpolate_boundary(space, f, u, colors);
    for (const Index j : space.boundary_dofs(colors)) {
      expected(first + j) = u(j);
      dofs.push_back(first + j);
    }
  };
  add(h1, 0, smooth<T, 2>, {5});
  add(hcurl, n1, smooth<T, 2>, {5, 1});
  add(hdiv, n1 + n2, [](PointsIn<T, 2>, MatrixOut<T> v) { v.setZero(); }, {5});
  add(hdiv, n1 + n2, field_of_flux<T, 2>(3), {3});
  EXPECT_FALSE(h1.boundary_dofs({5}).empty());
  expect_constrained(constraints, dofs, 0, expected, tol);
  EXPECT_FALSE(constraints.is_constrained(n - 1));

  // A flux needs a direction: on the wall, it throws before anything is constrained.
  const Index before = constraints.num_constrained();
  const std::string message =
      error_of([&] { constrain_trace(constraints, hdiv, smooth<T, 2>, {3, 5}, n1 + n2); });
  EXPECT_TRUE(contains(message, "constrain_trace: the facet ")) << message;
  EXPECT_TRUE(contains(message, " (colour 5) is inside the mesh, where the direction of the normal of a flux is not "
                                "defined"))
      << message;
  EXPECT_EQ(constraints.num_constrained(), before);
  EXPECT_TRUE(constraints.closed());

  // Lists of colours held in variables give the homogeneous version.
  std::vector<int> wall{5};
  const std::vector<int> sides{1, 2};
  AffineConstraints<T> homogeneous(n1);
  constrain_trace(homogeneous, h1, wall);
  constrain_trace(homogeneous, h1, sides, Index(0));
  homogeneous.close();
  const std::vector<Index> on_wall = h1.boundary_dofs(wall);
  std::set<Index> zero(on_wall.begin(), on_wall.end());
  for (const Index j : h1.boundary_dofs(sides)) zero.insert(j);
  const std::map<Index, T> zeros = constrained_values(homogeneous);
  EXPECT_EQ(zeros.size(), zero.size());
  for (const auto& entry : zeros) {
    EXPECT_EQ(zero.count(entry.first), 1u);
    EXPECT_EQ(entry.second, T(0));
  }

  // The last call wins on the DOFs that two sides share (the corner (0, 0)).
  AffineConstraints<T> corners(n1);
  constrain_trace(corners, h1, smooth<T, 2>, {1});
  constrain_trace(corners, h1, [](PointsIn<T, 2>, MatrixOut<T> v) { v.setConstant(T(7)); }, {3});
  corners.close();
  Vector<T> left = Vector<T>::Zero(n1);
  interpolate_boundary(h1, smooth<T, 2>, left, {1});
  const std::vector<Index> bottom = h1.boundary_dofs({3});
  const std::map<Index, T> values = constrained_values(corners);
  int shared = 0;
  for (const Index j : h1.boundary_dofs({1})) {
    const bool on_bottom = std::find(bottom.begin(), bottom.end(), j) != bottom.end();
    shared += on_bottom ? 1 : 0;
    EXPECT_NEAR(values.at(j), on_bottom ? T(7) : left(j), tol) << "DOF " << j;
  }
  EXPECT_EQ(shared, 1);
}

TYPED_TEST(ConstraintsTrace, FluxThroughACurvedSide) {
  using T = TypeParam;
  // quad_grid of order 2 on [0, 3] x [0, 2], its nodes moved by y -> y + a x^2 y / 2: the side y = 2 becomes the
  // parabola y = 2 + a x^2 exactly (the nodes of each facet are equispaced in x, so its quadratic map is the parabola),
  // the cells are curved, and the other sides stay straight.
  const T a = T(0.1);
  Mesh<T, 2> mesh = test::quad_grid<T>(3, 2, 2);
  colour_box<T>(mesh, {T(3), T(2)});
  for (Index k = 0; k < mesh.num_nodes(); ++k) {
    const T x = mesh.nodes()(0, k), y = mesh.nodes()(1, k);
    mesh.nodes()(1, k) = y + a * x * x * y / T(2);
  }
  // The flux of sigma = (0, c) out of the domain; on the parabola, n = (-2 a x, 1) / sqrt(1 + 4 a^2 x^2).
  const T c = T(1.5);
  const auto flux = [a, c](int side, const auto& x) {
    if (side == 3) return -c;
    if (side == 4) return c / std::sqrt(T(1) + T(4) * a * a * x(0) * x(0));
    return T(0);
  };
  const std::vector<std::pair<Family, int>> families{
      {Family::RT, 0}, {Family::RT, 1}, {Family::BDM, 1}, {Family::RT_points, 2}};
  for (const auto& [family, order] : families) {
    SCOPED_TRACE(std::string(detail::name(family)) + " " + std::to_string(order));
    const FunctionSpace<T, 2> space(mesh, family, order);
    AffineConstraints<T> constraints(space.num_dofs());
    for (int side = 1; side <= 4; ++side)
      constrain_trace(
          constraints, space,
          [&](PointsIn<T, 2> x, MatrixOut<T> g) {
            for (Eigen::Index q = 0; q < x.cols(); ++q) g(0, q) = flux(side, x.col(q));
          },
          {side});
    constraints.close();
    // The density of g against the length of the reference facet is constant on every facet, so the flux of the
    // discrete field through the mesh is g at every point, with the normals of the mesh.
    const Matrix<T> u = expand(constraints, Matrix<T>::Zero(static_cast<Index>(constraints.free_dofs().size()), 1));
    EXPECT_EQ(expect_boundary_flux(space, u, flux, test::value_tolerance<T>()), 10 * 3);
  }
}

/// Errors in L2 of sigma and u for the mixed Poisson problem sigma = -grad u, div sigma = f on the unit square cut
/// into n x n x 2 triangles, with RT_k x DG_k (l2_piola): u = exp(x + y / 2) is given on the sides x = 0 and x = 1
/// (a natural condition, in the right side), the flux sigma . n on the sides y = 0 and y = 1 (essential: constrain_trace).
/// The system [M -B^T; B 0] is not symmetric.
template <class T>
std::array<double, 2> mixed_poisson_errors(int n, int k) {
  Mesh<T, 2> mesh = test::triangle_grid<T>(n, n);
  colour_box<T>(mesh, {T(n), T(n)});
  mesh.nodes() /= T(n);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, k);
  SpaceOptions piola;
  piola.l2_piola = true;
  const FunctionSpace<T, 2> dg(mesh, Family::DG, k, piola);
  const Index nr = rt.num_dofs(), nd = dg.num_dofs();
  const auto exact = [](T x, T y) { return std::exp(x + y / T(2)); };

  std::vector<Eigen::Triplet<T>> triplets;
  Vector<T> b = Vector<T>::Zero(nr + nd);
  CellValues<T, 2> vr(rt), vd(dg);
  const QuadratureRule<T, 2>& rule = quadrature<T, 2>(Shape::triangle, 2 * k + 4);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    vr.reinit(c, rule);
    vd.reinit(c, rule);
    const Span<Index> r = vr.dofs(), d = vd.dofs();
    const VectorView<T> w = vr.weights();
    const MatrixView<T> x = vr.points();
    const PointValues<T, Eigen::Dynamic> psi = vr.bf(), phi = vd.bf();
    const PointValues<T, 1> div = vr.div_bf();
    for (int q = 0; q < vr.num_points(); ++q) {
      for (int i = 0; i < vr.size(); ++i) {
        const int ri = static_cast<int>(r[i]);
        for (int j = 0; j < vr.size(); ++j)
          triplets.emplace_back(ri, static_cast<int>(r[j]), w(q) * psi[q].row(i).dot(psi[q].row(j)));
        for (int m = 0; m < vd.size(); ++m) {
          const int dm = static_cast<int>(nr + d[m]);
          const T entry = w(q) * phi[q](m, 0) * div[q](i, 0);
          triplets.emplace_back(dm, ri, entry);
          triplets.emplace_back(ri, dm, -entry);
        }
      }
      const T f = -T(1.25) * exact(x(0, q), x(1, q));
      for (int m = 0; m < vd.size(); ++m) b(nr + d[m]) += w(q) * f * phi[q](m, 0);
    }
  }
  // The natural condition: -<u, tau . n> on x = 0 and x = 1.
  const QuadratureRule<T, 1>& line = quadrature<T, 1>(Shape::line, 2 * k + 4);
  for (Index e = 0; e < mesh.num_entities(1); ++e) {
    const int color = std::as_const(mesh).colors(1)[static_cast<std::size_t>(e)];
    if (color != 1 && color != 2) continue;
    const CellEntity side = mesh.entity_cells(1, e)[0];
    vr.reinit(side.cell, side.entity, line);
    const VectorView<T> w = vr.weights();
    const MatrixView<T> x = vr.points();
    const MatrixView<T> normal = vr.normals();
    const PointValues<T, Eigen::Dynamic> psi = vr.bf();
    for (int q = 0; q < vr.num_points(); ++q)
      for (int i = 0; i < vr.size(); ++i)
        b(vr.dofs()[i]) -= w(q) * exact(x(0, q), x(1, q)) * psi[q].row(i).dot(normal.col(q));
  }
  Eigen::SparseMatrix<T> a(nr + nd, nr + nd);
  a.setFromTriplets(triplets.begin(), triplets.end());

  // sigma = -(1, 1/2) u: its flux is u / 2 out of y = 0 (n = (0, -1)) and -u / 2 out of y = 1.
  AffineConstraints<T> constraints(nr + nd);
  constrain_trace(
      constraints, rt,
      [&](PointsIn<T, 2> x, MatrixOut<T> g) {
        for (Eigen::Index q = 0; q < x.cols(); ++q) g(0, q) = exact(x(0, q), x(1, q)) / T(2);
      },
      {3});
  constrain_trace(
      constraints, rt,
      [&](PointsIn<T, 2> x, MatrixOut<T> g) {
        for (Eigen::Index q = 0; q < x.cols(); ++q) g(0, q) = -exact(x(0, q), x(1, q)) / T(2);
      },
      {4});
  constraints.close();
  const Eigen::SparseMatrix<T> reduced = reduce(constraints, a);
  const Matrix<T> rhs = reduce_rhs(constraints, a, b);
  Eigen::SparseLU<Eigen::SparseMatrix<T>> solver;
  solver.compute(reduced);
  const Matrix<T> free = solver.solve(rhs);
  const Matrix<T> solution = expand(constraints, free);

  double sigma_error = 0, u_error = 0;
  const QuadratureRule<T, 2>& fine = quadrature<T, 2>(Shape::triangle, 2 * k + 6);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    vr.reinit(c, fine);
    vd.reinit(c, fine);
    const VectorView<T> w = vr.weights();
    const MatrixView<T> x = vr.points();
    const PointValues<T, Eigen::Dynamic> psi = vr.bf(), phi = vd.bf();
    for (int q = 0; q < vr.num_points(); ++q) {
      const T u = exact(x(0, q), x(1, q));
      Eigen::Matrix<T, 1, 2> sigma(u, u / T(2));  // sigma_h - sigma, sigma = -(u, u / 2)
      for (int i = 0; i < vr.size(); ++i) sigma += solution(vr.dofs()[i], 0) * psi[q].row(i);
      T u_h = 0;
      for (int m = 0; m < vd.size(); ++m) u_h += solution(nr + vd.dofs()[m], 0) * phi[q](m, 0);
      sigma_error += double(w(q)) * double(sigma.squaredNorm());
      u_error += double(w(q)) * double((u_h - u) * (u_h - u));
    }
  }
  return {std::sqrt(sigma_error), std::sqrt(u_error)};
}

TYPED_TEST(ConstraintsTrace, MixedPoissonConverges) {
  using T = TypeParam;
  for (int k = 0; k <= 1; ++k) {
    const int n = k == 0 ? 8 : 4;
    const std::array<double, 2> coarse = mixed_poisson_errors<T>(n, k);
    const std::array<double, 2> fine = mixed_poisson_errors<T>(2 * n, k);
    for (int e = 0; e < 2; ++e) {
      const double rate = std::log2(coarse[static_cast<std::size_t>(e)] / fine[static_cast<std::size_t>(e)]);
      EXPECT_GT(rate, k + 1 - 0.15) << (e == 0 ? "sigma" : "u") << ", k = " << k << ": errors "
                                    << coarse[static_cast<std::size_t>(e)] << ", " << fine[static_cast<std::size_t>(e)];
      EXPECT_LT(rate, k + 1 + 0.3) << (e == 0 ? "sigma" : "u") << ", k = " << k;
    }
  }
}

TYPED_TEST(ConstraintsTrace, RwgOnOpenPlate) {
  using T = TypeParam;
  // triangle_grid(3, 3) lifted to space and bent: z = 0.1 (x^2 - y^2) at the vertices, each triangle flat.
  Mesh<T, 2, 3> plate = test::lift<3>(test::triangle_grid<T>(3, 3));
  for (Index k = 0; k < plate.num_nodes(); ++k) {
    const T x = plate.nodes()(0, k), y = plate.nodes()(1, k);
    plate.nodes()(2, k) = T(0.1) * (x * x - y * y);
  }
  // No current leaves the plate: zero coefficients on the 12 free edges, the interior edges solved.
  const FunctionSpace<T, 2, 3> rwg(plate, Family::RT, 0);
  AffineConstraints<T> no_leak(rwg.num_dofs());
  constrain_trace(no_leak, rwg);
  no_leak.close();
  const std::vector<Index> free_edges = rwg.boundary_dofs();
  EXPECT_EQ(free_edges.size(), 12u);
  EXPECT_EQ(no_leak.num_constrained(), 12);
  const auto field = [](PointsIn<T, 3> x, MatrixOut<T> v) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) v.col(q) << T(1) + x(1, q), T(2) - x(0, q), x(0, q) * x(1, q);
  };
  const Matrix<T> current = projection(no_leak, rwg, field, 2);
  EXPECT_EQ(reduce(no_leak, mass_system(rwg, field, 2).first).rows(), rwg.num_dofs() - 12);
  for (const Index e : free_edges) EXPECT_EQ(current(e, 0), T(0));
  EXPECT_GT(current.norm(), T(0.1));

  // A flux through the free edges: sigma_h . m = g there, m the conormal of the plate; constant for RT_0, linear for
  // RT_1 (the triangles are flat, so the density of a linear g on an edge is linear).
  for (int k = 0; k <= 1; ++k) {
    const FunctionSpace<T, 2, 3> space(plate, Family::RT, k);
    const auto g = [k](int, const auto& x) {
      return k == 0 ? T(0.75) : T(1) + x(0) - T(2) * x(1) + T(3) * x(2);
    };
    AffineConstraints<T> constraints(space.num_dofs());
    constrain_trace(constraints, space, [&](PointsIn<T, 3> x, MatrixOut<T> flux) {
      for (Eigen::Index q = 0; q < x.cols(); ++q) flux(0, q) = g(0, x.col(q));
    });
    constraints.close();
    const Matrix<T> u = expand(constraints, Matrix<T>::Zero(static_cast<Index>(constraints.free_dofs().size()), 1));
    EXPECT_EQ(expect_boundary_flux(space, u, g, test::value_tolerance<T>() * T(10)), 12 * 3);
  }
}

TYPED_TEST(ConstraintsTrace, ErrorsAndWarnings) {
  using T = TypeParam;
  Mesh<T, 2> mesh = test::quad_grid<T>(2, 2);
  colour_box<T>(mesh, {T(2), T(2)});
  const FunctionSpace<T, 2> lagrange(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 1);
  const FunctionSpace<T, 2> dg_points(mesh, Family::DG_points, 1);
  const Index n = lagrange.num_dofs();
  ASSERT_EQ(n, 9);
  AffineConstraints<T> constraints(n + 2);
  constraints.constrain(n + 1, T(4));
  constraints.close();
  const auto unchanged = [&] { return constraints.closed() && constraints.num_constrained() == 1; };

  // No trace: the conditions of DG and DG_points are weak.
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, dg, smooth<T, 2>); }),
            "fe: constrain_trace: DG has no trace; its boundary conditions are weak, in the forms");
  EXPECT_TRUE(contains(error_of([&] { constrain_trace(constraints, dg_points, {1}); }), "DG_points has no trace"));
  // The block does not fit.
  EXPECT_EQ(error_of([&] { constrain_trace(constraints, lagrange, {}, Index(-1)); }),
            "fe: constrain_trace: the 9 DOFs of the space from unknown -1 do not fit in the 11 unknowns of the "
            "constraints");
  EXPECT_TRUE(contains(error_of([&] { constrain_trace(constraints, lagrange, smooth<T, 2>, {}, Index(3)); }),
                       "from unknown 3 do not fit"));
  EXPECT_TRUE(unchanged());
  // The last block that fits.
  constrain_trace(constraints, lagrange, {1}, Index(2));
  constraints.close();
  EXPECT_EQ(constraints.num_constrained(), 1 + 3);

  // A colour that no facet has: a warning, and the other colours are constrained.
  WarningCapture warnings;
  AffineConstraints<T> warned(n);
  constrain_trace(warned, lagrange, smooth<T, 2>, {1, 42});
  constrain_trace(warned, lagrange, {3});
  EXPECT_EQ(warnings.messages, std::vector<std::string>{"constrain_trace: no facet has the colour 42"});
  warned.close();
  EXPECT_EQ(warned.num_constrained(), static_cast<Index>(lagrange.boundary_dofs({1, 3}).size()));

  // Dimension 1: the colour of a vertex is that of its node. In these two quadratic segments, the vertices (numbered 0
  // to 2) are the nodes 1, 2 and 4, so the colour of the end node 4 is not that of vertex 4.
  PointMatrix<T, 2> nodes(2, 5);
  nodes << T(0.5), T(0), T(1), T(1.5), T(2),  //
      T(0), T(0), T(0), T(0.2), T(0.3);
  Mesh<T, 1, 2> segments(std::move(nodes));
  IndexMatrix cells(3, 2);
  cells << 1, 2,  // first vertices
      2, 4,       // second vertices
      0, 3;       // midpoints
  segments.add_cells({Family::Lagrange, Shape::line, 2, {}}, cells);
  segments.colors(0)(4) = 7;
  const FunctionSpace<T, 1, 2> line(segments, Family::Lagrange, 2);
  AffineConstraints<T> end(line.num_dofs());
  constrain_trace(end, line, smooth<T, 2>, {7});
  EXPECT_EQ(warnings.messages.size(), 1u);
  end.close();
  const std::map<Index, T> values = constrained_values(end);
  ASSERT_EQ(values.size(), 1u);
  Matrix<T> expected(1, 1);
  smooth<T, 2>(segments.nodes().col(4), expected);
  EXPECT_NEAR(values.begin()->second, expected(0, 0), test::tolerance<T>(10));
}

TYPED_TEST(ConstraintsTrace, HangingWall) {
  using T = TypeParam;
  // [0, 2] x [0, 1] with square 0 refined: on x = 1, the coarse edge of square 1 (colour 5) and the two fine edges on
  // it (colour 6) are interior facets with one cell each, across a hanging facet.
  Mesh<T, 2> mesh = refine(test::quad_grid<T>(2, 1), {0}, Conformity::non_conforming).mesh;
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(1);
  int coarse = 0, fine = 0;
  for (Index e = 0; e < mesh.num_entities(1); ++e) {
    const Eigen::Matrix<T, 2, 1> centre = facet_centre(mesh, e);
    if (std::abs(centre(0) - T(1)) > T(1e-3)) continue;
    const bool is_coarse = std::abs(centre(1) - T(0.5)) < T(1e-3);
    colors(e) = is_coarse ? 5 : 6;
    ++(is_coarse ? coarse : fine);
  }
  ASSERT_EQ(coarse, 1);
  ASSERT_EQ(fine, 2);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 1);
  AffineConstraints<T> constraints(rt.num_dofs());
  // A flux throws from the coarse side and from the fine sides.
  for (const int color : {5, 6}) {
    const std::string message = error_of([&] { constrain_trace(constraints, rt, smooth<T, 2>, {color}); });
    EXPECT_TRUE(contains(message, "(colour " + std::to_string(color) + ") is inside the mesh")) << message;
  }
  EXPECT_EQ(constraints.num_constrained(), 0);
  // Nothing crosses the wall: the homogeneous version.
  constrain_trace(constraints, rt, {5, 6});
  constraints.close();
  const std::vector<Index> wall = rt.boundary_dofs({5, 6});
  EXPECT_FALSE(wall.empty());
  EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(wall.size()));
}

}  // namespace
}  // namespace fe
