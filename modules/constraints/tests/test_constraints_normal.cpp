// Tests of constrain_normal_component (module 4, project 5 phase 3): u . n = g at every DOF of an inclined straight
// wall in 2D and 3D, for Lagrange and Serendipity, real and complex; a zero discrete flux through curved slip walls
// (consistent normals); the corners of a square and the edges and corners of a cube; a baffle inside the domain whose
// facets are seen from either side; the ends of an interval; a Stokes flow in a bend with slip walls against the exact
// flow between two concentric cylinders; the errors and warnings.

#include <gtest/gtest.h>

#include <Eigen/Geometry>
#include <Eigen/LU>

#include <cmath>
#include <complex>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "product_constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::colour_box;
using test::contains;
using test::error_of;
using test::RealOf;
using test::WarningCapture;

template <class T>
class ConstraintsNormal : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsNormal, test::Scalars);

template <class S>
class ConstraintsNormalComplex : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsNormalComplex, test::ComplexScalars);

// --- straight walls ---

/// The mesh turned by R, field 1 of a product (field 0 a P1 scalar) a vector field of the family, the product from
/// unknown 2 of the constraints: constrain_normal_component on the side x = 0 of the mesh before the turn (colour 1),
/// whose outward normal is n = -R e_x. Every DOF of the side has one constrained copy, and u_j . n = g(x_j) for random
/// values of the free unknowns.
template <class S, int Dim>
void check_inclined_wall(Mesh<RealOf<S>, Dim> mesh, Family family, int order, const Matrix<RealOf<S>>& R) {
  using T = RealOf<S>;
  mesh.nodes() = R * mesh.nodes();
  const FunctionSpace<T, Dim> space(mesh, family, order), p1(mesh, Family::Lagrange, 1);
  const Eigen::Matrix<T, Dim, 1> n = -R.col(0);
  const S i = test::unit<S>();
  const auto g = [i](PointsIn<T, Dim> x, MatrixOut<S> values) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      values(0, q) = S(1 + x(0, q) + 2 * x(1, q)) + i * S(x(Dim - 1, q));
  };
  const std::vector<Index> dofs = space.boundary_dofs({1});
  const PointMatrix<T, Dim> points = space.dof_points();
  ASSERT_GT(dofs.size(), 2u);
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, Dim> product({{&p1, 1}, {&space, Dim}}, numbering);
    const Index first = 2;
    AffineConstraints<S> constraints(first + product.num_dofs());
    constrain_normal_component(constraints, product, 1, g, {1}, first);
    constraints.close();
    EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(dofs.size()));
    const Matrix<S> u = expand(constraints, test::random_matrix<S>(Index(constraints.free_dofs().size()), 1, 4));
    for (const Index j : dofs) {
      int constrained = 0;
      S normal_component = 0;
      for (int c = 0; c < Dim; ++c) {
        constrained += constraints.is_constrained(first + product.dof(1, c, j));
        normal_component += n(c) * u(first + product.dof(1, c, j), 0);
      }
      EXPECT_EQ(constrained, 1) << "DOF " << j;
      Matrix<S> value(1, 1);
      g(PointsIn<T, Dim>(points.col(j)), MatrixOut<S>(value));
      EXPECT_LE(std::abs(normal_component - value(0, 0)), test::tolerance<T>(200)) << "DOF " << j;
    }
  }
}

/// The rotation of the plane by t, or a rotation of space about the axis (1, 2, 3).
template <class T, int Dim>
Matrix<T> turn(double t) {
  if constexpr (Dim == 2) {
    return test::rotation_2d<T>(t);
  } else {
    const Eigen::Matrix<double, 3, 1> axis = Eigen::Matrix<double, 3, 1>(1, 2, 3).normalized();
    return Eigen::AngleAxis<double>(t, axis).toRotationMatrix().cast<T>();
  }
}

template <class S>
void check_inclined_walls() {
  using T = RealOf<S>;
  check_inclined_wall<S, 2>(test::unit_square<T>(3, 2), Family::Lagrange, 2, turn<T, 2>(0.4));
  check_inclined_wall<S, 2>(test::unit_square<T>(3, 1, true), Family::Lagrange, 3, turn<T, 2>(-1.1));
  check_inclined_wall<S, 2>(test::unit_square<T>(2, 1), Family::Serendipity, 3, turn<T, 2>(2.5));
  // P2 on triangular faces: the vertex functions have a zero mean there, so their normal is the one near the DOF.
  Mesh<T, 3> cube = test::kuhn_cube<T>();
  colour_box<T>(cube, {T(1), T(1), T(1)});
  check_inclined_wall<S, 3>(std::move(cube), Family::Lagrange, 2, turn<T, 3>(0.7));
  Mesh<T, 3> hexahedra = test::hex_grid<T>(2);
  hexahedra.nodes() /= T(2);
  colour_box<T>(hexahedra, {T(1), T(1), T(1)});
  check_inclined_wall<S, 3>(std::move(hexahedra), Family::Lagrange, 2, turn<T, 3>(-0.3));
}

TYPED_TEST(ConstraintsNormal, InclinedWallGetsTheNormalComponent) { check_inclined_walls<TypeParam>(); }

TYPED_TEST(ConstraintsNormalComplex, InclinedWallGetsTheNormalComponent) { check_inclined_walls<TypeParam>(); }

/// The ends of the interval [0, 4]: n = -1 at 0 and +1 at 4, so u(0) = -g(0) and u(4) = g(4).
TYPED_TEST(ConstraintsNormal, EndsOfAnInterval) {
  using T = TypeParam;
  const Mesh<T, 1> mesh = test::wire<T, 1>(4);
  const FunctionSpace<T, 1> p2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 1> product({{&p2, 1}});
  AffineConstraints<T> constraints(product.num_dofs());
  constrain_normal_component(constraints, product, 0, [](PointsIn<T, 1> x, MatrixOut<T> g) { g = x.array() + 1; });
  constraints.close();
  const std::map<Index, T> values = test::constrained_values(constraints);
  ASSERT_EQ(values.size(), 2u);
  const PointMatrix<T, 1> points = p2.dof_points();
  for (const auto& [j, value] : values) {
    const T x = points(0, j);
    EXPECT_NEAR(value, x < T(1) ? T(-1) : T(5), test::tolerance<T>(10)) << "x = " << x;
  }
}

// --- curved walls ---

/// The flux of field `field` (a vector field) of x through the boundary facets of the colours, the integral of
/// u_h . n, and the integral of |u_h| there.
template <class S, class T>
std::pair<S, T> wall_flux(const ProductSpace<T, 2>& product, int field, const Vector<S>& x, Index first,
                          const std::vector<int>& colors) {
  const FunctionSpace<T, 2>& space = product.space(field);
  const Mesh<T, 2>& mesh = space.mesh();
  CellValues<T, 2> values(space);
  S flux = 0;
  T size = 0;
  for (Index f = 0; f < mesh.num_entities(1); ++f) {
    const int color = mesh.colors(1)[static_cast<std::size_t>(f)];
    if (std::find(colors.begin(), colors.end(), color) == colors.end()) continue;
    const CellEntity side = mesh.entity_cells(1, f)[0];
    values.reinit(side.cell, side.entity, quadrature<T, 1>(Shape::line, 14));
    const auto bf = values.bf();
    const Span<Index> dofs = values.dofs();
    for (int q = 0; q < values.num_points(); ++q) {
      Eigen::Matrix<S, 2, 1> u = Eigen::Matrix<S, 2, 1>::Zero();
      for (int i = 0; i < values.size(); ++i)
        for (int c = 0; c < 2; ++c) u(c) += bf[q](i, 0) * x(first + product.dof(field, c, dofs[i]));
      const T w = values.weights()(q);
      flux += w * (u(0) * values.normals()(0, q) + u(1) * values.normals()(1, q));
      size += w * T(u.norm());
    }
  }
  return {flux, size};
}

/// The arcs of a quarter of an annulus, with quadratic cells: random fields that satisfy the homogeneous condition on
/// the arcs have no flux through them, to rounding, while the same random values without the condition have one.
TYPED_TEST(ConstraintsNormal, CurvedWallsHaveNoDiscreteFlux) {
  using T = TypeParam;
  for (const bool triangles : {false, true})
    for (const int order : {2, 3}) {
      const Mesh<T, 2> mesh = test::polar_grid<T>(3, 4, 2, 1, 2, 0, test::pi / 2, triangles);
      const FunctionSpace<T, 2> space(mesh, Family::Lagrange, order);
      const ProductSpace<T, 2> product({{&space, 2}}, Numbering::by_node);
      AffineConstraints<T> constraints(product.num_dofs());
      constrain_normal_component(constraints, product, 0, {1, 2});
      constraints.close();
      EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(space.boundary_dofs({1, 2}).size()));
      const Vector<T> u = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 6));
      const auto [flux, size] = wall_flux<T>(product, 0, u, 0, {1, 2});
      EXPECT_LE(std::abs(flux), test::tolerance<T>(200) * size) << "triangles " << triangles << ", order " << order;
      const Vector<T> free = test::random_matrix<T>(product.num_dofs(), 1, 6);
      EXPECT_GT(std::abs(wall_flux<T>(product, 0, free, 0, {1, 2}).first), T(1e-3));
    }
}

// --- corners and edges ---

/// The square: two groups of facets at each corner (u = 0 there), one elsewhere (u . n = 0). With a corner angle of pi,
/// a corner is one group, whose normal is the diagonal. With g = 1 + x + y, the corner (0, 0) gets u = -(1, 1).
TYPED_TEST(ConstraintsNormal, CornersOfASquareAreFixed) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = test::unit_square<T>(2, 2);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&q2, 2}}, Numbering::by_node);
  const PointMatrix<T, 2> points = q2.dof_points();
  const std::vector<Index> boundary = q2.boundary_dofs();
  const T tol = test::tolerance<T>(100);
  const auto at_side = [](T x) { return std::abs(x) < T(1e-5) || std::abs(x - 1) < T(1e-5); };

  AffineConstraints<T> constraints(product.num_dofs());
  constrain_normal_component(constraints, product, 0);
  constraints.close();
  const std::map<Index, T> values = test::constrained_values(constraints);
  const Vector<T> u = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 8));
  int corners = 0;
  for (const Index j : boundary) {
    const bool corner = at_side(points(0, j)) && at_side(points(1, j));
    corners += corner;
    const int axis = at_side(points(0, j)) ? 0 : 1;  // the normal is e_axis, up to its sign, away from the corners
    for (int c = 0; c < 2; ++c) {
      const Index unknown = product.dof(0, c, j);
      EXPECT_EQ(constraints.is_constrained(unknown), corner || c == axis) << "DOF " << j << ", copy " << c;
      if (corner) EXPECT_EQ(values.at(unknown), T(0));
      if (!corner && c == axis) EXPECT_LE(std::abs(u(unknown)), tol);
    }
  }
  EXPECT_EQ(corners, 4);

  AffineConstraints<T> rounded(product.num_dofs());
  constrain_normal_component(rounded, product, 0, {}, 0, T(test::pi));
  rounded.close();
  EXPECT_EQ(rounded.num_constrained(), static_cast<Index>(boundary.size()));
  const Vector<T> v = expand(rounded, test::random_matrix<T>(Index(rounded.free_dofs().size()), 1, 8));
  for (const Index j : boundary)
    if (at_side(points(0, j)) && at_side(points(1, j))) {
      // The normal of the corner is along +-(1, 1) or +-(1, -1).
      const T sign = std::abs(points(0, j) - points(1, j)) < T(1e-5) ? T(1) : T(-1);
      EXPECT_LE(std::abs(v(product.dof(0, 0, j)) + sign * v(product.dof(0, 1, j))), tol) << "DOF " << j;
    }

  AffineConstraints<T> data(product.num_dofs());
  constrain_normal_component(data, product, 0, [](PointsIn<T, 2> x, MatrixOut<T> g) {
    g = (x.row(0) + x.row(1)).array() + 1;
  });
  data.close();
  const std::map<Index, T> data_values = test::constrained_values(data);
  for (const Index j : boundary)
    if (points.col(j).norm() < T(1e-5))
      for (int c = 0; c < 2; ++c) EXPECT_NEAR(data_values.at(product.dof(0, c, j)), T(-1), tol);
}

/// The unit cube, with hexahedra and with tetrahedra (P2 on flat triangular faces): u = 0 at the 8 corners, u along
/// the edge on the 12 edges, u . n = 0 on the faces.
template <class T>
void check_cube(const Mesh<T, 3>& mesh, int expected_edge_dofs) {
  const FunctionSpace<T, 3> p2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 3> product({{&p2, 3}});
  AffineConstraints<T> constraints(product.num_dofs());
  constrain_normal_component(constraints, product, 0);
  constraints.close();
  const PointMatrix<T, 3> points = p2.dof_points();
  const Vector<T> u = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 9));
  const T tol = test::tolerance<T>(100);
  int corners = 0, edges = 0;
  for (const Index j : p2.boundary_dofs()) {
    // The axes along which the DOF lies on a side of the cube: the components of u along them are zero.
    int sides = 0;
    for (int a = 0; a < 3; ++a) {
      const bool side = std::abs(points(a, j)) < T(1e-5) || std::abs(points(a, j) - 1) < T(1e-5);
      sides += side;
      const Index unknown = product.dof(0, a, j);
      EXPECT_EQ(constraints.is_constrained(unknown), side) << "DOF " << j << ", copy " << a;
      if (side)
        EXPECT_LE(std::abs(u(unknown)), tol) << "DOF " << j << ", copy " << a;
      else
        EXPECT_GT(std::abs(u(unknown)), T(0)) << "DOF " << j << ", copy " << a;
    }
    corners += sides == 3;
    edges += sides == 2;
  }
  EXPECT_EQ(corners, 8);
  EXPECT_EQ(edges, expected_edge_dofs);
}

TYPED_TEST(ConstraintsNormal, EdgesOfACubeLeaveTheTangent) {
  using T = TypeParam;
  Mesh<T, 3> hexahedra = test::hex_grid<T>(2);
  hexahedra.nodes() /= T(2);
  check_cube(hexahedra, 12 * 3);  // 2 cells per edge: 3 DOFs inside each edge
  check_cube(test::kuhn_cube<T>(), 12);
}

// --- a baffle ---

/// Grid of nx x ny squares of order 1 on [0, nx] x [0, ny], its rows of cells numbered alternately from the left and
/// from the right, so that the first cell of the interior facets of a vertical line is on either side.
template <class T>
Mesh<T, 2> snake_grid(int nx, int ny) {
  PointMatrix<T, 2> nodes(2, (nx + 1) * (ny + 1));
  for (int b = 0; b <= ny; ++b)
    for (int a = 0; a <= nx; ++a) nodes.col(a + (nx + 1) * b) << T(a), T(b);
  Mesh<T, 2> mesh(std::move(nodes));
  const ScalarElement<T, 2> element(Family::Lagrange, Shape::quadrangle, 1);
  const PointMatrix<T, 2>& xi = element.dof_points();
  IndexMatrix cells(element.size(), nx * ny);
  Index c = 0;
  for (int j = 0; j < ny; ++j)
    for (int k = 0; k < nx; ++k, ++c) {
      const int i = j % 2 == 0 ? k : nx - 1 - k;
      for (int l = 0; l < element.size(); ++l)
        cells(l, c) = (i + std::lround(xi(0, l))) + (nx + 1) * (j + std::lround(xi(1, l)));
    }
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, 1, {}}, cells);
  return mesh;
}

/// A baffle on the line x = 2 inside [0, 4] x [0, 4] (colour 7), its facets seen from either side: u_x = 0 at each of
/// its DOFs, its ends on the boundary included, and u_y free.
TYPED_TEST(ConstraintsNormal, BaffleInsideTheDomain) {
  using T = TypeParam;
  Mesh<T, 2> mesh = snake_grid<T>(4, 4);
  colour_box<T>(mesh, {T(4), T(4)}, 7, T(2));
  int left = 0, right = 0;
  for (Index f = 0; f < mesh.num_entities(1); ++f)
    if (mesh.colors(1)[static_cast<std::size_t>(f)] == 7) {
      const Index cell = mesh.entity_cells(1, f)[0].cell;
      const Span<Index> vertices = mesh.cell_nodes(cell);
      T x = 0;
      for (Index k = 0; k < vertices.size(); ++k) x += mesh.nodes()(0, vertices[k]);
      (x / T(vertices.size()) < T(2) ? left : right) += 1;
    }
  ASSERT_GT(left, 0);
  ASSERT_GT(right, 0);

  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> product({{&q2, 2}});
  AffineConstraints<T> constraints(product.num_dofs());
  constrain_normal_component(constraints, product, 0, {7});
  constraints.close();
  const std::vector<Index> baffle = q2.boundary_dofs({7});
  EXPECT_EQ(baffle.size(), 9u);
  EXPECT_EQ(constraints.num_constrained(), 9);
  const std::map<Index, T> values = test::constrained_values(constraints);
  for (const Index j : baffle) {
    EXPECT_EQ(values.at(product.dof(0, 0, j)), T(0)) << "DOF " << j;
    EXPECT_FALSE(constraints.is_constrained(product.dof(0, 1, j))) << "DOF " << j;
  }
  const Vector<T> u = expand(constraints, test::random_matrix<T>(Index(constraints.free_dofs().size()), 1, 2));
  for (const Index j : baffle) EXPECT_EQ(u(product.dof(0, 0, j)), T(0));
}

// --- errors ---

TYPED_TEST(ConstraintsNormal, ErrorsAndWarnings) {
  using T = TypeParam;
  Mesh<T, 2> mesh = test::unit_square<T>(2, 1);
  colour_box<T>(mesh, {T(1), T(1)}, 7, T(0.5));
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1), dg(mesh, Family::DG, 1);
  const ProductSpace<T, 2> product({{&p1, 2}, {&p1, 1}, {&dg, 2}});
  AffineConstraints<T> constraints(product.num_dofs());
  const auto g = [](PointsIn<T, 2>, MatrixOut<T> values) { values.setZero(); };

  EXPECT_EQ(error_of([&] { constrain_normal_component(constraints, product, 1); }),
            "fe: constrain_normal_component: field 1 is Lagrange with 1 copy, not a vector field (Lagrange or "
            "Serendipity with 2 copies)");
  EXPECT_TRUE(contains(error_of([&] { constrain_normal_component(constraints, product, 2, g); }),
                       "field 2 is DG with 2 copies, not a vector field"));
  EXPECT_EQ(error_of([&] { constrain_normal_component(constraints, product, 3); }),
            "fe: constrain_normal_component: field 3 out of range (3 fields)");
  EXPECT_TRUE(contains(error_of([&] { constrain_normal_component(constraints, product, 0, g, {1, 7}); }),
                       "(colour 7) is inside the mesh, where the direction of the normal is not defined; the version "
                       "without g accepts it, for an impermeable wall"));
  EXPECT_TRUE(contains(error_of([&] { constrain_normal_component(constraints, product, 0, {1}, 1); }),
                       "do not fit"));
  EXPECT_TRUE(contains(error_of([&] { constrain_normal_component(constraints, product, 0, {1}, -1); }),
                       "do not fit"));
  EXPECT_EQ(error_of([&] { constrain_normal_component(constraints, product, 0, {1}, 0, T(0)); }),
            "fe: constrain_normal_component: the corner angle 0 is not in (0, pi]");
  EXPECT_TRUE(contains(error_of([&] { constrain_normal_component(constraints, product, 0, {1}, 0, T(4)); }),
                       "the corner angle 4 is not in (0, pi]"));
  const Mesh<T, 2, 3> surface = test::octahedron<T>();
  const FunctionSpace<T, 2, 3> plate(surface, Family::Lagrange, 1);
  const ProductSpace<T, 2, 3> shell({{&plate, 3}});
  AffineConstraints<T> on_shell(shell.num_dofs());
  EXPECT_EQ(error_of([&] { constrain_normal_component(on_shell, shell, 0); }),
            "fe: constrain_normal_component: the cells have dimension 2 in a space of dimension 3; the normal "
            "component of a vector field needs cells of the dimension of the space");
  EXPECT_EQ(constraints.num_constrained(), 0);
  EXPECT_EQ(on_shell.num_constrained(), 0);

  WarningCapture warnings;
  constrain_normal_component(constraints, product, 0, {1, 9});
  EXPECT_EQ(warnings.messages, std::vector<std::string>{"constrain_normal_component: no facet has the colour 9"});
  EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(p1.boundary_dofs({1}).size()));
}

// --- Stokes flow in a bend ---

/// u = (-y, x) (1 + 1 / r^2), a rigid rotation plus a free vortex: both are harmonic and divergence-free, so u and
/// p = 0 solve the Stokes equations, and u . n = 0 on every circle about the origin.
template <class T>
Eigen::Matrix<T, 2, 1> vortex(T x, T y) {
  const T s = 1 + 1 / (x * x + y * y);
  return Eigen::Matrix<T, 2, 1>(-y * s, x * s);
}

/// The gradient of the vortex, G(a, b) = d u_a / d x_b.
template <class T>
Eigen::Matrix<T, 2, 2> vortex_gradient(T x, T y) {
  const T q = x * x + y * y, s = 1 + 1 / q, ds = -1 / (q * q);  // ds = d s / d q
  Eigen::Matrix<T, 2, 2> G;
  G << -2 * x * y * ds, -s - 2 * y * y * ds, s + 2 * x * x * ds, 2 * x * y * ds;
  return G;
}

/// The Stokes problem -laplacian(u) + grad(p) = 0, div(u) = 0 on the quarter of the annulus 1 < r < 2 cut into n x n
/// cells of order 2, Q2 x Q1: slip on both arcs (u . n = 0, with the traction (grad u) n of the exact flow on the
/// tangential part), the exact velocity on the radial sides, p = 0 at one DOF. Returns the L2 error of the velocity
/// and the discrete flux through the arcs.
template <class T>
std::pair<T, T> stokes_in_a_bend(int n) {
  const Mesh<T, 2> mesh = test::polar_grid<T>(n, n, 2, 1, 2, 0, test::pi / 2);
  const FunctionSpace<T, 2> q2(mesh, Family::Lagrange, 2), q1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> flow({{&q2, 2}, {&q1, 1}}, Numbering::by_node);
  const int velocity = 0, pressure = 1;
  const Index N = flow.num_dofs();

  Matrix<T> A = Matrix<T>::Zero(N, N);
  Vector<T> b = Vector<T>::Zero(N);
  CellValues<T, 2> v(q2), p(q1);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(Shape::quadrangle, 8);
    v.reinit(c, rule);
    p.reinit(c, rule);
    const auto G = v.grad_bf();
    const auto P = p.bf();
    for (int q = 0; q < v.num_points(); ++q) {
      const T w = v.weights()(q);
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i) {
          const Index row = flow.dof(velocity, a, v.dofs()[i]);
          for (int j = 0; j < v.size(); ++j)
            A(row, flow.dof(velocity, a, v.dofs()[j])) += w * G[q].row(i).dot(G[q].row(j));
          for (int k = 0; k < p.size(); ++k) {
            const Index column = flow.dof(pressure, 0, p.dofs()[k]);
            A(row, column) -= w * G[q](i, a) * P[q](k, 0);
            A(column, row) -= w * G[q](i, a) * P[q](k, 0);
          }
        }
    }
  }
  // The traction of the exact flow on the arcs.
  for (Index f = 0; f < mesh.num_entities(1); ++f) {
    const int color = mesh.colors(1)[static_cast<std::size_t>(f)];
    if (color != 1 && color != 2) continue;
    const CellEntity side = mesh.entity_cells(1, f)[0];
    v.reinit(side.cell, side.entity, quadrature<T, 1>(Shape::line, 10));
    const auto B = v.bf();
    for (int q = 0; q < v.num_points(); ++q) {
      const Eigen::Matrix<T, 2, 1> h =
          vortex_gradient(v.points()(0, q), v.points()(1, q)) * v.normals().col(q);
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i) b(flow.dof(velocity, a, v.dofs()[i])) += v.weights()(q) * h(a) * B[q](i, 0);
    }
  }

  AffineConstraints<T> constraints(N);
  constrain_normal_component(constraints, flow, velocity, {1, 2});
  constrain_trace(constraints, flow, velocity, all_copies, [](PointsIn<T, 2> x, MatrixOut<T> u) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) u.col(q) = vortex(x(0, q), x(1, q));
  }, {3, 4});
  constraints.constrain(flow.dof(pressure, 0, 0));
  constraints.close();
  const Matrix<T> reduced = reduce(constraints, A);
  const Matrix<T> rhs = reduce_rhs(constraints, A, b);
  const Vector<T> x = expand(constraints, Matrix<T>(reduced.partialPivLu().solve(rhs)));

  T error = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    v.reinit(c, quadrature<T, 2>(Shape::quadrangle, 8));
    const auto B = v.bf();
    for (int q = 0; q < v.num_points(); ++q) {
      Eigen::Matrix<T, 2, 1> u = -vortex(v.points()(0, q), v.points()(1, q));
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < v.size(); ++i) u(a) += B[q](i, 0) * x(flow.dof(velocity, a, v.dofs()[i]));
      error += v.weights()(q) * u.squaredNorm();
    }
  }
  return {std::sqrt(error), wall_flux<T>(flow, velocity, x, 0, {1, 2}).first};
}

TYPED_TEST(ConstraintsNormal, StokesFlowInABendWithSlipWalls) {
  using T = TypeParam;
  const bool single = std::is_same_v<T, float>;
  const std::vector<int> sizes = single ? std::vector<int>{2, 4} : std::vector<int>{2, 4, 8};
  std::vector<T> errors;
  for (const int n : sizes) {
    const auto [error, flux] = stokes_in_a_bend<T>(n);
    errors.push_back(error);
    EXPECT_LE(std::abs(flux), test::tolerance<T>(1000)) << "n = " << n;
  }
  for (std::size_t k = 1; k < errors.size(); ++k) {
    const T rate = std::log2(errors[k - 1] / errors[k]);
    EXPECT_GT(rate, T(2.7)) << "from n = " << sizes[k - 1] << " to " << sizes[k] << ": " << errors[k - 1] << " to "
                            << errors[k];
  }
  EXPECT_LT(errors.back(), single ? T(1e-3) : T(1e-4));
}

}  // namespace
}  // namespace fe
