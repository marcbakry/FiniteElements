// Tests of constrain_periodic (module 4, phase 4): the pairs of DOFs against a matching by brute force, on rotated,
// shuffled, mixed, non-conforming, surface, volume and 1D meshes, for Lagrange and Serendipity, in a block and with an
// antiperiodic factor; periodic and antiperiodic Poisson problems, which converge at the expected rate; the corners of
// a doubly periodic square and the projection onto its space; a rotation with a fixed point; the errors and warnings.

#include <gtest/gtest.h>

#include <Eigen/SparseCholesky>

#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "fe/mesh/refinement.hpp"
#include "space_constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::colour_box;
using test::contains;
using test::error_of;
using test::WarningCapture;

template <class T>
class ConstraintsPeriodic : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsPeriodic, test::Scalars);

constexpr double pi = 3.14159265358979323846;

// --- meshes and transforms ---

/// The unit square cut into k x k quadrangles of order p, its sides coloured 1 (x = 0), 2 (x = 1), 3 (y = 0) and
/// 4 (y = 1).
template <class T>
Mesh<T, 2> unit_square(int k, int p) {
  Mesh<T, 2> mesh = test::quad_grid<T>(k, k, p);
  mesh.nodes() /= T(k);
  colour_box<T>(mesh, {T(1), T(1)});
  return mesh;
}

/// The translation by d, as a batch transform.
template <class T, int SpaceDim>
auto translation(const Eigen::Matrix<T, SpaceDim, 1>& d) {
  return [d](PointsIn<T, SpaceDim> x, MatrixOut<T> y) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) y.col(q) = x.col(q) + d;
  };
}
template <class T>
auto translation(T dx, T dy) {
  return translation<T, 2>(Eigen::Matrix<T, 2, 1>(dx, dy));
}

// --- checks ---

/// constrain_periodic of the colours onto the target colours, the space starting at unknown 2 of a larger system,
/// against a matching by brute force: each DOF j of the colours holds factor times the value of the DOF of the target
/// colours whose point is the image of its own, for random values of the free unknowns, and the DOFs of the colours
/// are the constrained ones.
template <class T, int Dim, int SpaceDim, class Transform>
void check_pairs(const FunctionSpace<T, Dim, SpaceDim>& space, const std::vector<int>& colors,
                 const std::vector<int>& target_colors, const Transform& transform, T factor = T(1)) {
  const Index first = 2;
  AffineConstraints<T> constraints(first + space.num_dofs() + 1);
  constrain_periodic(constraints, space, colors, target_colors, transform, factor, first);
  constraints.close();
  const std::vector<Index> sources = space.boundary_dofs(colors);
  const std::vector<Index> targets = space.boundary_dofs(target_colors);
  ASSERT_FALSE(sources.empty());
  EXPECT_EQ(constraints.num_constrained(), static_cast<Index>(sources.size()));
  EXPECT_FALSE(constraints.is_constrained(0));
  EXPECT_FALSE(constraints.is_constrained(first + space.num_dofs()));

  const PointMatrix<T, SpaceDim> points = space.dof_points();
  PointMatrix<T, SpaceDim> x(SpaceDim, static_cast<Eigen::Index>(sources.size()));
  for (std::size_t s = 0; s < sources.size(); ++s) x.col(static_cast<Eigen::Index>(s)) = points.col(sources[s]);
  Matrix<T> images(SpaceDim, x.cols());
  transform(x, images);
  const Matrix<T> free = test::random_matrix<T>(static_cast<Index>(constraints.free_dofs().size()), 1, 7);
  const Matrix<T> values = expand(constraints, free);
  for (std::size_t s = 0; s < sources.size(); ++s) {
    EXPECT_TRUE(constraints.is_constrained(first + sources[s])) << "DOF " << sources[s];
    int matches = 0;
    for (const Index k : targets) {
      if ((points.col(k) - images.col(static_cast<Eigen::Index>(s))).norm() > T(1e-3)) continue;
      ++matches;
      EXPECT_NEAR(values(first + sources[s], 0), factor * values(first + k, 0), test::tolerance<T>(10))
          << "DOF " << sources[s] << ", partner " << k;
    }
    EXPECT_EQ(matches, 1) << "DOF " << sources[s];
  }
}

/// Stiffness matrix and load vector of -laplacian(u) = f on a plane mesh, with a rule of order `order`.
template <class T, class F>
std::pair<Eigen::SparseMatrix<T>, Vector<T>> poisson_system(const FunctionSpace<T, 2>& space, const F& f, int order) {
  std::vector<Eigen::Triplet<T>> entries;
  Vector<T> b = Vector<T>::Zero(space.num_dofs());
  CellValues<T, 2> values(space);
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    values.reinit(c, quadrature<T, 2>(space.mesh().cell_shape(c), order));
    const Span<Index> dofs = values.dofs();
    const VectorView<T> w = values.weights();
    const MatrixView<T> x = values.points();
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    const PointValues<T, 2> grad = values.grad_bf();
    for (int q = 0; q < values.num_points(); ++q) {
      const T load = f(x(0, q), x(1, q));
      for (int i = 0; i < values.size(); ++i) {
        b(dofs[i]) += w(q) * load * bf[q](i, 0);
        for (int j = 0; j < values.size(); ++j)
          entries.emplace_back(static_cast<int>(dofs[i]), static_cast<int>(dofs[j]),
                               w(q) * grad[q].row(i).dot(grad[q].row(j)));
      }
    }
  }
  Eigen::SparseMatrix<T> a(space.num_dofs(), space.num_dofs());
  a.setFromTriplets(entries.begin(), entries.end());
  return {std::move(a), std::move(b)};
}

/// L2 error of the discrete function u on a plane mesh against the exact function.
template <class T, class F>
double l2_error(const FunctionSpace<T, 2>& space, const Matrix<T>& u, const F& exact, int order) {
  CellValues<T, 2> values(space);
  double error = 0;
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    values.reinit(c, quadrature<T, 2>(space.mesh().cell_shape(c), order));
    const VectorView<T> w = values.weights();
    const MatrixView<T> x = values.points();
    const PointValues<T, Eigen::Dynamic> bf = values.bf();
    for (int q = 0; q < values.num_points(); ++q) {
      T u_h = 0;
      for (int i = 0; i < values.size(); ++i) u_h += u(values.dofs()[i], 0) * bf[q](i, 0);
      const double d = double(u_h) - double(exact(x(0, q), x(1, q)));
      error += double(w(q)) * d * d;
    }
  }
  return std::sqrt(error);
}

/// -laplacian(u) = f on the unit square cut into k x k Q2 quadrangles, u = 0 on y = 0 and y = 1 (constrain_trace), u
/// periodic in x (factor 1, u = sin(2 pi x) sin(pi y)) or antiperiodic (factor -1, u = cos(pi x) sin(pi y)): the L2
/// error. Without the periodic lines, the sides x = 0 and x = 1 would get the natural condition du/dx = 0, which u does
/// not satisfy.
template <class T>
double periodic_poisson_error(int k, T factor) {
  const Mesh<T, 2> mesh = unit_square<T>(k, 1);
  const FunctionSpace<T, 2> space(mesh, Family::Lagrange, 2);
  const bool periodic = factor == T(1);
  const auto exact = [periodic](T x, T y) {
    return periodic ? T(std::sin(2 * pi * x) * std::sin(pi * y)) : T(std::cos(pi * x) * std::sin(pi * y));
  };
  const T scale = periodic ? T(5 * pi * pi) : T(2 * pi * pi);
  const auto f = [&](T x, T y) { return scale * exact(x, y); };
  AffineConstraints<T> constraints(space.num_dofs());
  constrain_periodic(constraints, space, {2}, {1}, translation(T(-1), T(0)), factor);
  constrain_trace(constraints, space, {3, 4});  // after the periodic lines: it wins at the corners
  constraints.close();
  const std::pair<Eigen::SparseMatrix<T>, Vector<T>> system = poisson_system(space, f, 6);
  const Eigen::SparseMatrix<T> reduced = reduce(constraints, system.first);  // symmetric positive definite
  const Eigen::SimplicialLDLT<Eigen::SparseMatrix<T>> solver(reduced);
  const Matrix<T> free = solver.solve(reduce_rhs(constraints, system.first, system.second));
  return l2_error(space, expand(constraints, free), exact, 8);
}

// --- tests ---

TYPED_TEST(ConstraintsPeriodic, PairsOnEveryKindOfMesh) {
  using T = TypeParam;
  // Triangles in every orientation, periodic in x, and antiperiodic.
  Mesh<T, 2> triangles = test::rotated(test::triangle_grid<T>(3, 2), 1);
  colour_box<T>(triangles, {T(3), T(2)});
  check_pairs(FunctionSpace<T, 2>(triangles, Family::Lagrange, 3), {2}, {1}, translation(T(-3), T(0)));
  check_pairs(FunctionSpace<T, 2>(triangles, Family::Lagrange, 2), {2}, {1}, translation(T(-3), T(0)), T(-1));
  // Serendipity on shuffled quadrangles of order 2, periodic in y.
  Mesh<T, 2> quadrangles = test::shuffled(test::quad_grid<T>(2, 2, 2), 2);
  colour_box<T>(quadrangles, {T(2), T(2)});
  check_pairs(FunctionSpace<T, 2>(quadrangles, Family::Serendipity, 3), {4}, {3}, translation(T(0), T(-2)));
  // Quadrangles on the side x = 0, triangles on the side x = 4.
  Mesh<T, 2> mixed = test::mixed_mesh<T>(2);
  colour_box<T>(mixed, {T(4), T(2)});
  check_pairs(FunctionSpace<T, 2>(mixed, Family::Lagrange, 2), {2}, {1}, translation(T(-4), T(0)));
  // Both sides refined alike: hanging nodes inside, matching DOFs on the sides.
  Mesh<T, 2> hanging = refine(test::quad_grid<T>(3, 1), {0, 2}, Conformity::non_conforming).mesh;
  colour_box<T>(hanging, {T(3), T(1)});
  check_pairs(FunctionSpace<T, 2>(hanging, Family::Lagrange, 2), {2}, {1}, translation(T(-3), T(0)));
  // Shuffled hexahedra, periodic in z.
  Mesh<T, 3> hexahedra = test::shuffled(test::hex_grid<T>(2), 3);
  colour_box<T>(hexahedra, {T(2), T(2), T(2)});
  check_pairs(FunctionSpace<T, 3>(hexahedra, Family::Lagrange, 2), {6}, {5},
              translation<T, 3>(Eigen::Matrix<T, 3, 1>(T(0), T(0), T(-2))));
  // A surface in space, periodic in x.
  Mesh<T, 2, 3> plate = test::lift<3>(test::triangle_grid<T>(2, 2));
  colour_box<T>(plate, {T(2), T(2)});
  check_pairs(FunctionSpace<T, 2, 3>(plate, Family::Lagrange, 2), {2}, {1},
              translation<T, 3>(Eigen::Matrix<T, 3, 1>(T(-2), T(0), T(0))));
  // A segment [0, 4]: the colours of its ends are those of their nodes.
  Mesh<T, 1> segment = test::wire<T, 1>(4);
  segment.colors(0)(0) = 1;
  segment.colors(0)(4) = 2;
  check_pairs(FunctionSpace<T, 1>(segment, Family::Lagrange, 3), {2}, {1},
              translation<T, 1>(Eigen::Matrix<T, 1, 1>(T(-4))));
}

TYPED_TEST(ConstraintsPeriodic, PeriodicPoissonConverges) {
  using T = TypeParam;
  for (const T factor : {T(1), T(-1)}) {
    const double coarse = periodic_poisson_error<T>(4, factor);
    const double fine = periodic_poisson_error<T>(8, factor);
    const double rate = std::log2(coarse / fine);
    EXPECT_GT(rate, 2.8) << "factor " << factor << ": errors " << coarse << ", " << fine;
    EXPECT_LT(rate, 3.3) << "factor " << factor;
    EXPECT_LT(fine, 2e-3) << "factor " << factor;
  }
}

TYPED_TEST(ConstraintsPeriodic, DoublyPeriodicSquare) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = unit_square<T>(3, 1);
  const FunctionSpace<T, 2> space(mesh, Family::Lagrange, 2);  // 7 x 7 DOFs, 7 on each side
  AffineConstraints<T> constraints(space.num_dofs());
  constrain_periodic(constraints, space, {2}, {1}, translation(T(-1), T(0)));
  constrain_periodic(constraints, space, {4}, {3}, translation(T(0), T(-1)));
  constraints.close();
  // The corner (1, 1) is reached by both calls, so 7 + 7 - 1 lines, and the free DOFs are 6 x 6.
  EXPECT_EQ(constraints.num_constrained(), 13);
  EXPECT_EQ(constraints.free_dofs().size(), 36u);
  // The four corners are tied together, (0, 0) being the free one.
  const PointMatrix<T, 2> points = space.dof_points();
  std::vector<Index> corners;
  for (Index j = 0; j < space.num_dofs(); ++j) {
    const bool x_end = std::abs(points(0, j)) < T(1e-3) || std::abs(points(0, j) - 1) < T(1e-3);
    const bool y_end = std::abs(points(1, j)) < T(1e-3) || std::abs(points(1, j) - 1) < T(1e-3);
    if (x_end && y_end) corners.push_back(j);
  }
  ASSERT_EQ(corners.size(), 4u);
  const Matrix<T> values =
      expand(constraints, test::random_matrix<T>(static_cast<Index>(constraints.free_dofs().size()), 1, 3));
  int free_corners = 0;
  for (const Index j : corners) {
    EXPECT_NEAR(values(j, 0), values(corners[0], 0), test::tolerance<T>(10));
    free_corners += constraints.is_constrained(j) ? 0 : 1;
  }
  EXPECT_EQ(free_corners, 1);
  // A doubly periodic function of the space is its own projection under the constraints: the load of the projection is
  // M u, M being the mass matrix.
  const Vector<T> u = interpolate(space, [](PointsIn<T, 2> x, MatrixOut<T> v) {
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      v(0, q) = T(1 + std::sin(2 * pi * x(0, q)) * std::cos(2 * pi * x(1, q)));
  });
  const Matrix<T> mass = test::mass_system(space, [](PointsIn<T, 2>, MatrixOut<T> v) { v.setZero(); }, 4).first;
  const Vector<T> load = mass * u;
  const Matrix<T> reduced = reduce(constraints, mass);
  const Matrix<T> projected =
      expand(constraints, Matrix<T>(reduced.ldlt().solve(reduce_rhs(constraints, mass, load))));
  EXPECT_LE((projected.col(0) - u).cwiseAbs().maxCoeff(), test::value_tolerance<T>());
  // A function that is not periodic is not.
  Vector<T> broken = u;
  broken(corners[1]) += 1;
  const Matrix<T> other =
      expand(constraints, Matrix<T>(reduced.ldlt().solve(reduce_rhs(constraints, mass, Vector<T>(mass * broken)))));
  EXPECT_GT((other.col(0) - broken).cwiseAbs().maxCoeff(), T(0.1));
}

TYPED_TEST(ConstraintsPeriodic, RotationWithAFixedPoint) {
  using T = TypeParam;
  // The rotation by a quarter turn about the origin takes the side y = 0 (colour 3) to the side x = 0 (colour 1). The
  // DOF at the origin is its own image.
  const Mesh<T, 2> mesh = unit_square<T>(2, 1);
  const FunctionSpace<T, 2> space(mesh, Family::Lagrange, 2);  // 5 DOFs on each side
  const auto rotation = [](PointsIn<T, 2> x, MatrixOut<T> y) {
    y.row(0) = -x.row(1);
    y.row(1) = x.row(0);
  };
  const PointMatrix<T, 2> points = space.dof_points();
  Index origin = -1;
  for (Index j = 0; j < space.num_dofs(); ++j)
    if (points.col(j).norm() < T(1e-3)) origin = j;
  ASSERT_GE(origin, 0);
  const Index first = 1;  // the space in a block of a larger system
  for (const T factor : {T(1), T(-1)}) {
    AffineConstraints<T> constraints(first + space.num_dofs());
    constrain_periodic(constraints, space, {3}, {1}, rotation, factor, first);
    constraints.close();
    // factor = 1: x_0 = x_0 constrains nothing; factor = -1: x_0 = -x_0, so x_0 = 0.
    EXPECT_EQ(constraints.num_constrained(), factor == T(1) ? 4 : 5);
    EXPECT_EQ(constraints.is_constrained(first + origin), factor != T(1));
    EXPECT_FALSE(constraints.is_constrained(0));
    const Matrix<T> values =
        expand(constraints, test::random_matrix<T>(static_cast<Index>(constraints.free_dofs().size()), 1, 5));
    for (const Index j : space.boundary_dofs({3})) {
      for (const Index k : space.boundary_dofs({1}))
        if (std::abs(points(0, j) - points(1, k)) < T(1e-3) && j != k)
          EXPECT_NEAR(values(first + j, 0), factor * values(first + k, 0), test::tolerance<T>(10)) << "DOF " << j;
    }
    if (factor != T(1)) EXPECT_EQ(values(first + origin, 0), T(0));
  }
}

TYPED_TEST(ConstraintsPeriodic, ErrorsAndWarnings) {
  using T = TypeParam;
  Mesh<T, 2> mesh = test::quad_grid<T>(3, 1);
  colour_box<T>(mesh, {T(3), T(1)});
  const FunctionSpace<T, 2> lagrange(mesh, Family::Lagrange, 1);
  const auto shift = translation(T(-3), T(0));
  AffineConstraints<T> constraints(lagrange.num_dofs() + 1);
  const auto unchanged = [&] { return constraints.num_constrained() == 0; };

  // Families.
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 0);
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, rt, {2}, {1}, shift); }),
            "fe: constrain_periodic: RT is not a scalar point family (Lagrange or Serendipity)");
  const FunctionSpace<T, 2> dg_points(mesh, Family::DG_points, 1);
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, dg_points, {2}, {1}, shift); }),
                       "DG_points is not a scalar point family"));
  // The block.
  EXPECT_EQ(error_of([&] { constrain_periodic(constraints, lagrange, {2}, {1}, shift, 1, 2); }),
            "fe: constrain_periodic: the 8 DOFs of the space from unknown 2 do not fit in the 9 unknowns of the "
            "constraints");
  // A broken space has several DOFs at a point: the two cells along y = 0 that meet at (1, 0) each have their own.
  SpaceOptions broken;
  broken.broken = true;
  const FunctionSpace<T, 2> pieces(mesh, Family::Lagrange, 1, broken);
  AffineConstraints<T> broken_constraints(pieces.num_dofs());
  EXPECT_TRUE(contains(error_of([&] {
                         constrain_periodic(broken_constraints, pieces, {4}, {3}, translation(T(0), T(-1)));
                       }),
                       "has several partners at its image"));
  EXPECT_EQ(broken_constraints.num_constrained(), 0);
  // A transform that is not one-to-one: every image is the corner (0, 0).
  const auto collapse = [](PointsIn<T, 2>, MatrixOut<T> y) { y.setZero(); };
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, lagrange, {2}, {1}, collapse); }),
                       "the transform is not one-to-one on these DOFs"));
  EXPECT_TRUE(unchanged());

  // Sides meshed differently: square 0 refined, so the side x = 0 has a DOF at (0, 0.5) and the side x = 3 has none.
  Mesh<T, 2> refined = refine(test::quad_grid<T>(3, 1), {0}, Conformity::non_conforming).mesh;
  colour_box<T>(refined, {T(3), T(1)});
  const FunctionSpace<T, 2> uneven(refined, Family::Lagrange, 1);
  AffineConstraints<T> uneven_constraints(uneven.num_dofs());
  const std::string lonely = error_of([&] {
    constrain_periodic(uneven_constraints, uneven, {1}, {2}, translation(T(3), T(0)));
  });
  EXPECT_TRUE(contains(lonely, "constrain_periodic: DOF ")) << lonely;
  EXPECT_TRUE(contains(lonely, " at (0, 0.5) has no partner: no DOF of the target colours lies at its image (3, 0.5); "
                               "the nearest is at distance 0.5"))
      << lonely;
  EXPECT_EQ(error_of([&] { constrain_periodic(uneven_constraints, uneven, {2}, {1}, translation(T(-3), T(0))); }),
            "fe: constrain_periodic: the colours have 2 DOFs and the target colours 3, so some DOFs of the target "
            "colours are no image: the DOFs of the two sides do not match");
  EXPECT_EQ(uneven_constraints.num_constrained(), 0);

  // A colour that no facet has: a warning, then no partner for any DOF.
  WarningCapture warnings;
  EXPECT_TRUE(contains(error_of([&] { constrain_periodic(constraints, lagrange, {2}, {42}, shift); }),
                       "(the target colours have no DOF)"));
  EXPECT_EQ(warnings.messages, std::vector<std::string>{"constrain_periodic: no facet has the colour 42"});
  EXPECT_TRUE(unchanged());

  // A colour of the sources that no facet has: a warning, and the DOFs of the other colours are tied. An integer factor
  // converts to the scalar type.
  warnings.messages.clear();
  constrain_periodic(constraints, lagrange, {2, 43}, {1}, shift, -1);
  EXPECT_EQ(warnings.messages, std::vector<std::string>{"constrain_periodic: no facet has the colour 43"});
  constraints.close();
  EXPECT_EQ(constraints.num_constrained(), 2);
}

}  // namespace
}  // namespace fe
