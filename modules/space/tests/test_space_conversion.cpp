// Tests of the conversion mode of FunctionSpace (module 3, phase 6): meshes of triangles and quadrangles whose shapes
// use different points.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "fe/space/cell_values.hpp"
#include "fe/space/operations.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::contains;
using test::continuity_error;
using test::error_of;
using test::hex_grid;
using test::lift;
using test::mixed_mesh;
using test::quad_grid;
using test::rotated;
using test::scale_of;
using test::shuffled;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceConversion : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceConversion, test::Scalars);

// --- meshes, options and functions ---

template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> bent(Mesh<T, Dim, SpaceDim> mesh) {
  bend(mesh);
  return mesh;
}

/// Points `nodes` on the quadrangles (the triangles keep their standard points); with `target`, the conversion mode.
SpaceOptions with_points(NodeFamily nodes, std::optional<NodeFamily> target = std::nullopt) {
  SpaceOptions options;
  options.element.nodes = nodes;
  options.conversion = target;
  return options;
}

template <class T>
Vector<T> random_vector(Index n, unsigned seed) {
  std::mt19937 generator(seed);
  std::uniform_real_distribution<double> uniform(-1, 1);
  Vector<T> v(n);
  for (Index j = 0; j < n; ++j) v(j) = T(uniform(generator));
  return v;
}

/// The coefficients of the functions of a CellValues, from global coefficients.
template <class T, int Dim, int SpaceDim>
Vector<T> gather(const CellValues<T, Dim, SpaceDim>& values, const Vector<T>& u) {
  Vector<T> local(values.size());
  for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
  return local;
}

/// A smooth function in no space, with as many components as f has rows.
template <class T, int SpaceDim>
void smooth(PointsIn<T, SpaceDim> x, MatrixOut<T> f) {
  for (Eigen::Index q = 0; q < x.cols(); ++q)
    for (Eigen::Index r = 0; r < f.rows(); ++r)
      f(r, q) = std::sin(T(0.3) * T(r + 1) + T(0.7) * x(0, q) - T(0.4) * x(1, q)) + T(r) * x(0, q) * x(1, q);
}

/// The discrete function sum_j u_j psi_j of a space, as a callable of interpolate, which calls it once per cell in the
/// order of the cells; the reference points come from Mesh::project.
template <class T, int SpaceDim>
class Discrete {
 public:
  Discrete(const FunctionSpace<T, 2, SpaceDim>& space, const Vector<T>& u) : space_(&space), u_(&u), values_(space) {}

  void operator()(PointsIn<T, SpaceDim> x, MatrixOut<T> f) {
    const Index cell = next++;
    f.setZero();
    if (cell >= space_->mesh().num_cells() || x.cols() == 0) return;
    const Projection<T> p = space_->mesh().project(cell, x);
    failures += p.failures;
    values_.reinit(cell, p.xi);
    const Vector<T> local = gather(values_, *u_);
    const auto bf = values_.bf();
    for (int q = 0; q < bf.size(); ++q) f.col(q) = bf[q].transpose() * local;
  }

  Index next = 0;
  int failures = 0;

 private:
  const FunctionSpace<T, 2, SpaceDim>* space_;
  const Vector<T>* u_;
  CellValues<T, 2, SpaceDim> values_;
};

// --- checks ---

/// The global functions are continuous across the interior edges (values, normal or tangential components), seen by
/// cell reinits and by facet reinits.
template <class T, int SpaceDim>
void expect_continuous(const FunctionSpace<T, 2, SpaceDim>& space, const std::string& name) {
  SCOPED_TRACE(name);
  for (const bool facet_reinit : {false, true}) {
    int facets = 0;
    EXPECT_LE(continuity_error(space, facets, facet_reinit), value_tolerance<T>()) << "facet reinit: " << facet_reinit;
    EXPECT_GT(facets, 0);
  }
}

/// On straight cells, the interpolant of a polynomial of total degree `degree` (in the plane of the first two
/// coordinates, tangent on a lifted surface) is that polynomial: the space contains it.
template <class T, int SpaceDim>
void expect_polynomials(const FunctionSpace<T, 2, SpaceDim>& space, int degree, const std::string& name) {
  SCOPED_TRACE(name);
  const auto power = [](T x, int n) {
    T result = 1;
    for (int k = 0; k < n; ++k) result *= x;
    return result;
  };
  const auto f = [degree, power](PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
    values.setZero();
    for (Eigen::Index q = 0; q < x.cols(); ++q)
      for (Eigen::Index r = 0; r < std::min<Eigen::Index>(values.rows(), 2); ++r)
        for (int i = 0; i <= degree; ++i)
          for (int j = 0; i + j <= degree; ++j)
            values(r, q) += T(1 + i + 2 * j + 3 * static_cast<int>(r)) / T(7) * power(x(0, q), i) * power(x(1, q), j);
  };
  const Vector<T> u = interpolate(space, f);
  CellValues<T, 2, SpaceDim> values(space);
  T error = 0, scale = 1;
  for (Index c = 0; c < space.mesh().num_cells(); ++c) {
    values.reinit(c, quadrature<T, 2>(space.mesh().cell_shape(c), 4));
    const Vector<T> local = gather(values, u);
    Matrix<T> expected(space.value_size(), values.num_points());
    f(values.points(), expected);
    const auto bf = values.bf();
    for (int q = 0; q < bf.size(); ++q)
      error = std::max(error, (bf[q].transpose() * local - expected.col(q)).cwiseAbs().maxCoeff());
    scale = std::max(scale, scale_of(expected));
  }
  EXPECT_LE(error / scale, value_tolerance<T>());
}

/// Interpolating the discrete function of random DOFs gives them back.
template <class T, int SpaceDim>
void expect_reproduction(const FunctionSpace<T, 2, SpaceDim>& space, const std::string& name) {
  SCOPED_TRACE(name);
  const Vector<T> u0 = random_vector<T>(space.num_dofs(), 7);
  Discrete<T, SpaceDim> f(space, u0);
  const Vector<T> u = interpolate(space, f);
  EXPECT_EQ(f.failures, 0);
  EXPECT_LE((u - u0).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(u0));
}

/// On straight edges, the DOFs of each edge sit at the interior points of `line` (the trace element in the target
/// points), in the reference orientation of the edge (from its smaller node number). Point DOFs of the scalar families
/// are the values there.
template <class T, int SpaceDim>
void expect_edge_points(const FunctionSpace<T, 2, SpaceDim>& space, const FiniteElement<T, 1>& line,
                        const std::string& name) {
  SCOPED_TRACE(name);
  const Mesh<T, 2, SpaceDim>& mesh = space.mesh();
  const PointMatrix<T, SpaceDim> points = space.dof_points();
  const Indices owned = line.entity_dofs(1, 0);
  const PointMatrix<T, 1> eta = line.dof_points();
  for (Index e = 0; e < mesh.num_entities(1); ++e) {
    const DofRange range = space.entity_dofs(1, e);
    ASSERT_EQ(range.size, owned.size());
    const Span<Index> vertices = mesh.entity_vertices(1, e);
    const Eigen::Matrix<T, SpaceDim, 1> a = mesh.nodes().col(std::min(vertices[0], vertices[1]));
    const Eigen::Matrix<T, SpaceDim, 1> b = mesh.nodes().col(std::max(vertices[0], vertices[1]));
    for (int k = 0; k < range.size; ++k) {
      const Eigen::Matrix<T, SpaceDim, 1> p = points.col(range.first + k);
      const T t = (p - a).dot(b - a) / (b - a).squaredNorm();
      EXPECT_NEAR(t, eta(0, owned[k]), value_tolerance<T>()) << "edge " << e << ", DOF " << k;
      EXPECT_LE((a + t * (b - a) - p).norm(), value_tolerance<T>()) << "edge " << e << ", DOF " << k;
    }
  }
  if (space.value_size() == 1) {
    const Vector<T> u = interpolate(space, smooth<T, SpaceDim>);
    Matrix<T> expected(1, space.num_dofs());
    smooth<T, SpaceDim>(points, expected);
    EXPECT_LE((u.transpose() - expected).cwiseAbs().maxCoeff(), value_tolerance<T>());
  }
}

/// Two spaces with the same functions: the same numbering and the same values in every cell.
template <class T, int SpaceDim>
void expect_same(const FunctionSpace<T, 2, SpaceDim>& a, const FunctionSpace<T, 2, SpaceDim>& b,
                 const std::string& name) {
  SCOPED_TRACE(name);
  ASSERT_EQ(a.num_dofs(), b.num_dofs());
  CellValues<T, 2, SpaceDim> va(a), vb(b);
  for (Index c = 0; c < a.mesh().num_cells(); ++c) {
    const Span<Index> da = a.cell_dofs(c), db = b.cell_dofs(c);
    EXPECT_TRUE(std::equal(da.begin(), da.end(), db.begin(), db.end())) << "cell " << c;
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(a.mesh().cell_shape(c), 3);
    va.reinit(c, rule);
    vb.reinit(c, rule);
    EXPECT_EQ((va.bf().matrix() - vb.bf().matrix()).cwiseAbs().maxCoeff(), T(0)) << "cell " << c;
  }
}

/// derivative_matrix against CellValues: for random coefficients a, `derivative` of sum_j a_j psi_j (from the
/// CellValues of `from`) is sum_i (D a)_i chi_i at the points of a rule in every cell.
template <class T, class Derivative>
void expect_derivative(const FunctionSpace<T, 2>& from, const FunctionSpace<T, 2>& to, Derivative derivative,
                       const std::string& name) {
  SCOPED_TRACE(name);
  const Eigen::SparseMatrix<T> D = derivative_matrix(from, to);
  const Vector<T> a = random_vector<T>(from.num_dofs(), 3);
  const Vector<T> b = D * a;
  CellValues<T, 2> u(from), v(to);
  T error = 0, scale = 1;
  for (Index c = 0; c < from.mesh().num_cells(); ++c) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(from.mesh().cell_shape(c), 4);
    u.reinit(c, rule);
    v.reinit(c, rule);
    const Vector<T> la = gather(u, a), lb = gather(v, b);
    const auto du = derivative(u);
    const auto chi = v.bf();
    for (int q = 0; q < u.num_points(); ++q) {
      const Vector<T> expected = du[q].transpose() * la;
      error = std::max(error, (chi[q].transpose() * lb - expected).cwiseAbs().maxCoeff());
      scale = std::max(scale, expected.cwiseAbs().maxCoeff());
    }
  }
  EXPECT_LE(error / scale, value_tolerance<T>());
}

/// trace_matrix of an H1 space on the boundary of its mesh against CellValues: the values of sum_j a_j psi_j at points
/// of each boundary edge are those of sum_i (R a)_i chi_i, chi the basis of Lagrange `order` on the edges.
template <class T>
void expect_trace(const FunctionSpace<T, 2>& space, int order, const std::string& name) {
  SCOPED_TRACE(name);
  const DerivedMesh<T, 1, 2> derived = boundary(space.mesh());
  const FunctionSpace<T, 1, 2> trace(derived.mesh, Family::Lagrange, order);
  const Eigen::SparseMatrix<T> R = trace_matrix(space, trace, derived);
  const Vector<T> a = random_vector<T>(space.num_dofs(), 5);
  const Vector<T> b = R * a;
  CellValues<T, 2> u(space);
  CellValues<T, 1, 2> v(trace);
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 2 * order);
  T error = 0, scale = 1;
  for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
    v.reinit(c, rule);
    u.reinit(derived.link.cell[static_cast<std::size_t>(c)], source_points(space.mesh(), derived, c, rule.points()));
    const Vector<T> la = gather(u, a), lb = gather(v, b);
    for (int q = 0; q < rule.size(); ++q) {
      const T expected = (u.bf()[q].transpose() * la)(0);
      error = std::max(error, std::abs((v.bf()[q].transpose() * lb)(0) - expected));
      scale = std::max(scale, std::abs(expected));
    }
  }
  EXPECT_LE(error / scale, value_tolerance<T>());
}

// --- tests ---

TYPED_TEST(SpaceConversion, Continuity) {
  using T = TypeParam;
  const Mesh<T, 2> curved = shuffled(bent(mixed_mesh<T>(2)), 3);
  const Mesh<T, 2> turned = rotated(mixed_mesh<T>(1), 2);  // reflected cells, edges seen both ways
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  for (const Mesh<T, 2>* mesh : {&curved, &turned}) {
    const std::string where = mesh == &curved ? "curved mixed mesh" : "rotated mixed mesh";
    for (const NodeFamily target : {gl, NodeFamily::equispaced}) {
      const std::string to = target == gl ? ", Gauss-Lobatto edges" : ", equispaced edges";
      for (int p = 3; p <= 5; ++p)
        expect_continuous(FunctionSpace(*mesh, Family::Lagrange, p, with_points(gl, target)),
                          where + to + ": Lagrange " + std::to_string(p));
      for (int p = 3; p <= 4; ++p)
        expect_continuous(FunctionSpace(*mesh, Family::Serendipity, p, with_points(gl, target)),
                          where + to + ": serendipity " + std::to_string(p));
    }
    for (const NodeFamily target : {gauss, NodeFamily::equispaced_open}) {
      const std::string to = target == gauss ? ", Gauss edges" : ", open equispaced edges";
      for (int k = 1; k <= 3; ++k) {
        expect_continuous(FunctionSpace(*mesh, Family::RT_points, k, with_points(gauss, target)),
                          where + to + ": RT_points " + std::to_string(k));
        expect_continuous(FunctionSpace(*mesh, Family::N1_points, k, with_points(gauss, target)),
                          where + to + ": N1_points " + std::to_string(k));
      }
    }
  }
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
  expect_continuous(FunctionSpace(surface, Family::Lagrange, 4, with_points(gl, gl)), "surface: Lagrange 4, GL edges");
  expect_continuous(FunctionSpace(surface, Family::Lagrange, 4, with_points(gl, NodeFamily::equispaced)),
                    "surface: Lagrange 4, equispaced edges");
  expect_continuous(FunctionSpace(surface, Family::RT_points, 2, with_points(gauss, gauss)), "surface: RT_points 2");
  expect_continuous(FunctionSpace(surface, Family::N1_points, 2, with_points(gauss, NodeFamily::equispaced_open)),
                    "surface: N1_points 2");
}

TYPED_TEST(SpaceConversion, Polynomials) {
  using T = TypeParam;
  const Mesh<T, 2> straight = shuffled(mixed_mesh<T>(1), 5);
  const Mesh<T, 2> turned = rotated(mixed_mesh<T>(1), 3);
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  for (const Mesh<T, 2>* mesh : {&straight, &turned}) {
    const std::string where = mesh == &straight ? "straight mixed mesh" : "rotated mixed mesh";
    for (const NodeFamily target : {gl, NodeFamily::equispaced}) {
      const std::string to = target == gl ? ", Gauss-Lobatto edges" : ", equispaced edges";
      for (int p = 3; p <= 5; ++p)
        expect_polynomials(FunctionSpace(*mesh, Family::Lagrange, p, with_points(gl, target)), p,
                           where + to + ": Lagrange " + std::to_string(p));
      expect_polynomials(FunctionSpace(*mesh, Family::Serendipity, 4, with_points(gl, target)), 4,
                         where + to + ": serendipity 4");
    }
    for (const NodeFamily target : {gauss, NodeFamily::equispaced_open}) {
      const std::string to = target == gauss ? ", Gauss edges" : ", open equispaced edges";
      for (int k = 1; k <= 3; ++k) {
        expect_polynomials(FunctionSpace(*mesh, Family::RT_points, k, with_points(gauss, target)), k,
                           where + to + ": RT_points " + std::to_string(k));
        expect_polynomials(FunctionSpace(*mesh, Family::N1_points, k, with_points(gauss, target)), k,
                           where + to + ": N1_points " + std::to_string(k));
      }
    }
  }
  const Mesh<T, 2, 3> surface = shuffled(lift<3>(mixed_mesh<T>(1)), 6);
  expect_polynomials(FunctionSpace(surface, Family::Lagrange, 4, with_points(gl, gl)), 4, "surface: Lagrange 4");
  expect_polynomials(FunctionSpace(surface, Family::RT_points, 2, with_points(gauss, gauss)), 2,
                     "surface: RT_points 2");
}

TYPED_TEST(SpaceConversion, Reproduction) {
  using T = TypeParam;
  const Mesh<T, 2> curved = shuffled(bent(mixed_mesh<T>(2)), 7);
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  expect_reproduction(FunctionSpace(curved, Family::Lagrange, 4, with_points(gl, gl)), "Lagrange 4, GL edges");
  expect_reproduction(FunctionSpace(curved, Family::Lagrange, 4, with_points(gl, NodeFamily::equispaced)),
                      "Lagrange 4, equispaced edges");
  expect_reproduction(FunctionSpace(curved, Family::Serendipity, 4, with_points(gl, gl)), "serendipity 4");
  expect_reproduction(FunctionSpace(curved, Family::RT_points, 2, with_points(gauss, gauss)), "RT_points 2");
  expect_reproduction(FunctionSpace(curved, Family::N1_points, 2, with_points(gauss, NodeFamily::equispaced_open)),
                      "N1_points 2");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 8);
  expect_reproduction(FunctionSpace(surface, Family::Lagrange, 3, with_points(gl, gl)), "surface: Lagrange 3");
}

TYPED_TEST(SpaceConversion, EdgePoints) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = shuffled(mixed_mesh<T>(1), 9);
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  for (const NodeFamily target : {gl, NodeFamily::equispaced}) {
    const ScalarElement<T, 1> line(Family::Lagrange, Shape::line, 4, {target});
    expect_edge_points(FunctionSpace(mesh, Family::Lagrange, 4, with_points(gl, target)), line,
                       target == gl ? "Lagrange 4, GL edges" : "Lagrange 4, equispaced edges");
    expect_edge_points(FunctionSpace(mesh, Family::Serendipity, 4, with_points(gl, target)), line,
                       target == gl ? "serendipity 4, GL edges" : "serendipity 4, equispaced edges");
  }
  for (const NodeFamily target : {gauss, NodeFamily::equispaced_open}) {
    const ScalarElement<T, 1> line(Family::DG_points, Shape::line, 2, {target});
    expect_edge_points(FunctionSpace(mesh, Family::RT_points, 2, with_points(gauss, target)), line,
                       target == gauss ? "RT_points 2, Gauss edges" : "RT_points 2, open equispaced edges");
    expect_edge_points(FunctionSpace(mesh, Family::N1_points, 2, with_points(gauss, target)), line,
                       target == gauss ? "N1_points 2, Gauss edges" : "N1_points 2, open equispaced edges");
  }
}

TYPED_TEST(SpaceConversion, NothingToConvert) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(bent(mixed_mesh<T>(2)), 2);
  const Mesh<T, 2> quads = shuffled(quad_grid<T>(2, 2), 3);
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  // The same points on every edge: up to order 2, or a single shape.
  expect_same(FunctionSpace(mixed, Family::Lagrange, 2, with_points(gl, gl)),
              FunctionSpace(mixed, Family::Lagrange, 2, with_points(gl)), "Lagrange 2, mixed mesh");
  expect_same(FunctionSpace(quads, Family::Lagrange, 4, with_points(gl, gl)),
              FunctionSpace(quads, Family::Lagrange, 4, with_points(gl)), "Lagrange 4, quadrangles");
  expect_same(FunctionSpace(mixed, Family::RT_points, 0, with_points(gauss, gauss)),
              FunctionSpace(mixed, Family::RT_points, 0, with_points(gauss)), "RT_points 0, mixed mesh");
  expect_same(FunctionSpace(mixed, Family::BDM_points, 2, with_points(NodeFamily::equispaced, NodeFamily::equispaced)),
              FunctionSpace(mixed, Family::BDM_points, 2), "BDM_points 2, mixed mesh");
  // Nothing shared: the option is ignored.
  expect_same(FunctionSpace(mixed, Family::DG_points, 2, with_points(gl, NodeFamily::padua)),
              FunctionSpace(mixed, Family::DG_points, 2, with_points(gl)), "DG_points 2");
  SpaceOptions broken = with_points(gl, NodeFamily::equispaced), fixed = with_points(gl);
  broken.broken = fixed.broken = true;
  expect_same(FunctionSpace(mixed, Family::Lagrange, 3, broken), FunctionSpace(mixed, Family::Lagrange, 3, fixed),
              "broken Lagrange 3");
}

TYPED_TEST(SpaceConversion, Matrices) {
  using T = TypeParam;
  const Mesh<T, 2> curved = shuffled(bent(mixed_mesh<T>(2)), 4);
  const NodeFamily gl = NodeFamily::gauss_lobatto, gauss = NodeFamily::gauss;
  SpaceOptions piola;
  piola.l2_piola = true;
  const auto gradient = [](const CellValues<T, 2>& values) { return values.grad_bf(); };
  const auto divergence = [](const CellValues<T, 2>& values) { return values.div_bf(); };
  const auto curl = [](const CellValues<T, 2>& values) { return values.curl_bf(); };
  for (const NodeFamily target : {gl, NodeFamily::equispaced}) {
    const FunctionSpace p3(curved, Family::Lagrange, 3, with_points(gl, target));
    const std::string to = target == gl ? "GL edges" : "equispaced edges";
    expect_derivative(p3, FunctionSpace(curved, Family::N1, 2), gradient, "Lagrange 3 -> N1 2, " + to);
    expect_derivative(p3, FunctionSpace(curved, Family::N1_points, 2, with_points(gauss, gauss)), gradient,
                      "Lagrange 3 -> N1_points 2 (both converted), " + to);
    expect_trace(p3, 3, "trace of Lagrange 3, " + to);
  }
  expect_derivative(FunctionSpace(curved, Family::RT_points, 2, with_points(gauss, gauss)),
                    FunctionSpace(curved, Family::DG, 2, piola), divergence, "RT_points 2 -> DG 2");
  expect_derivative(FunctionSpace(curved, Family::N1_points, 2, with_points(gauss, NodeFamily::equispaced_open)),
                    FunctionSpace(curved, Family::DG, 2, piola), curl, "N1_points 2 -> DG 2");
}

TYPED_TEST(SpaceConversion, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = mixed_mesh<T>(1);
  const NodeFamily gl = NodeFamily::gauss_lobatto;
  // Fixed mode refuses the mixed points from order 3 and points to the conversion mode.
  EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 3, with_points(gl)); }),
                       "use the same points on every shape or SpaceOptions::conversion"));
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 3, with_points(gl, gl)); }), "");

  // Cells of dimension 1 and 3.
  const std::string dimension =
      "fe: FunctionSpace: the conversion mode is for cells of dimension 2 (triangles and quadrangles), not ";
  const Mesh<T, 1, 2> circle = wire<T, 2>(4, true);
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 1, 2>(circle, Family::Lagrange, 2, with_points(gl, gl)); }),
            dimension + "1");
  const Mesh<T, 3> hexahedra = hex_grid<T>(1);
  EXPECT_EQ(error_of([&] { FunctionSpace<T, 3>(hexahedra, Family::Lagrange, 2, with_points(gl, gl)); }),
            dimension + "3");

  // Families without points, even broken.
  for (const Family family : {Family::RT, Family::BDM, Family::N1, Family::N2, Family::DG}) {
    const int order = family == Family::BDM || family == Family::N2 ? 1 : 0;
    SpaceOptions options = with_points(NodeFamily::standard, NodeFamily::equispaced);
    EXPECT_EQ(error_of([&] { FunctionSpace<T, 2>(mixed, family, order, options); }),
              std::string("fe: FunctionSpace: the conversion mode is for the families with points, not for ") +
                  detail::name(family));
    options.broken = true;
    EXPECT_TRUE(contains(error_of([&] { FunctionSpace<T, 2>(mixed, family, order, options); }), "with points"));
  }

  // Point families that the family does not have on quadrangles.
  EXPECT_TRUE(contains(
      error_of([&] { FunctionSpace<T, 2>(mixed, Family::Lagrange, 3, with_points(gl, NodeFamily::gauss)); }),
      "fe: FunctionSpace: the conversion mode: "));
  EXPECT_TRUE(contains(
      error_of([&] { FunctionSpace<T, 2>(mixed, Family::RT_points, 1, with_points(NodeFamily::gauss, gl)); }),
      "fe: FunctionSpace: the conversion mode: "));
  EXPECT_TRUE(contains(
      error_of([&] { FunctionSpace<T, 2>(mixed, Family::BDM_points, 1, with_points(NodeFamily::standard, gl)); }),
      "fe: FunctionSpace: the conversion mode: "));
}

}  // namespace
}  // namespace fe
