// Tests of the facet terms (module 5, phase 4): the divergence theorem with the facet operators on the boundary mesh and
// with boundary kernels, the jumps of interior kernels on conforming and non-conforming meshes, the selection of the
// facets by colour, junctions, and the facets of meshes of lines (points).

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "assembly_test_helpers.hpp"

namespace fe::test {
namespace {

template <class T>
class AssemblyFacets : public ::testing::Test {};
TYPED_TEST_SUITE(AssemblyFacets, Scalars);

template <class T>
T tolerance_of() {
  return T(std::is_same_v<T, float> ? 2e-4 : 1e-11);
}

/// A mesh moved by an affine map, so that its normals are not along the axes and every integral stays polynomial.
template <class T, int Dim>
Mesh<T, Dim> sheared(Mesh<T, Dim> mesh) {
  mesh.transform(some_matrix<T, Dim>(false), Eigen::Matrix<T, Dim, 1>::Constant(T(0.3)));
  return mesh;
}

/// A polynomial vector field of degree 2.
template <class T, int Dim>
void quadratic_field(PointsIn<T, Dim> x, MatrixOut<T> values) {
  for (Index q = 0; q < x.cols(); ++q)
    for (int c = 0; c < Dim; ++c) {
      const T a = x(c, q);
      const T b = x((c + 1) % Dim, q);
      values(c, q) = T(1 + c) + a * b - T(0.5) * b * b + T(0.25) * a;
    }
}

TYPED_TEST(AssemblyFacets, DivergenceTheoremOnTheBoundaryMesh) {
  using T = TypeParam;
  // The integral of u . n over the boundary, with normal_component on a vector field that lives on the boundary mesh,
  // equals the integral of div u over the domain, with div on a vector field of the domain; the trace of the second
  // field is the first one.
  const auto check = [](const auto& domain, auto dimension) {
    constexpr int D = decltype(dimension)::value;
    const DerivedMesh<T, D - 1, D> gamma = boundary(domain);
    const FunctionSpace<T, D> volume(domain, Family::Lagrange, 2);
    const FunctionSpace<T, D - 1, D> surface(gamma.mesh, Family::Lagrange, 2);
    const ProductSpace<T, D> u({{&volume, D}});
    const ProductSpace<T, D - 1, D> v({{&surface, D}});
    auto div = linear_form<T>(u, 4);
    div.add(0, Operator::div, domain, T(1));
    auto flux = linear_form<T>(v, 4);
    flux.add(0, Operator::normal_component, gamma.mesh, T(1));
    Vector<T> x = Vector<T>::Zero(u.num_dofs());
    Vector<T> y = Vector<T>::Zero(v.num_dofs());
    interpolate(u, 0, quadratic_field<T, D>, x);
    interpolate(v, 0, quadratic_field<T, D>, y);
    const T inside = dense(div).col(0).dot(x);
    const T through = dense(flux).col(0).dot(y);
    EXPECT_NEAR(through, inside, tolerance_of<T>() * (T(1) + std::abs(inside))) << "dimension " << D;
    EXPECT_GT(std::abs(inside), T(0.1));
  };
  check(sheared<T, 2>(triangle_grid<T>(2, 3, 2)), std::integral_constant<int, 2>());
  check(sheared<T, 2>(quad_grid<T>(3, 2, 2)), std::integral_constant<int, 2>());
  check(sheared<T, 3>(kuhn_cube<T>()), std::integral_constant<int, 3>());

  // On a surface, the gradient is tangential: its normal derivative is zero.
  const Mesh<T, 2, 3> octa = octahedron<T>();
  const FunctionSpace<T, 2, 3> s2(octa, Family::Lagrange, 2);
  auto normal = bilinear_form<T>(s2, s2, 4);
  normal.add(Operator::normal_derivative, Operator::value, octa);
  EXPECT_LT(double(dense(normal).cwiseAbs().maxCoeff()), matrix_tolerance<T>());
}

TYPED_TEST(AssemblyFacets, BoundaryKernelsGiveTheDivergenceTheorem) {
  using T = TypeParam;
  // The integral over the boundary of v (u . n) equals that of v div u + grad v . u over the domain.
  const Mesh<T, 2> mesh = sheared<T, 2>(triangle_grid<T>(3, 2, 2));
  const FunctionSpace<T, 2> V(mesh, Family::Lagrange, 2);
  const ProductSpace<T, 2> U({{&V, 2}}, Numbering::by_node);
  auto facets = bilinear_form<T>(V, U, 4);
  facets.add_boundary([](const auto& c, MatrixOut<T> local) {
    const auto& u = c.trial.field(0);
    const auto n = c.test.normals();
    const auto w = c.test.weights();
    const auto phi = c.test.bf();
    const auto psi = u.bf();
    for (int q = 0; q < c.test.num_points(); ++q)
      for (int d = 0; d < 2; ++d)
        local.block(0, c.trial.row(0, d), c.test.size(), u.size()).noalias() +=
            (w(q) * n(d, q)) * phi[q] * psi[q].transpose();
  });
  auto cells = bilinear_form<T>(V, U, 4);
  cells.add(0, Operator::value, 0, Operator::div, mesh).add(0, Operator::grad, 0, Operator::value, mesh);
  EXPECT_LT(relative_difference(dense(facets), dense(cells)), matrix_tolerance<T>());

  // The same for a right side: the integral of phi n_x over the boundary is that of d phi / dx.
  auto boundary_load = linear_form<T>(V, 4, 2);
  boundary_load.add_boundary([](const auto& c, MatrixOut<T> local) {
    const auto n = c.test.normals();
    const auto w = c.test.weights();
    const auto phi = c.test.bf();
    for (int q = 0; q < c.test.num_points(); ++q)
      for (int d = 0; d < 2; ++d) local.col(d) += (w(q) * n(d, q)) * phi[q].col(0);
  });
  auto volume_load = linear_form<T>(V, 4, 2);
  volume_load.add(Operator::grad, mesh, Matrix<T>(Eigen::Matrix<T, 2, 1>(T(1), T(0))), {}, 0)
      .add(Operator::grad, mesh, Matrix<T>(Eigen::Matrix<T, 2, 1>(T(0), T(1))), {}, 1);
  EXPECT_LT(relative_difference(dense(boundary_load), dense(volume_load)), matrix_tolerance<T>());
}

/// The kernel of sigma times the integral of [u] [v] over the interior facets: rows of the first side, then across.
template <class T>
auto jump_kernel(T sigma) {
  return [sigma](const auto& c, MatrixOut<T> local) {
    const auto& v1 = c.test;
    const auto& v2 = *c.test_across;
    const auto phi1 = v1.bf();
    const auto phi2 = v2.bf();
    const auto w = v1.weights();
    Vector<T> jump(v1.size() + v2.size());
    for (int q = 0; q < v1.num_points(); ++q) {
      jump << phi1[q].col(0), -phi2[q].col(0);
      local.noalias() += sigma * w(q) * jump * jump.transpose();
    }
  };
}

TYPED_TEST(AssemblyFacets, InteriorKernelsGiveJumps) {
  using T = TypeParam;
  const T tol = tolerance_of<T>();
  // The jumps of a continuous polynomial vanish; those of cellwise constants c_K add up to sigma sum |F| (c_K - c_L)^2.
  const Mesh<T, 2> mesh = sheared<T, 2>(triangle_grid<T>(2, 2, 1));
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 2);
  auto jumps = bilinear_form<T>(dg, dg, 4);
  jumps.add_interior(jump_kernel(T(10)));
  const Matrix<T> J = dense(jumps);
  const Vector<T> smooth = interpolate(dg, [](PointsIn<T, 2> x, MatrixOut<T> values) {
    values.row(0) = x.row(0).array().square() - x.row(0).array() * x.row(1).array() + T(2);
  });
  EXPECT_LT(double((J * smooth).cwiseAbs().maxCoeff()), double(tol) * 100);
  EXPECT_LT(relative_difference(J, Matrix<T>(J.transpose())), matrix_tolerance<T>());

  const Mesh<T, 2> grid = quad_grid<T>(3, 3, 1);
  const FunctionSpace<T, 2> p0(grid, Family::DG, 0);
  auto penalty = bilinear_form<T>(p0, p0, 2);
  penalty.add_interior(jump_kernel(T(2)));
  Vector<T> c(9);
  for (int k = 0; k < 9; ++k) c(p0.cell_dofs(k)[0]) = T(k);
  // 6 facets between horizontal neighbours (difference 1), 6 between vertical ones (difference 3), each of length 1.
  EXPECT_NEAR(c.dot(dense(penalty) * c), T(2 * (6 * 1 + 6 * 9)), tol * 200);
}

TYPED_TEST(AssemblyFacets, HangingFacetsAreVisitedFromTheFineSide) {
  using T = TypeParam;
  const T tol = tolerance_of<T>();
  // [0, 2]^2 with cell 0 refined: the interior facets are 4 segments of length 1, the 2 new ones inside cell 0, and the
  // 4 fine halves along the coarse facets, which replace them: 6 in all. The boundary keeps its length 8.
  const Mesh<T, 2> coarse = quad_grid<T>(2, 2, 1);
  const Mesh<T, 2> mesh = refine(coarse, {0}, Conformity::non_conforming).mesh;
  ASSERT_FALSE(mesh.conforming());
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  const auto measure = [](const auto& c, MatrixOut<T> local) { local(0, 0) += c.test.weights().sum(); };
  auto lengths = linear_form<T>(p0, 2);
  lengths.add_interior(measure);
  auto perimeter = linear_form<T>(p0, 2);
  perimeter.add_boundary(measure);
  EXPECT_NEAR(dense(lengths).sum(), T(6), tol * 10);
  EXPECT_NEAR(dense(perimeter).sum(), T(8), tol * 10);
  // A linear function interpolated cell by cell in DG1 has no jump, the hanging facets included.
  const FunctionSpace<T, 2> dg(mesh, Family::DG, 1);
  auto jumps = bilinear_form<T>(dg, dg, 2);
  jumps.add_interior(jump_kernel(T(1)));
  const Vector<T> smooth = interpolate(dg, [](PointsIn<T, 2> x, MatrixOut<T> values) {
    values.row(0) = T(1) + x.row(0).array() - T(2) * x.row(1).array();
  });
  EXPECT_LT(double((dense(jumps) * smooth).cwiseAbs().maxCoeff()), double(tol) * 10);
  // A jump of 1 across the line x = 1 gives its length, 2, of which one half is made of hanging facets.
  auto steps = bilinear_form<T>(p0, p0, 2);
  steps.add_interior(jump_kernel(T(1)));
  Vector<T> step(p0.num_dofs());
  for (Index cell = 0; cell < mesh.num_cells(); ++cell)
    step(p0.cell_dofs(cell)[0]) = mesh.map(cell, quadrature<T, 2>(Shape::quadrangle, 1))(0, 0) < T(1) ? T(0) : T(1);
  EXPECT_NEAR(step.dot(dense(steps) * step), T(2), tol * 10);
}

TYPED_TEST(AssemblyFacets, ColoursSelectTheFacets) {
  using T = TypeParam;
  const T tol = tolerance_of<T>();
  Mesh<T, 2> mesh = quad_grid<T>(2, 2, 1);
  colour_box<T>(mesh, {T(2), T(2)});  // 1: x = 0, 2: x = 2, 3: y = 0, 4: y = 2
  for (Index f = 0; f < mesh.num_entities(1); ++f)
    if (mesh.entity_cells(1, f).size() == 2) mesh.colors(1)(f) = 7;
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  std::vector<int> seen;
  const auto measure = [&seen](const auto& c, MatrixOut<T> local) {
    local(0, 0) += c.test.weights().sum();
    seen.push_back(c.color);
    // Both sides see the same points.
    if (c.test_across != nullptr)
      EXPECT_LT(double((c.test.points() - c.test_across->points()).cwiseAbs().maxCoeff()), 1e-5);
  };
  auto sides = linear_form<T>(p0, 2);
  sides.add_boundary(measure, {1, 3});
  EXPECT_NEAR(dense(sides).sum(), T(4), tol * 10);
  for (const int color : seen) EXPECT_TRUE(color == 1 || color == 3);
  auto inside = linear_form<T>(p0, 2);
  inside.add_interior(measure, {7});
  EXPECT_NEAR(dense(inside).sum(), T(4), tol * 10);
  auto none = linear_form<T>(p0, 2);
  none.add_interior(measure, {1});  // a colour of boundary facets only
  EXPECT_EQ(dense(none).sum(), T(0));
}

TYPED_TEST(AssemblyFacets, JunctionsThrow) {
  using T = TypeParam;
  // Three triangles in space sharing the edge (0, 1).
  PointMatrix<T, 3> nodes(3, 5);
  nodes << T(0), T(1), T(0.5), T(0.5), T(0.5),  //
      T(0), T(0), T(1), T(-1), T(0),              //
      T(0), T(0), T(0), T(0), T(1);
  Mesh<T, 2, 3> mesh(std::move(nodes));
  IndexMatrix cells(3, 3);
  cells << 0, 1, 0,  //
      1, 0, 1,       //
      2, 3, 4;
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, cells);
  const FunctionSpace<T, 2, 3> p0(mesh, Family::DG, 0);
  auto a = bilinear_form<T>(p0, p0, 2);
  a.add_interior([](const auto&, MatrixOut<T>) {});
  EXPECT_TRUE(contains(error_of([&] { dense(a); }), "is a junction of 3 cells"));
  auto b = bilinear_form<T>(p0, p0, 2);
  b.add_interior([](const auto&, MatrixOut<T>) {}, {5});  // no facet has this colour
  EXPECT_EQ(error_of([&] { dense(b); }), "");
}

TYPED_TEST(AssemblyFacets, PointsAreTheFacetsOfLines) {
  using T = TypeParam;
  const T tol = tolerance_of<T>();
  // On [0, 4] cut into 4 segments: the boundary term of u n gives u(4) - u(0), the jumps of a continuous u vanish.
  const Mesh<T, 1> line = wire<T, 1>(4);
  const FunctionSpace<T, 1> dg(line, Family::DG, 1);
  auto ends = linear_form<T>(dg, 2);
  ends.add_boundary([](const auto& c, MatrixOut<T> local) {
    local.col(0) += (c.test.weights()(0) * c.test.normals()(0, 0)) * c.test.bf()[0].col(0);
  });
  const Vector<T> u = interpolate(dg, [](PointsIn<T, 1> x, MatrixOut<T> values) {
    values.row(0) = T(3) * x.row(0).array() + T(1);
  });
  EXPECT_NEAR(dense(ends).col(0).dot(u), T(12), tol * 10);
  auto jumps = bilinear_form<T>(dg, dg, 2);
  jumps.add_interior(jump_kernel(T(1)));
  EXPECT_LT(double((dense(jumps) * u).cwiseAbs().maxCoeff()), double(tol) * 10);

  // The colour of a point is that of its node. On a mesh of order 2 whose midpoints come first, vertex v is not node v:
  // the nodes 0 to 3 are the midpoints x = 0.5 to 3.5, and the nodes 4 to 8 the vertices x = 0 to 4.
  PointMatrix<T, 1> nodes(1, 9);
  for (int i = 0; i < 4; ++i) nodes(0, i) = T(i) + T(0.5);
  for (int i = 0; i <= 4; ++i) nodes(0, 4 + i) = T(i);
  Mesh<T, 1> curved(std::move(nodes));
  IndexMatrix cells(3, 4);
  for (int i = 0; i < 4; ++i) cells.col(i) << 4 + i, 5 + i, i;
  curved.add_cells({Family::Lagrange, Shape::line, 2, {}}, cells);
  curved.colors(0)(8) = 7;  // the end x = 4
  curved.colors(0)(6) = 5;  // the point x = 2
  const FunctionSpace<T, 1> p0(curved, Family::DG, 0);
  auto right_end = linear_form<T>(p0, 2);
  right_end.add_boundary([](const auto& c, MatrixOut<T> local) { local(0, 0) += T(1) + T(c.cell); }, {7});
  const Matrix<T> R = dense(right_end);
  EXPECT_NEAR(R.sum(), T(4), tol);  // only cell 3, at x = 4
  auto middle = bilinear_form<T>(p0, p0, 2);
  middle.add_interior(jump_kernel(T(1)), {5});
  Vector<T> step(4);
  for (int k = 0; k < 4; ++k) step(p0.cell_dofs(k)[0]) = T(k * k);  // jumps 1, 3 and 5 at x = 1, 2 and 3
  EXPECT_NEAR(step.dot(dense(middle) * step), T(9), tol * 10);   // the jump at x = 2 only
}

}  // namespace
}  // namespace fe::test
