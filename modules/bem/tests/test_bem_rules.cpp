// Tests of the cheap rules of BemQuadrature: the far pairs of cells, whose rule of degree far_degree is used where the
// cells are small for their curvature, and only there, and the cells that share a vertex. Both against finer rules, for
// several kernels, on curved triangles, on quadrangles and on a few cells of order 3 and 4.

#include <gtest/gtest.h>

#include <atomic>
#include <complex>
#include <cstdio>
#include <string>

#include "bem_test_helpers.hpp"
#include "fe/bem/assemble.hpp"

namespace fe {
namespace {

using C = std::complex<double>;
using Waves = BemModel<double, 3>;
constexpr auto val = Operator::value;

Waves between(const Mesh<double, 2, 3>& mesh, double k) {
  const auto medium = [&](int id) { return Medium<C>::acoustic(id, 1, 2 * test::pi / k, 1); };
  return Waves({medium(0), medium(1)}, {{&mesh, 1, 0}});
}
MatrixOptions threads() {
  MatrixOptions options;
  options.threads = 8;
  return options;
}

/// Four unit balls in a row of `level` refinements, so that coarse cells of high order have distant pairs.
Mesh<double, 2, 3> row_of_spheres(int level, int order) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int s = 0; s < 4; ++s)
    for (std::array<Eigen::Vector3d, 3> triangle : test::sphere_triangles(level)) {
      for (Eigen::Vector3d& x : triangle) x(0) += 3 * s;
      flat.push_back(triangle);
    }
  return test::triangle_mesh<double>(flat, order, [](const Eigen::Vector3d& x) -> Eigen::Vector3d {
    const Eigen::Vector3d centre(3 * std::round(x(0) / 3), 0, 0);
    return centre + (x - centre).normalized();
  });
}

/// The Helmholtz kernel, which counts the pairs of points.
struct Counted {
  using Scalar = C;
  double k;
  std::atomic<long long>* count;
  int rows() const { return 1; }
  int cols() const { return 1; }
  KernelInfo<double> info() const {
    KernelInfo<double> info{Singularity::weak, 0, true};
    info.difference_only = true;
    return info;
  }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<C> values) const {
    EXPECT_EQ(p.x.cols() + p.y.cols() + p.nx.cols() + p.ny.cols(), 0);  // it only reads x - y
    *count += p.d.cols();
    Helmholtz<double, 3>{C(k)}(p, values);
  }
};

TEST(BemRules, WhereTheFarRuleIsUsed) {
  const auto mesh = test::sphere<double>(3, 2);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0), p2(mesh, Family::DG, 2);
  const double k = 2;
  const Waves model = between(mesh, k);
  struct Result {
    long long pairs;
    Matrix<C> matrix;
  };
  const auto assembled = [&](const BemQuadrature& rules, const FunctionSpace<double, 2, 3>& space) {
    std::atomic<long long> count{0};
    auto V = boundary_operator<C>(model, {{&space}}, rules);
    V.add(0, val, 0, val, Side::outside, Counted{k, &count});
    Result r;
    assemble(V, r.matrix, threads());
    r.pairs = count;
    return r;
  };
  const auto same = [](const Result& a, const Result& b) { return a.pairs == b.pairs && a.matrix == b.matrix; };
  BemQuadrature without;
  without.far_degree = without.degree;
  const Result reference = assembled(without, p0), cheap = assembled({}, p0);
  std::printf("%lld pairs of points, and %lld without the far rule\n", cheap.pairs, reference.pairs);
  EXPECT_LT(cheap.pairs, reference.pairs);
  EXPECT_GT((cheap.matrix - reference.matrix).norm(), 0);
  // The distance is an option, and never reaches the near pairs.
  BemQuadrature distant, close;
  distant.far = 1000, close.far = 0;
  EXPECT_TRUE(same(assembled(distant, p0), reference));
  const Result everywhere = assembled(close, p0);
  EXPECT_LT(everywhere.pairs, cheap.pairs);
  close.far = 2;
  EXPECT_TRUE(same(assembled(close, p0), everywhere));
  // Functions of degree 2 raise far_degree to `degree`, and a rule of the user replaces everything.
  EXPECT_TRUE(same(assembled({}, p2), assembled(without, p2)));
  BemQuadrature user = without;
  user.degree_rule = [](double distance, double a, double b) { return distance > 2 * std::max(a, b) ? 4 : 8; };
  BemQuadrature both = user;
  both.far_degree = 2;
  EXPECT_TRUE(same(assembled(both, p0), assembled(user, p0)));
}

TEST(BemRules, CellsThatTheFarRuleSuits) {
  // Flat cells, curved ones that are small for their curvature, and coarse ones of high order, which keep `degree`.
  BemQuadrature without;
  without.far_degree = without.degree;
  const auto used = [&](const Mesh<double, 2, 3>& mesh, Family family, int order) {
    const BemModel<double, 3, Medium<double>> model({Medium<double>::other(0), Medium<double>::other(1)},
                                                    {{&mesh, 1, 0}});
    const FunctionSpace<double, 2, 3> space(mesh, family, order);
    Matrix<double> m[2];
    for (int k = 0; k < 2; ++k) {
      auto V = boundary_operator<double>(model, {{&space}}, k == 0 ? BemQuadrature() : without);
      V.add(0, val, 0, val, Side::outside, laplace());
      assemble(V, m[k], threads());
    }
    return m[0] != m[1];
  };
  EXPECT_TRUE(used(row_of_spheres(1, 1), Family::Lagrange, 1));
  EXPECT_TRUE(used(test::sphere<double>(3, 2), Family::Lagrange, 1));
  EXPECT_FALSE(used(row_of_spheres(1, 2), Family::DG, 0));
  for (const int order : {3, 4}) EXPECT_FALSE(used(row_of_spheres(1, order), Family::RT, 0)) << order;
}

TEST(BemRules, Lines) {
  // The lines keep `degree` far away, and two lines with a common vertex take the second number of singular_order.
  const auto mesh = test::circle<double>(60, 1);  // straight ones, which a rule of degree 2 would suit
  const BemModel<double, 2, Medium<double>> model({Medium<double>::other(0), Medium<double>::other(1)},
                                                  {{&mesh, 1, 0}});
  const FunctionSpace<double, 1, 2> p1(mesh, Family::Lagrange, 1);
  const auto assembled = [&](int far_degree, int edge, int vertex) {
    BemQuadrature rules;
    rules.far_degree = far_degree;
    rules.singular_order = {5, edge, vertex};
    auto V = boundary_operator<double>(model, {{&p1}}, rules);
    V.add(0, val, 0, val, Side::outside, laplace());
    Matrix<double> m;
    assemble(V, m, threads());
    return m;
  };
  const Matrix<double> reference = assembled(4, 5, 5);
  EXPECT_EQ(assembled(2, 5, 5), reference);
  EXPECT_EQ(assembled(4, 5, 2), reference);
  EXPECT_NE(assembled(4, 2, 5), reference);
}

TEST(BemRules, InvalidOptions) {
  const auto mesh = test::sphere<double>(0, 1);
  const Waves model = between(mesh, 1);
  const FunctionSpace<double, 2, 3> p0(mesh, Family::DG, 0);
  for (int k = 0; k < 3; ++k) {
    BemQuadrature rules;
    if (k == 0) rules.far_degree = -1;
    if (k == 1) rules.far = -1;
    if (k == 2) rules.far = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(boundary_operator<C>(model, {{&p0}}, rules), std::invalid_argument) << k;
  }
}

TEST(BemRules, Accuracy) {
  struct Case {
    std::string name;
    Mesh<double, 2, 3> mesh;
  };
  std::vector<Case> cases;
  cases.push_back({"sphere of order 2", test::sphere<double>(3, 2)});
  cases.push_back({"4 spheres of 32 triangles of order 3", row_of_spheres(1, 3)});
  cases.push_back({"4 spheres of 32 triangles of order 4", row_of_spheres(1, 4)});
  cases.push_back({"rounded cube, 150 quadrangles of order 3", test::quadrangle_cube<double>(5, 3, true)});
  for (const Case& c : cases) {
    const double h = detail::cell_balls(c.mesh).diameter.maxCoeff();
    const FunctionSpace<double, 2, 3> p1(c.mesh, Family::Lagrange, 1), rt(c.mesh, Family::RT, 0);
    for (const double cells : {1e3, 10.0, 6.01}) {  // per wavelength
      const double k = 2 * test::pi / (cells * h);
      const Waves model = between(c.mesh, k);
      const auto error = [&](int which, const BemQuadrature& rules, const BemQuadrature& finer) {
        Matrix<C> m[2];
        for (int r = 0; r < 2; ++r) {
          auto op = boundary_operator<C>(model, {{which == 2 ? &rt : &p1}}, r == 0 ? rules : finer);
          if (which != 1) op.add(0, val, 0, val, Side::outside, helmholtz());
          if (which == 1) op.add(0, val, 0, val, Side::outside, helmholtz(KernelPart::normal_y));
          if (which == 2)
            op.add(0, Operator::div, 0, Operator::div, Side::outside, helmholtz(), C(-1 / std::max(k * k, 1.0)));
          assemble(op, m[r], threads());
        }
        return double((m[0] - m[1]).norm() / m[1].norm());
      };
      double far = 0, vertex = 0;
      for (int which = 0; which < 3; ++which) {  // V, K and T
        BemQuadrature finer;
        finer.far_degree = finer.degree;
        far = std::max(far, error(which, {}, finer));
        finer = {};
        finer.singular_order[2] = 6;
        vertex = std::max(vertex, error(which, {}, finer));
      }
      std::printf("%-42s %6.0f cells per wavelength: far rule %.1e, vertices %.1e\n", c.name.c_str(), cells, far,
                  vertex);
      EXPECT_LT(far, cells > 7 ? 5e-5 : 2e-4) << c.name << ", " << cells;
      EXPECT_LT(vertex, 1e-4) << c.name << ", " << cells;
    }
  }
}

TEST(BemRules, KernelsThatReadOtherPoints) {
  // The single and the double layer in one operator: the first reads x - y alone, the second the normals too.
  for (const int order : {2, 4}) {
    const auto mesh = order == 2 ? test::sphere<double>(2, 2) : test::quadrangle_cube<double>(2, 4, true);
    const Waves model = between(mesh, 2);
    const FunctionSpace<double, 2, 3> p1(mesh, Family::Lagrange, 1);
    using Term = std::pair<KernelPart, C>;
    const Term single{KernelPart::value, 2}, other{KernelPart::normal_y, C(0, 1)}, third{KernelPart::normals, 3};
    const auto assembled = [&](const std::vector<Term>& terms) {
      auto op = boundary_operator<C>(model, {{&p1}});
      for (const auto& [part, factor] : terms) op.add(0, val, 0, val, Side::outside, helmholtz(part), factor);
      Matrix<C> A;
      assemble(op, A, threads());
      return A;
    };
    const Matrix<C> parts = assembled({single}) + assembled({other}) + assembled({third});
    for (const auto& terms : {std::vector<Term>{single, other, third}, {other, third, single}, {other, single, third}})
      EXPECT_LT((assembled(terms) - parts).norm(), 1e-14 * parts.norm()) << order;
  }
}

}  // namespace
}  // namespace fe
