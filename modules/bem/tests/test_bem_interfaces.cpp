// Tests of the medium level: operators with several fields on one or several interfaces, with the media on both sides.
// The PMCHWT formulation of electromagnetism against the Mie series: a lossy sphere, a coated sphere (two nested
// interfaces, whose shared medium sees them from opposite sides), and a sphere next to an invisible one (two disjoint
// interfaces). Open interfaces with a basis without the functions of their edge, against the exact flow through a disk
// and a segment. Two interfaces that meet, and two that coincide, against one mesh.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

#include "bem_test_helpers.hpp"
#include "layered_sphere.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

/// A sphere of the PMCHWT tests: its radius and centre, and the number of the medium behind and in front of its normals.
struct Ball {
  double radius;
  int inside, outside;
  Eigen::Vector3d centre = Eigen::Vector3d::Zero();
};

/// The extinction cross-section of spheres lit by a plane wave of wavenumber 1 along z, polarized along x, in the medium
/// 0 (vacuum), by the PMCHWT formulation with RT currents of order `current_order` on triangles of order `cell_order`. `materials` gives epsilon and mu of
/// each medium. On each interface with the mesh normal n, the unknowns are J = n x H and M = E x n.
///
/// In a medium m, with the signs s of the interfaces (+1 when m is inside), the traces of its fields satisfy
///   s_i [E_inc - eta T (sum_j s_j J_j) + K (sum_j s_j M_j)]  summed over the media of interface i = 0,
/// since the tangential E is the same on both sides; the same for H. So the system is [eta T, -K; K, T / eta], summed
/// over the media, with the right side s_i E_inc and s_i H_inc, where s_i = -1 for the medium 0.
template <class T>
double extinction(const std::vector<std::pair<C, C>>& materials, const std::vector<Ball>& balls, int level,
                  int cell_order = 2, int current_order = 0) {
  using S = std::complex<T>;
  const T frequency = T(299792458.0 / (2 * test::pi));  // k = 1 in the vacuum
  std::vector<Medium<S>> media;
  for (std::size_t m = 0; m < materials.size(); ++m)
    media.push_back(Medium<S>::electromagnetic(static_cast<int>(m), frequency, S(materials[m].first), S(materials[m].second)));
  std::vector<std::unique_ptr<Mesh<T, 2, 3>>> meshes;
  std::vector<Interface<T, 3>> interfaces;
  for (const Ball& b : balls) {
    meshes.push_back(std::make_unique<Mesh<T, 2, 3>>(
        test::triangle_mesh<T>(test::sphere_triangles(level), cell_order, [&b](const Eigen::Vector3d& x) {
          return Eigen::Vector3d(b.centre + b.radius * x.normalized());
        })));
    interfaces.push_back({meshes.back().get(), b.inside, b.outside});
  }
  const BemModel<T, 3> model(media, interfaces);
  std::vector<std::unique_ptr<FunctionSpace<T, 2, 3>>> spaces;
  std::vector<BoundaryField<T, 3>> currents;
  for (const auto& mesh : meshes) {
    spaces.push_back(std::make_unique<FunctionSpace<T, 2, 3>>(*mesh, Family::RT, current_order));
    for (int k = 0; k < 2; ++k) currents.push_back({spaces.back().get(), 1, nullptr, true});
  }
  auto Z = boundary_operator<S>(model, currents);
  constexpr auto val = Operator::value, div = Operator::div;
  const auto ik = [](const Medium<S>& m) { return S(0, 1) * m.wavenumber(); };
  const auto eta = [](const Medium<S>& m) { return m.impedance(); };
  const auto grad = helmholtz(KernelPart::gradient_x);
  const int n = static_cast<int>(balls.size());
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const int J = 2 * i, M = J + 1, Jt = 2 * j, Mt = Jt + 1;
      Z.add(J, val, Jt, val, Side::both, helmholtz(), [&](const auto& m) { return eta(m) * ik(m); })
          .add(J, div, Jt, div, Side::both, helmholtz(), [&](const auto& m) { return eta(m) / ik(m); })
          .add(M, val, Mt, val, Side::both, helmholtz(), [&](const auto& m) { return ik(m) / eta(m); })
          .add(M, div, Mt, div, Side::both, helmholtz(), [&](const auto& m) { return S(1) / (ik(m) * eta(m)); })
          .add(J, val, Mt, val, Side::both, grad, S(-1), Product::cross)
          .add(M, val, Jt, val, Side::both, grad, S(1), Product::cross);
    }
  // The incident traces <E_inc, v> and <H_inc, v> on the interfaces of the medium 0.
  const T eta0 = model.medium(0).impedance().real();
  Vector<S> incident = Vector<S>::Zero(Z.rows());
  for (int i = 0; i < n; ++i) {
    if (balls[static_cast<std::size_t>(i)].outside != 0) continue;
    const auto& space = *spaces[static_cast<std::size_t>(i)];
    CellValues<T, 2, 3> v(space);
    for (Index c = 0; c < space.mesh().num_cells(); ++c) {
      v.reinit(c, quadrature<T, 2>(Shape::triangle, 8 + 2 * cell_order));
      for (int q = 0; q < v.num_points(); ++q) {
        const S wave = std::exp(S(0, v.points()(2, q))) * v.weights()(q);
        for (int k = 0; k < v.size(); ++k) {
          incident(Z.row_offset(2 * i) + v.dofs()[k]) += wave * v.bf()[q](k, 0);
          incident(Z.row_offset(2 * i + 1) + v.dofs()[k]) += wave / eta0 * v.bf()[q](k, 1);
        }
      }
    }
  }
  BlockMatrix<S> blocks;
  MatrixOptions options;
  options.threads = 8;
  assemble(Z, blocks, {Format::dense}, options);
  Matrix<S> z(Z.rows(), Z.cols());
  for (int r = 0; r < blocks.block_rows(); ++r)
    for (int c = 0; c < blocks.block_cols(); ++c)
      z.block(blocks.row_offset(r), blocks.col_offset(c), blocks.row_size(r), blocks.col_size(c)) = blocks.dense(r, c).matrix();
  const Vector<S> x = z.partialPivLu().solve(-incident);
  // The extinguished power: eta0 Re integral of E_inc . conj(J) + conj(H_inc) . M, for |E_inc| = 1.
  S power = 0;
  for (int i = 0; i < n; ++i) {
    const Index j = Z.row_offset(2 * i), m = Z.row_offset(2 * i + 1), size = Z.row_size(2 * i);
    power += x.segment(j, size).dot(incident.segment(j, size)) + incident.segment(m, size).dot(x.segment(m, size));
  }
  return double(eta0 * power.real());
}

/// The relative error of extinction() for levels 1 and 2: printed, below `bound` on the finer meshes, and divided by 5.
template <class F>
void expect_mie(const char* name, double exact, double bound, F&& computed) {
  const double coarse = std::abs(computed(1) / exact - 1), fine = std::abs(computed(2) / exact - 1);
  std::printf("%s: extinction %.5f, errors %.1e then %.1e\n", name, exact, coarse, fine);
  EXPECT_LT(fine, bound) << name;
  EXPECT_LT(fine, coarse / 5) << name;
}

TEST(BemInterfaces, LayeredSphere) {
  // The exact series itself: energy conservation, a sphere cut into two equal layers, and an invisible coating.
  const auto glass = test::layered_sphere({{1.0, 2.25}}, 3.0);
  EXPECT_NEAR(glass.extinction, glass.scattering, 1e-12 * glass.extinction);
  const C lossy(2.25, 0.3);
  const auto whole = test::layered_sphere({{1.0, lossy, 1.2}}, 2.0), cut = test::layered_sphere({{0.4, lossy, 1.2}, {1.0, lossy, 1.2}}, 2.0);
  EXPECT_GT(whole.extinction, whole.scattering * 1.1);
  EXPECT_NEAR(cut.extinction, whole.extinction, 1e-12 * whole.extinction);
  const auto coated = test::layered_sphere({{0.5, lossy}, {1.0, 1.0}}, 2.0), bare = test::layered_sphere({{0.5, lossy}}, 2.0);
  EXPECT_NEAR(coated.extinction, bare.extinction, 1e-12 * bare.extinction);
  // Rayleigh's limit: 24 pi^3 V^2 / lambda^4 |(eps - 1) / (eps + 2)|^2 = (8 pi / 3) k^4 |...|^2 for the unit sphere.
  const auto small = test::layered_sphere({{1.0, 2.25}}, 1e-3);
  EXPECT_NEAR(small.scattering, 8 * test::pi / 3 * 1e-12 * std::pow(1.25 / 4.25, 2), 1e-5 * small.scattering);
}

TEST(BemInterfaces, PmchwtSphere) {
  const C epsilon(2.25, 0.3), mu = 1.4;
  const double exact = test::layered_sphere({{1.0, epsilon, mu}}, 1.0).extinction;
  expect_mie("PMCHWT, lossy magnetic sphere", exact, 1e-2, [&](int level) {
    return extinction<double>({{1, 1}, {epsilon, mu}}, {{1.0, 1, 0}}, level);
  });
  // In float, the same to the precision of the solution.
  const double in_double = extinction<double>({{1, 1}, {epsilon, mu}}, {{1.0, 1, 0}}, 1);
  const double in_float = extinction<float>({{1, 1}, {epsilon, mu}}, {{1.0, 1, 0}}, 1);
  EXPECT_NEAR(in_float, in_double, 1e-4 * in_double);
}

TEST(BemInterfaces, PmchwtHighOrder) {
  // The same coated sphere with few cells of order 3 and 4 and currents of higher order: 8 triangles per sphere, then 32.
  const C core(4.0, 0.2), shell(2.0, 0.1), mu = 1.3;
  const double exact = test::layered_sphere({{0.6, core}, {1.0, shell, mu}}, 1.0).extinction;
  double errors[3][2];
  const int orders[3][2] = {{2, 0}, {3, 1}, {4, 2}};  // of the cells, of the currents
  for (int k = 0; k < 3; ++k)
    for (int level = 0; level < 2; ++level)
      errors[k][level] = std::abs(extinction<double>({{1, 1}, {shell, mu}, {core, 1}}, {{1.0, 1, 0}, {0.6, 2, 1}}, level,
                                                     orders[k][0], orders[k][1]) / exact - 1);
  for (int k = 0; k < 3; ++k)
    std::printf("PMCHWT, cells of order %d, RT_%d: errors %.1e with 8 triangles per sphere, %.1e with 32\n", orders[k][0],
                orders[k][1], errors[k][0], errors[k][1]);
  // Measured: 35 % and 6 %, then 0.5 % and 0.4 %, then 1.2 % and 0.08 %.
  EXPECT_LT(errors[1][0], 1e-2);
  EXPECT_LT(errors[1][1], 8e-3);
  EXPECT_LT(errors[2][1], 2e-3);
}

TEST(BemInterfaces, PmchwtNested) {
  // A core of radius 0.6 in a shell: the shell is inside the outer sphere and outside the inner one, so the oriented
  // currents of the two interfaces meet in it with opposite signs.
  const C core(4.0, 0.2), shell(2.0, 0.1), mu = 1.3;
  const double exact = test::layered_sphere({{0.6, core}, {1.0, shell, mu}}, 1.0).extinction;
  expect_mie("PMCHWT, coated sphere", exact, 1.5e-2, [&](int level) {
    return extinction<double>({{1, 1}, {shell, mu}, {core, 1}}, {{1.0, 1, 0}, {0.6, 2, 1}}, level);
  });
}

TEST(BemInterfaces, PmchwtDisjoint) {
  // A second sphere of vacuum, 0.3 away, scatters nothing: the extinction is that of the first sphere.
  const C epsilon(2.25, 0.3);
  const double exact = test::layered_sphere({{1.0, epsilon}}, 1.0).extinction;
  expect_mie("PMCHWT, next to an invisible sphere", exact, 1e-2, [&](int level) {
    return extinction<double>({{1, 1}, {epsilon, 1}, {1, 1}}, {{1.0, 1, 0}, {0.7, 2, 0, Eigen::Vector3d(1.2, 0, 1.6)}}, level);
  });
}

/// The basis of the functions of a space that are not on the edge of its mesh: columns of the identity.
template <class T, int Dim, int SpaceDim>
Eigen::SparseMatrix<T> interior_basis(const FunctionSpace<T, Dim, SpaceDim>& space) {
  std::vector<char> edge(static_cast<std::size_t>(space.num_dofs()), 0);
  for (const Index dof : space.boundary_dofs()) edge[static_cast<std::size_t>(dof)] = 1;
  std::vector<Eigen::Triplet<T>> entries;
  for (Index dof = 0; dof < space.num_dofs(); ++dof)
    if (!edge[static_cast<std::size_t>(dof)]) entries.emplace_back(int(dof), int(entries.size()), T(1));
  Eigen::SparseMatrix<T> basis(space.num_dofs(), static_cast<Index>(entries.size()));
  basis.setFromTriplets(entries.begin(), entries.end());
  return basis;
}

/// The integral of the jump p of the potential across an open interface, W p = 1 with p = 0 on its edge: the flow
/// through a screen, by Galerkin's method in the basis without the functions of the edge.
template <class T, int SpaceDim>
double flow(const Mesh<T, SpaceDim - 1, SpaceDim>& screen) {
  const BemModel<T, SpaceDim, Medium<T>> model({Medium<T>::other(0)}, {{&screen, 0, 0}});  // the same medium on both sides
  const FunctionSpace<T, SpaceDim - 1, SpaceDim> p1(screen, Family::Lagrange, 1), p0(screen, Family::DG, 0);
  const Eigen::SparseMatrix<T> basis = interior_basis(p1);
  auto W = boundary_operator<T>(model, {{&p1, 1, &basis}});
  W.add(0, Operator::curlS, 0, Operator::curlS, Side::inside, laplace());
  auto M = boundary_operator<T>(model, {{&p1, 1, &basis}}, {{&p0}});
  M.add_local(0, Operator::value, 0, Operator::value);
  MatrixOptions options;
  options.threads = 8;
  Matrix<T> w, m;
  assemble(W, w, options);
  assemble(M, m);
  const Vector<T> load = m.rowwise().sum();
  return double(load.dot(w.ldlt().solve(load)));
}

TEST(BemInterfaces, OpenInterfaces) {
  // Across the unit disk, p = (4 / pi) sqrt(1 - r^2) and the flow is 8 / 3; across the segment [-1, 1] of the plane,
  // p = 2 sqrt(1 - x^2) and the flow is pi. Galerkin's values are below and converge like h, for the edge of p.
  const auto expect_below = [](const char* name, double exact, double coarse, double fine) {
    std::printf("%s: errors %.1e then %.1e\n", name, 1 - coarse / exact, 1 - fine / exact);
    EXPECT_LT(coarse, exact);
    EXPECT_LT(fine, exact);
    EXPECT_LT(1 - fine / exact, 0.6 * (1 - coarse / exact));
  };
  const double disk = flow<double, 3>(test::disk<double>(3));
  expect_below("flow through a disk", 8.0 / 3, flow<double, 3>(test::disk<double>(2)), disk);
  EXPECT_LT(1 - disk / (8.0 / 3), 0.06);
  const auto segment = [](int cells) {
    return test::curve_mesh<double>(cells, 1, false, [](double t) { return Eigen::Vector2d(2 * t - 1, 0); });
  };
  const double line = flow<double, 2>(segment(64));
  expect_below("flow through a segment", test::pi, flow<double, 2>(segment(32)), line);
  EXPECT_LT(1 - line / test::pi, 0.02);
  EXPECT_NEAR((flow<float, 3>(test::disk<float>(2))), (flow<double, 3>(test::disk<double>(2))), 1e-4);
}

template <class T>
class BemContact : public ::testing::Test {};
TYPED_TEST_SUITE(BemContact, test::Scalars);

// Two halves of a sphere as two interfaces that meet along the equator, where their cells touch by their coordinates:
// the blocks are those of the whole sphere, whose cells touch by the topology of its mesh. And two meshes of the same
// half as two interfaces that coincide. The nodes of the second mesh are moved by a few units of the last place.
TYPED_TEST(BemContact, MeetingAndCoincidentInterfaces) {
  using T = TypeParam;
  const int level = 1;
  const Mesh<T, 2, 3> whole = test::sphere<T>(level, 2), upper = test::sphere<T>(level, 2, 1, 1);
  const auto moved = [&](int half) {
    const double shift = 2 * double(std::numeric_limits<T>::epsilon());
    return test::triangle_mesh<T>(test::sphere_triangles(level, half), 2, [shift](const Eigen::Vector3d& x) {
      return Eigen::Vector3d(x.normalized() * (1 + shift));
    });
  };
  const Mesh<T, 2, 3> lower = moved(-1), copy = moved(1);
  // The cells of the halves in the whole sphere, by their centroids.
  const auto cells_of = [&](const Mesh<T, 2, 3>& part) {
    std::vector<Index> cells;
    const PointMatrix<T, 2> centroid = PointMatrix<T, 2>::Constant(2, 1, T(1) / 3);
    for (Index c = 0; c < part.num_cells(); ++c)
      for (Index d = 0; d < whole.num_cells(); ++d)
        if ((part.map(c, centroid) - whole.map(d, centroid)).norm() < T(1e-3)) cells.push_back(d);
    return cells;
  };
  const std::vector<Index> up = cells_of(upper), low = cells_of(lower);
  ASSERT_EQ(up.size() + low.size(), static_cast<std::size_t>(whole.num_cells()));

  using Model = BemModel<T, 3, Medium<T>>;
  const std::vector<Medium<T>> media{Medium<T>::other(0), Medium<T>::other(1)};
  const Model one(media, {{&whole, 0, 1}}), two(media, {{&upper, 0, 1}, {&lower, 0, 1}, {&copy, 0, 1}});
  const FunctionSpace<T, 2, 3> p(whole, Family::DG, 0), pu(upper, Family::DG, 0), pl(lower, Family::DG, 0), pc(copy, Family::DG, 0);
  for (const KernelPart part : {KernelPart::value, KernelPart::normal_y}) {
    auto A = boundary_operator<T>(one, {{&p}});
    A.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(part));
    auto B = boundary_operator<T>(two, {{&pu}}, {{&pl}, {&pc}});
    B.add(0, Operator::value, 0, Operator::value, Side::inside, laplace(part))
        .add(0, Operator::value, 1, Operator::value, Side::inside, laplace(part));
    Matrix<T> a, b;
    assemble(A, a);
    assemble(B, b);
    double meeting = 0, coincident = 0;
    for (std::size_t i = 0; i < up.size(); ++i) {
      for (std::size_t j = 0; j < low.size(); ++j)
        meeting = std::max(meeting, std::abs(double(b(Index(i), Index(j)) - a(up[i], low[j]))));
      for (std::size_t j = 0; j < up.size(); ++j)
        coincident = std::max(coincident, std::abs(double(b(Index(i), Index(low.size() + j)) - a(up[i], up[j]))));
    }
    const double scale = double(a.cwiseAbs().maxCoeff()), tolerance = std::is_same_v<T, float> ? 1e-5 : 1e-13;
    std::printf("%s, part %d: meeting %.1e, coincident %.1e\n", std::is_same_v<T, float> ? "float" : "double",
                static_cast<int>(part), meeting / scale, coincident / scale);
    EXPECT_LT(meeting, tolerance * scale);
    EXPECT_LT(coincident, tolerance * scale);
  }
}

}  // namespace
}  // namespace fe
