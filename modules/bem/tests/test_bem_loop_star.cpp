// Tests of the loop-star decompositions: the numbers of loops, stars and global loops against the topology (genus,
// boundary curves, parts, parts that touch at a vertex), on meshes of triangles and quadrangles of order 1 to 4, most
// of them with few cells; the divergence of the loops; the loops as surface curls of hat functions; the completeness of
// the three families. Then the EFIE of a perfect conductor: the same current as with the RT_0 functions on any surface,
// and at low frequency a condition number that stays bounded and the static dipoles of a sphere.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "bem_test_helpers.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/space/operations.hpp"

namespace fe {
namespace {

using C = std::complex<double>;

/// A grid of n x m quadrangles (each cut into two triangles for Shape::triangle) of order `order`, its points (i, j)
/// with 0 <= i <= n and 0 <= j <= m placed by x(i, j); the cells with skip(i, j) are left out. Points at the same place
/// are the same node, so that x closes the surface or not.
template <class T>
Mesh<T, 2, 3> grid(int n, int m, Shape shape, int order, const std::function<Eigen::Vector3d(double, double)>& x,
                   const std::function<bool(int, int)>& skip = {}) {
  const ElementKey key{Family::Lagrange, shape, order, {}};
  const PointMatrix<T, 2> ref = ScalarElement<T, 2>(key).dof_points();
  test::NodeSet<T, 3> nodes;
  std::vector<std::vector<Index>> cells;
  const auto add = [&](const std::array<Eigen::Vector2d, 3>& corners) {  // the images of (0, 0), (1, 0) and (0, 1)
    std::vector<Index> cell;
    for (Index k = 0; k < ref.cols(); ++k) {
      const Eigen::Vector2d at =
          corners[0] + double(ref(0, k)) * (corners[1] - corners[0]) + double(ref(1, k)) * (corners[2] - corners[0]);
      cell.push_back(nodes.add(x(at(0), at(1)).template cast<T>()));
    }
    cells.push_back(cell);
  };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) {
      if (skip && skip(i, j)) continue;
      const Eigen::Vector2d a(i, j), b(i + 1, j), c(i + 1, j + 1), d(i, j + 1);
      add({a, b, d});
      if (shape == Shape::triangle) add({c, d, b});
    }
  IndexMatrix numbers(ref.cols(), static_cast<Index>(cells.size()));
  for (std::size_t c = 0; c < cells.size(); ++c)
    for (Index k = 0; k < ref.cols(); ++k) numbers(k, static_cast<Index>(c)) = cells[c][static_cast<std::size_t>(k)];
  Mesh<T, 2, 3> mesh(nodes.nodes());
  mesh.add_cells(key, numbers);
  return mesh;
}

/// A torus of radii 1 and 0.4 as a grid of n x m; normals outwards.
template <class T>
Mesh<T, 2, 3> torus(int n, int m, Shape shape, int order) {
  return grid<T>(n, m, shape, order, [n, m](double i, double j) {
    const double u = 2 * test::pi * i / n, v = 2 * test::pi * j / m;
    return Eigen::Vector3d((1 + 0.4 * std::cos(v)) * std::cos(u), (1 + 0.4 * std::cos(v)) * std::sin(u),
                           0.4 * std::sin(v));
  });
}

/// The surface of a set of unit cubes, whose corners have integer coordinates: quadrangles, normals outwards.
Mesh<double, 2, 3> cubes(const std::set<std::array<int, 3>>& filled) {
  test::NodeSet<double, 3> nodes;
  std::vector<std::array<Index, 4>> cells;
  for (const auto& cube : filled)
    for (int axis = 0; axis < 3; ++axis)
      for (const int side : {0, 1}) {
        std::array<int, 3> other = cube;
        other[std::size_t(axis)] += side ? 1 : -1;
        if (filled.count(other)) continue;
        std::array<Index, 4> cell{};
        const int corners[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int k = 0; k < 4; ++k) {
          Eigen::Vector3d x(cube[0], cube[1], cube[2]);
          x(axis) += side;
          x((axis + 1) % 3) += corners[k][side ? 0 : 1];
          x((axis + 2) % 3) += corners[k][side ? 1 : 0];
          cell[std::size_t(k)] = nodes.add(x);
        }
        cells.push_back(cell);
      }
  IndexMatrix numbers(4, static_cast<Index>(cells.size()));
  for (std::size_t c = 0; c < cells.size(); ++c)
    for (int k = 0; k < 4; ++k) numbers(k, static_cast<Index>(c)) = cells[c][std::size_t(k)];
  Mesh<double, 2, 3> mesh(nodes.nodes());
  mesh.add_cells(ElementKey{Family::Lagrange, Shape::quadrangle, 1, {}}, numbers);
  return mesh;
}

/// The smallest and the largest singular values of a matrix.
std::pair<double, double> singular_values(const Matrix<double>& a) {
  if (a.cols() == 0) return {1, 1};
  const Eigen::VectorXd s = Eigen::BDCSVD<Eigen::MatrixXd>(a).singularValues();
  return {s(s.size() - 1), s(0)};
}

/// Checks the decomposition of the RT_0 space of a mesh: the numbers of functions, their coefficients, no flux through
/// the boundary, no divergence, and completeness.
template <class T>
void check(const std::string& name, const Mesh<T, 2, 3>& mesh, Index loops, Index stars, Index globals) {
  SCOPED_TRACE(name);
  const FunctionSpace<T, 2, 3> rt(mesh, Family::RT, 0);
  const LoopStar<T> ls = loop_star(rt);
  EXPECT_EQ(ls.loops.cols(), loops);
  EXPECT_EQ(ls.stars.cols(), stars);
  EXPECT_EQ(ls.globals.cols(), globals);
  std::vector<Index> inside;
  for (Index e = 0; e < mesh.num_entities(1); ++e)
    if (mesh.entity_cells(1, e).size() == 2) inside.push_back(rt.entity_dofs(1, e).first);
  Matrix<double> all(rt.num_dofs(), ls.loops.cols() + ls.stars.cols() + ls.globals.cols());
  all << Matrix<double>(Matrix<T>(ls.loops).template cast<double>()),
      Matrix<double>(Matrix<T>(ls.stars).template cast<double>()),
      Matrix<double>(Matrix<T>(ls.globals).template cast<double>());
  ASSERT_EQ(all.cols(), static_cast<Index>(inside.size()));
  Matrix<double> kept(all.cols(), all.cols());
  for (std::size_t k = 0; k < inside.size(); ++k) kept.row(Index(k)) = all.row(inside[k]);
  EXPECT_EQ(all.cwiseAbs().sum(), kept.cwiseAbs().sum()) << "flux through the boundary";
  EXPECT_LE(all.size() ? all.cwiseAbs().maxCoeff() : 0, 1);
  for (Index i = 0; i < kept.cols(); ++i)
    for (Index j = 0; j < kept.rows(); ++j) ASSERT_EQ(kept(j, i), std::round(kept(j, i)));
  // Complete: the square matrix on the inside edges is invertible, and its determinant is an integer, so the smallest
  // singular value says it clearly on meshes of a few hundred edges.
  if (all.cols() > 0) EXPECT_GT(singular_values(kept).first, 1e-3);
  // No divergence, computed by the space; the divergence of the stars is not zero.
  CellValues<T, 2, 3> v(rt);
  double worst = 0, scale = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    v.reinit(c, quadrature<T, 2>(mesh.cell_shape(c), 2));
    for (int q = 0; q < v.num_points(); ++q) {
      const Vector<double> div = v.div_bf()[q].template cast<double>();
      scale = std::max(scale, div.cwiseAbs().maxCoeff());
      for (Index f = 0; f < all.cols(); ++f) {
        if (f >= loops && f < loops + stars) continue;
        double sum = 0;
        for (int i = 0; i < v.size(); ++i) sum += div(i) * all(v.dofs()[i], f);
        worst = std::max(worst, std::abs(sum));
      }
    }
  }
  EXPECT_LE(worst, (std::is_same_v<T, float> ? 1e-6 : 1e-14) * scale);
}

TEST(BemLoopStar, ClosedSurfaces) {
  // E = (V - 1) + (F - 1) + 2 g.
  check("sphere of 8 triangles", test::sphere<double>(0, 1), 5, 7, 0);
  check("sphere of 8 triangles of order 4", test::sphere<double>(0, 4), 5, 7, 0);
  check("sphere of 128 triangles", test::sphere<double>(2, 2), 65, 127, 0);
  check("sphere of 6 quadrangles of order 3", test::quadrangle_cube<double>(1, 3, true), 7, 5, 0);
  for (const int order : {1, 2, 3, 4}) {
    check("torus of 3 x 3 quadrangles, order " + std::to_string(order), torus<double>(3, 3, Shape::quadrangle, order),
          8, 8, 2);
    check("torus of 18 triangles, order " + std::to_string(order), torus<double>(3, 3, Shape::triangle, order), 8, 17,
          2);
  }
  check("torus of 8 x 5 quadrangles", torus<double>(8, 5, Shape::quadrangle, 2), 39, 39, 2);
  // Slabs of cubes with 1 to 3 holes: genus 1 to 3.
  for (int holes = 1; holes <= 3; ++holes) {
    std::set<std::array<int, 3>> slab;
    for (int i = 0; i < 2 * holes + 1; ++i)
      for (int j = 0; j < 3; ++j)
        if (i % 2 == 0 || j != 1) slab.insert({i, j, 0});
    const Mesh<double, 2, 3> mesh = cubes(slab);
    const Index edges = mesh.num_entities(1), cells = mesh.num_cells(), vertices = mesh.num_entities(0);
    ASSERT_EQ(vertices - edges + cells, 2 - 2 * holes);
    check("slab of cubes with " + std::to_string(holes) + " holes", mesh, vertices - 1, cells - 1, 2 * holes);
  }
  // Two parts; a solid with a cavity, whose surface has two parts too.
  check("two cubes apart", cubes({{0, 0, 0}, {3, 0, 0}}), 14, 10, 0);
  std::set<std::array<int, 3>> shell;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        if (i != 1 || j != 1 || k != 1) shell.insert({i, j, k});
  check("cube with a cavity", cubes(shell), 55 + 7, 53 + 5, 0);
}

TEST(BemLoopStar, OpenSurfaces) {
  // One loop per inside vertex, F - 1 stars, and b - 1 + 2 g global loops.
  const auto flat = [](double i, double j) { return Eigen::Vector3d(i, j, 0); };
  check("disk", test::disk<double>(1), 5, 15, 0);
  check(
      "one triangle",
      test::triangle_mesh<double>({{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}}, 1, [](const Eigen::Vector3d& x) { return x; }),
      0, 0, 0);
  for (const Shape shape : {Shape::quadrangle, Shape::triangle}) {
    const std::string kind = shape == Shape::triangle ? ", triangles" : ", quadrangles";
    const Index per = shape == Shape::triangle ? 2 : 1;
    check("plate" + kind, grid<double>(4, 3, shape, 2, flat), 6, 12 * per - 1, 0);
    check("plate with a hole" + kind, grid<double>(3, 3, shape, 1, flat, [](int i, int j) { return i == 1 && j == 1; }),
          0, 8 * per - 1, 1);
    check("plate with three holes" + kind,
          grid<double>(
              7, 5, shape, 1, flat,
              [](int i, int j) { return (i == 1 && j == 1) || (i == 3 && j == 3) || (i == 5 && (j == 1 || j == 2)); }),
          24 - 4 - 4 - 6, 31 * per - 1, 3);
    // Two holes that touch at a vertex have one boundary curve.
    check("plate with two holes that touch" + kind,
          grid<double>(4, 4, shape, 1, flat, [](int i, int j) { return i == j && (i == 1 || i == 2); }), 2,
          14 * per - 1, 1);
    check("cylinder" + kind,
          grid<double>(5, 3, shape, 3,
                       [](double i, double j) {
                         return Eigen::Vector3d(std::cos(2 * test::pi * i / 5), std::sin(2 * test::pi * i / 5), j);
                       }),
          10, 15 * per - 1, 1);
    check("torus with a hole" + kind,
          grid<double>(
              5, 4, shape, 2,
              [](double i, double j) {
                const double u = 2 * test::pi * i / 5, v = 2 * test::pi * j / 4;
                return Eigen::Vector3d((1 + 0.4 * std::cos(v)) * std::cos(u), (1 + 0.4 * std::cos(v)) * std::sin(u),
                                       0.4 * std::sin(v));
              },
              [](int i, int j) { return i == 2 && j == 2; }),
          16, 19 * per - 1, 2);
  }
}

TEST(BemLoopStar, PartsThatTouch) {
  // Two cubes that share a vertex: one part per cube, each with its own loops.
  const Mesh<double, 2, 3> touching = cubes({{0, 0, 0}, {1, 1, 1}});
  ASSERT_EQ(touching.num_entities(0), 15);
  check("cubes that share a vertex", touching, 14, 10, 0);
  // One part that touches itself: a chain of cubes whose ends share a vertex only, which is a sphere with two points
  // glued together. The glued vertex has two loops, and there is no global loop.
  const Mesh<double, 2, 3> chain = cubes({{0, 0, 0},
                                          {-1, 0, 0},
                                          {-2, 0, 0},
                                          {-3, 0, 0},
                                          {-3, 1, 0},
                                          {-3, 2, 0},
                                          {-2, 2, 0},
                                          {-1, 2, 0},
                                          {-1, 2, 1},
                                          {0, 2, 1},
                                          {1, 2, 1},
                                          {1, 1, 1}});
  ASSERT_EQ(chain.num_entities(0) + 1, chain.num_cells() + 2);  // a sphere of quadrangles has F + 2 vertices
  check("chain of cubes closed at a vertex", chain, chain.num_entities(0), chain.num_cells() - 1, 0);
  // Two triangles that share a vertex only: no edge inside.
  check("two triangles at a vertex",
        test::triangle_mesh<double>({{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}}, {{{0, 0, 0}, {-1, 0, 0}, {0, -1, 0}}}}, 1,
                                    [](const Eigen::Vector3d& x) { return x; }),
        0, 0, 0);
}

TEST(BemLoopStar, TrianglesAndQuadrangles) {
  // The surface of a prism, with bent faces of order 1 to 3: 6 vertices, 9 edges, 2 triangles and 3 quadrangles.
  for (const int order : {1, 2, 3}) {
    const Eigen::Vector3d corners[6] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {0, 1, 1}};
    test::NodeSet<double, 3> nodes;
    const auto face = [&](const ElementKey& key, const std::vector<int>& v, IndexMatrix& cells, Index c) {
      const PointMatrix<double, 2> ref = ScalarElement<double, 2>(key).dof_points();
      cells.conservativeResize(ref.cols(), c + 1);
      for (Index k = 0; k < ref.cols(); ++k) {
        const double s = ref(0, k), t = ref(1, k);
        Eigen::Vector3d x =
            corners[v[0]] + s * (corners[v[1]] - corners[v[0]]) + t * (corners[v.back()] - corners[v[0]]);
        if (v.size() == 4) x += s * t * (corners[v[0]] - corners[v[1]] + corners[v[2]] - corners[v[3]]);
        cells(k, c) = nodes.add(x * (1 + 0.2 * x.squaredNorm()));
      }
    };
    const ElementKey triangle{Family::Lagrange, Shape::triangle, order, {}},
        quadrangle{Family::Lagrange, Shape::quadrangle, order, {}};
    IndexMatrix triangles, quadrangles;
    face(triangle, {0, 2, 1}, triangles, 0);
    face(triangle, {3, 4, 5}, triangles, 1);
    face(quadrangle, {0, 1, 4, 3}, quadrangles, 0);
    face(quadrangle, {1, 2, 5, 4}, quadrangles, 1);
    face(quadrangle, {2, 0, 3, 5}, quadrangles, 2);
    Mesh<double, 2, 3> mesh(nodes.nodes());
    mesh.add_cells(triangle, triangles);
    mesh.add_cells(quadrangle, quadrangles);
    check("prism, order " + std::to_string(order), mesh, 5, 4, 0);
  }
}

TEST(BemLoopStar, LoopsAreSurfaceCurls) {
  // With normals on one side, each loop is curlS of the hat function of its vertex, by the derivative matrix of
  // module 3.
  const auto expect = [](const char* name, const Mesh<double, 2, 3>& mesh, bool closed) {
    const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0), p1(mesh, Family::Lagrange, 1);
    const LoopStar<double> ls = loop_star(rt);
    const Matrix<double> curl = derivative_matrix(p1, rt).toDense(), loops = ls.loops.toDense();
    Index found = 0;
    for (Index f = 0; f < loops.cols(); ++f)
      for (Index v = 0; v < curl.cols(); ++v)
        if ((loops.col(f) - curl.col(v)).cwiseAbs().maxCoeff() < 1e-12) ++found;
    EXPECT_EQ(found, loops.cols()) << name;
    EXPECT_EQ(loops.cols(), closed ? p1.num_dofs() - 1 : p1.num_dofs() - static_cast<Index>(p1.boundary_dofs().size()))
        << name;
  };
  expect("sphere", test::sphere<double>(1, 2), true);
  expect("torus", torus<double>(5, 4, Shape::quadrangle, 3), true);
  expect("disk", test::disk<double>(1), false);
}

TEST(BemLoopStar, Float) {
  check("torus of 18 triangles of order 3, float", torus<float>(3, 3, Shape::triangle, 3), 8, 17, 2);
  check("sphere, float", test::sphere<float>(1, 2), 17, 31, 0);
}

/// A plane wave in no direction of symmetry of the surfaces, which would not excite their global loops.
const Eigen::Vector3d wave_direction(1.0 / 3, 2.0 / 3, 2.0 / 3), wave_polarization(2.0 / 3, 1.0 / 3, -2.0 / 3);

/// The EFIE of a perfect conductor in the vacuum, lit by this plane wave with the wavenumber k:
///   i k eta <S J, v> + eta / (i k) <S div J, div v> = -<E_inc, v>,   J = n x H the current.
/// J is in RT_0 without flux through the boundary: in the RT_0 functions of the inside edges, or in the loop-star
/// decomposition. There, the loops are divided by sqrt(k) and the stars multiplied by sqrt(k).
enum class Functions { rt, loop_star, no_globals };
template <class T>
struct Efie {
  Vector<std::complex<T>> current;  ///< times eta: in the RT_0 functions
  double condition;                 ///< of the scaled matrix
};

template <class T>
Efie<T> efie(const FunctionSpace<T, 2, 3>& rt, double k, Functions functions) {
  using S = std::complex<T>;
  const BemModel<T, 3> model(
      {Medium<S>::electromagnetic(0, T(k * 299792458.0 / (2 * test::pi)), S(1)), Medium<S>::perfect_conductor(1)},
      {{&rt.mesh(), 1, 0}});
  std::vector<Eigen::SparseMatrix<T>> bases;
  std::vector<double> scales;
  std::vector<char> has_divergence;
  if (functions != Functions::rt) {
    const LoopStar<T> ls = loop_star(rt);
    for (const auto* loops : {&ls.loops, &ls.globals})
      if (loops == &ls.loops || functions == Functions::loop_star) {  // an empty family is an empty block
        bases.push_back(*loops);
        scales.push_back(1 / std::sqrt(k));
        has_divergence.push_back(0);
      }
    bases.push_back(ls.stars);
    scales.push_back(std::sqrt(k));
    has_divergence.push_back(1);
  } else {
    std::vector<Eigen::Triplet<T>> entries;
    for (Index e = 0; e < rt.mesh().num_entities(1); ++e)
      if (rt.mesh().entity_cells(1, e).size() == 2)
        entries.emplace_back(int(rt.entity_dofs(1, e).first), int(entries.size()), T(1));
    bases.emplace_back(rt.num_dofs(), static_cast<Index>(entries.size()));
    bases.back().setFromTriplets(entries.begin(), entries.end());
    scales.push_back(1);
    has_divergence.push_back(1);
  }
  const int n = static_cast<int>(bases.size());
  std::vector<BoundaryField<T, 3>> fields;
  for (const auto& basis : bases) fields.push_back({&rt, 1, &basis, true});
  auto op = boundary_operator<S>(model, fields);
  for (int a = 0; a < n; ++a)
    for (int b = 0; b < n; ++b) {
      op.add(a, Operator::value, b, Operator::value, Side::outside, helmholtz(),
             [](const Medium<S>& m) { return S(0, 1) * m.wavenumber(); });
      if (has_divergence[std::size_t(a)] && has_divergence[std::size_t(b)])
        op.add(a, Operator::div, b, Operator::div, Side::outside, helmholtz(),
               [](const Medium<S>& m) { return S(1) / (S(0, 1) * m.wavenumber()); });
    }
  Matrix<S> z;
  assemble(op, z);

  Vector<S> incident = Vector<S>::Zero(rt.num_dofs());
  CellValues<T, 2, 3> v(rt);
  for (Index c = 0; c < rt.mesh().num_cells(); ++c) {
    v.reinit(c, quadrature<T, 2>(rt.mesh().cell_shape(c), 12));
    for (int q = 0; q < v.num_points(); ++q)
      for (int i = 0; i < v.size(); ++i)
        incident(v.dofs()[i]) += std::exp(S(0, T(k) * v.points().col(q).dot(wave_direction.cast<T>()))) *
                                 v.weights()(q) * v.bf()[q].row(i).dot(wave_polarization.cast<T>());
  }
  Vector<S> right(op.rows());
  Vector<T> scale(op.rows());
  for (int a = 0; a < n; ++a) {
    right.segment(op.row_offset(a), op.row_size(a)) = -(bases[std::size_t(a)].transpose() * incident);
    scale.segment(op.row_offset(a), op.row_size(a)).setConstant(T(scales[std::size_t(a)]));
  }
  const Matrix<S> scaled = scale.asDiagonal() * z * scale.asDiagonal();
  const Vector<S> x =
      scale.asDiagonal() * Vector<S>(scaled.partialPivLu().solve(Vector<S>(scale.asDiagonal() * right)));
  Efie<T> result{Vector<S>::Zero(rt.num_dofs()), 0};
  for (int a = 0; a < n; ++a) result.current += bases[std::size_t(a)] * x.segment(op.row_offset(a), op.row_size(a));
  const Eigen::VectorXd sigma = Eigen::BDCSVD<Eigen::MatrixXcd>(scaled.template cast<C>()).singularValues();
  result.condition = sigma(0) / sigma(sigma.size() - 1);
  return result;
}

/// The relative errors of the dipoles of the current of the unit sphere against the static ones, which are exact up to
/// k^2: p = 4 pi epsilon E, so that the integral of eta J is -4 pi i k E; and m = -2 pi H, so that the integral of
/// eta x ^ J / 2 is -2 pi (direction ^ E).
template <class T>
std::pair<double, double> dipole_errors(const FunctionSpace<T, 2, 3>& rt, double k,
                                        const Vector<std::complex<T>>& current) {
  Eigen::Vector3cd electric = Eigen::Vector3cd::Zero(), magnetic = Eigen::Vector3cd::Zero();
  CellValues<T, 2, 3> v(rt);
  for (Index c = 0; c < rt.mesh().num_cells(); ++c) {
    v.reinit(c, quadrature<T, 2>(rt.mesh().cell_shape(c), 8));
    for (int q = 0; q < v.num_points(); ++q) {
      Eigen::Vector3cd j = Eigen::Vector3cd::Zero();
      for (int i = 0; i < v.size(); ++i) j += C(current(v.dofs()[i])) * v.bf()[q].row(i).transpose().template cast<C>();
      const Eigen::Vector3d x = v.points().col(q).template cast<double>();
      electric += double(v.weights()(q)) * j;
      magnetic += 0.5 * double(v.weights()(q)) *
                  Eigen::Vector3cd(x(1) * j(2) - x(2) * j(1), x(2) * j(0) - x(0) * j(2), x(0) * j(1) - x(1) * j(0));
    }
  }
  return {(electric / C(0, -4 * test::pi * k) - wave_polarization).norm(),
          (magnetic / (-2 * test::pi) - wave_direction.cross(wave_polarization)).norm()};
}

TEST(BemLoopStar, SameCurrentAsTheSpace) {
  // The three families span the space: the current is the same, on any surface. Without the global loops it is not.
  const auto expect = [](const char* name, const Mesh<double, 2, 3>& mesh) {
    const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0);
    const auto difference = [&, plain = efie(rt, 1.3, Functions::rt).current](Functions functions) {
      return (efie(rt, 1.3, functions).current - plain).norm() / plain.norm();
    };
    EXPECT_LT(difference(Functions::loop_star), 1e-11) << name;
    if (loop_star(rt).globals.cols() > 0) EXPECT_GT(difference(Functions::no_globals), 1e-2) << name;
  };
  expect("sphere of 6 quadrangles of order 3", test::quadrangle_cube<double>(1, 3, true));
  expect("torus of 12 quadrangles of order 3", torus<double>(4, 3, Shape::quadrangle, 3));
  expect("torus of 18 triangles of order 2", torus<double>(3, 3, Shape::triangle, 2));
  expect("plate with a hole",
         grid<double>(
             3, 3, Shape::triangle, 1, [](double i, double j) { return Eigen::Vector3d(i / 3, j / 3, 0); },
             [](int i, int j) { return i == 1 && j == 1; }));
}

TEST(BemLoopStar, LowFrequency) {
  // The condition number of the EFIE grows like 1 / k^2 in the RT_0 functions and stays bounded in the decomposition.
  const auto conditions = [](const char* name, const Mesh<double, 2, 3>& mesh) {
    const FunctionSpace<double, 2, 3> rt(mesh, Family::RT, 0);
    double plain[2], split[2];
    const double k[2] = {1e-2, 1e-5};
    for (int i = 0; i < 2; ++i) {
      plain[i] = efie(rt, k[i], Functions::rt).condition;
      split[i] = efie(rt, k[i], Functions::loop_star).condition;
    }
    std::printf("EFIE, %s: condition numbers for k = 1e-2 and 1e-5: %.1e and %.1e (RT_0), %.1f and %.1f (loop-star)\n",
                name, plain[0], plain[1], split[0], split[1]);
    EXPECT_GT(plain[1], 1e5 * plain[0]) << name;
    EXPECT_NEAR(split[1] / split[0], 1, 1e-3) << name;
  };
  conditions("sphere of 32 triangles of order 3", test::sphere<double>(1, 3));
  conditions("torus of 20 quadrangles of order 2", torus<double>(5, 4, Shape::quadrangle, 2));
  conditions("plate with a hole",
             grid<double>(
                 3, 3, Shape::quadrangle, 1, [](double i, double j) { return Eigen::Vector3d(i / 3, j / 3, 0); },
                 [](int i, int j) { return i == 1 && j == 1; }));
}

TEST(BemLoopStar, StaticDipoles) {
  const auto errors = [](const char* name, const auto& mesh, double k, Functions functions) {
    const FunctionSpace rt(mesh, Family::RT, 0);
    const auto e = dipole_errors(rt, k, efie(rt, k, functions).current);
    std::printf("EFIE, %s, k = %.0e, %s: errors of the dipoles %.1e (electric), %.1e (magnetic)\n", name, k,
                functions == Functions::rt ? "RT_0" : "loop-star", e.first, e.second);
    return std::max(e.first, e.second);
  };
  const auto triangles = test::sphere<double>(2, 2);
  const auto quadrangles = test::quadrangle_cube<double>(2, 4, true);
  for (const double k : {1e-3, 1e-9}) {
    EXPECT_LT(errors("128 triangles of order 2", triangles, k, Functions::loop_star), 5e-3);
    EXPECT_LT(errors("24 quadrangles of order 4", quadrangles, k, Functions::loop_star), 2e-2);
  }
  EXPECT_GT(errors("128 triangles of order 2", triangles, 1e-9, Functions::rt), 0.1);  // the breakdown
  EXPECT_LT(errors("32 triangles of order 3, float", test::sphere<float>(1, 3), 1e-4, Functions::loop_star), 2e-2);
}

TEST(BemLoopStar, Errors) {
  const Mesh<double, 2, 3> sphere = test::sphere<double>(0, 1);
  EXPECT_THROW(loop_star(FunctionSpace<double, 2, 3>(sphere, Family::RT, 1)), std::invalid_argument);
  EXPECT_THROW(loop_star(FunctionSpace<double, 2, 3>(sphere, Family::BDM, 1)), std::invalid_argument);
  for (const Family family : {Family::DG, Family::N1}) {
    std::string message;
    try {
      loop_star(FunctionSpace<double, 2, 3>(sphere, family, 0));
    } catch (const std::invalid_argument& e) {
      message = e.what();
    }
    EXPECT_NE(message.find("only RT 0"), std::string::npos) << message;
  }
  SpaceOptions broken;
  broken.broken = true;
  EXPECT_THROW(loop_star(FunctionSpace<double, 2, 3>(sphere, Family::RT, 0, broken)), std::invalid_argument);
  // Three half planes that meet along an edge: the space itself refuses them.
  const Mesh<double, 2, 3> junction = test::triangle_mesh<double>({{{{0, 0, 0}, {0, 0, 1}, {1, 0, 0}}},
                                                                   {{{0, 0, 0}, {0, 0, 1}, {-1, 1, 0}}},
                                                                   {{{0, 0, 0}, {0, 0, 1}, {-1, -1, 0}}}},
                                                                  1, [](const Eigen::Vector3d& x) { return x; });
  EXPECT_THROW((FunctionSpace<double, 2, 3>(junction, Family::RT, 0)), std::invalid_argument);
  const auto refined = refine(sphere, {0}, Conformity::non_conforming);
  EXPECT_THROW(loop_star(FunctionSpace<double, 2, 3>(refined.mesh, Family::RT, 0)), std::invalid_argument);
}

}  // namespace
}  // namespace fe
