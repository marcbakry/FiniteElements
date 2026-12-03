// Tests of the interpolation (module 3, phase 4): interpolate gives back the discrete functions of every family on
// curved, mixed, reversed and surface meshes, and the polynomials of the spaces on straight cells; it does not depend
// on the order of the cells, dense blocks included; interpolate_boundary writes the boundary DOFs from values on the
// selected facets only; dof_points, node_values, the callables and the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "fe/space/operations.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::bend;
using test::error_of;
using test::hex_grid;
using test::kuhn_cube;
using test::lift;
using test::mixed_3d;
using test::mixed_mesh;
using test::octahedron;
using test::one_cell;
using test::scale_of;
using test::rotated;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;
using test::wire;

template <class T>
class SpaceInterpolation : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceInterpolation, test::Scalars);

// --- meshes and options ---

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

/// The same mesh with its cells in the reverse order: same nodes, same node numbers.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> reversed_cells(const Mesh<T, Dim, SpaceDim>& mesh) {
  Mesh<T, Dim, SpaceDim> out(mesh.nodes());
  for (Index c = mesh.num_cells() - 1; c >= 0; --c) {
    const Span<Index> nodes = mesh.cell_nodes(c);
    IndexMatrix cell(nodes.size(), 1);
    for (Index k = 0; k < nodes.size(); ++k) cell(k, 0) = nodes[k];
    out.add_cells(mesh.cell_key(c), cell);
  }
  return out;
}

/// Colours of the facets of a box [0, a] x ...: 1 in the plane x0 = 0, 2 in the plane x0 = `inner`.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> coloured(Mesh<T, Dim, SpaceDim> mesh, T inner) {
  const Index num_facets = mesh.num_entities(Dim - 1);
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(Dim - 1);
  EXPECT_EQ(colors.size(), num_facets);
  for (Index f = 0; f < num_facets; ++f) {
    bool zero = true, plane = true;
    for (const Index node : mesh.entity_vertices(Dim - 1, f)) {
      zero = zero && std::abs(mesh.nodes()(0, node)) < T(1e-3);
      plane = plane && std::abs(mesh.nodes()(0, node) - inner) < T(1e-3);
    }
    if (zero) colors(f) = 1;
    if (plane) colors(f) = 2;
  }
  return mesh;
}

SpaceOptions broken_space() {
  SpaceOptions options;
  options.broken = true;
  return options;
}

SpaceOptions l2_piola() {
  SpaceOptions options;
  options.l2_piola = true;
  return options;
}

SpaceOptions with_nodes(NodeFamily nodes) {
  SpaceOptions options;
  options.element.nodes = nodes;
  return options;
}

// --- functions ---

/// A smooth function in no space, with as many components as f has rows.
template <class T, int SpaceDim>
void smooth(PointsIn<T, SpaceDim> x, MatrixOut<T> f) {
  for (Eigen::Index q = 0; q < x.cols(); ++q) {
    for (Eigen::Index r = 0; r < f.rows(); ++r) {
      T s = T(0.3) * T(r + 1);
      for (int a = 0; a < SpaceDim; ++a) s += T(0.5) * T(a + r + 1) * x(a, q);
      f(r, q) = std::sin(s) + std::exp(T(0.2) * x(0, q)) * T(r + 1) / T(3);
    }
  }
}

/// A plane, for the callables.
template <class T>
void plane(PointsIn<T, 2> x, MatrixOut<T> f) {
  f = ((T(2) * x.row(0) - x.row(1)).array() + T(1)).matrix();
}

template <class T>
struct PlaneFunctor {
  void operator()(PointsIn<T, 2> x, MatrixOut<T> f) const { plane<T>(x, f); }
};

/// The discrete function sum_j u_j psi_j of a space, as a callable of interpolate. interpolate calls it once per cell,
/// in the order of the cells (`next` counts the calls); the reference points of the physical points come from
/// Mesh::project, whose largest residual |F(xi) - x| (`residual`) checks that the points are in the cell of the call.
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
    residual = std::max(residual, (p.points - x).cwiseAbs().maxCoeff());
    values_.reinit(cell, p.xi);
    Vector<T> local(values_.size());
    for (int i = 0; i < values_.size(); ++i) local(i) = (*u_)(values_.dofs()[i]);
    const auto bf = values_.bf();
    for (int q = 0; q < bf.size(); ++q) f.col(q) = bf[q].transpose() * local;
  }

  Index next = 0;
  T residual = 0;
  int failures = 0;

 private:
  const FunctionSpace<T, Dim, SpaceDim>* space_;
  const Vector<T>* u_;
  CellValues<T, Dim, SpaceDim> values_;
};

// --- checks ---

/// Largest difference between two arrays of the same size, relative to their size.
template <class T, class A, class B>
T relative(const A& a, const B& b) {
  const Matrix<T> x = a, y = b;
  return x.size() == 0 ? T(0) : (x - y).cwiseAbs().maxCoeff() / std::max(scale_of(x), scale_of(y));
}

/// Interpolating the discrete function of random DOFs gives them back.
template <class T, int Dim, int SpaceDim>
void expect_reproduction(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  std::mt19937 generator(7);
  std::uniform_real_distribution<double> uniform(-1, 1);
  Vector<T> u0(space.num_dofs());
  for (Index j = 0; j < u0.size(); ++j) u0(j) = T(uniform(generator));
  Discrete<T, Dim, SpaceDim> f(space, u0);
  const Vector<T> u = interpolate(space, f);
  EXPECT_EQ(f.next, space.mesh().num_cells());
  EXPECT_EQ(f.failures, 0);
  EXPECT_LE(f.residual, value_tolerance<T>() * scale_of(space.mesh().nodes()));
  EXPECT_LE(relative<T>(u, u0), value_tolerance<T>());
}

/// On straight cells, the interpolant of a polynomial of the space is that polynomial: its values (CellValues) at the
/// points of a rule in every cell.
template <class T, int Dim, int SpaceDim, class F>
void expect_polynomial(const FunctionSpace<T, Dim, SpaceDim>& space, F f, const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const Vector<T> u = interpolate(space, f);
  CellValues<T, Dim, SpaceDim> values(space);
  T error = 0, scale = 1;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 4));
    Vector<T> local(values.size());
    for (int i = 0; i < values.size(); ++i) local(i) = u(values.dofs()[i]);
    const Matrix<T> x = values.points();
    Matrix<T> expected(space.value_size(), values.num_points());
    f(x, expected);
    const auto bf = values.bf();
    for (int q = 0; q < bf.size(); ++q) {
      const Vector<T> v = bf[q].transpose() * local;
      error = std::max(error, (v - expected.col(q)).cwiseAbs().maxCoeff());
    }
    scale = std::max(scale, scale_of(expected));
  }
  EXPECT_LE(error / scale, value_tolerance<T>());
}

/// The DOFs and the points of each mesh entity do not depend on the order of the cells: on the mesh with its cells
/// reversed, where another cell writes each shared DOF last, every entity gets the same values and points.
template <class T, int Dim, int SpaceDim>
void expect_order_free(const Mesh<T, Dim, SpaceDim>& mesh, Family family, Orders orders, const SpaceOptions& options,
                       const char* name) {
  SCOPED_TRACE(name);
  const Mesh<T, Dim, SpaceDim> other = reversed_cells(mesh);
  const FunctionSpace<T, Dim, SpaceDim> a(mesh, family, orders, options), b(other, family, orders, options);
  ASSERT_EQ(a.num_dofs(), b.num_dofs());
  const Vector<T> ua = interpolate(a, smooth<T, SpaceDim>), ub = interpolate(b, smooth<T, SpaceDim>);
  const PointMatrix<T, SpaceDim> pa = a.dof_points(), pb = b.dof_points();
  const T tolerance = value_tolerance<T>();
  const T scale = std::max(scale_of(ua), scale_of(ub)), size = scale_of(mesh.nodes());
  Index compared = 0;
  const auto compare = [&](DofRange ra, DofRange rb, const std::string& where) {
    ASSERT_EQ(ra.size, rb.size) << where;
    for (int k = 0; k < ra.size; ++k) {
      EXPECT_LE(std::abs(ua(ra.first + k) - ub(rb.first + k)), tolerance * scale) << where << ", DOF " << k;
      EXPECT_LE((pa.col(ra.first + k) - pb.col(rb.first + k)).norm(), tolerance * size) << where << ", DOF " << k;
    }
    compared += ra.size;
  };
  for (int d = 0; d < Dim; ++d) {
    std::map<std::vector<Index>, Index> entities;
    for (Index e = 0; e < other.num_entities(d); ++e) {
      const Span<Index> vertices = other.entity_vertices(d, e);
      entities[std::vector<Index>(vertices.begin(), vertices.end())] = e;
    }
    for (Index e = 0; e < mesh.num_entities(d); ++e) {
      const Span<Index> vertices = mesh.entity_vertices(d, e);
      const auto found = entities.find(std::vector<Index>(vertices.begin(), vertices.end()));
      ASSERT_TRUE(found != entities.end());
      compare(a.entity_dofs(d, e), b.entity_dofs(d, found->second),
              "entity " + std::to_string(e) + " of dimension " + std::to_string(d));
    }
  }
  const Index n = mesh.num_cells();
  for (Index c = 0; c < n; ++c) compare(a.entity_dofs(Dim, c), b.entity_dofs(Dim, n - 1 - c), "cell " + std::to_string(c));
  EXPECT_EQ(compared, a.num_dofs());
}

/// The DOFs of Lagrange, serendipity and DG_points are the values at dof_points.
template <class T, int Dim, int SpaceDim>
void expect_point_values(const FunctionSpace<T, Dim, SpaceDim>& space, const char* name) {
  SCOPED_TRACE(name);
  const PointMatrix<T, SpaceDim> p = space.dof_points();
  ASSERT_EQ(p.cols(), space.num_dofs());
  const Vector<T> u = interpolate(space, smooth<T, SpaceDim>);
  Matrix<T> expected(1, space.num_dofs());
  smooth<T, SpaceDim>(p, expected);
  EXPECT_LE(relative<T>(u.transpose(), expected), value_tolerance<T>());
}

/// True if x is on a facet selected by `colors` in the box [0, size(0)] x ... coloured by `coloured`.
template <class T, int Dim, class Point>
bool on_selected(const Point& x, const std::vector<int>& colors, const Eigen::Matrix<T, Dim, 1>& size, T inner) {
  const auto near = [](T a, T b) { return std::abs(a - b) < T(1e-3); };
  if (colors.empty()) {
    for (int a = 0; a < Dim; ++a)
      if (near(x(a), T(0)) || near(x(a), size(a))) return true;
    return false;
  }
  for (const int color : colors)
    if ((color == 1 && near(x(0), T(0))) || (color == 2 && near(x(0), inner))) return true;
  return false;
}

/// interpolate_boundary writes the entries boundary_dofs(colors) of interpolate and no other, and evaluates the
/// function only on the selected facets.
template <class T, int Dim>
void expect_boundary(const FunctionSpace<T, Dim, Dim>& space, const Eigen::Matrix<T, Dim, 1>& size, T inner,
                     const char* name) {
  SCOPED_TRACE(name);
  const Index n = space.num_dofs();
  const Vector<T> full = interpolate(space, smooth<T, Dim>);
  const T tolerance = value_tolerance<T>() * scale_of(full);
  const T sentinel = T(7.5);
  const std::vector<std::vector<int>> selections = {{}, {1}, {2}, {1, 2}};
  for (const std::vector<int>& colors : selections) {
    std::string description = "colours";
    for (const int color : colors) description += " " + std::to_string(color);
    SCOPED_TRACE(colors.empty() ? "the boundary" : description);
    Vector<T> u = Vector<T>::Constant(n, sentinel);
    int calls = 0, outside = 0;
    interpolate_boundary(
        space,
        [&](PointsIn<T, Dim> x, MatrixOut<T> f) {
          ++calls;
          for (Eigen::Index q = 0; q < x.cols(); ++q)
            if (!on_selected<T, Dim>(x.col(q), colors, size, inner)) ++outside;
          smooth<T, Dim>(x, f);
        },
        u, colors);
    const std::vector<Index> selected = space.boundary_dofs(colors);
    std::vector<bool> written(static_cast<std::size_t>(n), false);
    for (const Index j : selected) written[static_cast<std::size_t>(j)] = true;
    for (Index j = 0; j < n; ++j) {
      if (written[static_cast<std::size_t>(j)])
        EXPECT_NEAR(u(j), full(j), tolerance) << "DOF " << j;
      else
        EXPECT_EQ(u(j), sentinel) << "DOF " << j;
    }
    EXPECT_EQ(outside, 0);
    EXPECT_EQ(calls > 0, !selected.empty());
  }
}

// --- tests ---

TYPED_TEST(SpaceInterpolation, Reproduction) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  expect_reproduction(FunctionSpace(mixed, Family::Lagrange, 3), "P3 and Q3 on a curved mixed mesh");
  expect_reproduction(FunctionSpace(mixed, Family::Serendipity, 4), "serendipity 4 and P4");
  expect_reproduction(FunctionSpace(mixed, Family::DG, 2), "DG 2");
  expect_reproduction(FunctionSpace(mixed, Family::DG_points, 2), "DG_points 2");
  expect_reproduction(FunctionSpace(mixed, Family::DG, 1, l2_piola()), "DG 1 with l2_piola");
  expect_reproduction(FunctionSpace(mixed, Family::RT, 1), "RT 1");
  expect_reproduction(FunctionSpace(mixed, Family::RT_points, 2), "RT_points 2");
  expect_reproduction(FunctionSpace(mixed, Family::BDM, 2), "BDM 2");
  expect_reproduction(FunctionSpace(mixed, Family::BDM_points, 2), "BDM_points 2");
  expect_reproduction(FunctionSpace(mixed, Family::N1, 1), "N1 1");
  expect_reproduction(FunctionSpace(mixed, Family::N1_points, 2), "N1_points 2");
  expect_reproduction(FunctionSpace(mixed, Family::N2, 2), "N2 2");
  expect_reproduction(FunctionSpace(mixed, Family::N2_points, 2), "N2_points 2");
  expect_reproduction(FunctionSpace(mixed, Family::RT, 1, broken_space()), "broken RT 1");

  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(bent(kuhn_cube<T>())), 9);
  expect_reproduction(FunctionSpace(tetrahedra, Family::Lagrange, 4), "P4 on tetrahedra");
  expect_reproduction(FunctionSpace(tetrahedra, Family::RT, 2), "RT 2 on tetrahedra (dense blocks)");
  expect_reproduction(FunctionSpace(tetrahedra, Family::N1, 2), "N1 2 on tetrahedra");
  expect_reproduction(FunctionSpace(tetrahedra, Family::N2, 2), "N2 2 on tetrahedra (dense blocks)");
  expect_reproduction(FunctionSpace(tetrahedra, Family::N1_points, 1), "N1_points 1 on tetrahedra (dense blocks)");
  expect_reproduction(FunctionSpace(tetrahedra, Family::N2_points, 2), "N2_points 2 on tetrahedra (dense blocks)");
  expect_reproduction(FunctionSpace(tetrahedra, Family::BDM_points, 2), "BDM_points 2 on tetrahedra");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  expect_reproduction(FunctionSpace(hexahedra, Family::Serendipity, 5), "serendipity 5 on curved hexahedra (dense)");
  expect_reproduction(FunctionSpace(hexahedra, Family::BDM_points, 3), "BDM_points 3 on curved hexahedra (dense)");
  expect_reproduction(FunctionSpace(hexahedra, Family::N2_points, 3), "N2_points 3 on curved hexahedra (Padua faces)");
  expect_reproduction(FunctionSpace(hexahedra, Family::RT, 1), "RT 1 on curved hexahedra");
  expect_reproduction(FunctionSpace(hexahedra, Family::N1, 1), "N1 1 on curved hexahedra");
  expect_reproduction(FunctionSpace(hexahedra, Family::Lagrange, 2), "Q2 on curved hexahedra");
  // Cells that see their shared faces in different orientations: the closure corrections of the dense blocks.
  for (unsigned seed = 1; seed <= 2; ++seed) {
    const Mesh<T, 3> turned = bent(rotated(hex_grid<T>(2), seed));
    expect_reproduction(FunctionSpace(turned, Family::Serendipity, 5), "serendipity 5 on rotated hexahedra");
    expect_reproduction(FunctionSpace(turned, Family::Serendipity, 6), "serendipity 6 on rotated hexahedra");
    expect_reproduction(FunctionSpace(turned, Family::N2_points, 3), "N2_points 3 on rotated hexahedra");
    const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), seed);
    expect_reproduction(FunctionSpace(turned_tetrahedra, Family::N2_points, 2), "N2_points 2 on rotated tetrahedra");
    expect_reproduction(FunctionSpace(turned_tetrahedra, Family::N2_points, 3), "N2_points 3 on rotated tetrahedra");
    expect_reproduction(FunctionSpace(turned_tetrahedra, Family::RT, 2), "RT 2 on rotated tetrahedra");
  }

  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
  expect_reproduction(FunctionSpace(surface, Family::Lagrange, 2), "P2 and Q2 on a curved surface");
  expect_reproduction(FunctionSpace(surface, Family::RT, 1), "RT 1 on a curved surface");
  expect_reproduction(FunctionSpace(surface, Family::N1, 1), "N1 1 on a curved surface");
  expect_reproduction(FunctionSpace(surface, Family::BDM_points, 2, broken_space()), "broken BDM_points 2 on a surface");
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  expect_reproduction(FunctionSpace(sphere, Family::RT, 0), "RWG on the octahedron");
  expect_reproduction(FunctionSpace(sphere, Family::N2_points, 2), "N2_points 2 on the octahedron");
  const Mesh<T, 1> line = wire<T, 1>(3);
  expect_reproduction(FunctionSpace(line, Family::Lagrange, 3), "P3 on a line");
  const Mesh<T, 1, 2> circle = wire<T, 2>(5, true);
  expect_reproduction(FunctionSpace(circle, Family::Lagrange, 2), "P2 on a closed wire");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_reproduction(FunctionSpace(helix, Family::DG, 2, l2_piola()), "DG 2 with l2_piola on a helix");
}

TYPED_TEST(SpaceInterpolation, Polynomials) {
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
  const Mesh<T, 2> mixed = shuffled(half_reversed(mixed_mesh<T>(1)), 3);
  expect_polynomial(FunctionSpace(mixed, Family::Lagrange, 3), cubic, "P3 and Q3");
  expect_polynomial(FunctionSpace(mixed, Family::Serendipity, 3), cubic, "serendipity 3 and P3");
  expect_polynomial(FunctionSpace(mixed, Family::DG_points, 3), cubic, "DG_points 3");
  expect_polynomial(FunctionSpace(mixed, Family::DG, 3, l2_piola()), cubic, "DG 3 with l2_piola");
  expect_polynomial(FunctionSpace(mixed, Family::RT, 1), linear_field, "RT 1");
  expect_polynomial(FunctionSpace(mixed, Family::RT_points, 1), linear_field, "RT_points 1");
  expect_polynomial(FunctionSpace(mixed, Family::N1, 1), linear_field, "N1 1");
  expect_polynomial(FunctionSpace(mixed, Family::N1_points, 1), linear_field, "N1_points 1");
  expect_polynomial(FunctionSpace(mixed, Family::BDM, 2), quadratic_field, "BDM 2");
  expect_polynomial(FunctionSpace(mixed, Family::BDM_points, 2), quadratic_field, "BDM_points 2");
  expect_polynomial(FunctionSpace(mixed, Family::N2, 2), quadratic_field, "N2 2");
  expect_polynomial(FunctionSpace(mixed, Family::N2_points, 2), quadratic_field, "N2_points 2");

  const auto cubic_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X * X - T(2) * X * Y * Z + Z * Z + Y;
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
  const auto quadratic_field_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X - Y * Z + T(1);
      f(1, q) = X * Y + Z * Z;
      f(2, q) = Z * X - Y + T(2);
    }
  };
  const auto cubic_field_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X * X - Y * Z * Z;
      f(1, q) = X * Y * Z + Y * Y * Y;
      f(2, q) = Z * Z * Z - X * X * Y + T(1);
    }
  };
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  expect_polynomial(FunctionSpace(tetrahedra, Family::Lagrange, 3), cubic_3d, "P3 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::RT, 2), quadratic_field_3d, "RT 2 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::N1, 2), quadratic_field_3d, "N1 2 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::N2, 2), quadratic_field_3d, "N2 2 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::N1_points, 1), linear_field_3d, "N1_points 1 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::N2_points, 2), quadratic_field_3d, "N2_points 2 on tetrahedra");
  expect_polynomial(FunctionSpace(tetrahedra, Family::BDM_points, 2), quadratic_field_3d, "BDM_points 2 on tetrahedra");
  const Mesh<T, 3> cubes = shuffled(half_reversed(hex_grid<T>(2)), 10);
  expect_polynomial(FunctionSpace(cubes, Family::Serendipity, 5), quintic_3d, "serendipity 5 on cubes");
  expect_polynomial(FunctionSpace(cubes, Family::BDM_points, 3), cubic_field_3d, "BDM_points 3 on cubes");
  expect_polynomial(FunctionSpace(cubes, Family::N2_points, 3), cubic_field_3d, "N2_points 3 on cubes (Padua faces)");
  const Mesh<T, 3> turned_cubes = rotated(hex_grid<T>(2), 4);
  expect_polynomial(FunctionSpace(turned_cubes, Family::Serendipity, 5), quintic_3d, "serendipity 5 on rotated cubes");
  expect_polynomial(FunctionSpace(turned_cubes, Family::N2_points, 3), cubic_field_3d, "N2_points 3 on rotated cubes");
  const Mesh<T, 3> turned_tetrahedra = rotated(kuhn_cube<T>(), 4);
  expect_polynomial(FunctionSpace(turned_tetrahedra, Family::N2_points, 2), quadratic_field_3d,
                    "N2_points 2 on rotated tetrahedra");

  // Curved cells: the linear functions are in the Lagrange spaces of an order at least that of the geometry.
  const auto linear = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    f = ((T(2) * x.row(0) - x.row(1)).array() + T(1)).matrix();
  };
  const Mesh<T, 2> curved = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 4);
  expect_polynomial(FunctionSpace(curved, Family::Lagrange, 2), linear, "P2 and Q2 on a curved mixed mesh");
  const auto linear_3d = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    f = ((T(2) * x.row(0) - x.row(1) + T(0.5) * x.row(2)).array() + T(1)).matrix();
  };
  const Mesh<T, 3> curved_hexahedra = shuffled(bent(hex_grid<T>(2, 2)), 5);
  expect_polynomial(FunctionSpace(curved_hexahedra, Family::Lagrange, 2), linear_3d, "Q2 on curved hexahedra");
  const Mesh<T, 2, 3> surface = bent(lift<3>(mixed_mesh<T>(2)));
  expect_polynomial(FunctionSpace(surface, Family::Lagrange, 3), linear_3d, "P3 and Q3 on a curved surface");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_polynomial(FunctionSpace(helix, Family::Lagrange, 3), linear_3d, "P3 on a helix");
}

TYPED_TEST(SpaceInterpolation, PrismsAndPyramids) {
  using T = TypeParam;
  const Mesh<T, 3> mixed = shuffled(half_reversed(mixed_3d<T>()), 6);
  expect_reproduction(FunctionSpace(mixed, Family::Lagrange, 3), "Lagrange 3 on mixed cells");
  expect_reproduction(FunctionSpace(mixed, Family::DG_points, 2), "DG_points 2 on mixed cells");
  expect_reproduction(FunctionSpace(mixed, Family::DG, 2, l2_piola()), "DG 2 with l2_piola on mixed cells");
  for (unsigned seed = 1; seed <= 2; ++seed) {
    const Mesh<T, 3> turned = rotated(mixed_3d<T>(), seed);
    expect_reproduction(FunctionSpace(turned, Family::Lagrange, 4), "Lagrange 4 on turned mixed cells");
  }
  // Every space contains P_p, the pyramids included (their space is rational).
  const auto cubic = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      const T X = x(0, q), Y = x(1, q), Z = x(2, q);
      f(0, q) = X * X * X - T(2) * X * Y * Z + Z * Z + Y;
    }
  };
  expect_polynomial(FunctionSpace(mixed, Family::Lagrange, 3), cubic, "Lagrange 3 on mixed cells");
  expect_polynomial(FunctionSpace(mixed, Family::DG_points, 3), cubic, "DG_points 3 on mixed cells");
  expect_polynomial(FunctionSpace(mixed, Family::DG, 3, l2_piola()), cubic, "DG 3 with l2_piola on mixed cells");
  // Curved cells: the linear functions are in the Lagrange spaces of an order at least that of the geometry.
  const auto linear = [](PointsIn<T, 3> x, MatrixOut<T> f) {
    f = ((T(2) * x.row(0) - x.row(1) + T(0.5) * x.row(2)).array() + T(1)).matrix();
  };
  const Mesh<T, 3> extruded =
      shuffled(bent(extrude<3>(mixed_mesh<T>(2), Eigen::Matrix<T, 3, 1>(T(0), T(0), T(1)), 2, 2)), 7);
  expect_polynomial(FunctionSpace(extruded, Family::Lagrange, 2), linear, "Lagrange 2 on curved prisms and hexahedra");
  const Mesh<T, 3> pyramid = shuffled(one_cell<T, 3>({Family::Lagrange, Shape::pyramid, 2, {}}));
  expect_polynomial(FunctionSpace(pyramid, Family::Lagrange, 2), linear, "Lagrange 2 on a curved pyramid");
}

TYPED_TEST(SpaceInterpolation, CellOrder) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  expect_order_free(mixed, Family::Lagrange, 4, {}, "P4 and Q4 on a curved mixed mesh");
  expect_order_free(mixed, Family::RT_points, 2, {}, "RT_points 2");
  expect_order_free(mixed, Family::N1, 2, {}, "N1 2");
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(bent(kuhn_cube<T>())), 9);
  expect_order_free(tetrahedra, Family::Lagrange, 4, {}, "P4 on tetrahedra");
  expect_order_free(tetrahedra, Family::RT, 2, {}, "RT 2 on tetrahedra (dense blocks)");
  expect_order_free(tetrahedra, Family::N2, 2, {}, "N2 2 on tetrahedra (dense blocks)");
  expect_order_free(tetrahedra, Family::N1_points, 1, {}, "N1_points 1 on tetrahedra (dense blocks)");
  expect_order_free(tetrahedra, Family::N2_points, 2, {}, "N2_points 2 on tetrahedra (dense blocks)");
  expect_order_free(tetrahedra, Family::N2_points, 3, {}, "N2_points 3 on tetrahedra (dense blocks)");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  expect_order_free(hexahedra, Family::Serendipity, 5, {}, "serendipity 5 on curved hexahedra (dense blocks)");
  expect_order_free(hexahedra, Family::Serendipity, 6, {}, "serendipity 6 on curved hexahedra (dense blocks)");
  expect_order_free(hexahedra, Family::BDM_points, 3, {}, "BDM_points 3 on curved hexahedra (dense blocks)");
  expect_order_free(hexahedra, Family::N2_points, 3, {}, "N2_points 3 on curved hexahedra (Padua faces)");
  expect_order_free(hexahedra, Family::Lagrange, 3, with_nodes(NodeFamily::gauss_lobatto), "Gauss-Lobatto Q3");
  expect_order_free(bent(rotated(hex_grid<T>(2), 5)), Family::Serendipity, 5, {}, "serendipity 5 on rotated hexahedra");
  expect_order_free(rotated(kuhn_cube<T>(), 5), Family::N2_points, 2, {}, "N2_points 2 on rotated tetrahedra");
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  expect_order_free(sphere, Family::RT, 1, {}, "RT 1 on the octahedron (mean of the two cells)");
  expect_order_free(sphere, Family::N1, 1, {}, "N1 1 on the octahedron");
  expect_order_free(sphere, Family::Lagrange, 2, {}, "P2 on the octahedron");
}

TYPED_TEST(SpaceInterpolation, DofPoints) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = shuffled(half_reversed(bent(mixed_mesh<T>(2))), 3);
  expect_point_values(FunctionSpace(mixed, Family::Lagrange, 3), "P3 and Q3 on a curved mixed mesh");
  expect_point_values(FunctionSpace(mixed, Family::Serendipity, 3), "serendipity 3 and P3");
  expect_point_values(FunctionSpace(mixed, Family::DG_points, 2), "DG_points 2");
  expect_point_values(FunctionSpace(mixed, Family::Lagrange, 3, broken_space()), "broken P3 and Q3");
  const Mesh<T, 3> hexahedra = shuffled(half_reversed(bent(hex_grid<T>(2, 2))), 10);
  expect_point_values(FunctionSpace(hexahedra, Family::Serendipity, 5), "serendipity 5 on curved hexahedra (dense)");
  expect_point_values(FunctionSpace(hexahedra, Family::Lagrange, 3, with_nodes(NodeFamily::gauss_lobatto)),
                      "Gauss-Lobatto Q3");
  const Mesh<T, 2, 3> surface = shuffled(bent(lift<3>(mixed_mesh<T>(2))), 4);
  expect_point_values(FunctionSpace(surface, Family::Lagrange, 2), "P2 and Q2 on a curved surface");
  const Mesh<T, 1, 3> helix = wire<T, 3>(4);
  expect_point_values(FunctionSpace(helix, Family::Lagrange, 3), "P3 on a helix");
  const Mesh<T, 1> line = wire<T, 1>(3);
  expect_point_values(FunctionSpace(line, Family::DG_points, 2), "DG_points 2 on a line");

  // Integral DOFs: the centroid of their sub-entity, on straight triangles and tetrahedra.
  const Mesh<T, 2> triangles = shuffled(half_reversed(triangle_grid<T>(2, 2)), 2);
  const Mesh<T, 3> tetrahedra = shuffled(half_reversed(kuhn_cube<T>()), 9);
  const auto expect_centroids = [](const auto& space, int dim, const char* name) {
    SCOPED_TRACE(name);
    const auto& mesh = space.mesh();
    const auto p = space.dof_points();
    ASSERT_EQ(p.cols(), space.num_dofs());
    for (Index e = 0; e < mesh.num_entities(dim); ++e) {
      const Span<Index> vertices = dim == p.rows() ? mesh.cell_nodes(e) : mesh.entity_vertices(dim, e);
      Matrix<T> centroid = Matrix<T>::Zero(p.rows(), 1);
      const Index corners = dim == p.rows() ? dim + 1 : vertices.size();
      for (Index k = 0; k < corners; ++k) centroid += mesh.nodes().col(vertices[k]) / T(corners);
      const DofRange range = space.entity_dofs(dim, e);
      for (int k = 0; k < range.size; ++k)
        EXPECT_LE((p.col(range.first + k) - centroid).norm(), value_tolerance<T>()) << "entity " << e << ", DOF " << k;
    }
  };
  const FunctionSpace rt(triangles, Family::RT, 1);
  expect_centroids(rt, 1, "RT 1: edges");
  expect_centroids(rt, 2, "RT 1: cells");
  const FunctionSpace n2(tetrahedra, Family::N2, 2);
  expect_centroids(n2, 1, "N2 2: edges");
  expect_centroids(n2, 2, "N2 2: faces");
}

TYPED_TEST(SpaceInterpolation, Boundary) {
  using T = TypeParam;
  const Mesh<T, 2> mixed = coloured(shuffled(half_reversed(mixed_mesh<T>(1)), 3), T(2));
  const Eigen::Matrix<T, 2, 1> box(T(4), T(2));
  expect_boundary(FunctionSpace(mixed, Family::Lagrange, 3), box, T(2), "P3 and Q3");
  expect_boundary(FunctionSpace(mixed, Family::Serendipity, 3), box, T(2), "serendipity 3 and P3");
  expect_boundary(FunctionSpace(mixed, Family::RT, 1), box, T(2), "RT 1");
  expect_boundary(FunctionSpace(mixed, Family::BDM_points, 2), box, T(2), "BDM_points 2");
  expect_boundary(FunctionSpace(mixed, Family::N1, 1), box, T(2), "N1 1");
  expect_boundary(FunctionSpace(mixed, Family::N1_points, 2), box, T(2), "N1_points 2");
  expect_boundary(FunctionSpace(mixed, Family::RT, 1, broken_space()), box, T(2), "broken RT 1");
  expect_boundary(FunctionSpace(mixed, Family::DG, 1), box, T(2), "DG 1 (no trace)");
  const Mesh<T, 3> hexahedra = coloured(shuffled(half_reversed(hex_grid<T>(2)), 10), T(1));
  const Eigen::Matrix<T, 3, 1> cube(T(2), T(2), T(2));
  expect_boundary(FunctionSpace(hexahedra, Family::Serendipity, 5), cube, T(1), "serendipity 5 (dense blocks)");
  expect_boundary(FunctionSpace(hexahedra, Family::BDM_points, 3), cube, T(1), "BDM_points 3 (dense blocks)");
  expect_boundary(FunctionSpace(hexahedra, Family::N1, 1), cube, T(1), "N1 1 on hexahedra");
  const Mesh<T, 3> tetrahedra = coloured(shuffled(half_reversed(kuhn_cube<T>()), 9), T(1));
  const Eigen::Matrix<T, 3, 1> unit(T(1), T(1), T(1));
  expect_boundary(FunctionSpace(tetrahedra, Family::N2_points, 2), unit, T(1), "N2_points 2 (dense blocks)");
  expect_boundary(FunctionSpace(tetrahedra, Family::RT, 2), unit, T(1), "RT 2 (dense blocks)");
  expect_boundary(FunctionSpace(tetrahedra, Family::Lagrange, 3), unit, T(1), "P3 on tetrahedra");

  // A line: its two ends.
  const Mesh<T, 1> line = wire<T, 1>(3);
  const FunctionSpace p2(line, Family::Lagrange, 2);
  const Vector<T> full = interpolate(p2, smooth<T, 1>);
  Vector<T> u = Vector<T>::Zero(p2.num_dofs());
  interpolate_boundary(p2, smooth<T, 1>, u);
  const std::vector<Index> ends = p2.boundary_dofs();
  ASSERT_EQ(ends.size(), 2u);
  for (Index j = 0; j < p2.num_dofs(); ++j) {
    if (std::find(ends.begin(), ends.end(), j) != ends.end())
      EXPECT_NEAR(u(j), full(j), value_tolerance<T>()) << "DOF " << j;
    else
      EXPECT_EQ(u(j), T(0)) << "DOF " << j;
  }
}

/// H(div) on a bent surface: the DOFs of an edge are the mean of its two cells, the flux through (m_a - m_b) / 2.
TYPED_TEST(SpaceInterpolation, BentSurfaces) {
  using T = TypeParam;
  const Mesh<T, 2, 3> sphere = coloured(shuffled(octahedron<T>(), 5), T(2));  // colour 1 only
  // Every edge of the octahedron lies in a coordinate plane, and (m_a - m_b) / 2 is along the third axis: the radial
  // field x has no flux through it, while each cell alone sees the flux density x . m = 1 / sqrt(6) along the edge.
  const auto radial = [](PointsIn<T, 3> x, MatrixOut<T> values) { values = x; };
  const std::vector<std::pair<Family, int>> edge_only = {{Family::RT, 0}, {Family::BDM, 1}, {Family::BDM_points, 1}};
  for (const auto& [family, order] : edge_only) {
    SCOPED_TRACE(detail::name(family) + std::string(" ") + std::to_string(order));
    const FunctionSpace<T, 2, 3> space(sphere, family, order);
    EXPECT_LE(interpolate(space, radial).cwiseAbs().maxCoeff(), value_tolerance<T>());
    const FunctionSpace<T, 2, 3> broken(sphere, family, order, broken_space());
    EXPECT_GT(interpolate(broken, radial).cwiseAbs().maxCoeff(), T(0.3));
  }
  // Colour 1: the four edges in the plane x0 = 0, each shared by two cells. interpolate_boundary writes the mean too.
  const FunctionSpace<T, 2, 3> rt(sphere, Family::RT, 1);
  const Vector<T> full = interpolate(rt, smooth<T, 3>);
  const std::vector<Index> selected = rt.boundary_dofs({1});
  EXPECT_EQ(selected.size(), 8u);
  const T sentinel = T(7.5);
  Vector<T> u = Vector<T>::Constant(rt.num_dofs(), sentinel);
  interpolate_boundary(rt, smooth<T, 3>, u, {1});
  for (Index j = 0; j < rt.num_dofs(); ++j) {
    if (std::find(selected.begin(), selected.end(), j) != selected.end())
      EXPECT_NEAR(u(j), full(j), value_tolerance<T>() * scale_of(full)) << "DOF " << j;
    else
      EXPECT_EQ(u(j), sentinel) << "DOF " << j;
  }
}

TYPED_TEST(SpaceInterpolation, NodeValues) {
  using T = TypeParam;
  const T tolerance = value_tolerance<T>();
  // P2 on curved P2 triangles: the nodes of the mesh are the points of the DOFs.
  const Mesh<T, 2> curved = shuffled(half_reversed(bent(triangle_grid<T>(2, 2, 2))), 4);
  const FunctionSpace p2(curved, Family::Lagrange, 2);
  const Matrix<T> nodal = node_values(p2, interpolate(p2, smooth<T, 2>));
  ASSERT_EQ(nodal.rows(), 1);
  ASSERT_EQ(nodal.cols(), curved.num_nodes());
  Matrix<T> expected(1, curved.num_nodes());
  smooth<T, 2>(curved.nodes(), expected);
  EXPECT_LE(relative<T>(nodal, expected), tolerance);

  // RT 1 and N1 1 on straight cells: a linear field, continuous, is in both spaces.
  const Mesh<T, 2> mixed = shuffled(half_reversed(mixed_mesh<T>(1)), 3);
  const auto field = [](PointsIn<T, 2> x, MatrixOut<T> f) {
    f.row(0) = ((T(2) * x.row(0) + x.row(1)).array() - T(1)).matrix();
    f.row(1) = ((x.row(0) - T(3) * x.row(1)).array() + T(2)).matrix();
  };
  Matrix<T> expected_field(2, mixed.num_nodes());
  field(mixed.nodes(), expected_field);
  for (const Family family : {Family::RT, Family::N1}) {
    const FunctionSpace space(mixed, family, 1);
    const Matrix<T> values = node_values(space, interpolate(space, field));
    ASSERT_EQ(values.rows(), 2);
    EXPECT_LE(relative<T>(values, expected_field), tolerance) << detail::name(family);
  }

  // DG 0: the mean of the values of the cells around each node.
  const FunctionSpace dg(mixed, Family::DG, 0);
  Vector<T> u(dg.num_dofs());
  for (Index c = 0; c < mixed.num_cells(); ++c) u(dg.cell_dofs(c)[0]) = T(c);
  const Matrix<T> means = node_values(dg, u);
  Vector<T> sum = Vector<T>::Zero(mixed.num_nodes()), count = Vector<T>::Zero(mixed.num_nodes());
  for (Index c = 0; c < mixed.num_cells(); ++c) {
    for (const Index node : mixed.cell_nodes(c)) {
      sum(node) += T(c);
      count(node) += T(1);
    }
  }
  for (Index k = 0; k < mixed.num_nodes(); ++k) EXPECT_NEAR(means(0, k), sum(k) / count(k), tolerance) << "node " << k;

  // A surface: SpaceDim components; P1 at the vertices of the octahedron.
  const Mesh<T, 2, 3> sphere = shuffled(octahedron<T>(), 5);
  const FunctionSpace p1(sphere, Family::Lagrange, 1);
  Matrix<T> at_nodes(1, sphere.num_nodes());
  smooth<T, 3>(sphere.nodes(), at_nodes);
  EXPECT_LE(relative<T>(node_values(p1, interpolate(p1, smooth<T, 3>)), at_nodes), tolerance);
  const FunctionSpace rwg(sphere, Family::RT, 0);
  const Matrix<T> currents = node_values(rwg, Vector<T>::Ones(rwg.num_dofs()));
  EXPECT_EQ(currents.rows(), 3);
  EXPECT_EQ(currents.cols(), sphere.num_nodes());
}

TYPED_TEST(SpaceInterpolation, Callables) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = shuffled(triangle_grid<T>(2, 2), 2);
  const FunctionSpace p1(mesh, Family::Lagrange, 1);
  const Index n = p1.num_dofs();
  const T tolerance = value_tolerance<T>();
  // A plain function; the DOFs of P1 are the values at the vertices.
  const Vector<T> expected = interpolate(p1, plane<T>);
  for (Index v = 0; v < mesh.num_vertices(); ++v) {
    const auto x = mesh.nodes().col(mesh.vertex_node(v));
    EXPECT_NEAR(expected(p1.entity_dofs(0, v).first), T(2) * x(0) - x(1) + T(1), tolerance) << "vertex " << v;
  }
  // A const functor, in place.
  Vector<T> u(n);
  const PlaneFunctor<T> functor;
  interpolate(p1, functor, u);
  EXPECT_LE(relative<T>(u, expected), tolerance);
  // A mutable lambda with its own state (its call operator is not const).
  u.setZero();
  interpolate(
      p1,
      [calls = 0](PointsIn<T, 2> x, MatrixOut<T> f) mutable {
        plane<T>(x, f);
        if (++calls > 1000) f.setZero();  // never: the mesh has fewer cells
      },
      u);
  EXPECT_LE(relative<T>(u, expected), tolerance);
  // One call per cell.
  int calls = 0;
  const auto counting = [&calls](PointsIn<T, 2> x, MatrixOut<T> f) {
    ++calls;
    plane<T>(x, f);
  };
  interpolate(p1, counting, u);
  EXPECT_EQ(calls, mesh.num_cells());
  // A generic lambda, into a segment of a longer vector.
  Vector<T> longer = Vector<T>::Zero(n + 2);
  interpolate(p1, [](const auto& x, auto f) { plane<T>(x, f); }, longer.segment(1, n));
  EXPECT_LE(relative<T>(longer.segment(1, n), expected), tolerance);
  EXPECT_EQ(longer(0), T(0));
  EXPECT_EQ(longer(n + 1), T(0));
  // interpolate_boundary: one call per boundary facet.
  calls = 0;
  u.setZero();
  interpolate_boundary(p1, counting, u);
  EXPECT_EQ(calls, 8);
  for (const Index j : p1.boundary_dofs()) EXPECT_NEAR(u(j), expected(j), tolerance);
}

TYPED_TEST(SpaceInterpolation, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace p1(mesh, Family::Lagrange, 1);
  const auto zero = [](PointsIn<T, 2>, MatrixOut<T> f) { f.setZero(); };
  Vector<T> u = Vector<T>::Zero(3);
  EXPECT_EQ(error_of([&] { interpolate(p1, zero, u); }), "fe: interpolate: u has 3 entries, the space has 4 DOFs");
  EXPECT_EQ(error_of([&] { interpolate_boundary(p1, zero, u); }),
            "fe: interpolate_boundary: u has 3 entries, the space has 4 DOFs");
  EXPECT_EQ(error_of([&] { node_values(p1, u); }), "fe: node_values: u has 3 entries, the space has 4 DOFs");
  EXPECT_EQ(u, Vector<T>::Zero(3));
}

}  // namespace
}  // namespace fe
