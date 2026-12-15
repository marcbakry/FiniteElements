#pragma once
/// \file
/// Helpers of the tests of module bem: flat and curved meshes of lines and surfaces (squares, segments, spheres and
/// circles of any order), and the interpolation of a function on a space.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <complex>
#include <map>
#include <tuple>
#include <vector>

#include "fe/bem/bem.hpp"
#include "fe/elements/scalar_element.hpp"
#include "fe_test_helpers.hpp"

namespace fe::test {

constexpr double pi = 3.14159265358979323846;

template <class S>
using RealOf = typename Eigen::NumTraits<S>::Real;

/// Nodes deduplicated by their coordinates, rounded to 1e-9 of the size of the mesh.
template <class T, int SpaceDim>
class NodeSet {
 public:
  Index add(const Eigen::Matrix<T, SpaceDim, 1>& x) {
    std::array<long long, 3> key{0, 0, 0};
    for (int a = 0; a < SpaceDim; ++a) key[static_cast<std::size_t>(a)] = std::llround(double(x(a)) * 1e9);
    const auto it = index_.find(key);
    if (it != index_.end()) return it->second;
    const Index n = static_cast<Index>(nodes_.size());
    index_.emplace(key, n);
    nodes_.push_back(x);
    return n;
  }
  PointMatrix<T, SpaceDim> nodes() const {
    PointMatrix<T, SpaceDim> m(SpaceDim, static_cast<Index>(nodes_.size()));
    for (std::size_t k = 0; k < nodes_.size(); ++k) m.col(static_cast<Index>(k)) = nodes_[k];
    return m;
  }

 private:
  std::map<std::array<long long, 3>, Index> index_;
  std::vector<Eigen::Matrix<T, SpaceDim, 1>> nodes_;
};

/// A mesh of triangles of order `order` from flat triangles (vertices a, b, c) and a map of their points onto the
/// surface (the identity for flat meshes, the projection onto a sphere).
template <class T, class Map>
Mesh<T, 2, 3> triangle_mesh(const std::vector<std::array<Eigen::Vector3d, 3>>& flat, int order, Map&& onto) {
  const ScalarElement<T, 2> element(ElementKey{Family::Lagrange, Shape::triangle, order, {}});
  const PointMatrix<T, 2> ref = element.dof_points();
  NodeSet<T, 3> nodes;
  IndexMatrix cells(ref.cols(), static_cast<Index>(flat.size()));
  for (std::size_t c = 0; c < flat.size(); ++c)
    for (Index k = 0; k < ref.cols(); ++k) {
      const double s = double(ref(0, k)), t = double(ref(1, k));
      const Eigen::Vector3d x = flat[c][0] + s * (flat[c][1] - flat[c][0]) + t * (flat[c][2] - flat[c][0]);
      cells(k, static_cast<Index>(c)) = nodes.add(onto(x).template cast<T>());
    }
  Mesh<T, 2, 3> mesh(nodes.nodes());
  mesh.add_cells(ElementKey{Family::Lagrange, Shape::triangle, order, {}}, cells);
  return mesh;
}

/// The unit square [0, 1]^2 in the plane z = 0, cut into n x n squares, each cut into two triangles; normals +z.
template <class T>
Mesh<T, 2, 3> unit_square(int n) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      const Eigen::Vector3d a(double(i) / n, double(j) / n, 0), b(double(i + 1) / n, double(j) / n, 0),
          c(double(i + 1) / n, double(j + 1) / n, 0), d(double(i) / n, double(j + 1) / n, 0);
      flat.push_back({a, b, c});
      flat.push_back({a, c, d});
    }
  return triangle_mesh<T>(flat, 1, [](const Eigen::Vector3d& x) { return x; });
}

/// The unit square cut into n x n quadrangles of order 1, normals +z.
template <class T>
Mesh<T, 2, 3> unit_square_quads(int n) {
  PointMatrix<T, 3> nodes(3, (n + 1) * (n + 1));
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) nodes.col(j * (n + 1) + i) = Eigen::Matrix<T, 3, 1>(T(i) / T(n), T(j) / T(n), T(0));
  IndexMatrix cells(4, n * n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const Index a = j * (n + 1) + i;
      cells.col(j * n + i) << a, a + 1, a + n + 2, a + n + 1;
    }
  Mesh<T, 2, 3> mesh(std::move(nodes));
  mesh.add_cells(ElementKey{Family::Lagrange, Shape::quadrangle, 1, {}}, cells);
  return mesh;
}

/// The sphere of radius `radius`: the octahedron refined `levels` times, its triangles of order `order` with every node
/// on the sphere; normals outwards.
template <class T>
Mesh<T, 2, 3> sphere(int levels, int order, double radius = 1) {
  std::vector<std::array<Eigen::Vector3d, 3>> flat;
  for (int sx = 0; sx < 2; ++sx)
    for (int sy = 0; sy < 2; ++sy)
      for (int sz = 0; sz < 2; ++sz) {
        Eigen::Vector3d a = Eigen::Vector3d::Zero(), b = a, c = a;
        a(0) = sx ? -1 : 1, b(1) = sy ? -1 : 1, c(2) = sz ? -1 : 1;
        if ((sx + sy + sz) % 2 == 1) std::swap(b, c);
        flat.push_back({a, b, c});
      }
  for (int level = 0; level < levels; ++level) {
    std::vector<std::array<Eigen::Vector3d, 3>> finer;
    for (const auto& t : flat) {
      const Eigen::Vector3d ab = (t[0] + t[1]).normalized(), bc = (t[1] + t[2]).normalized(),
                            ca = (t[2] + t[0]).normalized();
      finer.push_back({t[0], ab, ca});
      finer.push_back({ab, t[1], bc});
      finer.push_back({ca, bc, t[2]});
      finer.push_back({ab, bc, ca});
    }
    flat = finer;
  }
  return triangle_mesh<T>(flat, order, [radius](const Eigen::Vector3d& x) { return Eigen::Vector3d(radius * x.normalized()); });
}

/// A polygonal line of `cells` lines of order `order`, the images of [0, 1] by curve(t), traversed with t.
template <class T, class Curve>
Mesh<T, 1, 2> curve_mesh(int cells, int order, bool closed, Curve&& curve) {
  const ScalarElement<T, 1> element(ElementKey{Family::Lagrange, Shape::line, order, {}});
  const PointMatrix<T, 1> ref = element.dof_points();
  NodeSet<T, 2> nodes;
  IndexMatrix cell_nodes(ref.cols(), cells);
  for (int c = 0; c < cells; ++c)
    for (Index k = 0; k < ref.cols(); ++k) {
      double t = (c + double(ref(0, k))) / cells;
      if (closed && t >= 1 - 1e-14) t = 0;  // the same node at both ends
      cell_nodes(k, c) = nodes.add(curve(t).template cast<T>());
    }
  Mesh<T, 1, 2> mesh(nodes.nodes());
  mesh.add_cells(ElementKey{Family::Lagrange, Shape::line, order, {}}, cell_nodes);
  return mesh;
}

/// The circle of radius `radius`, counterclockwise (normals outwards), lines of order `order` parametrized by the angle.
template <class T>
Mesh<T, 1, 2> circle(int cells, int order, double radius = 1) {
  return curve_mesh<T>(cells, order, true, [radius](double t) {
    return Eigen::Vector2d(radius * std::cos(2 * pi * t), radius * std::sin(2 * pi * t));
  });
}

/// The segment [0, 1] x {0} cut into `cells` lines.
template <class T>
Mesh<T, 1, 2> unit_segment(int cells) {
  return curve_mesh<T>(cells, 1, false, [](double t) { return Eigen::Vector2d(t, 0); });
}

/// The coefficients of the interpolant of f(x) on a Lagrange space (the values at its DOF points).
template <class T, int Dim, int SpaceDim, class F>
Vector<T> interpolate(const FunctionSpace<T, Dim, SpaceDim>& space, F&& f) {
  const PointMatrix<T, SpaceDim> x = space.dof_points();
  Vector<T> u(x.cols());
  for (Index k = 0; k < x.cols(); ++k) u(k) = T(f(Eigen::Matrix<T, SpaceDim, 1>(x.col(k))));
  return u;
}

}  // namespace fe::test
