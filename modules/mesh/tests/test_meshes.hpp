#pragma once
/// \file
/// Meshes shared by the tests of the mesh module.

#include <array>
#include <cmath>
#include <utility>
#include <vector>

#include "fe/mesh/mesh.hpp"

namespace fe::test {

/// Converts a view to a vector, for comparisons.
template <class V>
std::vector<V> to_vector(Span<V> span) {
  return std::vector<V>(span.begin(), span.end());
}

/// Grid of nx x ny quadrangles of order p on [0, nx] x [0, ny]. The nodes form the lattice of step 1/p (node a + m b
/// at (a, b) / p, with m = p nx + 1); the nodes of each cell follow the DOF order of the Lagrange element of module 1.
/// Cell i + nx j is the square [i, i + 1] x [j, j + 1].
template <class T>
Mesh<T, 2> quad_grid(int nx, int ny, int p = 1) {
  const int mx = p * nx + 1;
  const int my = p * ny + 1;
  PointMatrix<T, 2> nodes(2, mx * my);
  for (int b = 0; b < my; ++b)
    for (int a = 0; a < mx; ++a) nodes.col(a + mx * b) << T(a) / T(p), T(b) / T(p);
  Mesh<T, 2> mesh(std::move(nodes));
  const ScalarElement<T, 2> element(Family::Lagrange, Shape::quadrangle, p);
  const PointMatrix<T, 2>& xi = element.dof_points();
  IndexMatrix cells(element.size(), nx * ny);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      for (int k = 0; k < element.size(); ++k) {
        const long a = p * i + std::lround(p * xi(0, k));
        const long b = p * j + std::lround(p * xi(1, k));
        cells(k, i + nx * j) = a + mx * b;
      }
  mesh.add_cells({Family::Lagrange, Shape::quadrangle, p, {}}, cells);
  return mesh;
}

/// The grid of quad_grid with each square split into two triangles along its diagonal from (i, j) to (i + 1, j + 1):
/// cell 2 (i + nx j) is the lower triangle (i, j), (i + 1, j), (i + 1, j + 1), the next one the upper triangle
/// (i, j), (i + 1, j + 1), (i, j + 1); both are counterclockwise.
template <class T>
Mesh<T, 2> triangle_grid(int nx, int ny, int p = 1) {
  const int mx = p * nx + 1;
  const int my = p * ny + 1;
  PointMatrix<T, 2> nodes(2, mx * my);
  for (int b = 0; b < my; ++b)
    for (int a = 0; a < mx; ++a) nodes.col(a + mx * b) << T(a) / T(p), T(b) / T(p);
  Mesh<T, 2> mesh(std::move(nodes));
  const ScalarElement<T, 2> element(Family::Lagrange, Shape::triangle, p);
  const PointMatrix<T, 2>& xi = element.dof_points();
  IndexMatrix cells(element.size(), 2 * nx * ny);
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i)
      for (int k = 0; k < element.size(); ++k) {
        const long s = std::lround(p * xi(0, k));
        const long t = std::lround(p * xi(1, k));
        // Lower: x = (i, j) + xi (1, 0) + eta (1, 1). Upper: x = (i, j) + xi (1, 1) + eta (0, 1).
        cells(k, 2 * (i + nx * j)) = (p * i + s + t) + mx * (p * j + t);
        cells(k, 2 * (i + nx * j) + 1) = (p * i + s) + mx * (p * j + s + t);
      }
  mesh.add_cells({Family::Lagrange, Shape::triangle, p, {}}, cells);
  return mesh;
}

/// Grid of n x n x n hexahedra of order p on [0, n]^3, built like quad_grid.
template <class T>
Mesh<T, 3> hex_grid(int n, int p = 1) {
  const int m = p * n + 1;
  PointMatrix<T, 3> nodes(3, m * m * m);
  for (int c = 0; c < m; ++c)
    for (int b = 0; b < m; ++b)
      for (int a = 0; a < m; ++a) nodes.col(a + m * (b + m * c)) << T(a) / T(p), T(b) / T(p), T(c) / T(p);
  Mesh<T, 3> mesh(std::move(nodes));
  const ScalarElement<T, 3> element(Family::Lagrange, Shape::hexahedron, p);
  const PointMatrix<T, 3>& xi = element.dof_points();
  IndexMatrix cells(element.size(), n * n * n);
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i)
        for (int l = 0; l < element.size(); ++l) {
          const long a = p * i + std::lround(p * xi(0, l));
          const long b = p * j + std::lround(p * xi(1, l));
          const long c = p * k + std::lround(p * xi(2, l));
          cells(l, i + n * (j + n * k)) = a + m * (b + m * c);
        }
  mesh.add_cells({Family::Lagrange, Shape::hexahedron, p, {}}, cells);
  return mesh;
}

/// Unit cube split into 6 tetrahedra of order 1 around its diagonal (Kuhn): node x + 2 y + 4 z at (x, y, z), and
/// one tetrahedron per order of the axes, along the path (0,0,0) -> ... -> (1,1,1).
template <class T>
Mesh<T, 3> kuhn_cube() {
  PointMatrix<T, 3> nodes(3, 8);
  for (int v = 0; v < 8; ++v) nodes.col(v) << T(v & 1), T((v >> 1) & 1), T((v >> 2) & 1);
  Mesh<T, 3> mesh(std::move(nodes));
  const std::array<std::array<int, 3>, 6> orders{{{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}}};
  IndexMatrix cells(4, 6);
  for (int t = 0; t < 6; ++t) {
    const auto& axes = orders[static_cast<std::size_t>(t)];
    cells(0, t) = 0;
    cells(1, t) = Index(1) << axes[0];
    cells(2, t) = (Index(1) << axes[0]) | (Index(1) << axes[1]);
    cells(3, t) = 7;
  }
  mesh.add_cells({Family::Lagrange, Shape::tetrahedron, 1, {}}, cells);
  return mesh;
}

/// Moves every node by x -> x + 0.1 (y^2, z^2, x^2) (as many components as SpaceDim), so that the high-order nodes are
/// not where straight cells would put them.
template <class T, int Dim, int SpaceDim>
void bend(Mesh<T, Dim, SpaceDim>& mesh) {
  for (Index k = 0; k < mesh.num_nodes(); ++k) {
    const Eigen::Matrix<T, SpaceDim, 1> y = mesh.nodes().col(k);
    for (int a = 0; a < SpaceDim; ++a) mesh.nodes()(a, k) = y(a) + T(0.1) * y((a + 1) % SpaceDim) * y((a + 1) % SpaceDim);
  }
}

/// One cell of a kind, its nodes at the DOF points of its element, bent (see bend).
template <class T, int Dim>
Mesh<T, Dim> one_cell(const ElementKey& key) {
  const ScalarElement<T, Dim> element(key);
  Mesh<T, Dim> mesh(element.dof_points());
  IndexMatrix cells(element.size(), 1);
  for (int k = 0; k < element.size(); ++k) cells(k, 0) = k;
  mesh.add_cells(key, cells);
  bend(mesh);
  return mesh;
}

/// The same mesh in a space of higher dimension (the new coordinates are 0), with the colours of its cells.
template <int NewSpaceDim, class T, int Dim, int SpaceDim>
Mesh<T, Dim, NewSpaceDim> lift(const Mesh<T, Dim, SpaceDim>& mesh) {
  PointMatrix<T, NewSpaceDim> nodes = PointMatrix<T, NewSpaceDim>::Zero(NewSpaceDim, mesh.num_nodes());
  nodes.template topRows<SpaceDim>() = mesh.nodes();
  Mesh<T, Dim, NewSpaceDim> out(std::move(nodes));
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> cell_nodes = mesh.cell_nodes(c);
    IndexMatrix cell(cell_nodes.size(), 1);
    for (Index k = 0; k < cell_nodes.size(); ++k) cell(k, 0) = cell_nodes[k];
    out.add_cells(mesh.cell_key(c), cell, {mesh.colors(Dim)[static_cast<std::size_t>(c)]});
  }
  return out;
}

/// Surface of the octahedron |x| + |y| + |z| = 1: nodes +x, -x, +y, -y, +z, -z and 8 triangles of order 1, all
/// oriented outwards.
template <class T>
Mesh<T, 2, 3> octahedron() {
  PointMatrix<T, 3> nodes = PointMatrix<T, 3>::Zero(3, 6);
  for (int axis = 0; axis < 3; ++axis) {
    nodes(axis, 2 * axis) = T(1);
    nodes(axis, 2 * axis + 1) = T(-1);
  }
  Mesh<T, 2, 3> mesh(std::move(nodes));
  IndexMatrix cells(3, 8);
  int t = 0;
  for (int sx = 0; sx < 2; ++sx)
    for (int sy = 0; sy < 2; ++sy)
      for (int sz = 0; sz < 2; ++sz, ++t) {
        Index a = sx, b = 2 + sy, c = 4 + sz;
        if ((sx + sy + sz) % 2 == 1) std::swap(b, c);  // an odd number of negative directions reverses the order
        cells(0, t) = a;
        cells(1, t) = b;
        cells(2, t) = c;
      }
  mesh.add_cells({Family::Lagrange, Shape::triangle, 1, {}}, cells);
  return mesh;
}

}  // namespace fe::test
