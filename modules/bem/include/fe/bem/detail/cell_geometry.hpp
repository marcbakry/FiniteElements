#pragma once
/// \file
/// The cells of an interface as the rules of singular/rules.hpp see them, the balls that classify the pairs of cells,
/// and how two cells touch.

#include <limits>
#include <algorithm>
#include <cmath>
#include <vector>

#include "fe/bem/singular/rules.hpp"
#include "fe/mesh/geometry.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe/reference/quadrature.hpp"

namespace fe::detail {

/// Reference points of a cell for its size and ball: the vertices, the midpoints of the edges and the centroid (m = 2),
/// or a finer lattice (m = 4), D x n.
template <class T, int Dim>
Matrix<T> reference_lattice(Shape shape, int m) {
  std::vector<std::array<T, 2>> points;
  for (int i = 0; i <= m; ++i)
    for (int j = 0; j <= (Dim > 1 ? m : 0); ++j)
      if (shape != Shape::triangle || i + j <= m) points.push_back({T(i) / T(m), T(j) / T(m)});
  Matrix<T> out(Dim, static_cast<Index>(points.size()));
  for (std::size_t k = 0; k < points.size(); ++k)
    for (int a = 0; a < Dim; ++a) out(a, static_cast<Index>(k)) = points[k][static_cast<std::size_t>(a)];
  return out;
}

/// The view of a cell for the rules, in double. Keeps the address of the mesh.
template <class T, int Dim, int SpaceDim>
singular::GeoView cell_view(const Mesh<T, Dim, SpaceDim>& mesh, Index cell) {
  using singular::MatX;
  using singular::VecX;
  singular::GeoView g;
  g.shape = mesh.cell_shape(cell);
  g.D = Dim;
  g.N = SpaceDim;
  g.single = std::is_same_v<T, float>;
  const Mesh<T, Dim, SpaceDim>* m = &mesh;
  if (mesh.cell_orders(cell)[0] == 1 && (g.shape == Shape::line || g.shape == Shape::triangle)) {
    // An affine cell: F(u) = x0 + J u, from its vertices; the differences are exact.
    const Span<Index> nodes = mesh.cell_nodes(cell);
    const Eigen::Matrix<double, SpaceDim, 1> x0 = mesh.nodes().col(nodes[0]).template cast<double>();
    Eigen::Matrix<double, SpaceDim, Dim> J;
    for (int j = 0; j < Dim; ++j) J.col(j) = mesh.nodes().col(nodes[j + 1]).template cast<double>() - x0;
    Eigen::Matrix<double, 1, SpaceDim * Dim> flat;
    for (int j = 0; j < Dim; ++j) flat.segment(SpaceDim * j, SpaceDim) = J.col(j).transpose();
    g.affine = true;
    g.eval = [x0, J, flat](const MatX& u, MatX& y, MatX& dF) {
      y = (u * J.transpose()).rowwise() + x0.transpose();
      dF = flat.replicate(u.rows(), 1);
    };
    g.diff = [J](const VecX&, const MatX& du, MatX& dy) { dy = du * J.transpose(); };
    double h = 0;
    for (int i = 0; i <= Dim; ++i)
      for (int j = i + 1; j <= Dim; ++j)
        h = std::max(h, (mesh.nodes().col(nodes[i]) - mesh.nodes().col(nodes[j])).template cast<double>().norm());
    g.size = [h]() { return h; };
    Eigen::Matrix<double, SpaceDim, 1> centre = x0;
    for (int j = 0; j < Dim; ++j) centre += J.col(j) / double(Dim + 1);
    double radius = 0;
    for (int i = 0; i <= Dim; ++i)
      radius = std::max(radius, (mesh.nodes().col(nodes[i]).template cast<double>() - centre).norm());
    g.ball = [centre, radius](VecX& c, double& r) {
      c = centre;
      r = radius;
    };
    return g;
  }
  // The degree of F along a segment in any direction: the sum of the orders on a quadrangle.
  const Orders orders = mesh.cell_orders(cell);
  g.order = g.shape == Shape::quadrangle ? orders[0] + orders[1] : orders[0];
  g.eval = [m, cell](const MatX& u, MatX& y, MatX& dF) {
    // Reused buffers: the evaluations come in many small batches.
    thread_local Matrix<T> xi, x;
    thread_local std::vector<Jacobian<T, SpaceDim, Dim>> J;
    const Index q = u.rows();
    xi = u.transpose().template cast<T>();
    x.resize(SpaceDim, q);
    m->map(cell, xi, x);
    m->jacobians(cell, xi, J);
    y = x.transpose().template cast<double>();
    dF.resize(q, SpaceDim * Dim);
    for (Index k = 0; k < q; ++k)
      for (int j = 0; j < Dim; ++j)
        for (int i = 0; i < SpaceDim; ++i) dF(k, i + SpaceDim * j) = double(J[static_cast<std::size_t>(k)](i, j));
  };
  // F(u0 + du) - F(u0) without cancellation: the integral of DF du along the segment, a polynomial of degree order - 1,
  // by a Gauss rule of ceil(order / 2) points, exact; the plain difference for the long offsets.
  const int points = std::max(1, (g.order + 1) / 2);
  g.diff = [g, points](const VecX& u0, const MatX& du, MatX& dy) {
    const QuadratureRule<double, 1>& gl = quadrature<double, 1>(Shape::line, 2 * points - 1);
    const int m = gl.size();
    const Index q = du.rows();
    dy.resize(q, SpaceDim);
    MatX s(m * q + 1, Dim), y, dF;
    for (Index k = 0; k < q; ++k)
      for (int t = 0; t < m; ++t) s.row(m * k + t) = (u0 + gl.points()(0, t) * du.row(k).transpose()).transpose();
    s.row(m * q) = u0.transpose();
    g.eval(s, y, dF);
    for (Index k = 0; k < q; ++k) {
      if (du.row(k).norm() >= 0.25) {  // far from u0: no cancellation to fear
        MatX end, endJ;
        g.eval(MatX(u0.transpose() + du.row(k)), end, endJ);
        dy.row(k) = end.row(0) - y.row(m * q);
        continue;
      }
      VecX acc = VecX::Zero(SpaceDim);
      for (int t = 0; t < m; ++t)
        for (int j = 0; j < Dim; ++j)
          for (int i = 0; i < SpaceDim; ++i) acc(i) += gl.weights()(t) * dF(m * k + t, i + SpaceDim * j) * du(k, j);
      dy.row(k) = acc.transpose();
    }
  };
  g.size = [g]() {
    const Matrix<T> P = reference_lattice<T, Dim>(g.shape, 2);
    const MatX Y = g.y_at(P.transpose().template cast<double>());
    double h = 0;
    for (Index i = 0; i < Y.rows(); ++i)
      for (Index j = i + 1; j < Y.rows(); ++j) h = std::max(h, (Y.row(i) - Y.row(j)).norm());
    return h;
  };
  g.ball = [g](VecX& centre, double& radius) {
    const Matrix<T> P = reference_lattice<T, Dim>(g.shape, 4);
    const MatX Y = g.y_at(P.transpose().template cast<double>());
    centre = Y.colwise().mean().transpose();
    double r = 0, h = 0;
    for (Index i = 0; i < Y.rows(); ++i) {
      r = std::max(r, (Y.row(i).transpose() - centre).norm());
      h = std::max(h, (Y.row(i) - Y.row(0)).norm());
    }
    radius = r + 0.05 * h;
  };
  return g;
}

/// The balls of the cells of a mesh, to classify the pairs: centres (SpaceDim x n), radii and diameters.
template <class T, int SpaceDim>
struct CellBalls {
  PointMatrix<T, SpaceDim> centre;
  Vector<T> radius, diameter;
};

/// From the images of a lattice of each cell (4 intervals per edge), the radius enlarged by 5 % of the diameter for the
/// curvature between them, as singint does.
template <class T, int Dim, int SpaceDim>
CellBalls<T, SpaceDim> cell_balls(const Mesh<T, Dim, SpaceDim>& mesh) {
  CellBalls<T, SpaceDim> balls;
  const Index n = mesh.num_cells();
  balls.centre.resize(SpaceDim, n);
  balls.radius.resize(n);
  balls.diameter.resize(n);
  Matrix<T> lattice[2];
  for (Index c = 0; c < n; ++c) {
    const Shape shape = mesh.cell_shape(c);
    Matrix<T>& P = lattice[shape == Shape::quadrangle ? 1 : 0];
    if (P.size() == 0) P = reference_lattice<T, Dim>(shape, 4);
    const Matrix<T> Y = mesh.map(c, P);
    const Eigen::Matrix<T, SpaceDim, 1> centre = Y.rowwise().mean();
    T r = 0, h = 0;
    for (Index i = 0; i < Y.cols(); ++i) {
      r = std::max(r, (Y.col(i) - centre).norm());
      for (Index j = i + 1; j < Y.cols(); ++j) h = std::max(h, (Y.col(i) - Y.col(j)).norm());
    }
    balls.centre.col(c) = centre;
    balls.radius(c) = r + T(0.05) * h;
    balls.diameter(c) = h;
  }
  return balls;
}

/// How two cells of the same mesh touch, from their vertices.
template <class T, int Dim, int SpaceDim>
singular::Contact topological_contact(const Mesh<T, Dim, SpaceDim>& mesh, Index a, Index b) {
  singular::Contact contact;
  contact.same_element = a == b;
  if (a == b) return contact;
  const Span<Index> va = mesh.cell_entities(a, 0), vb = mesh.cell_entities(b, 0);
  for (Index i = 0; i < va.size(); ++i)
    for (Index j = 0; j < vb.size(); ++j)
      if (va[i] == vb[j]) contact.shared_vertices.emplace_back(static_cast<int>(i), static_cast<int>(j));
  return contact;
}

/// Two points of different meshes closer than this times the size of their cells are the same point: sqrt(epsilon).
template <class T>
T contact_tolerance() {
  return std::sqrt(std::numeric_limits<T>::epsilon());
}

/// How two cells of different meshes touch: their vertices that are the same points (contact_tolerance), `diameter`
/// being the larger diameter of the two cells.
template <class T, int Dim, int SpaceDim>
singular::Contact geometric_contact(const Mesh<T, Dim, SpaceDim>& ma, Index a, const Mesh<T, Dim, SpaceDim>& mb,
                                    Index b, T diameter) {
  singular::Contact contact;
  const Span<Index> va = ma.cell_entities(a, 0), vb = mb.cell_entities(b, 0);
  const T tolerance = contact_tolerance<T>() * diameter;
  for (Index i = 0; i < va.size(); ++i)
    for (Index j = 0; j < vb.size(); ++j)
      if ((ma.nodes().col(ma.vertex_node(va[i])) - mb.nodes().col(mb.vertex_node(vb[j]))).norm() <= tolerance)
        contact.shared_vertices.emplace_back(static_cast<int>(i), static_cast<int>(j));
  return contact;
}

}  // namespace fe::detail
