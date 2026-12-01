#pragma once
/// \file
/// Internal: member functions of fe::Mesh (included by fe/mesh/mesh.hpp).

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>

#include "fe/reference/detail/topology.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/reference/warning.hpp"

namespace fe {

// --- construction ---

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::add_cells(const ElementKey& key, const Eigen::Ref<const IndexMatrix>& cells,
                                       const std::vector<int>& colors) {
  const ElementKey normalized = normalize(key);
  if (!detail::is_h1(normalized.family))
    detail::invalid_argument(std::string("Mesh::add_cells: the geometry of a cell is a Lagrange or serendipity element, "
                                         "not ") +
                             detail::name(normalized.family));
  if (fe::dimension(normalized.shape) != Dim)
    detail::invalid_argument(std::string("Mesh::add_cells: a ") + detail::name(normalized.shape) +
                             " is not a cell of dimension " + std::to_string(Dim));

  const int existing = connectivity_.find_kind(normalized);
  std::shared_ptr<const ScalarElement<T, Dim>> element;
  detail::CellKind new_kind{normalized, 0, {}};
  if (existing < 0) {
    element = std::make_shared<const ScalarElement<T, Dim>>(normalized);
    new_kind.num_nodes = element->size();
    for (int v = 0; v < fe::num_vertices(normalized.shape); ++v) new_kind.vertex_nodes.push_back(element->entity_dofs(0, v)[0]);
  }
  const detail::CellKind& kind = existing >= 0 ? connectivity_.kind(existing) : new_kind;
  connectivity_.check_cells(kind, cells.data(), cells.rows(), cells.cols(), cells.outerStride(), colors);
  if (cells.cols() == 0) return;
  if (element) elements_.push_back(std::move(element));
  connectivity_.add_cells(kind, cells.data(), cells.cols(), cells.outerStride(), colors);
}

// --- sizes and nodes ---

template <class T, int Dim, int SpaceDim>
Index Mesh<T, Dim, SpaceDim>::num_entities(int dim) const {
  check_dim(dim, "Mesh::num_entities");
  return dim == Dim ? num_cells() : connectivity_.topology().num_entities(dim);
}

template <class T, int Dim, int SpaceDim>
Eigen::AlignedBox<T, SpaceDim> Mesh<T, Dim, SpaceDim>::bounding_box() const {
  Eigen::AlignedBox<T, SpaceDim> box;
  box.setEmpty();
  for (Eigen::Index j = 0; j < nodes_.cols(); ++j) box.extend(nodes_.col(j));
  return box;
}

template <class T, int Dim, int SpaceDim>
std::vector<Index> Mesh<T, Dim, SpaceDim>::remove_unused_nodes() {
  const auto n = static_cast<Index>(nodes_.cols());
  std::vector<char> used(static_cast<std::size_t>(n), 0);
  for (Index c = 0; c < num_cells(); ++c)
    for (Index node : connectivity_.cell_nodes(c)) used[static_cast<std::size_t>(node)] = 1;
  std::vector<Index> new_number(static_cast<std::size_t>(n), -1);
  std::vector<Index> old_number;
  for (Index i = 0; i < n; ++i)
    if (used[static_cast<std::size_t>(i)]) {
      new_number[static_cast<std::size_t>(i)] = static_cast<Index>(old_number.size());
      old_number.push_back(i);
    }
  const auto count = static_cast<Index>(old_number.size());
  for (Index j = 0; j < count; ++j)
    if (old_number[static_cast<std::size_t>(j)] != j) nodes_.col(j) = nodes_.col(old_number[static_cast<std::size_t>(j)]);
  nodes_.conservativeResize(Eigen::NoChange, count);
  connectivity_.renumber_nodes(new_number, count);
  return old_number;
}

// --- topology ---

template <class T, int Dim, int SpaceDim>
Span<Index> Mesh<T, Dim, SpaceDim>::cell_entities(Index cell, int dim) const {
  check_dim(dim, "Mesh::cell_entities");
  connectivity_.check_cell(cell, "Mesh::cell_entities");
  const detail::Topology& t = connectivity_.topology();
  const auto d = static_cast<std::size_t>(dim);
  const Index first = t.cell_offsets[d][static_cast<std::size_t>(cell)];
  return Span<Index>(t.cell_entities[d].data() + first, t.cell_offsets[d][static_cast<std::size_t>(cell) + 1] - first);
}

template <class T, int Dim, int SpaceDim>
Span<std::uint8_t> Mesh<T, Dim, SpaceDim>::cell_entity_orientations(Index cell, int dim) const {
  check_dim(dim, "Mesh::cell_entity_orientations");
  connectivity_.check_cell(cell, "Mesh::cell_entity_orientations");
  const detail::Topology& t = connectivity_.topology();
  const auto d = static_cast<std::size_t>(dim);
  const Index first = t.cell_offsets[d][static_cast<std::size_t>(cell)];
  return Span<std::uint8_t>(t.cell_orientations[d].data() + first,
                            t.cell_offsets[d][static_cast<std::size_t>(cell) + 1] - first);
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::check_entity(int dim, Index e, const char* where) const {
  check_dim(dim, where);
  const Index count = num_entities(dim);
  if (e < 0 || e >= count)
    detail::invalid_argument(std::string(where) + ": entity " + std::to_string(e) + " of dimension " +
                             std::to_string(dim) + " does not exist (" + std::to_string(count) + " entities)");
}

template <class T, int Dim, int SpaceDim>
Span<Index> Mesh<T, Dim, SpaceDim>::entity_vertices(int dim, Index e) const {
  check_entity(dim, e, "Mesh::entity_vertices");
  const detail::Topology& t = connectivity_.topology();
  const auto d = static_cast<std::size_t>(dim);
  const Index first = t.entity_offsets[d][static_cast<std::size_t>(e)];
  return Span<Index>(t.entity_vertices[d].data() + first, t.entity_offsets[d][static_cast<std::size_t>(e) + 1] - first);
}

template <class T, int Dim, int SpaceDim>
Span<CellEntity> Mesh<T, Dim, SpaceDim>::entity_cells(int dim, Index e) const {
  check_entity(dim, e, "Mesh::entity_cells");
  const detail::Topology& t = connectivity_.topology();
  const auto d = static_cast<std::size_t>(dim);
  const Index first = t.cell_list_offsets[d][static_cast<std::size_t>(e)];
  return Span<CellEntity>(t.entity_cells[d].data() + first,
                          t.cell_list_offsets[d][static_cast<std::size_t>(e) + 1] - first);
}

template <class T, int Dim, int SpaceDim>
Index Mesh<T, Dim, SpaceDim>::vertex_node(Index v) const {
  const detail::Topology& t = connectivity_.topology();
  const auto count = static_cast<Index>(t.vertex_nodes.size());
  if (v < 0 || v >= count)
    detail::invalid_argument("Mesh::vertex_node: vertex " + std::to_string(v) + " does not exist (" +
                             std::to_string(count) + " vertices)");
  return t.vertex_nodes[static_cast<std::size_t>(v)];
}

template <class T, int Dim, int SpaceDim>
Span<CellEntity> Mesh<T, Dim, SpaceDim>::neighbours(Index cell, int facet) const {
  if constexpr (Dim == 0) {
    (void)cell;
    (void)facet;
    detail::invalid_argument("Mesh::neighbours: the cells of a mesh of points have no facets");
  } else {
    connectivity_.check_cell(cell, "Mesh::neighbours");
    const detail::Topology& t = connectivity_.topology();
    const auto d = static_cast<std::size_t>(Dim - 1);
    const Index first = t.cell_offsets[d][static_cast<std::size_t>(cell)];
    const Index count = t.cell_offsets[d][static_cast<std::size_t>(cell) + 1] - first;
    if (facet < 0 || facet >= count)
      detail::invalid_argument("Mesh::neighbours: cell " + std::to_string(cell) + " has no facet " + std::to_string(facet) +
                               " (" + std::to_string(count) + " facets)");
    const auto slot = static_cast<std::size_t>(first + facet);
    const Index begin = t.neighbour_offsets[slot];
    return Span<CellEntity>(t.neighbours.data() + begin, t.neighbour_offsets[slot + 1] - begin);
  }
}

// --- geometry ---

template <class T, int Dim, int SpaceDim>
Eigen::Map<PointMatrix<T, SpaceDim>> Mesh<T, Dim, SpaceDim>::gather(Index cell, std::vector<T>& buffer) const {
  const Span<Index> nodes = connectivity_.cell_nodes(cell);
  T* data = detail::GeometryScratch<T>::take(buffer, SpaceDim * nodes.size());
  Eigen::Map<PointMatrix<T, SpaceDim>> X(data, SpaceDim, nodes.size());
  for (Index k = 0; k < nodes.size(); ++k) X.col(k) = nodes_.col(nodes[k]);
  return X;
}

template <class T, int Dim, int SpaceDim>
typename Mesh<T, Dim, SpaceDim>::Point Mesh<T, Dim, SpaceDim>::vertex(Index cell, int v) const {
  const detail::CellKind& kind = connectivity_.kind(connectivity_.cell_kind(cell));
  return nodes_.col(connectivity_.cell_nodes(cell)[kind.vertex_nodes[static_cast<std::size_t>(v)]]);
}

template <class T, int Dim, int SpaceDim>
template <class Derived>
void Mesh<T, Dim, SpaceDim>::write_jacobians(const Eigen::Map<PointMatrix<T, SpaceDim>>& X,
                                             const Eigen::MatrixBase<Derived>& gradients, std::vector<CellJacobian>& J) {
  static_assert(sizeof(CellJacobian) == sizeof(T) * SpaceDim * Dim, "the Jacobians must be stored contiguously");
  if (J.empty()) return;
  Eigen::Map<PointMatrix<T, SpaceDim>> all(J.front().data(), SpaceDim, Dim * static_cast<Eigen::Index>(J.size()));
  all.noalias() = X * gradients;
}

template <class T, int Dim, int SpaceDim>
template <class Derived>
void Mesh<T, Dim, SpaceDim>::write_normals(const Eigen::Map<PointMatrix<T, SpaceDim>>& X,
                                           const Eigen::MatrixBase<Derived>& gradients, MatrixOut<T>& n) {
  for (Eigen::Index q = 0; q < n.cols(); ++q) {
    const CellJacobian J = X * gradients.middleCols(Dim * q, Dim);
    Point normal;
    if constexpr (SpaceDim == 3)
      normal = J.col(0).cross(J.col(1));
    else
      normal << J(1, 0), -J(0, 0);
    n.col(q) = normal.normalized();
  }
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::map(Index cell, PointsIn<T, Dim> xi, MatrixOut<T> x) const {
  connectivity_.check_cell(cell, "Mesh::map");
  FE_ASSERT(x.rows() == SpaceDim && x.cols() == xi.cols());
  detail::GeometryScratch<T>& scratch = detail::geometry_scratch<T>();
  const auto X = gather(cell, scratch.coordinates);
  const ScalarElement<T, Dim>& element = element_of(cell);
  Eigen::Map<Matrix<T>> values(detail::GeometryScratch<T>::take(scratch.values, element.size() * xi.cols()),
                               element.size(), xi.cols());
  element.bf(xi, values);
  x.noalias() = X * values;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::map(Index cell, const QuadratureRule<T, Dim>& rule, MatrixOut<T> x) const {
  connectivity_.check_cell(cell, "Mesh::map");
  FE_ASSERT(x.rows() == SpaceDim && x.cols() == rule.size());
  const auto X = gather(cell, detail::geometry_scratch<T>().coordinates);
  const detail::Tabulation<T>& table = tables_.get(connectivity_.cell_kind(cell), element_of(cell), rule);
  x.noalias() = X * table.values;
}

template <class T, int Dim, int SpaceDim>
Matrix<T> Mesh<T, Dim, SpaceDim>::map(Index cell, PointsIn<T, Dim> xi) const {
  Matrix<T> x(SpaceDim, xi.cols());
  map(cell, xi, x);
  return x;
}

template <class T, int Dim, int SpaceDim>
Matrix<T> Mesh<T, Dim, SpaceDim>::map(Index cell, const QuadratureRule<T, Dim>& rule) const {
  Matrix<T> x(SpaceDim, rule.size());
  map(cell, rule, x);
  return x;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::jacobians(Index cell, PointsIn<T, Dim> xi, std::vector<CellJacobian>& J) const {
  connectivity_.check_cell(cell, "Mesh::jacobians");
  J.resize(static_cast<std::size_t>(xi.cols()));
  if constexpr (Dim > 0) {
    detail::GeometryScratch<T>& scratch = detail::geometry_scratch<T>();
    const auto X = gather(cell, scratch.coordinates);
    const ScalarElement<T, Dim>& element = element_of(cell);
    Eigen::Map<Matrix<T>> gradients(
        detail::GeometryScratch<T>::take(scratch.gradients, element.size() * Dim * xi.cols()), element.size(),
        Dim * xi.cols());
    element.grad_bf(xi, gradients);
    write_jacobians(X, gradients, J);
  }
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::jacobians(Index cell, const QuadratureRule<T, Dim>& rule,
                                       std::vector<CellJacobian>& J) const {
  connectivity_.check_cell(cell, "Mesh::jacobians");
  J.resize(static_cast<std::size_t>(rule.size()));
  if constexpr (Dim > 0) {
    const auto X = gather(cell, detail::geometry_scratch<T>().coordinates);
    const detail::Tabulation<T>& table = tables_.get(connectivity_.cell_kind(cell), element_of(cell), rule);
    write_jacobians(X, table.gradients, J);
  }
}

template <class T, int Dim, int SpaceDim>
std::vector<Jacobian<T, SpaceDim, Dim>> Mesh<T, Dim, SpaceDim>::jacobians(Index cell, PointsIn<T, Dim> xi) const {
  std::vector<CellJacobian> J;
  jacobians(cell, xi, J);
  return J;
}

template <class T, int Dim, int SpaceDim>
std::vector<Jacobian<T, SpaceDim, Dim>> Mesh<T, Dim, SpaceDim>::jacobians(Index cell,
                                                                       const QuadratureRule<T, Dim>& rule) const {
  std::vector<CellJacobian> J;
  jacobians(cell, rule, J);
  return J;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::normals(Index cell, PointsIn<T, Dim> xi, MatrixOut<T> x, MatrixOut<T> n) const {
  if constexpr (Dim == 0 || Dim + 1 != SpaceDim) {
    (void)cell;
    (void)xi;
    (void)x;
    (void)n;
    detail::invalid_argument("Mesh::normals: only lines in the plane and surfaces in space have normals");
  } else {
    connectivity_.check_cell(cell, "Mesh::normals");
    FE_ASSERT(x.rows() == SpaceDim && x.cols() == xi.cols() && n.rows() == SpaceDim && n.cols() == xi.cols());
    detail::GeometryScratch<T>& scratch = detail::geometry_scratch<T>();
    const auto X = gather(cell, scratch.coordinates);
    const ScalarElement<T, Dim>& element = element_of(cell);
    Eigen::Map<Matrix<T>> values(detail::GeometryScratch<T>::take(scratch.values, element.size() * xi.cols()),
                                 element.size(), xi.cols());
    Eigen::Map<Matrix<T>> gradients(
        detail::GeometryScratch<T>::take(scratch.gradients, element.size() * Dim * xi.cols()), element.size(),
        Dim * xi.cols());
    element.bf(xi, values);
    element.grad_bf(xi, gradients);
    x.noalias() = X * values;
    write_normals(X, gradients, n);
  }
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::normals(Index cell, const QuadratureRule<T, Dim>& rule, MatrixOut<T> x,
                                     MatrixOut<T> n) const {
  if constexpr (Dim == 0 || Dim + 1 != SpaceDim) {
    (void)cell;
    (void)rule;
    (void)x;
    (void)n;
    detail::invalid_argument("Mesh::normals: only lines in the plane and surfaces in space have normals");
  } else {
    connectivity_.check_cell(cell, "Mesh::normals");
    FE_ASSERT(x.rows() == SpaceDim && x.cols() == rule.size() && n.rows() == SpaceDim && n.cols() == rule.size());
    const auto X = gather(cell, detail::geometry_scratch<T>().coordinates);
    const detail::Tabulation<T>& table = tables_.get(connectivity_.cell_kind(cell), element_of(cell), rule);
    x.noalias() = X * table.values;
    write_normals(X, table.gradients, n);
  }
}

template <class T, int Dim, int SpaceDim>
std::pair<Matrix<T>, Matrix<T>> Mesh<T, Dim, SpaceDim>::normals(Index cell, PointsIn<T, Dim> xi) const {
  std::pair<Matrix<T>, Matrix<T>> result(Matrix<T>(SpaceDim, xi.cols()), Matrix<T>(SpaceDim, xi.cols()));
  normals(cell, xi, result.first, result.second);
  return result;
}

template <class T, int Dim, int SpaceDim>
std::pair<Matrix<T>, Matrix<T>> Mesh<T, Dim, SpaceDim>::normals(Index cell, const QuadratureRule<T, Dim>& rule) const {
  std::pair<Matrix<T>, Matrix<T>> result(Matrix<T>(SpaceDim, rule.size()), Matrix<T>(SpaceDim, rule.size()));
  normals(cell, rule, result.first, result.second);
  return result;
}

// --- measures, sizes and quality ---

template <class T, int Dim, int SpaceDim>
Orders Mesh<T, Dim, SpaceDim>::measure_orders(const ElementKey& key) {
  const bool simplex = fe::is_simplex(key.shape);
  const auto order = [&](int d) {
    const int p = key.orders[d];
    if (Dim < SpaceDim) return 2 * p + 2;
    return simplex ? std::max(Dim * (p - 1), 1) : std::max(Dim * p - 1, 1);
  };
  if (simplex) return Orders(order(0));
  if constexpr (Dim <= 1)
    return Orders(order(0));
  else if constexpr (Dim == 2)
    return Orders{order(0), order(1)};
  else
    return Orders{order(0), order(1), order(2)};
}

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::measure(Index cell) const {
  connectivity_.check_cell(cell, "Mesh::measure");
  if constexpr (Dim == 0) {
    return T(1);
  } else {
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(cell_shape(cell), measure_orders(cell_key(cell)));
    thread_local std::vector<CellJacobian> J;
    thread_local Vector<T> det;
    jacobians(cell, rule, J);
    determinants(J, det);
    return rule.weights().dot(det.cwiseAbs());
  }
}

template <class T, int Dim, int SpaceDim>
std::pair<T, T> Mesh<T, Dim, SpaceDim>::edge_extremes(Index cell) const {
  const fe::detail::EntityTable& edges = fe::detail::entities(cell_shape(cell), 1);
  T shortest = std::numeric_limits<T>::infinity();
  T longest = T(0);
  for (int i = 0; i < edges.count; ++i) {
    const int first = edges.offsets[i];
    const T length = (vertex(cell, edges.vertices[first]) - vertex(cell, edges.vertices[first + 1])).norm();
    shortest = std::min(shortest, length);
    longest = std::max(longest, length);
  }
  return {shortest, longest};
}

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::size(Index cell, CellSize kind) const {
  connectivity_.check_cell(cell, "Mesh::size");
  if constexpr (Dim == 0) {
    (void)kind;
    return T(0);
  } else {
    switch (kind) {
      case CellSize::diameter: {
        const Span<Index> nodes = connectivity_.cell_nodes(cell);
        T largest = T(0);
        for (Index a = 0; a < nodes.size(); ++a)
          for (Index b = a + 1; b < nodes.size(); ++b)
            largest = std::max(largest, (nodes_.col(nodes[a]) - nodes_.col(nodes[b])).squaredNorm());
        return std::sqrt(largest);
      }
      case CellSize::min_edge:
        return edge_extremes(cell).first;
      default:
        return std::pow(measure(cell), T(1) / T(Dim));
    }
  }
}

namespace detail {

/// Liu-Joe mean ratio Dim |d|^(2/Dim) / |M|_F^2, with the sign of d, of a SpaceDim x Dim matrix M whose ideal value is
/// a rotation: d = det M if Dim = SpaceDim, sqrt(det(M^T M)) otherwise.
template <class T, int SpaceDim, int Dim>
T mean_ratio_of(const Jacobian<T, SpaceDim, Dim>& M) {
  T d;
  if constexpr (Dim == SpaceDim)
    d = M.determinant();
  else if constexpr (Dim == 1)
    d = M.norm();
  else
    d = M.col(0).cross(M.col(1)).norm();
  const T frobenius = M.squaredNorm();
  if (!(frobenius > T(0))) return T(0);
  const T ratio = T(Dim) * std::pow(std::abs(d), T(2) / T(Dim)) / frobenius;
  return d < T(0) ? -ratio : ratio;
}

}  // namespace detail

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::mean_ratio(Index cell) const {
  if constexpr (Dim == 0) {
    (void)cell;
    return T(1);
  } else {
    const Shape shape = cell_shape(cell);
    if (fe::is_simplex(shape)) {
      // Edge vectors from vertex 0, times the inverse of those of the equilateral simplex of edge 1.
      CellJacobian M;
      for (int a = 0; a < Dim; ++a) M.col(a) = vertex(cell, a + 1) - vertex(cell, 0);
      Eigen::Matrix<T, Dim, Dim> W = Eigen::Matrix<T, Dim, Dim>::Identity();
      if constexpr (Dim == 2) {
        W << T(1), T(0.5), T(0), std::sqrt(T(3)) / T(2);
      } else if constexpr (Dim == 3) {
        W << T(1), T(0.5), T(0.5), T(0), std::sqrt(T(3)) / T(2), std::sqrt(T(3)) / T(6), T(0), T(0),
            std::sqrt(T(2) / T(3));
      }
      return detail::mean_ratio_of<T, SpaceDim, Dim>(M * W.inverse());
    }
    // Quadrangle, hexahedron: mean over the corners of the edge vectors along the positive reference axes.
    const int nv = fe::num_vertices(shape);
    const int* coordinates = fe::detail::vertex_coordinates(shape);
    T sum = T(0);
    for (int v = 0; v < nv; ++v) {
      CellJacobian M;
      for (int a = 0; a < Dim; ++a) {
        int neighbour = -1;
        for (int w = 0; w < nv && neighbour < 0; ++w) {
          bool along = true;
          for (int b = 0; b < Dim; ++b)
            along = along && (coordinates[w * Dim + b] == coordinates[v * Dim + b]) == (b != a);
          if (along) neighbour = w;
        }
        const T sign = coordinates[v * Dim + a] == 0 ? T(1) : T(-1);
        M.col(a) = sign * (vertex(cell, neighbour) - vertex(cell, v));
      }
      sum += detail::mean_ratio_of<T, SpaceDim, Dim>(M);
    }
    return sum / T(nv);
  }
}

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::radius_ratio(Index cell) const {
  if constexpr (Dim <= 1) {
    (void)cell;
    return T(1);
  } else if constexpr (Dim == 2) {
    const Point a = vertex(cell, 1) - vertex(cell, 0);
    const Point b = vertex(cell, 2) - vertex(cell, 0);
    const T la = a.norm(), lb = b.norm(), lc = (b - a).norm();
    const T area = std::sqrt(std::max(T(0), a.squaredNorm() * b.squaredNorm() - a.dot(b) * a.dot(b))) / T(2);
    if (!(area > T(0))) return T(0);
    const T inradius = T(2) * area / (la + lb + lc);
    const T circumradius = la * lb * lc / (T(4) * area);
    return T(2) * inradius / circumradius;
  } else {
    const Point a = vertex(cell, 1) - vertex(cell, 0);
    const Point b = vertex(cell, 2) - vertex(cell, 0);
    const Point c = vertex(cell, 3) - vertex(cell, 0);
    const T triple = a.dot(b.cross(c));
    const T volume = std::abs(triple) / T(6);
    if (!(volume > T(0))) return T(0);
    const T faces = (a.cross(b).norm() + b.cross(c).norm() + c.cross(a).norm() + (b - a).cross(c - a).norm()) / T(2);
    const T inradius = T(3) * volume / faces;
    const Point center = (a.squaredNorm() * b.cross(c) + b.squaredNorm() * c.cross(a) + c.squaredNorm() * a.cross(b)) /
                         (T(2) * triple);
    return T(3) * inradius / center.norm();
  }
}

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::cell_quality(Index cell, Quality indicator) const {
  if constexpr (Dim == 0) {
    (void)cell;
    (void)indicator;
    return T(1);
  } else {
    switch (indicator) {
      case Quality::scaled_jacobian: {
        thread_local std::vector<CellJacobian> J;
        thread_local Vector<T> det;
        jacobians(cell, element_of(cell).dof_points(), J);
        determinants(J, det);
        const T largest = det.cwiseAbs().maxCoeff();
        return largest > T(0) ? det.minCoeff() / largest : T(0);
      }
      case Quality::mean_ratio:
        return mean_ratio(cell);
      case Quality::edge_ratio: {
        const std::pair<T, T> edges = edge_extremes(cell);
        return edges.second > T(0) ? edges.first / edges.second : T(0);
      }
      default:
        return radius_ratio(cell);
    }
  }
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::quality(Quality indicator, Eigen::Ref<Vector<T>> out) const {
  FE_ASSERT(out.size() == num_cells());
  if (indicator == Quality::radius_ratio)
    for (Index c = 0; c < num_cells(); ++c)
      if (!fe::is_simplex(cell_shape(c)))
        detail::invalid_argument("Mesh::quality: the radius ratio needs simplices, and cell " + std::to_string(c) +
                                 " is a " + detail::name(cell_shape(c)));
  for (Index c = 0; c < num_cells(); ++c) out(c) = cell_quality(c, indicator);
}

template <class T, int Dim, int SpaceDim>
Vector<T> Mesh<T, Dim, SpaceDim>::quality(Quality indicator) const {
  Vector<T> out(num_cells());
  quality(indicator, out);
  return out;
}

// --- orientation ---

template <class T, int Dim, int SpaceDim>
std::vector<int> Mesh<T, Dim, SpaceDim>::reversal(int kind) const {
  const ScalarElement<T, Dim>& element = *elements_[static_cast<std::size_t>(kind)];
  std::vector<int> permutation(static_cast<std::size_t>(element.size()));
  if constexpr (Dim == 0) {
    permutation[0] = 0;
  } else {
    // Image of each vertex under a reflection that keeps the reference element and its lattices of points.
    std::vector<int> image;
    switch (element.shape()) {
      case Shape::line:
        image = {1, 0};
        break;
      case Shape::triangle:
        image = {0, 2, 1};
        break;
      case Shape::quadrangle:
        image = {1, 0, 3, 2};
        break;
      case Shape::tetrahedron:
        image = {0, 2, 1, 3};
        break;
      default:
        image = {1, 0, 3, 2, 5, 4, 7, 6};
        break;
    }
    const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(element.shape());
    int s = 0;
    while (s < reference.num_symmetries() &&
           !std::equal(image.begin(), image.end(), reference.symmetry(s).begin()))
      ++s;
    if (s == reference.num_symmetries()) throw std::logic_error("fe internal error: Mesh: no reflection found");
    const AffineMap<T, Dim, Dim>& reflection = reference.symmetry_map(s);
    // New node k sits where old node permutation[k] was: its point is the image of point k.
    const PointMatrix<T, Dim>& points = element.dof_points();
    std::vector<char> taken(permutation.size(), 0);
    for (Eigen::Index k = 0; k < points.cols(); ++k) {
      const Eigen::Matrix<T, Dim, 1> target = reflection.origin + reflection.jacobian * points.col(k);
      Eigen::Index nearest = 0;
      (points.colwise() - target).colwise().squaredNorm().minCoeff(&nearest);
      if (taken[static_cast<std::size_t>(nearest)])
        throw std::logic_error("fe internal error: Mesh: the points of the element are not symmetric");
      taken[static_cast<std::size_t>(nearest)] = 1;
      permutation[static_cast<std::size_t>(k)] = static_cast<int>(nearest);
    }
  }
  return permutation;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::reverse_cells(const std::vector<Index>& cells) {
  if constexpr (Dim > 0) {
    std::vector<std::vector<int>> permutations(elements_.size());
    for (Index cell : cells) {
      std::vector<int>& permutation = permutations[static_cast<std::size_t>(connectivity_.cell_kind(cell))];
      if (permutation.empty()) permutation = reversal(connectivity_.cell_kind(cell));
    }
    connectivity_.permute_cell_nodes(cells, permutations);
  } else {
    (void)cells;
  }
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::reverse_orientation(Index cell) {
  connectivity_.check_cell(cell, "Mesh::reverse_orientation");
  reverse_cells({cell});
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::reverse_orientation() {
  std::vector<Index> cells(static_cast<std::size_t>(num_cells()));
  for (Index c = 0; c < num_cells(); ++c) cells[static_cast<std::size_t>(c)] = c;
  reverse_cells(cells);
}

template <class T, int Dim, int SpaceDim>
Index Mesh<T, Dim, SpaceDim>::orient() {
  if constexpr (Dim == 0) {
    return 0;
  } else if constexpr (Dim == SpaceDim) {
    std::vector<Index> inverted;
    std::vector<CellJacobian> J;
    for (Index c = 0; c < num_cells(); ++c) {
      jacobians(c, reference_element<T, Dim>(cell_shape(c)).centroid(), J);
      if (J[0].determinant() < T(0)) inverted.push_back(c);
    }
    reverse_cells(inverted);
    return static_cast<Index>(inverted.size());
  } else {
    return orient_manifold();
  }
}

template <class T, int Dim, int SpaceDim>
T Mesh<T, Dim, SpaceDim>::enclosed_volume(const std::vector<Index>& part, const std::vector<int>& flip) const {
  if constexpr (Dim == 0 || Dim + 1 != SpaceDim) {
    (void)part;
    (void)flip;
    return T(0);
  } else {
    T volume = T(0);
    Matrix<T> x;
    std::vector<CellJacobian> J;
    for (Index c : part) {
      const ElementKey& key = cell_key(c);
      int order = 0;
      for (int d = 0; d < Dim; ++d) order = std::max(order, key.orders[d]);
      const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(key.shape, 3 * order);
      x.resize(SpaceDim, rule.size());
      map(c, rule, x);
      jacobians(c, rule, J);
      T integral = T(0);
      for (int q = 0; q < rule.size(); ++q) {
        Point normal;  // n times the length or area element
        if constexpr (SpaceDim == 3)
          normal = J[static_cast<std::size_t>(q)].col(0).cross(J[static_cast<std::size_t>(q)].col(1));
        else
          normal << J[static_cast<std::size_t>(q)](1, 0), -J[static_cast<std::size_t>(q)](0, 0);
        integral += rule.weights()(q) * x.col(q).dot(normal);
      }
      volume += flip[static_cast<std::size_t>(c)] != 0 ? -integral : integral;
    }
    return volume / T(SpaceDim);
  }
}

template <class T, int Dim, int SpaceDim>
Index Mesh<T, Dim, SpaceDim>::orient_manifold() {
  if constexpr (Dim == 0 || Dim == SpaceDim) {
    return 0;
  } else {
    constexpr int facet_dim = Dim - 1;
    const Index n = num_cells();
    // +1 if the own orientation of a facet agrees with the orientation the cell induces on it, -1 otherwise; then the
    // same relative to the reference orientation of the facet in the mesh. Two cells are consistent across a facet when
    // they induce opposite orientations on it.
    const auto global_sign = [&](Index c, int f) {
      const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(cell_shape(c));
      int sign = reference.facet_normal(f).dot(reference.outward_normal(f)) > T(0) ? 1 : -1;
      if (cell_entity_orientations(c, facet_dim)[f] != 0) sign = -sign;
      return sign;
    };
    Index non_manifold = 0;
    for (Index e = 0; e < num_entities(facet_dim); ++e)
      if (entity_cells(facet_dim, e).size() > 2) ++non_manifold;

    std::vector<int> flip(static_cast<std::size_t>(n), -1);
    std::vector<Index> reversed;
    Index open = 0, non_orientable = 0;
    for (Index start = 0; start < n; ++start) {
      if (flip[static_cast<std::size_t>(start)] >= 0) continue;
      std::vector<Index> part{start};
      bool closed = true, orientable = true;
      flip[static_cast<std::size_t>(start)] = 0;
      std::queue<Index> queue;
      queue.push(start);
      while (!queue.empty()) {
        const Index c = queue.front();
        queue.pop();
        const Span<Index> facets = cell_entities(c, facet_dim);
        for (int f = 0; f < static_cast<int>(facets.size()); ++f) {
          const Span<CellEntity> cells = entity_cells(facet_dim, facets[f]);
          if (cells.size() != 2) {
            closed = false;  // a boundary facet, or a junction where no inside can be defined
            continue;
          }
          const CellEntity other = (cells[0].cell == c && cells[0].entity == f) ? cells[1] : cells[0];
          const int required =
              flip[static_cast<std::size_t>(c)] ^ (global_sign(c, f) == global_sign(other.cell, other.entity) ? 1 : 0);
          int& state = flip[static_cast<std::size_t>(other.cell)];
          if (state < 0) {
            state = required;
            part.push_back(other.cell);
            queue.push(other.cell);
          } else if (state != required) {
            orientable = false;
          }
        }
      }
      if (!orientable) {
        ++non_orientable;
      } else if constexpr (Dim + 1 == SpaceDim) {
        if (!closed)
          ++open;
        else if (enclosed_volume(part, flip) < T(0))
          for (Index c : part) flip[static_cast<std::size_t>(c)] ^= 1;
      }
      for (Index c : part)
        if (flip[static_cast<std::size_t>(c)] == 1) reversed.push_back(c);
    }
    std::sort(reversed.begin(), reversed.end());
    reverse_cells(reversed);

    if (open > 0)
      warn("Mesh::orient: " + std::to_string(open) +
           " open parts have no inside: each keeps the orientation of its lowest-numbered cell");
    if (non_orientable > 0)
      warn("Mesh::orient: " + std::to_string(non_orientable) +
           " parts are not orientable: their orientation is consistent only where possible");
    if (non_manifold > 0)
      warn("Mesh::orient: " + std::to_string(non_manifold) +
           " facets are shared by more than two cells: orientations are not propagated across them");
    return static_cast<Index>(reversed.size());
  }
}

// --- projection onto a cell ---

namespace detail {

/// Constraints normals[i] . xi <= bounds[i] that define a reference element: xi >= 0, and sum xi <= 1 (simplices) or
/// xi <= 1 (quadrangle, hexahedron).
template <class T, int Dim>
void reference_constraints(Shape shape, std::vector<Eigen::Matrix<T, Dim, 1>>& normals, std::vector<T>& bounds) {
  normals.clear();
  bounds.clear();
  for (int a = 0; a < Dim; ++a) {
    normals.push_back(-Eigen::Matrix<T, Dim, 1>::Unit(a));
    bounds.push_back(T(0));
  }
  if (fe::is_simplex(shape)) {
    normals.push_back(Eigen::Matrix<T, Dim, 1>::Ones());
    bounds.push_back(T(1));
  } else {
    for (int a = 0; a < Dim; ++a) {
      normals.push_back(Eigen::Matrix<T, Dim, 1>::Unit(a));
      bounds.push_back(T(1));
    }
  }
}

/// Closest point of the reference element.
template <class T, int Dim>
Eigen::Matrix<T, Dim, 1> project_onto_reference(Shape shape, const Eigen::Matrix<T, Dim, 1>& xi) {
  if (!fe::is_simplex(shape) || Dim <= 1) return xi.cwiseMax(T(0)).cwiseMin(T(1));
  const Eigen::Matrix<T, Dim, 1> positive = xi.cwiseMax(T(0));
  if (positive.sum() <= T(1)) return positive;
  // Projection onto the face sum xi = 1, xi >= 0: xi - theta, cut at 0 (sort-based algorithm).
  std::array<T, static_cast<std::size_t>(Dim)> sorted;
  for (int a = 0; a < Dim; ++a) sorted[static_cast<std::size_t>(a)] = xi(a);
  std::sort(sorted.begin(), sorted.end(), [](T a, T b) { return a > b; });
  T cumulative = T(0), theta = T(0);
  for (int j = 0; j < Dim; ++j) {
    cumulative += sorted[static_cast<std::size_t>(j)];
    const T candidate = (cumulative - T(1)) / T(j + 1);
    if (sorted[static_cast<std::size_t>(j)] > candidate) theta = candidate;
  }
  return (xi.array() - theta).cwiseMax(T(0)).matrix();
}

}  // namespace detail

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::local_map(const ScalarElement<T, Dim>& element,
                                       const Eigen::Map<PointMatrix<T, SpaceDim>>& X,
                                       const Eigen::Matrix<T, Dim, 1>& xi, int derivatives, LocalMap& out) {
  detail::GeometryScratch<T>& scratch = detail::geometry_scratch<T>();
  const int m = element.size();
  Eigen::Map<Matrix<T>> values(detail::GeometryScratch<T>::take(scratch.values, m), m, 1);
  element.bf(xi, values);
  out.value.noalias() = X * values;
  if constexpr (Dim > 0) {
    if (derivatives >= 1) {
      Eigen::Map<Matrix<T>> gradients(detail::GeometryScratch<T>::take(scratch.gradients, m * Dim), m, Dim);
      element.grad_bf(xi, gradients);
      out.jacobian.noalias() = X * gradients;
    }
    if (derivatives >= 2) {
      Eigen::Map<Matrix<T>> hessians(detail::GeometryScratch<T>::take(scratch.hessians, m * Dim * Dim), m, Dim * Dim);
      element.hessian_bf(xi, hessians);
      const Eigen::Matrix<T, SpaceDim, Dim * Dim> second = X * hessians;
      for (int k = 0; k < SpaceDim; ++k)
        for (int a = 0; a < Dim; ++a)
          for (int b = 0; b < Dim; ++b) out.hessians[static_cast<std::size_t>(k)](a, b) = second(k, Dim * a + b);
    }
  } else {
    (void)derivatives;
  }
}

template <class T, int Dim, int SpaceDim>
bool Mesh<T, Dim, SpaceDim>::project_point(const ScalarElement<T, Dim>& element,
                                           const Eigen::Map<PointMatrix<T, SpaceDim>>& X, const Point& target,
                                           Eigen::Matrix<T, Dim, 1>& xi, Point& image,
                                           const ProjectionOptions<T>& options) {
  LocalMap here;
  if constexpr (Dim == 0) {
    (void)options;
    (void)target;
    local_map(element, X, xi, 0, here);
    image = here.value;
    return true;
  } else {
    using Reference = Eigen::Matrix<T, Dim, 1>;
    using ReferenceMatrix = Eigen::Matrix<T, Dim, Dim>;
    // Small matrices with at most Dim columns (or 2 Dim constraints): no allocation.
    using Basis = Eigen::Matrix<T, Dim, Eigen::Dynamic, Eigen::ColMajor, Dim, Dim>;
    using Square = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor, Dim, Dim>;
    using Column = Eigen::Matrix<T, Eigen::Dynamic, 1, Eigen::ColMajor, Dim, 1>;
    using Active = Eigen::Matrix<T, Eigen::Dynamic, Dim, Eigen::ColMajor, 2 * Dim, Dim>;

    const Shape shape = element.shape();
    const T tol = options.tolerance > T(0) ? options.tolerance : T(100) * std::numeric_limits<T>::epsilon();
    const auto feasible = [&](const Reference& p) -> Reference {
      return options.inside ? detail::project_onto_reference<T, Dim>(shape, p) : p;
    };
    std::vector<Reference> normals;
    std::vector<T> bounds;
    if (options.inside) detail::reference_constraints<T, Dim>(shape, normals, bounds);

    LocalMap trial;
    T damping = T(-1);
    bool converged = false;
    for (int iteration = 0; iteration < options.max_iterations && !converged; ++iteration) {
      local_map(element, X, xi, 2, here);
      const Point r = target - here.value;
      const T f = r.squaredNorm() / T(2);
      const Reference g = -(here.jacobian.transpose() * r);  // gradient of f
      const ReferenceMatrix JtJ = here.jacobian.transpose() * here.jacobian;
      ReferenceMatrix H = JtJ;  // Hessian of f
      for (int k = 0; k < SpaceDim; ++k) H -= r(k) * here.hessians[static_cast<std::size_t>(k)];

      // Free directions: the faces where xi lies and that the steepest descent leaves stay fixed.
      Active active(0, Dim);
      for (std::size_t i = 0; i < normals.size(); ++i)
        if (normals[i].dot(xi) >= bounds[i] - T(10) * tol && normals[i].dot(-g) > T(0)) {
          active.conservativeResize(active.rows() + 1, Eigen::NoChange);
          active.row(active.rows() - 1) = normals[i].transpose();
        }
      Basis Z;
      if (active.rows() == 0) {
        Z = ReferenceMatrix::Identity();
      } else {
        const Eigen::FullPivLU<Active> lu(active);
        if (lu.dimensionOfKernel() == 0) {  // a vertex the descent leaves: the closest point
          converged = true;
          break;
        }
        Z = lu.kernel();
      }
      const Column reduced = Z.transpose() * g;
      const Square reduced_hessian = Z.transpose() * H * Z;
      const Eigen::SelfAdjointEigenSolver<Square> curvature(reduced_hessian);
      const T scale = here.jacobian.norm();
      const T lowest = curvature.eigenvalues()(0);

      // Line search along the projected path xi(alpha) = feasible(xi + alpha direction): sufficient decrease.
      Reference next;
      const auto search = [&](const Reference& direction) {
        if (!(g.dot(direction) < T(0))) return false;
        T alpha = T(1);
        for (int k = 0; k < 40; ++k, alpha /= T(2)) {
          next = feasible(xi + alpha * direction);
          local_map(element, X, next, 0, trial);
          if ((target - trial.value).squaredNorm() / T(2) <= f + T(1e-4) * g.dot(next - xi)) return true;
        }
        return false;
      };

      bool moved = false;
      if (reduced.norm() <= tol * scale * std::max(scale, r.norm())) {
        // Stationary: a minimum, unless the distance decreases along a direction of negative curvature (as at the
        // apex of a curved line seen from inside its curvature).
        if (!(lowest < -tol * scale * scale)) {
          converged = true;
          break;
        }
        const Reference escape = Z * curvature.eigenvectors().col(0);
        T alpha = T(1);
        for (int k = 0; k < 40 && !moved; ++k, alpha /= T(2))
          for (const T sign : {T(1), T(-1)}) {
            next = feasible(xi + sign * alpha * escape);
            local_map(element, X, next, 0, trial);
            if ((target - trial.value).squaredNorm() / T(2) < f) {
              moved = true;
              break;
            }
          }
        if (!moved) {  // no decrease within rounding: a minimum after all
          converged = true;
          break;
        }
        xi = next;
        continue;
      }

      // Newton step, if the reduced Hessian is positive definite: it converges quadratically near the solution.
      if (lowest > T(0)) {
        const Reference direction = -(Z * reduced_hessian.llt().solve(reduced));
        if (direction.norm() <= tol) {
          xi = feasible(xi + direction);
          converged = true;
          break;
        }
        moved = search(direction);
      }
      // Otherwise damped Gauss-Newton (Levenberg-Marquardt) steps, always descent directions.
      if (!moved) {
        const Square metric = Z.transpose() * JtJ * Z;
        if (damping < T(0)) damping = T(1e-3) * std::max(metric.trace(), std::numeric_limits<T>::min());
        for (int attempt = 0; attempt < 16 && !moved; ++attempt) {
          const Square damped = metric + damping * Square::Identity(metric.rows(), metric.cols());
          const Reference direction = -(Z * damped.llt().solve(reduced));
          moved = search(direction);
          damping = moved ? damping / T(3) : damping * T(10);
        }
      }
      if (!moved) break;  // no descent left: not converged
      const T step = (next - xi).norm();
      xi = next;
      if (step <= tol) converged = true;
    }
    local_map(element, X, xi, 0, here);
    image = here.value;
    return converged;
  }
}

template <class T, int Dim, int SpaceDim>
int Mesh<T, Dim, SpaceDim>::project(Index cell, PointsIn<T, SpaceDim> x, MatrixOut<T> xi, MatrixOut<T> projected,
                                    const ProjectionOptions<T>& options) const {
  connectivity_.check_cell(cell, "Mesh::project");
  FE_ASSERT(xi.rows() == Dim && xi.cols() == x.cols() && projected.rows() == SpaceDim && projected.cols() == x.cols());
  const ScalarElement<T, Dim>& element = element_of(cell);
  const auto X = gather(cell, detail::geometry_scratch<T>().coordinates);
  // Starting points: the nodes of the cell and its centroid; each point starts from the closest image.
  PointMatrix<T, Dim> starts(Dim, element.size() + 1);
  starts.leftCols(element.size()) = element.dof_points();
  starts.col(element.size()) = reference_element<T, Dim>(element.shape()).centroid();
  const Matrix<T> images = X * element.bf(starts);
  int failures = 0;
  for (Eigen::Index j = 0; j < x.cols(); ++j) {
    Eigen::Index best = 0;
    (images.colwise() - x.col(j)).colwise().squaredNorm().minCoeff(&best);
    Eigen::Matrix<T, Dim, 1> reference = starts.col(best);
    Point image;
    if (!project_point(element, X, x.col(j), reference, image, options)) ++failures;
    xi.col(j) = reference;
    projected.col(j) = image;
  }
  return failures;
}

template <class T, int Dim, int SpaceDim>
Projection<T> Mesh<T, Dim, SpaceDim>::project(Index cell, PointsIn<T, SpaceDim> x,
                                              const ProjectionOptions<T>& options) const {
  Projection<T> result;
  result.xi.resize(Dim, x.cols());
  result.points.resize(SpaceDim, x.cols());
  result.failures = project(cell, x, result.xi, result.points, options);
  return result;
}

// --- transformations ---

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::transform(const Eigen::Matrix<T, SpaceDim, SpaceDim>& A,
                                       const Eigen::Matrix<T, SpaceDim, 1>& b) {
  nodes_ = A * nodes_;
  nodes_.colwise() += b;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::translate(const Eigen::Matrix<T, SpaceDim, 1>& b) {
  nodes_.colwise() += b;
}

template <class T, int Dim, int SpaceDim>
void Mesh<T, Dim, SpaceDim>::scale(T factor, const Eigen::Matrix<T, SpaceDim, 1>& center) {
  nodes_.colwise() -= center;
  nodes_ *= factor;
  nodes_.colwise() += center;
}

}  // namespace fe
