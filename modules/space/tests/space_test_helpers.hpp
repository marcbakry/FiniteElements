#pragma once
/// \file
/// Meshes and checks shared by the tests of module 3.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/mesh/operations.hpp"
#include "fe/reference/orientation.hpp"
#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe_test_helpers.hpp"
#include "test_meshes.hpp"

namespace fe::test {

// --- meshes ---

/// The same mesh with its nodes renumbered by a random permutation, so that the shared edges and faces are seen with
/// all their orientations. Both cells of a face see it in the same orientation where their local frames agree (as on
/// the grids): see rotated.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> shuffled(const Mesh<T, Dim, SpaceDim>& mesh, unsigned seed = 1) {
  std::vector<Index> number(static_cast<std::size_t>(mesh.num_nodes()));
  std::iota(number.begin(), number.end(), Index(0));
  std::mt19937 generator(seed);
  std::shuffle(number.begin(), number.end(), generator);
  PointMatrix<T, SpaceDim> nodes(SpaceDim, mesh.num_nodes());
  for (Index k = 0; k < mesh.num_nodes(); ++k) nodes.col(number[static_cast<std::size_t>(k)]) = mesh.nodes().col(k);
  Mesh<T, Dim, SpaceDim> out(std::move(nodes));
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Span<Index> cell_nodes = mesh.cell_nodes(c);
    IndexMatrix cell(cell_nodes.size(), 1);
    for (Index k = 0; k < cell_nodes.size(); ++k) cell(k, 0) = number[static_cast<std::size_t>(cell_nodes[k])];
    out.add_cells(mesh.cell_key(c), cell);
  }
  return out;
}

/// The same mesh of order-1 cells, the local frame of each cell turned by a random symmetry of its reference element:
/// any permutation of the vertices of a simplex, any signed permutation of the axes of a quadrangle or a hexahedron
/// (reflections included), any symmetry of the reference prism or pyramid. The two cells of a shared face then see it in different orientations, which shuffled
/// never gives on a grid.
template <class T, int Dim, int SpaceDim>
Mesh<T, Dim, SpaceDim> rotated(const Mesh<T, Dim, SpaceDim>& mesh, unsigned seed = 1) {
  Mesh<T, Dim, SpaceDim> out(mesh.nodes());
  std::mt19937 generator(seed);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const Shape shape = mesh.cell_shape(c);
    const PointMatrix<T, Dim> V = reference_element<T, Dim>(shape).vertices();
    const int n = static_cast<int>(V.cols());
    const Span<Index> nodes = mesh.cell_nodes(c);
    if (nodes.size() != n) throw std::invalid_argument("rotated: cells of order 1 only");
    // symmetries[s][k]: the vertex that takes the place of vertex k.
    std::vector<std::vector<int>> symmetries;
    if (shape == Shape::line || shape == Shape::triangle || shape == Shape::tetrahedron) {
      std::vector<int> p(static_cast<std::size_t>(n));
      std::iota(p.begin(), p.end(), 0);
      do symmetries.push_back(p);
      while (std::next_permutation(p.begin(), p.end()));
    } else if (shape == Shape::prism || shape == Shape::pyramid) {
      const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(shape);
      for (int s = 0; s < reference.num_symmetries(); ++s) {
        const Indices image = reference.symmetry(s);
        symmetries.emplace_back(image.begin(), image.end());
      }
    } else {
      std::vector<int> axes(Dim);
      std::iota(axes.begin(), axes.end(), 0);
      do {
        for (int flips = 0; flips < (1 << Dim); ++flips) {
          std::vector<int> p(static_cast<std::size_t>(n), -1);
          for (int k = 0; k < n; ++k) {
            Eigen::Matrix<T, Dim, 1> y;
            for (int a = 0; a < Dim; ++a) {
              const T v = V(axes[static_cast<std::size_t>(a)], k);
              y(a) = (flips >> a) & 1 ? T(1) - v : v;
            }
            for (int j = 0; j < n; ++j)
              if ((V.col(j) - y).norm() < T(1e-3)) p[static_cast<std::size_t>(k)] = j;
          }
          symmetries.push_back(std::move(p));
        }
      } while (std::next_permutation(axes.begin(), axes.end()));
    }
    const std::vector<int>& p = symmetries[generator() % symmetries.size()];
    IndexMatrix cell(n, 1);
    for (int k = 0; k < n; ++k) cell(k, 0) = nodes[p[static_cast<std::size_t>(k)]];
    out.add_cells(mesh.cell_key(c), cell);
  }
  return out;
}

/// [0, 4] x [0, 2]: quad_grid(2, 2, p) and, on its right, triangle_grid(2, 2, p).
template <class T>
Mesh<T, 2> mixed_mesh(int p = 1) {
  const Mesh<T, 2> quads = quad_grid<T>(2, 2, p);
  Mesh<T, 2> triangles = triangle_grid<T>(2, 2, p);
  triangles.translate(Eigen::Matrix<T, 2, 1>(T(2), T(0)));
  const Mesh<T, 2>& right = triangles;
  return concatenate({&quads, &right}).mesh;
}

/// Polyline of n segments of order 1: on the x axis (SpaceDim = 1), on the unit circle (2) or on a helix (3); closed
/// (the last segment back to node 0) if `closed`.
template <class T, int SpaceDim>
Mesh<T, 1, SpaceDim> wire(int n, bool closed = false) {
  const int num_nodes = closed ? n : n + 1;
  PointMatrix<T, SpaceDim> nodes(SpaceDim, num_nodes);
  for (int j = 0; j < num_nodes; ++j) {
    const double s = 6.283185307179586 * j / (n + 1);
    const double x[3] = {SpaceDim == 1 ? double(j) : std::cos(s), std::sin(s), 0.2 * j};
    for (int a = 0; a < SpaceDim; ++a) nodes(a, j) = T(x[a]);
  }
  Mesh<T, 1, SpaceDim> mesh(std::move(nodes));
  IndexMatrix cells(2, n);
  for (int i = 0; i < n; ++i) {
    cells(0, i) = i;
    cells(1, i) = (i + 1) % num_nodes;
  }
  mesh.add_cells({Family::Lagrange, Shape::line, 1, {}}, cells);
  return mesh;
}

/// The reference element of a shape as a mesh of one straight cell mapped by x -> A x + b. Its nodes are numbered by
/// increasing x + 2 y + 4 z of the reference vertices, which puts every sub-entity in orientation 0 (the local order
/// would not: edge (3,2) of the quadrangle, for example).
template <class T, int Dim>
Mesh<T, Dim> affine_cell(Shape shape, const Eigen::Matrix<T, Dim, Dim>& A, const Eigen::Matrix<T, Dim, 1>& b) {
  const PointMatrix<T, Dim> vertices = reference_element<T, Dim>(shape).vertices();
  const int n = num_vertices(shape);
  std::vector<int> rank(static_cast<std::size_t>(n)), order(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k)
    for (int a = 0; a < Dim; ++a) rank[static_cast<std::size_t>(k)] += vertices(a, k) > T(0.5) ? 1 << a : 0;
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(),
            [&](int i, int j) { return rank[static_cast<std::size_t>(i)] < rank[static_cast<std::size_t>(j)]; });
  PointMatrix<T, Dim> nodes(Dim, n);
  IndexMatrix cell(n, 1);
  for (int node = 0; node < n; ++node) {
    const int k = order[static_cast<std::size_t>(node)];
    nodes.col(node) = vertices.col(k);
    cell(k, 0) = node;
  }
  Mesh<T, Dim> mesh(std::move(nodes));
  mesh.add_cells({Family::Lagrange, shape, 1, {}}, cell);
  mesh.transform(A, b);
  return mesh;
}

/// An invertible matrix, with a negative determinant if `reflection`.
template <class T, int Dim>
Eigen::Matrix<T, Dim, Dim> some_matrix(bool reflection) {
  Eigen::Matrix<T, Dim, Dim> A;
  for (int r = 0; r < Dim; ++r)
    for (int s = 0; s < Dim; ++s) A(r, s) = r == s ? T(1.5) + T(0.25) * T(r) : T(0.2) * T(r - s) + T(0.1);
  if (reflection) A.row(0) *= T(-1);
  return A;
}

/// A mesh and a space on it, kept together so that a test can build both in one expression. The space keeps the
/// address of the mesh, so the holder cannot move.
template <class T, int Dim, int SpaceDim>
class WithMesh {
 public:
  WithMesh(Mesh<T, Dim, SpaceDim> mesh, Family family, Orders orders, const SpaceOptions& options = {})
      : mesh_(std::move(mesh)), space_(mesh_, family, orders, options) {}
  WithMesh(const WithMesh&) = delete;
  const FunctionSpace<T, Dim, SpaceDim>& operator*() const noexcept { return space_; }

 private:
  Mesh<T, Dim, SpaceDim> mesh_;
  FunctionSpace<T, Dim, SpaceDim> space_;
};

// --- errors ---

/// Message of the std::invalid_argument thrown by f, or "" if it throws nothing.
template <class F>
std::string error_of(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument& error) {
    return error.what();
  }
  return "";
}

inline bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// --- values ---

/// Tolerance of values computed in two ways, relative to their size: about 1e-3 in float, 1e-9 in double.
template <class T>
T value_tolerance() {
  return std::is_same_v<T, float> ? T(2e-3) : T(1e-9);
}

/// Largest entry of a matrix in absolute value, at least 1.
template <class Derived>
typename Derived::Scalar scale_of(const Eigen::MatrixBase<Derived>& m) {
  using S = typename Derived::Scalar;
  return m.size() == 0 ? S(1) : std::max(S(1), m.cwiseAbs().maxCoeff());
}

/// Reference points in a cell (Dim x m) of the points eta of one of its facets ((Dim - 1) x m), given in the reference
/// orientation of the mesh facet: both cells of an interior facet get the same physical points, in the same order.
template <class T, int Dim, int SpaceDim>
PointMatrix<T, Dim> facet_points(const Mesh<T, Dim, SpaceDim>& mesh, const CellEntity& side,
                                 const PointMatrix<T, Dim - 1>& eta) {
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(mesh.cell_shape(side.cell));
  const AffineMap<T, Dim, Dim - 1>& facet = reference.template entity_map<Dim - 1>(side.entity);
  PointMatrix<T, Dim> xi(Dim, eta.cols());
  for (Eigen::Index j = 0; j < eta.cols(); ++j) xi.col(j) = facet.origin;
  if constexpr (Dim > 1) {
    // orientation_map takes the coordinates in the cell's order to the coordinates in the order of the mesh facet.
    const int o = mesh.cell_entity_orientations(side.cell, Dim - 1)[side.entity];
    const AffineMap<T, Dim - 1, Dim - 1>& orientation =
        orientation_map<T, Dim - 1>(reference.entity_shape(Dim - 1, side.entity), o);
    const Eigen::Matrix<T, Dim - 1, Dim - 1> inverse = orientation.jacobian.inverse();
    for (Eigen::Index j = 0; j < eta.cols(); ++j)
      xi.col(j) += facet.jacobian * (inverse * (eta.col(j) - orientation.origin));
  }
  return xi;
}

/// Unit outward conormals of facet `facet` of the cell of `values` at its points (J^+T n_ref, normalised): the outward
/// normals of a plane or volume cell, the outward normals in the tangent plane of a surface cell. SpaceDim x n.
template <class T, int Dim, int SpaceDim>
Matrix<T> outward_conormals(const CellValues<T, Dim, SpaceDim>& values, int facet) {
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(values.space().mesh().cell_shape(values.cell()));
  const std::vector<Jacobian<T, SpaceDim, Dim>> K = inverse_transposes(values.jacobians());
  Matrix<T> m(SpaceDim, values.num_points());
  for (int q = 0; q < values.num_points(); ++q)
    m.col(q) = (K[static_cast<std::size_t>(q)] * reference.outward_normal(facet)).normalized();
  return m;
}

/// Tangent vectors of facet `facet` of the cell of `values` at its points: J times the columns of the facet map,
/// SpaceDim x ((Dim - 1) n), the Dim - 1 vectors of point q side by side.
template <class T, int Dim, int SpaceDim>
Matrix<T> facet_tangents(const CellValues<T, Dim, SpaceDim>& values, int facet) {
  const ReferenceElement<T, Dim>& reference = reference_element<T, Dim>(values.space().mesh().cell_shape(values.cell()));
  const AffineMap<T, Dim, Dim - 1>& map = reference.template entity_map<Dim - 1>(facet);
  Matrix<T> t(SpaceDim, (Dim - 1) * values.num_points());
  for (int q = 0; q < values.num_points(); ++q)
    t.middleCols((Dim - 1) * q, Dim - 1) = values.jacobians()[static_cast<std::size_t>(q)] * map.jacobian;
  return t;
}

/// Row of each global DOF in a CellValues.
template <class T, int Dim, int SpaceDim>
std::map<Index, int> rows_of(const CellValues<T, Dim, SpaceDim>& values) {
  std::map<Index, int> rows;
  for (int i = 0; i < values.size(); ++i) rows[values.dofs()[i]] = i;
  return rows;
}

/// Largest mismatch, relative to the size of the traces, of the global functions of a space across the interior
/// facets of its mesh, both cells evaluated at the same points of each facet:
/// - scalar families: the values;
/// - H(div): the normal components, u . m_a + u . m_b = 0 with m_a and m_b the outward conormals of the two cells
///   (opposite on plane and volume meshes; on surfaces they lie in the tangent plane of each cell);
/// - H(curl): the tangential components, u . t for the tangent vectors t of the facet.
/// A function missing from a cell counts as zero there. `facets` receives the number of facets checked. The cells are
/// evaluated by a cell reinit at the points given by facet_points, or with `facet_reinit` by the facet reinit, whose
/// normals then replace outward_conormals.
template <class T, int Dim, int SpaceDim>
T continuity_error(const FunctionSpace<T, Dim, SpaceDim>& space, int& facets, bool facet_reinit = false) {
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues<T, Dim, SpaceDim> a(space), b(space);
  const bool hdiv = detail::is_hdiv(space.family());
  const bool hcurl = detail::is_hcurl(space.family());
  T error = 0;
  facets = 0;
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, f);
    if (cells.size() != 2) continue;
    const CellEntity sa = cells[0], sb = cells[1];
    const Shape shape = reference_element<T, Dim>(mesh.cell_shape(sa.cell)).entity_shape(Dim - 1, sa.entity);
    const QuadratureRule<T, Dim - 1>& rule = quadrature<T, Dim - 1>(shape, 3);
    if (facet_reinit) {
      a.reinit(sa.cell, sa.entity, rule);
      b.reinit(sb.cell, sb.entity, rule);
    } else {
      a.reinit(sa.cell, facet_points(mesh, sa, rule.points()));
      b.reinit(sb.cell, facet_points(mesh, sb, rule.points()));
    }
    EXPECT_LE((a.points() - b.points()).norm(), value_tolerance<T>() * scale_of(a.points())) << "facet " << f;
    const int n = a.num_points();
    // Traces of the rows of one side: one column per component and point.
    Matrix<T> tangents;
    if (hcurl) tangents = facet_tangents(a, sa.entity);
    const auto traces = [&](const CellValues<T, Dim, SpaceDim>& values, int facet) {
      const auto bf = values.bf();
      if (hdiv) {
        const Matrix<T> m = facet_reinit ? Matrix<T>(values.normals()) : outward_conormals(values, facet);
        Matrix<T> t(values.size(), n);
        for (int q = 0; q < n; ++q) t.col(q) = bf[q] * m.col(q);
        return t;
      }
      if (hcurl) {
        Matrix<T> t(values.size(), (Dim - 1) * n);
        for (int q = 0; q < n; ++q) t.middleCols((Dim - 1) * q, Dim - 1) = bf[q] * tangents.middleCols((Dim - 1) * q, Dim - 1);
        return t;
      }
      return Matrix<T>(bf.matrix());
    };
    const Matrix<T> ta = traces(a, sa.entity), tb = traces(b, sb.entity);
    const T sign = hdiv ? T(-1) : T(1);  // relation: trace_a = sign trace_b
    const std::map<Index, int> rows_a = rows_of(a), rows_b = rows_of(b);
    std::map<Index, bool> dofs;
    for (const auto& [g, row] : rows_a) dofs[g] = true;
    for (const auto& [g, row] : rows_b) dofs[g] = true;
    const T scale = std::max(scale_of(ta), scale_of(tb));
    for (const auto& [g, unused] : dofs) {
      const auto in_a = rows_a.find(g), in_b = rows_b.find(g);
      Vector<T> difference = Vector<T>::Zero(ta.cols());
      if (in_a != rows_a.end()) difference += ta.row(in_a->second).transpose();
      if (in_b != rows_b.end()) difference -= sign * tb.row(in_b->second).transpose();
      error = std::max(error, difference.cwiseAbs().maxCoeff() / scale);
    }
    ++facets;
  }
  return error;
}

// --- finite differences ---

/// Step of the finite differences: their truncation error is O(h^4), their rounding error O(epsilon / h).
template <class T>
T step() {
  return std::is_same_v<T, float> ? T(0.05) : T(1e-3);
}

/// Tolerance of a finite difference against the exact derivative, relative to the size of the values.
template <class T>
T difference_tolerance() {
  return std::is_same_v<T, float> ? T(5e-3) : T(1e-7);
}

/// Point xi followed, for each reference direction a, by xi + 2h e_a, xi + h e_a, xi - h e_a and xi - 2h e_a.
template <class T, int Dim>
PointMatrix<T, Dim> stencil(const Eigen::Matrix<T, Dim, 1>& xi, T h) {
  PointMatrix<T, Dim> points(Dim, 1 + 4 * Dim);
  points.col(0) = xi;
  const T offsets[4] = {2 * h, h, -h, -2 * h};
  for (int a = 0; a < Dim; ++a)
    for (int k = 0; k < 4; ++k) {
      points.col(1 + 4 * a + k) = xi;
      points(a, 1 + 4 * a + k) += offsets[k];
    }
  return points;
}

/// Derivative along reference direction a of a quantity known at the points of stencil(): quantity(k) is its value
/// at point k (any matrix). Central differences of order 4.
template <class T, class Quantity>
Matrix<T> difference(const Quantity& quantity, int a, T h) {
  return (-Matrix<T>(quantity(1 + 4 * a)) + T(8) * Matrix<T>(quantity(2 + 4 * a)) -
          T(8) * Matrix<T>(quantity(3 + 4 * a)) + Matrix<T>(quantity(4 + 4 * a))) /
         (T(12) * h);
}

/// A point inside the reference element of a shape, away from its symmetries, where finite differences of step 2h
/// stay inside.
template <class T, int Dim>
Eigen::Matrix<T, Dim, 1> inner_point(Shape shape) {
  Eigen::Matrix<T, Dim, 1> xi = reference_element<T, Dim>(shape).centroid();
  const T shift[3] = {T(0.03), T(-0.02), T(0.01)};
  for (int a = 0; a < Dim; ++a) xi(a) += shift[a];
  return xi;
}

}  // namespace fe::test
