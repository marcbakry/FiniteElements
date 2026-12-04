#pragma once
/// \file
/// Implementation of space_constraints.hpp.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

/// True if Scalar, the scalar of the constraints, may go with the real T of a space: T or std::complex<T>.
template <class Scalar, class T>
constexpr bool is_scalar_of = std::is_same_v<Scalar, T> || std::is_same_v<Scalar, std::complex<T>>;

/// Throws if the DOFs of the space, from unknown `first`, do not fit in the unknowns of the constraints.
template <class Scalar, class T, int Dim, int SpaceDim>
void check_block(const char* function, const AffineConstraints<Scalar>& constraints,
                 const FunctionSpace<T, Dim, SpaceDim>& space, Index first) {
  if (first < 0 || first > constraints.num_dofs() - space.num_dofs())
    invalid_argument(std::string(function) + ": the " + std::to_string(space.num_dofs()) +
                     " DOFs of the space from unknown " + std::to_string(first) + " do not fit in the " +
                     std::to_string(constraints.num_dofs()) + " unknowns of the constraints");
}

/// Warns for each of the colours that no facet has.
template <class T, int Dim, int SpaceDim>
void warn_missing_colors(const char* function, const FunctionSpace<T, Dim, SpaceDim>& space,
                         const std::vector<int>& colors) {
  if (colors.empty()) return;
  // The colours of dimension 0 are those of the nodes.
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  const std::vector<int>& facet_colors = mesh.colors(Dim - 1);
  std::vector<char> found(colors.size(), 0);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const int color = facet_colors[static_cast<std::size_t>(Dim == 1 ? mesh.vertex_node(f) : f)];
    for (std::size_t k = 0; k < colors.size(); ++k)
      if (colors[k] == color) found[k] = 1;
  }
  for (std::size_t k = 0; k < colors.size(); ++k)
    if (!found[k]) warn(std::string(function) + ": no facet has the colour " + std::to_string(colors[k]));
}

/// Throws for the families without a trace (DG and DG_points).
template <class T, int Dim, int SpaceDim>
void check_has_trace(const FunctionSpace<T, Dim, SpaceDim>& space) {
  const Family family = space.family();
  if (family == Family::DG || family == Family::DG_points)
    invalid_argument(std::string("constrain_trace: ") + name(family) +
                     " has no trace; its boundary conditions are weak, in the forms");
}

/// The checks of both versions of constrain_trace, made before any constraint is added, and the warning for the colours
/// that no facet has.
template <class Scalar, class T, int Dim, int SpaceDim>
void check_trace(const AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                 const std::vector<int>& colors, Index first) {
  check_has_trace(space);
  check_block("constrain_trace", constraints, space, first);
  warn_missing_colors("constrain_trace", space, colors);
}

/// The DOFs of the trace of f on the facets of the colours, in a vector of the whole space (zero elsewhere), as
/// constrain_trace sets them: interpolate_boundary of module 3, or the flux of an H(div) space. A complex f is
/// interpolated as two real functions, its real and imaginary parts.
template <class Scalar, class T, int Dim, int SpaceDim, class F>
Vector<Scalar> trace_dofs(const FunctionSpace<T, Dim, SpaceDim>& space, F& f, const std::vector<int>& colors) {
  // The DOFs of the trace of a real function g, as module 3 writes them.
  const auto trace = [&space, &colors](auto&& g, Vector<T>& u) {
    u = Vector<T>::Zero(space.num_dofs());
    if (is_hdiv(space.family()))
      interpolate_boundary_flux("constrain_trace", space, g, u, colors);
    else
      fe::interpolate_boundary(space, g, u, colors);
  };
  if constexpr (std::is_same_v<Scalar, T>) {
    Vector<T> u;
    trace(f, u);
    return u;
  } else {
    // The real and imaginary parts, each a real function interpolated by module 3.
    Matrix<Scalar> buffer;
    const auto part = [&f, &buffer](bool imaginary) {
      return [&f, &buffer, imaginary](PointsIn<T, SpaceDim> x, MatrixOut<T> values) {
        buffer.resize(values.rows(), values.cols());
        f(x, MatrixOut<Scalar>(buffer));
        if (imaginary)
          values = buffer.imag();
        else
          values = buffer.real();
      };
    };
    Vector<T> re, im;
    trace(part(false), re);
    trace(part(true), im);
    Vector<Scalar> u(re.size());
    for (Eigen::Index j = 0; j < u.size(); ++j) u(j) = Scalar(re(j), im(j));
    return u;
  }
}

/// A point, as "(x, y)", for messages.
template <class Derived>
std::string point_text(const Eigen::MatrixBase<Derived>& x) {
  std::ostringstream text;
  text << '(';
  for (Eigen::Index a = 0; a < x.size(); ++a) text << (a > 0 ? ", " : "") << x(a);
  text << ')';
  return text.str();
}

/// The partner of each source DOF for constrain_periodic: the target DOF whose point lies at the image of the point of
/// the source, within `tolerance`. Throws std::invalid_argument, before anything is constrained, if a source has no
/// partner or several, if two sources have the same partner, or if some targets are no partner (the DOFs of the two
/// sides do not match). The targets are sorted along the axis where their points spread most, so that each source
/// looks only at the targets whose coordinate on that axis is within the tolerance.
template <class T, int SpaceDim>
std::vector<Index> periodic_partners(const PointMatrix<T, SpaceDim>& points, const std::vector<Index>& sources,
                                     const std::vector<Index>& targets, const Matrix<T>& images, T tolerance) {
  const auto column = [&points](Index dof) { return points.col(dof); };
  int axis = 0;
  if (!targets.empty()) {
    Eigen::Matrix<T, SpaceDim, 1> low = column(targets[0]), high = low;
    for (const Index t : targets) {
      low = low.cwiseMin(column(t));
      high = high.cwiseMax(column(t));
    }
    (high - low).maxCoeff(&axis);
  }
  std::vector<Index> order = targets;
  std::sort(order.begin(), order.end(), [&](Index a, Index b) {
    return points(axis, a) < points(axis, b) || (points(axis, a) == points(axis, b) && a < b);
  });

  std::vector<Index> partners(sources.size(), -1);
  for (std::size_t s = 0; s < sources.size(); ++s) {
    const auto image = images.col(static_cast<Eigen::Index>(s));
    const T low = image(axis) - tolerance;
    auto k = std::lower_bound(order.begin(), order.end(), low,
                              [&](Index t, T value) { return points(axis, t) < value; });
    std::vector<Index> found;
    for (; k != order.end() && points(axis, *k) <= image(axis) + tolerance; ++k)
      if ((column(*k) - image).norm() <= tolerance) found.push_back(*k);
    const std::string where =
        "constrain_periodic: DOF " + std::to_string(sources[s]) + " at " + point_text(column(sources[s]));
    if (found.empty()) {
      std::ostringstream text;
      text << where << " has no partner: no DOF of the target colours lies at its image " << point_text(image);
      if (targets.empty()) {
        text << " (the target colours have no DOF)";
      } else {
        T nearest = std::numeric_limits<T>::infinity();
        for (const Index t : targets) nearest = std::min(nearest, T((column(t) - image).norm()));
        text << "; the nearest is at distance " << nearest;
      }
      invalid_argument(text.str());
    }
    if (found.size() > 1)
      invalid_argument(where + " has several partners at its image " + point_text(image) + ": DOFs " +
                       std::to_string(found[0]) + " and " + std::to_string(found[1]));
    partners[s] = found[0];
  }

  // One-to-one: two sources never share a partner, and every target is one.
  std::vector<std::pair<Index, std::size_t>> taken(sources.size());
  for (std::size_t s = 0; s < sources.size(); ++s) taken[s] = {partners[s], s};
  std::sort(taken.begin(), taken.end());
  for (std::size_t s = 1; s < taken.size(); ++s)
    if (taken[s].first == taken[s - 1].first)
      invalid_argument("constrain_periodic: DOFs " + std::to_string(sources[taken[s - 1].second]) + " and " +
                       std::to_string(sources[taken[s].second]) + " have the same partner " +
                       std::to_string(taken[s].first) + ": the transform is not one-to-one on these DOFs");
  if (targets.size() != sources.size())
    invalid_argument("constrain_periodic: the colours have " + std::to_string(sources.size()) +
                     " DOFs and the target colours " + std::to_string(targets.size()) +
                     ", so some DOFs of the target colours are no image: the DOFs of the two sides do not match");
  return partners;
}

/// The DOFs of the colours (first) and their partners among the DOFs of the target colours (second), for
/// constrain_periodic: the partner of a DOF lies at the image of its point by the transform, within sqrt(epsilon)
/// times the diagonal of the bounding box of the mesh. Warns for the colours that no facet has; throws as
/// periodic_partners.
template <class T, int Dim, int SpaceDim, class Transform>
std::pair<std::vector<Index>, std::vector<Index>> periodic_pairs(const FunctionSpace<T, Dim, SpaceDim>& space,
                                                                 const std::vector<int>& colors,
                                                                 const std::vector<int>& target_colors,
                                                                 Transform& transform) {
  warn_missing_colors("constrain_periodic", space, colors);
  warn_missing_colors("constrain_periodic", space, target_colors);
  std::vector<Index> sources = space.boundary_dofs(colors);
  const std::vector<Index> targets = space.boundary_dofs(target_colors);
  const PointMatrix<T, SpaceDim> points = space.dof_points();

  // The images of the points of the sources, matched within a tolerance relative to the size of the mesh.
  PointMatrix<T, SpaceDim> x(SpaceDim, static_cast<Eigen::Index>(sources.size()));
  for (std::size_t s = 0; s < sources.size(); ++s) x.col(static_cast<Eigen::Index>(s)) = points.col(sources[s]);
  Matrix<T> images(SpaceDim, x.cols());
  const PointsIn<T, SpaceDim> in(x);
  MatrixOut<T> out(images);
  transform(in, out);
  const PointMatrix<T, SpaceDim>& nodes = space.mesh().nodes();
  const T diagonal = nodes.cols() > 0 ? T((nodes.rowwise().maxCoeff() - nodes.rowwise().minCoeff()).norm()) : T(0);
  std::vector<Index> partners = periodic_partners(points, sources, targets, images,
                                                  T(std::sqrt(std::numeric_limits<T>::epsilon())) * diagonal);
  return {std::move(sources), std::move(partners)};
}

// --- products ---

/// Throws unless the field is one of the product.
template <class T, int Dim, int SpaceDim>
void check_field_of(const char* function, const ProductSpace<T, Dim, SpaceDim>& product, int field) {
  if (field < 0 || field >= product.num_fields())
    invalid_argument(std::string(function) + ": field " + std::to_string(field) + " out of range (" +
                     std::to_string(product.num_fields()) + (product.num_fields() == 1 ? " field)" : " fields)"));
}

/// The copies [first, last) that `copy` selects: one copy, or every copy for all_copies. Throws if the field or the
/// copy is out of range.
template <class T, int Dim, int SpaceDim>
std::pair<int, int> copy_range(const char* function, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                               int copy) {
  check_field_of(function, product, field);
  const int copies = product.copies(field);
  if (copy == all_copies) return {0, copies};
  if (copy < 0 || copy >= copies)
    invalid_argument(std::string(function) + ": copy " + std::to_string(copy) + " of field " + std::to_string(field) +
                     " out of range (" + std::to_string(copies) + (copies == 1 ? " copy" : " copies") +
                     "; all_copies for every copy)");
  return {copy, copy + 1};
}

/// Throws if the DOFs of the product, from unknown `first`, do not fit in the unknowns of the constraints.
template <class Scalar, class T, int Dim, int SpaceDim>
void check_product_block(const char* function, const AffineConstraints<Scalar>& constraints,
                         const ProductSpace<T, Dim, SpaceDim>& product, Index first) {
  if (first < 0 || first > constraints.num_dofs() - product.num_dofs())
    invalid_argument(std::string(function) + ": the " + std::to_string(product.num_dofs()) +
                     " DOFs of the product from unknown " + std::to_string(first) + " do not fit in the " +
                     std::to_string(constraints.num_dofs()) + " unknowns of the constraints");
}

/// Throws unless the field is a vector field: a scalar point family (Lagrange or Serendipity) with SpaceDim copies.
template <class T, int Dim, int SpaceDim>
void check_vector_field(const char* function, const ProductSpace<T, Dim, SpaceDim>& product, int field) {
  check_field_of(function, product, field);
  const Family family = product.space(field).family();
  const int copies = product.copies(field);
  if (!is_h1(family) || copies != SpaceDim)
    invalid_argument(std::string(function) + ": field " + std::to_string(field) + " is " + name(family) + " with " +
                     std::to_string(copies) + (copies == 1 ? " copy" : " copies") +
                     ", not a vector field (Lagrange or Serendipity with " + std::to_string(SpaceDim) + " copies)");
}

/// Constrains the copies of one DOF, the unknowns `unknowns` (one per column of A), by the conditions A u = b (one row
/// per condition), by Gauss-Jordan elimination with complete pivoting: each independent condition constrains the copy
/// of its pivot in terms of the copies that no condition constrains, which are its masters. A condition that depends on
/// the others within sqrt(epsilon) is dropped. A and b are overwritten.
template <class Scalar>
void constrain_copies(AffineConstraints<Scalar>& constraints, const std::vector<Index>& unknowns, Matrix<Scalar>& A,
                      Vector<Scalar>& b) {
  using Real = typename Eigen::NumTraits<Scalar>::Real;
  const Eigen::Index m = A.rows(), n = A.cols();
  const Real scale = A.size() > 0 ? std::max(Real(1), Real(A.cwiseAbs().maxCoeff())) : Real(1);
  const Real tolerance = std::sqrt(std::numeric_limits<Real>::epsilon()) * scale;
  std::vector<char> row_done(static_cast<std::size_t>(m), 0), column_done(static_cast<std::size_t>(n), 0);
  std::vector<std::pair<Eigen::Index, Eigen::Index>> pivots;
  for (;;) {
    Real best = 0;
    Eigen::Index row = -1, column = -1;
    for (Eigen::Index i = 0; i < m; ++i) {
      if (row_done[static_cast<std::size_t>(i)]) continue;
      for (Eigen::Index c = 0; c < n; ++c)
        if (!column_done[static_cast<std::size_t>(c)] && std::abs(A(i, c)) > best) {
          best = std::abs(A(i, c));
          row = i;
          column = c;
        }
    }
    if (row < 0 || best <= tolerance) break;
    const Scalar pivot = A(row, column);
    A.row(row) /= pivot;
    b(row) /= pivot;
    for (Eigen::Index i = 0; i < m; ++i) {
      if (i == row) continue;
      const Scalar s = A(i, column);
      if (s == Scalar(0)) continue;
      A.row(i) -= s * A.row(row);
      b(i) -= s * b(row);
      A(i, column) = Scalar(0);
    }
    row_done[static_cast<std::size_t>(row)] = 1;
    column_done[static_cast<std::size_t>(column)] = 1;
    pivots.emplace_back(row, column);
  }
  // Coefficients of the size of rounding errors (the row is scaled to a pivot of 1) are no masters.
  const Real negligible = 4 * std::numeric_limits<Real>::epsilon();
  std::vector<std::pair<Index, Scalar>> terms;
  for (const auto& [row, column] : pivots) {
    terms.clear();
    for (Eigen::Index c = 0; c < n; ++c)
      if (!column_done[static_cast<std::size_t>(c)] && std::abs(A(row, c)) > negligible)
        terms.emplace_back(unknowns[static_cast<std::size_t>(c)], -A(row, c));
    constraints.constrain(unknowns[static_cast<std::size_t>(column)], terms, b(row));
  }
}

/// The largest order of a set of orders over the Dim directions.
inline int largest_order(const Orders& orders, int dim) {
  int largest = 0;
  for (int a = 0; a < dim; ++a) largest = std::max(largest, orders[a]);
  return largest;
}

/// Both versions of constrain_normal_component; g writes the data at the points of the DOFs, unless `homogeneous`.
template <class Scalar, class T, int Dim, int SpaceDim, class G>
void normal_component(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                      G& g, bool homogeneous, const std::vector<int>& colors, Index first, T corner_angle) {
  const char* function = "constrain_normal_component";
  check_vector_field(function, product, field);
  if (Dim != SpaceDim)
    invalid_argument(std::string(function) + ": the cells have dimension " + std::to_string(Dim) +
                     " in a space of dimension " + std::to_string(SpaceDim) +
                     "; the normal component of a vector field needs cells of the dimension of the space");
  const T half_turn = T(3.14159265358979323846);
  if (!(corner_angle > T(0) && corner_angle <= half_turn)) {
    std::ostringstream text;
    text << function << ": the corner angle " << corner_angle << " is not in (0, pi]";
    invalid_argument(text.str());
  }
  check_product_block(function, constraints, product, first);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();

  // The selected facets, as module 3 selects them (every boundary facet without colours), each seen from its first
  // cell. Every facet is checked before anything is constrained.
  struct SelectedFacet {
    CellEntity side;
    bool interior;
  };
  std::vector<SelectedFacet> facets;
  const std::vector<int>& facet_colors = mesh.colors(Dim - 1);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, f);
    const bool interior = !(cells.size() == 1 && mesh.neighbours(cells[0].cell, cells[0].entity).size() == 0);
    // The colours of dimension 0 are those of the nodes.
    const int color = colors.empty() ? 0 : facet_colors[static_cast<std::size_t>(Dim == 1 ? mesh.vertex_node(f) : f)];
    const bool selected = colors.empty() ? !interior : std::find(colors.begin(), colors.end(), color) != colors.end();
    if (!selected) continue;
    if (interior && !homogeneous)
      invalid_argument(std::string(function) + ": the facet " + std::to_string(f) + " (colour " +
                       std::to_string(color) +
                       ") is inside the mesh, where the direction of the normal is not defined; the version without "
                       "g accepts it, for an impermeable wall");
    facets.push_back(SelectedFacet{cells[0], interior});
  }
  warn_missing_colors(function, space, colors);

  // For each DOF of the facets and each facet around it: the integrals of phi_j n (the consistent normal), of
  // phi_j^2 n (the normal near the DOF) and of |phi_j|, exact for the first two with a rule of degree p + 2 q (phi_j
  // of degree p times n dA, a polynomial of degree 2 q - 1 or less for cells of order q).
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  struct Contribution {
    Point consistent, near;
    T magnitude;
    bool interior;
  };
  const std::vector<Index> dofs = space.boundary_dofs(colors);
  std::vector<Index> slot(static_cast<std::size_t>(space.num_dofs()), -1);
  for (std::size_t s = 0; s < dofs.size(); ++s) slot[static_cast<std::size_t>(dofs[s])] = static_cast<Index>(s);
  std::vector<std::vector<Contribution>> contributions(dofs.size());
  CellValues<T, Dim, SpaceDim> values(space);
  const int p = largest_order(space.orders(), Dim);
  for (const SelectedFacet& facet : facets) {
    const Index cell = facet.side.cell;
    const int degree = p + 2 * largest_order(mesh.cell_orders(cell), Dim);
    const Shape shape = reference_element<T, Dim>(mesh.cell_shape(cell)).entity_shape(Dim - 1, facet.side.entity);
    values.reinit(cell, facet.side.entity, quadrature<T, Dim - 1>(shape, degree));
    const auto bf = values.bf();
    const VectorView<T> w = values.weights();
    const MatrixView<T> normals = values.normals();
    const Span<Index> cell_dofs = values.dofs();
    // A function of the cell whose trace on the facet is zero evaluates to rounding errors there: it is no part of the
    // facet, whose functions have an integral of |phi| of a fraction of its area.
    const T negligible = std::sqrt(std::numeric_limits<T>::epsilon()) * w.sum();
    for (int i = 0; i < values.size(); ++i) {
      const Index s = slot[static_cast<std::size_t>(cell_dofs[i])];
      if (s < 0) continue;
      Contribution k{Point::Zero(), Point::Zero(), T(0), facet.interior};
      for (int q = 0; q < values.num_points(); ++q) {
        const T phi = bf[q](i, 0);
        k.consistent += (w(q) * phi) * normals.col(q);
        k.near += (w(q) * phi * phi) * normals.col(q);
        k.magnitude += w(q) * std::abs(phi);
      }
      if (k.magnitude > negligible) contributions[static_cast<std::size_t>(s)].push_back(k);
    }
  }

  // The data at the points of the DOFs.
  Matrix<Scalar> data = Matrix<Scalar>::Zero(1, static_cast<Eigen::Index>(dofs.size()));
  if (!homogeneous && !dofs.empty()) {
    const PointMatrix<T, SpaceDim> points = space.dof_points();
    PointMatrix<T, SpaceDim> x(SpaceDim, static_cast<Eigen::Index>(dofs.size()));
    for (std::size_t s = 0; s < dofs.size(); ++s) x.col(static_cast<Eigen::Index>(s)) = points.col(dofs[s]);
    g(PointsIn<T, SpaceDim>(x), MatrixOut<Scalar>(data));
  }

  // The facets around each DOF in groups of close normals, one condition per group.
  struct Group {
    Point direction, consistent, near;
    T magnitude;
    bool interior;
  };
  const T cosine = std::cos(corner_angle);
  std::vector<Group> groups;
  Matrix<Scalar> A;
  Vector<Scalar> b;
  std::vector<Index> unknowns(static_cast<std::size_t>(SpaceDim));
  for (std::size_t s = 0; s < dofs.size(); ++s) {
    groups.clear();
    for (const Contribution& k : contributions[s]) {
      const T length = k.near.norm();
      if (length == T(0)) continue;
      const Point direction = k.near / length;
      bool joined = false;
      for (Group& group : groups) {
        // Inside the mesh, the normal of a facet points out of its first cell: its sign is no information.
        T c = direction.dot(group.direction);
        T sign = T(1);
        if (c < T(0) && (k.interior || group.interior)) {
          c = -c;
          sign = T(-1);
        }
        if (c <= cosine) continue;
        group.consistent += sign * k.consistent;
        group.near += sign * k.near;
        group.magnitude += k.magnitude;
        group.interior = group.interior || k.interior;
        group.direction = group.near.normalized();
        joined = true;
        break;
      }
      if (!joined) groups.push_back(Group{direction, k.consistent, k.near, k.magnitude, k.interior});
    }
    if (groups.empty()) continue;
    A.resize(static_cast<Eigen::Index>(groups.size()), SpaceDim);
    b.resize(static_cast<Eigen::Index>(groups.size()));
    for (std::size_t r = 0; r < groups.size(); ++r) {
      const Group& group = groups[r];
      // The consistent normal, unless it is small or turns away from the normal near the DOF.
      Point normal = group.direction;
      const T length = group.consistent.norm();
      if (length >= T(0.1) * group.magnitude && group.consistent.dot(group.direction) > cosine * length)
        normal = group.consistent / length;
      for (int a = 0; a < SpaceDim; ++a) A(static_cast<Eigen::Index>(r), a) = Scalar(normal(a));
      b(static_cast<Eigen::Index>(r)) = data(0, static_cast<Eigen::Index>(s));
    }
    for (int c = 0; c < SpaceDim; ++c) unknowns[static_cast<std::size_t>(c)] = first + product.dof(field, c, dofs[s]);
    constrain_copies(constraints, unknowns, A, b);
  }
}

}  // namespace detail

template <class Scalar, class T, int Dim, int SpaceDim, class F, class>
void constrain_trace(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space, F&& f,
                     const std::vector<int>& colors, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_trace: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "space");
  detail::check_trace(constraints, space, colors, first);
  const Vector<Scalar> u = detail::trace_dofs<Scalar>(space, f, colors);
  for (const Index j : space.boundary_dofs(colors)) constraints.constrain(first + j, u(j));
}

template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                     const std::vector<int>& colors, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_trace: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "space");
  detail::check_trace(constraints, space, colors, first);
  for (const Index j : space.boundary_dofs(colors)) constraints.constrain(first + j);
}

template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const FunctionSpace<T, Dim, SpaceDim>& space,
                        const std::vector<int>& colors, const std::vector<int>& target_colors, Transform&& transform,
                        detail::NoDeduction<Scalar> factor, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_periodic: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "space");
  if (!detail::is_h1(space.family()))
    detail::invalid_argument(std::string("constrain_periodic: ") + detail::name(space.family()) +
                             " is not a scalar point family (Lagrange or Serendipity)");
  detail::check_block("constrain_periodic", constraints, space, first);
  const auto [sources, partners] = detail::periodic_pairs(space, colors, target_colors, transform);
  for (std::size_t s = 0; s < sources.size(); ++s) {
    const Index j = sources[s], k = partners[s];
    if (j != k)
      constraints.constrain(first + j, {{first + k, factor}});
    else if (factor != Scalar(1))
      constraints.constrain(first + j);  // x_j = factor x_j with factor != 1: x_j = 0
  }
}

// --- products ---

template <class Scalar, class T, int Dim, int SpaceDim, class F, class>
void constrain_trace(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                     int copy, F&& f, const std::vector<int>& colors, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_trace: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "spaces");
  const auto [copy_begin, copy_end] = detail::copy_range("constrain_trace", product, field, copy);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  detail::check_has_trace(space);
  detail::check_product_block("constrain_trace", constraints, product, first);
  detail::warn_missing_colors("constrain_trace", space, colors);
  const std::vector<Index> dofs = space.boundary_dofs(colors);
  // With all_copies, the rows of copy c of f: the flux of an H(div) copy is one row.
  const int copies = product.copies(field);
  const int rows = detail::is_hdiv(space.family()) ? 1 : space.value_size();
  Matrix<Scalar> buffer;
  for (int c = copy_begin; c < copy_end; ++c) {
    auto copy_of_f = [&f, &buffer, c, copies, rows](PointsIn<T, SpaceDim> x, MatrixOut<Scalar> values) {
      buffer.resize(static_cast<Eigen::Index>(copies) * rows, x.cols());
      f(x, MatrixOut<Scalar>(buffer));
      values = buffer.middleRows(static_cast<Eigen::Index>(c) * rows, rows);
    };
    const Vector<Scalar> u = copy == all_copies ? detail::trace_dofs<Scalar>(space, copy_of_f, colors)
                                                : detail::trace_dofs<Scalar>(space, f, colors);
    for (const Index j : dofs) constraints.constrain(first + product.dof(field, c, j), u(j));
  }
}

template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_trace(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product, int field,
                     int copy, const std::vector<int>& colors, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_trace: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "spaces");
  const auto [copy_begin, copy_end] = detail::copy_range("constrain_trace", product, field, copy);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  detail::check_has_trace(space);
  detail::check_product_block("constrain_trace", constraints, product, first);
  detail::warn_missing_colors("constrain_trace", space, colors);
  const std::vector<Index> dofs = space.boundary_dofs(colors);
  for (int c = copy_begin; c < copy_end; ++c)
    for (const Index j : dofs) constraints.constrain(first + product.dof(field, c, j));
}

template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                        int field, int copy, const std::vector<int>& colors, const std::vector<int>& target_colors,
                        Transform&& transform, detail::NoDeduction<Scalar> factor, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_periodic: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "spaces");
  const auto [copy_begin, copy_end] = detail::copy_range("constrain_periodic", product, field, copy);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  if (!detail::is_h1(space.family()))
    detail::invalid_argument(std::string("constrain_periodic: ") + detail::name(space.family()) +
                             " is not a scalar point family (Lagrange or Serendipity)");
  detail::check_product_block("constrain_periodic", constraints, product, first);
  const auto [sources, partners] = detail::periodic_pairs(space, colors, target_colors, transform);
  for (int c = copy_begin; c < copy_end; ++c)
    for (std::size_t s = 0; s < sources.size(); ++s) {
      const Index j = first + product.dof(field, c, sources[s]), k = first + product.dof(field, c, partners[s]);
      if (j != k)
        constraints.constrain(j, {{k, factor}});
      else if (factor != Scalar(1))
        constraints.constrain(j);  // x_j = factor x_j with factor != 1: x_j = 0
    }
}

template <class Scalar, class T, int Dim, int SpaceDim, class Transform>
void constrain_periodic(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                        int field, const std::vector<int>& colors, const std::vector<int>& target_colors,
                        Transform&& transform, const detail::NoDeduction<Matrix<T>>& rotation,
                        detail::NoDeduction<Scalar> factor, Index first) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_periodic: the scalar of the constraints must be T or std::complex<T>, T being that of the "
                "spaces");
  detail::check_vector_field("constrain_periodic", product, field);
  if (rotation.rows() != SpaceDim || rotation.cols() != SpaceDim)
    detail::invalid_argument("constrain_periodic: the rotation is " + std::to_string(rotation.rows()) + " x " +
                             std::to_string(rotation.cols()) + "; a " + std::to_string(SpaceDim) + " x " +
                             std::to_string(SpaceDim) + " matrix is expected");
  const T departure =
      (rotation.transpose() * rotation - Matrix<T>::Identity(SpaceDim, SpaceDim)).cwiseAbs().maxCoeff();
  if (!(departure <= T(std::sqrt(std::numeric_limits<T>::epsilon())))) {
    std::ostringstream text;
    text << "constrain_periodic: the rotation is not orthogonal: the largest entry of R^T R - I is " << departure;
    detail::invalid_argument(text.str());
  }
  detail::check_product_block("constrain_periodic", constraints, product, first);
  const FunctionSpace<T, Dim, SpaceDim>& space = product.space(field);
  const auto [sources, partners] = detail::periodic_pairs(space, colors, target_colors, transform);

  std::vector<std::pair<Index, Scalar>> terms;
  std::vector<Index> unknowns(static_cast<std::size_t>(SpaceDim));
  Matrix<Scalar> M;
  Vector<Scalar> zero;
  for (std::size_t s = 0; s < sources.size(); ++s) {
    const Index j = sources[s], k = partners[s];
    if (j != k) {
      // u_{j,c} = factor sum over d of R_dc u_{k,d}
      for (int c = 0; c < SpaceDim; ++c) {
        terms.clear();
        for (int d = 0; d < SpaceDim; ++d)
          if (rotation(d, c) != T(0))
            terms.emplace_back(first + product.dof(field, d, k), factor * Scalar(rotation(d, c)));
        constraints.constrain(first + product.dof(field, c, j), terms);
      }
      continue;
    }
    // Its own image: (I - factor R^T) u_j = 0.
    for (int c = 0; c < SpaceDim; ++c) unknowns[static_cast<std::size_t>(c)] = first + product.dof(field, c, j);
    M = Matrix<Scalar>::Identity(SpaceDim, SpaceDim) - factor * rotation.transpose().template cast<Scalar>();
    zero = Vector<Scalar>::Zero(SpaceDim);
    detail::constrain_copies(constraints, unknowns, M, zero);
  }
}

template <class Scalar, class T, int Dim, int SpaceDim, class G, class>
void constrain_normal_component(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                                int field, G&& g, const std::vector<int>& colors, Index first,
                                detail::NoDeduction<T> corner_angle) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_normal_component: the scalar of the constraints must be T or std::complex<T>, T being "
                "that of the spaces");
  detail::normal_component(constraints, product, field, g, false, colors, first, corner_angle);
}

template <class Scalar, class T, int Dim, int SpaceDim>
void constrain_normal_component(AffineConstraints<Scalar>& constraints, const ProductSpace<T, Dim, SpaceDim>& product,
                                int field, const std::vector<int>& colors, Index first,
                                detail::NoDeduction<T> corner_angle) {
  static_assert(detail::is_scalar_of<Scalar, T>,
                "constrain_normal_component: the scalar of the constraints must be T or std::complex<T>, T being "
                "that of the spaces");
  const auto none = [](PointsIn<T, SpaceDim>, MatrixOut<Scalar>) {};
  detail::normal_component(constraints, product, field, none, true, colors, first, corner_angle);
}

}  // namespace fe
