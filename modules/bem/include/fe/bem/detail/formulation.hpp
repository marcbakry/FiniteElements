#pragma once
/// \file
/// What the ready-made formulations share: the checks of their interfaces and sources, the basis of the functions of
/// an open interface, and the integrals of their right sides.

#include <Eigen/SparseCore>

#include <algorithm>
#include <complex>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/assembly_impl.hpp"
#include "fe/bem/detail/cell_geometry.hpp"
#include "fe/bem/detail/locate.hpp"
#include "fe/bem/model.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/space/cell_values.hpp"

namespace fe::detail {

/// The id of the medium on one side of an interface (Side::inside or Side::outside).
template <class T, int SpaceDim>
int medium_on(const Interface<T, SpaceDim>& f, Side side) {
  return side == Side::inside ? f.inside : f.outside;
}

/// The basis of the functions that vanish on the edge of an open interface (their trace, or their flux): columns of the
/// identity. Null for a closed interface, where every function is kept.
template <class T, int Dim, int SpaceDim>
std::unique_ptr<Eigen::SparseMatrix<T>> interior_basis(const FunctionSpace<T, Dim, SpaceDim>& space) {
  const std::vector<Index> edge = space.boundary_dofs();  // sorted
  if (edge.empty()) return nullptr;
  std::vector<Eigen::Triplet<T>> entries;
  for (Index dof = 0; dof < space.num_dofs(); ++dof)
    if (!std::binary_search(edge.begin(), edge.end(), dof))
      entries.emplace_back(static_cast<int>(dof), static_cast<int>(entries.size()), T(1));
  auto basis = std::make_unique<Eigen::SparseMatrix<T>>(space.num_dofs(), static_cast<Index>(entries.size()));
  basis->setFromTriplets(entries.begin(), entries.end());
  return basis;
}

/// The pairs of vertices of two meshes at the same point: closer than `tolerance`. The vertices are sorted along a
/// direction in no particular position, so that the points of a plane are not all candidates.
template <class T, int Dim, int SpaceDim>
std::vector<std::pair<Index, Index>> common_vertices(const Mesh<T, Dim, SpaceDim>& a, const Mesh<T, Dim, SpaceDim>& b,
                                                     T tolerance) {
  using Point = Eigen::Matrix<T, SpaceDim, 1>;
  const Point slant = Eigen::Matrix<T, 3, 1>(T(0.6134), T(0.5327), T(0.5832)).template head<SpaceDim>();
  const auto sorted = [&slant](const Mesh<T, Dim, SpaceDim>& mesh) {
    std::vector<std::pair<T, Index>> along;
    for (Index v = 0; v < mesh.num_entities(0); ++v)
      along.emplace_back(slant.dot(mesh.nodes().col(mesh.vertex_node(v))), v);
    std::sort(along.begin(), along.end());
    return along;
  };
  const auto va = sorted(a), vb = sorted(b);
  std::vector<std::pair<Index, Index>> common;
  std::size_t first = 0;
  for (const auto& [s, v] : va) {
    while (first < vb.size() && vb[first].first < s - tolerance) ++first;
    for (std::size_t k = first; k < vb.size() && vb[k].first <= s + tolerance; ++k)
      if ((a.nodes().col(a.vertex_node(v)) - b.nodes().col(b.vertex_node(vb[k].second))).norm() <= tolerance)
        common.emplace_back(v, vb[k].second);
  }
  return common;
}

/// True if two meshes have a common edge (surfaces in space) or a common vertex (lines in the plane).
template <class T, int Dim, int SpaceDim>
bool share_facet(const Mesh<T, Dim, SpaceDim>& a, const Mesh<T, Dim, SpaceDim>& b) {
  if (a.num_cells() == 0 || b.num_cells() == 0) return false;
  const T size = std::max(a.size(0), b.size(0));
  const std::vector<std::pair<Index, Index>> common = common_vertices(a, b, contact_tolerance<T>() * size);
  if constexpr (Dim == 1) {
    return !common.empty();
  } else {
    if (common.size() < 2) return false;
    std::map<Index, Index> in_a, in_b;  // node -> number of the common point
    for (std::size_t k = 0; k < common.size(); ++k) {
      in_a.emplace(a.vertex_node(common[k].first), static_cast<Index>(k));
      in_b.emplace(b.vertex_node(common[k].second), static_cast<Index>(k));
    }
    const auto common_edges = [](const Mesh<T, Dim, SpaceDim>& mesh, const std::map<Index, Index>& point) {
      std::set<std::pair<Index, Index>> edges;
      for (Index e = 0; e < mesh.num_entities(1); ++e) {
        const Span<Index> ends = mesh.entity_vertices(1, e);
        const auto p = point.find(ends[0]), q = point.find(ends[1]);
        if (p != point.end() && q != point.end()) edges.insert(std::minmax(p->second, q->second));
      }
      return edges;
    };
    const auto ea = common_edges(a, in_a), eb = common_edges(b, in_b);
    return std::any_of(ea.begin(), ea.end(), [&eb](const auto& edge) { return eb.count(edge) > 0; });
  }
}

/// Throws std::invalid_argument for a model that no formulation takes: an interface with the same medium on both sides,
/// and two interfaces that meet along an edge (in 2D, at a vertex), where the functions of three sides or more would
/// have to be matched.
template <class Model>
void check_interfaces(const Model& model, const std::string& where) {
  for (int i = 0; i < model.num_interfaces(); ++i) {
    const auto& f = model.interface(i);
    if (f.inside == f.outside)
      invalid_argument(where + ": interface " + std::to_string(i) + " has the medium " + std::to_string(f.inside) +
                       " on both sides");
    for (int j = 0; j < i; ++j)
      if (share_facet(*f.mesh, *model.interface(j).mesh))
        invalid_argument(where + ": the interfaces " + std::to_string(j) + " and " + std::to_string(i) +
                         " meet along their cells (a junction). Interfaces between the same two media are one mesh; "
                         "junctions of three media are not handled yet");
  }
}

/// Throws std::invalid_argument for a null source, two sources with the same id, and a source in an unknown medium or
/// one without field.
template <class Model, class Source>
void check_sources(const Model& model, const std::vector<const Source*>& sources, const std::string& where) {
  std::set<int> ids;
  for (const Source* s : sources) {
    if (!s) invalid_argument(where + ": a source is null");
    if (!ids.insert(s->id()).second) invalid_argument(where + ": two sources have the id " + std::to_string(s->id()));
    if (!model.medium(s->medium()).has_field())
      invalid_argument(where + ": the source " + std::to_string(s->id()) + " is in the medium " +
                       std::to_string(s->medium()) + ", which has no field");
  }
}

/// The position of the source of an id. Throws std::invalid_argument for an unknown id.
template <class Source>
int source_column(const std::vector<const Source*>& sources, int id, const std::string& where) {
  for (std::size_t c = 0; c < sources.size(); ++c)
    if (sources[c]->id() == id) return static_cast<int>(c);
  invalid_argument(where + ": no source has the id " + std::to_string(id));
}

/// Sizes an empty right side with zeros; throws std::invalid_argument for a filled one of another size.
template <class S>
void prepare_right_sides(Matrix<S>& B, Index rows, std::size_t sources, const std::string& where) {
  const Index cols = static_cast<Index>(sources);
  if (B.size() == 0) B.setZero(rows, cols);
  if (B.rows() != rows || B.cols() != cols)
    invalid_argument(where + ": the right sides are " + std::to_string(B.rows()) + " x " + std::to_string(B.cols()) +
                     " for " + std::to_string(rows) + " unknowns and " + std::to_string(cols) + " sources");
}

/// Every cell of a mesh, for integrate_against.
template <class T, int Dim, int SpaceDim>
std::vector<Index> all_cells(const Mesh<T, Dim, SpaceDim>& mesh) {
  std::vector<Index> cells(static_cast<std::size_t>(mesh.num_cells()));
  std::iota(cells.begin(), cells.end(), Index(0));
  return cells;
}

/// The integrals of f . v over the given cells of the mesh of a space, for each function v: f(x, n, values) writes the
/// value size of the space rows at the points x with the normals n of the mesh.
template <class S, class T, int Dim, int SpaceDim, class F>
Vector<S> integrate_against(const FunctionSpace<T, Dim, SpaceDim>& space, const std::vector<Index>& cells, int degree,
                            F&& f) {
  Vector<S> load = Vector<S>::Zero(space.num_dofs());
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  CellValues<T, Dim, SpaceDim> v(space);
  Matrix<S> values;
  for (const Index c : cells) {
    v.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), degree));
    values.setZero(space.value_size(), v.num_points());
    f(v.points(), v.normals(), values);
    for (int q = 0; q < v.num_points(); ++q) {
      const auto functions = v.bf()[q];  // size x value size
      for (int i = 0; i < v.size(); ++i)
        for (int a = 0; a < space.value_size(); ++a)
          load(v.dofs()[i]) += v.weights()(q) * functions(i, a) * values(a, q);
    }
  }
  return load;
}

/// Adds a load of the functions of a space to the rows of a field, in its basis.
template <class S, class T, int SpaceDim, class Rows>
void add_load(const BoundaryField<T, SpaceDim>& field, const Vector<S>& load, Rows&& rows) {
  if (field.basis)
    rows += field.basis->transpose() * load;
  else
    rows += load;
}

/// The degree of the rules of the right sides: that of the close pairs of cells, for the functions of the space.
template <class T, int Dim, int SpaceDim>
int load_degree(const BemQuadrature& quadrature, const FunctionSpace<T, Dim, SpaceDim>& space) {
  return quadrature.near_degree + 2 * polynomial_degree(space);
}

/// Calls f(medium, positions, points) for each medium with a field that some points are in. The points on an interface
/// go with the medium that they take their limit from (PointLocation).
template <class Model, class F>
void for_each_medium(const Model& model, PointsIn<typename Model::Real, Model::space_dim> points,
                     const EvaluationOptions& options, F&& f) {
  std::map<int, std::vector<Index>> in;
  const std::vector<PointLocation> locations = MediaLocator<Model>(model, options).at(points);
  for (std::size_t j = 0; j < locations.size(); ++j) in[locations[j].medium].push_back(static_cast<Index>(j));
  for (const auto& [medium, positions] : in)
    if (model.medium(medium).has_field())
      f(medium, positions,
        PointMatrix<typename Model::Real, Model::space_dim>(points(Eigen::placeholders::all, positions)));
}

/// Throws std::invalid_argument unless there is one solution per source, and the values have one row per component of
/// each point and one column per source.
template <class Solutions, class Values>
void check_fields_arguments(const Solutions& X, Index unknowns, std::size_t sources, const Values& values, Index rows,
                            const std::string& where) {
  if (X.rows() != unknowns || X.cols() != static_cast<Index>(sources))
    invalid_argument(where + ": " + std::to_string(X.rows()) + " x " + std::to_string(X.cols()) + " solutions for " +
                     std::to_string(unknowns) + " unknowns and " + std::to_string(sources) + " sources");
  if (values.rows() != rows || values.cols() != X.cols())
    invalid_argument(where + ": " + std::to_string(values.rows()) + " x " + std::to_string(values.cols()) +
                     " values instead of " + std::to_string(rows) + " x " + std::to_string(X.cols()));
}

/// The far field of the Helmholtz kernel: for a unit vector e in the place of x,
///   G(r e, y) = exp(i k r) / r^((SpaceDim - 1) / 2) (K(e, y) + O(1 / r)),
/// K = exp(-i k e . y) / (4 pi) in 3D and exp(i pi / 4) / sqrt(8 pi k) exp(-i k e . y) in 2D; or its derivative along
/// n_y (part normal_y).
template <class T, int SpaceDim>
class FarHelmholtz {
 public:
  using Scalar = std::complex<T>;
  FarHelmholtz(Scalar wavenumber, KernelPart part) : k_(wavenumber), part_(part) {}
  int rows() const noexcept { return 1; }
  int cols() const noexcept { return 1; }
  KernelInfo<T> info() const noexcept { return {Singularity::none, 0, false}; }
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<Scalar> values) const {
    const Scalar minus_ik = Scalar(0, -1) * k_;
    const Scalar c = SpaceDim == 3 ? Scalar(T(1 / (4 * constants::pi)))
                                   : std::polar(T(1), T(constants::pi / 4)) / std::sqrt(T(8 * constants::pi) * k_);
    const auto dots = [](const auto& a, const auto& b) {
      return a.cwiseProduct(b).colwise().sum().template cast<Scalar>();
    };
    values.row(0) = c * (minus_ik * dots(p.x, p.y)).array().exp().matrix();
    if (part_ == KernelPart::normal_y) values.row(0) = (minus_ik * values.row(0).cwiseProduct(dots(p.x, p.ny))).eval();
  }
  friend bool operator==(const FarHelmholtz& a, const FarHelmholtz& b) noexcept {
    return a.k_ == b.k_ && a.part_ == b.part_;
  }

 private:
  Scalar k_;
  KernelPart part_;
};

}  // namespace fe::detail
