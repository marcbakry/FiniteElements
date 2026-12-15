#pragma once
/// \file
/// The medium of a point. The winding number of a closed interface, minus the double layer of the constant 1 for the
/// Laplace kernel, is 1 behind its normals and 0 in front of them; when they point into the surface, it is 0 behind
/// them and -1 in front. So it tells on which side of the interface a point is. The medium is then that of an interface
/// which no other one separates from the point: the two are on the same side of every other closed interface.

#include <memory>
#include <string>
#include <vector>

#include "fe/bem/detail/evaluation.hpp"
#include "fe/bem/potential.hpp"

namespace fe::detail {

/// Where a point is. On an interface (its index, -1 elsewhere), the medium is that of the limits that the formulations
/// take: the outside one, or the inside one if the outside one has no field.
struct PointLocation {
  int medium = -1;
  int interface = -1;
};

template <class Model>
class MediaLocator {
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  static constexpr int Dim = SpaceDim - 1;
  using WindingModel = BemModel<T, SpaceDim, Medium<T>>;

 public:
  /// Throws std::invalid_argument for a model without interface.
  MediaLocator(const Model& model, const EvaluationOptions& options);
  /// The location of each point. Throws std::invalid_argument when the closed interfaces cross or disagree.
  std::vector<PointLocation> at(PointsIn<T, SpaceDim> points) const;
  /// The medium that extends to infinity.
  int unbounded() const { return medium_of(far_side_); }

 private:
  /// For each closed interface (rows) and point: 1 on the side of its inside medium, 0 on that of the outside one.
  Matrix<T> sides(PointsIn<T, SpaceDim> points) const;
  int medium_of(const std::vector<char>& sides) const;
  int limit_medium(int interface) const {
    const auto& f = model_.interface(interface);
    return model_.medium(f.outside).has_field() ? f.outside : f.inside;
  }

  const Model& model_;
  EvaluationOptions options_;
  std::vector<int> closed_;     ///< the closed interfaces
  std::vector<char> far_side_;  ///< the side of each of them that infinity is on
  /// A connected part of a closed interface (its position in closed_), and the side of each closed one that it is on.
  struct Part {
    std::size_t closed;
    std::vector<char> sides;
  };
  std::vector<Part> parts_;
  // For the winding numbers: the closed interfaces between two media without coefficients, each with a function 1.
  std::unique_ptr<WindingModel> windings_;
  std::vector<std::unique_ptr<FunctionSpace<T, Dim, SpaceDim>>> ones_;
};

template <class Model>
MediaLocator<Model>::MediaLocator(const Model& model, const EvaluationOptions& options)
    : model_(model), options_(options) {
  options_.tolerance = 1e-3;  // the winding numbers are integers
  if (model.num_interfaces() == 0) invalid_argument("locate_media: the model has no interface");
  std::vector<Interface<T, SpaceDim>> interfaces;
  PointMatrix<T, SpaceDim> middles(SpaceDim, 0);  // a point of each part
  for (int i = 0; i < model.num_interfaces(); ++i) {
    const Mesh<T, Dim, SpaceDim>& mesh = *model.interface(i).mesh;
    if (is_open(mesh)) continue;
    // The sign of the volume behind the normals: negative when they point into the surface.
    T volume = 0;
    for (Index c = 0; c < mesh.num_cells(); ++c) {
      const auto [x, n] = mesh.normals(c, quadrature<T, Dim>(mesh.cell_shape(c), 1));
      volume += (x.col(0) - mesh.nodes().col(0)).dot(n.col(0)) * mesh.measure(c);
    }
    for (const Index c : one_cell_per_part(mesh)) {
      middles.conservativeResize(SpaceDim, middles.cols() + 1);
      middles.rightCols(1) = mesh.map(c, quadrature<T, Dim>(mesh.cell_shape(c), 1)).leftCols(1);
      parts_.push_back({closed_.size(), {}});
    }
    closed_.push_back(i);
    far_side_.push_back(volume < 0);
    interfaces.push_back({&mesh, 0, 1});
    ones_.push_back(std::make_unique<FunctionSpace<T, Dim, SpaceDim>>(mesh, Family::DG_points, 0));
  }
  if (closed_.empty()) return;
  windings_ = std::make_unique<WindingModel>(std::vector<Medium<T>>{Medium<T>::other(0), Medium<T>::other(1)},
                                             std::move(interfaces));
  const Matrix<T> s = sides(middles);
  for (std::size_t p = 0; p < parts_.size(); ++p)
    for (Index i = 0; i < s.rows(); ++i) parts_[p].sides.push_back(s(i, static_cast<Index>(p)) > T(0.5));
}

template <class Model>
Matrix<typename Model::Real> MediaLocator<Model>::sides(PointsIn<T, SpaceDim> points) const {
  const int n = static_cast<int>(closed_.size());
  std::vector<BoundaryField<T, SpaceDim>> fields;
  for (const auto& space : ones_) fields.push_back({space.get()});
  Potential<T, WindingModel> winding(*windings_, std::move(fields), n);
  for (int i = 0; i < n; ++i)
    winding.add(i, Operator::value, Side::inside, laplace(KernelPart::normal_y), T(-1), Product::dot, i);
  Matrix<T> values = Matrix<T>::Zero(n * points.cols(), 1);
  PotentialEvaluator<T, WindingModel>(winding, options_).run(points, Matrix<T>::Ones(winding.size(), 1), values);
  Matrix<T> sides = Eigen::Map<const Matrix<T>>(values.data(), n, points.cols());
  for (int i = 0; i < n; ++i)
    if (far_side_[static_cast<std::size_t>(i)]) sides.row(i).array() += T(1);
  return sides;
}

template <class Model>
int MediaLocator<Model>::medium_of(const std::vector<char>& sides) const {
  if (closed_.empty()) return limit_medium(0);
  for (const Part& part : parts_) {
    bool together = true;
    for (std::size_t i = 0; i < sides.size(); ++i)
      together = together && (i == part.closed || sides[i] == part.sides[i]);
    const auto& f = model_.interface(closed_[part.closed]);
    if (together) return sides[part.closed] ? f.inside : f.outside;
  }
  invalid_argument("locate_media: the closed interfaces cross, or do not agree on the medium between them");
}

template <class Model>
std::vector<PointLocation> MediaLocator<Model>::at(PointsIn<T, SpaceDim> points) const {
  const int threads = worker_count(options_.threads, "locate_media");
  std::vector<PointLocation> out(static_cast<std::size_t>(points.cols()));
  for (int i = 0; i < model_.num_interfaces(); ++i) {
    const auto& mesh = *model_.interface(i).mesh;
    const CellTree<T, SpaceDim> tree(cell_balls(mesh));
    parallel_for(points.cols(), threads, [&](Index j) {
      PointLocation& l = out[static_cast<std::size_t>(j)];
      const Eigen::Matrix<T, SpaceDim, 1> x = points.col(j);
      if (l.interface >= 0) return;
      const auto foot = find_foot(mesh, tree, x, close_cells(mesh, tree.within(x, T(2 * foot_step<T>)), tree, x,
                                                             2 * foot_step<T>));
      if (foot && foot->distance == 0) l = {limit_medium(i), i};
    });
  }
  const Matrix<T> s = closed_.empty() ? Matrix<T>(0, points.cols()) : sides(points);
  std::vector<char> side(closed_.size());
  for (Index j = 0; j < points.cols(); ++j) {
    PointLocation& l = out[static_cast<std::size_t>(j)];
    if (l.interface >= 0) continue;
    for (std::size_t i = 0; i < side.size(); ++i) side[i] = s(static_cast<Index>(i), j) > T(0.5);
    l.medium = medium_of(side);
  }
  return out;
}

}  // namespace fe::detail
