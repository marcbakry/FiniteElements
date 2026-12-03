#pragma once
/// \file
/// Internal: definitions of the ReferenceElement templates (included by reference_element.hpp).

#include <cmath>
#include <cstddef>
#include <string>

#include "fe/reference/detail/topology.hpp"

namespace fe {

template <class T, int Dim>
ReferenceElement<T, Dim>::ReferenceElement(Shape shape)
    : shape_(shape), measure_(static_cast<T>(detail::measure(shape))) {
  const int nv = num_vertices(shape);
  const int* coordinates = detail::vertex_coordinates(shape);
  vertices_.resize(Dim, nv);
  for (int v = 0; v < nv; ++v)
    for (int i = 0; i < Dim; ++i) vertices_(i, v) = static_cast<T>(coordinates[Dim * v + i]);
  centroid_ = vertices_.rowwise().sum() / static_cast<T>(nv);

  build_entity_maps<0>();
  if constexpr (Dim >= 1) build_entity_maps<1>();
  if constexpr (Dim >= 2) build_entity_maps<2>();
  if constexpr (Dim >= 3) build_entity_maps<3>();
  build_normals();

  const int* axes = detail::axis_vertices(shape);
  const int ns = detail::num_symmetries(shape);
  symmetry_maps_.resize(static_cast<std::size_t>(ns));
  for (int s = 0; s < ns; ++s) {
    const int* image = detail::symmetry(shape, s);
    AffineMap<T, Dim, Dim>& map = symmetry_maps_[static_cast<std::size_t>(s)];
    map.origin = vertices_.col(image[0]);
    if constexpr (Dim > 0)
      for (int a = 0; a < Dim; ++a) map.jacobian.col(a) = vertices_.col(image[axes[a]]) - map.origin;
  }
}

template <class T, int Dim>
template <int EDim>
void ReferenceElement<T, Dim>::build_entity_maps() {
  const detail::EntityTable& table = detail::entities(shape_, EDim);
  auto& maps = std::get<EDim>(entity_maps_);
  maps.resize(static_cast<std::size_t>(table.count));
  for (int e = 0; e < table.count; ++e) {
    const int* v = table.vertices + table.offsets[e];
    const int* axes = detail::axis_vertices(table.shapes[e]);
    AffineMap<T, Dim, EDim>& map = maps[static_cast<std::size_t>(e)];
    map.origin = vertices_.col(v[0]);
    if constexpr (EDim > 0)
      for (int a = 0; a < EDim; ++a) map.jacobian.col(a) = vertices_.col(v[axes[a]]) - map.origin;
  }
}

template <class T, int Dim>
void ReferenceElement<T, Dim>::build_normals() {
  if constexpr (Dim >= 1) {
    const detail::EntityTable& table = detail::entities(shape_, Dim - 1);
    const auto& maps = std::get<Dim - 1>(entity_maps_);
    outward_normals_.resize(static_cast<std::size_t>(table.count));
    facet_normals_.resize(static_cast<std::size_t>(table.count));
    for (int f = 0; f < table.count; ++f) {
      const AffineMap<T, Dim, Dim - 1>& map = maps[static_cast<std::size_t>(f)];
      Point n;
      T gram = T(1);  // sqrt(det(J^T J)): ratio between the facet measure and the measure of its reference element
      if constexpr (Dim == 1) {
        n(0) = T(1);
      } else if constexpr (Dim == 2) {
        n(0) = map.jacobian(1, 0);
        n(1) = -map.jacobian(0, 0);
        gram = map.jacobian.col(0).norm();
      } else {
        n = map.jacobian.col(0).cross(map.jacobian.col(1));
        gram = std::sqrt((map.jacobian.transpose() * map.jacobian).determinant());
      }
      const Point unit = n.normalized();
      facet_normals_[static_cast<std::size_t>(f)] = unit * (gram * static_cast<T>(detail::measure(table.shapes[f])));
      outward_normals_[static_cast<std::size_t>(f)] = unit.dot(map.origin - centroid_) < T(0) ? Point(-unit) : unit;
    }
  }
}

template <class T, int Dim>
int ReferenceElement<T, Dim>::num_entities(int entity_dim) const noexcept {
  FE_ASSERT(entity_dim >= 0 && entity_dim <= Dim);
  return detail::entities(shape_, entity_dim).count;
}

template <class T, int Dim>
Shape ReferenceElement<T, Dim>::entity_shape(int entity_dim, int index) const noexcept {
  const detail::EntityTable& table = detail::entities(shape_, entity_dim);
  FE_ASSERT(index >= 0 && index < table.count);
  return table.shapes[index];
}

template <class T, int Dim>
Indices ReferenceElement<T, Dim>::entity_vertices(int entity_dim, int index) const noexcept {
  const detail::EntityTable& table = detail::entities(shape_, entity_dim);
  FE_ASSERT(index >= 0 && index < table.count);
  return Indices(table.vertices + table.offsets[index], table.offsets[index + 1] - table.offsets[index]);
}

template <class T, int Dim>
bool ReferenceElement<T, Dim>::contains(const Point& x, T tolerance) const {
  if (is_simplex(shape_)) {
    T sum = T(0);
    for (int i = 0; i < Dim; ++i) {
      if (x(i) < -tolerance) return false;
      sum += x(i);
    }
    return sum <= T(1) + tolerance;
  }
  if constexpr (Dim == 3) {
    if (shape_ == Shape::prism)
      return x(0) >= -tolerance && x(1) >= -tolerance && x(0) + x(1) <= T(1) + tolerance && x(2) >= -tolerance &&
             x(2) <= T(1) + tolerance;
    if (shape_ == Shape::pyramid)
      return x(0) >= -tolerance && x(1) >= -tolerance && x(2) >= -tolerance && x(0) + x(2) <= T(1) + tolerance &&
             x(1) + x(2) <= T(1) + tolerance;
  }
  for (int i = 0; i < Dim; ++i)
    if (x(i) < -tolerance || x(i) > T(1) + tolerance) return false;
  return true;
}

template <class T, int Dim>
void ReferenceElement<T, Dim>::barycentric(PointsIn<T, Dim> x, MatrixOut<T> lambda) const {
  if (!is_simplex(shape_))
    detail::invalid_argument(std::string("barycentric: the ") + detail::name(shape_) + " is not a simplex");
  FE_ASSERT(lambda.rows() == Dim + 1 && lambda.cols() == x.cols());
  lambda.row(0).setOnes();
  if constexpr (Dim > 0) {
    lambda.row(0) -= x.colwise().sum();
    lambda.bottomRows(Dim) = x;
  }
}

template <class T, int Dim>
template <int EDim>
const AffineMap<T, Dim, EDim>& ReferenceElement<T, Dim>::entity_map(int index) const {
  static_assert(EDim >= 0 && EDim <= Dim, "entity_map: EDim must be between 0 and Dim");
  const auto& maps = std::get<EDim>(entity_maps_);
  if (index < 0 || index >= static_cast<int>(maps.size()))
    detail::invalid_argument("entity_map: the " + std::string(detail::name(shape_)) + " has no sub-entity " +
                             std::to_string(index) + " of dimension " + std::to_string(EDim));
  return maps[static_cast<std::size_t>(index)];
}

template <class T, int Dim>
const typename ReferenceElement<T, Dim>::Point& ReferenceElement<T, Dim>::outward_normal(int facet) const {
  if (facet < 0 || facet >= static_cast<int>(outward_normals_.size()))
    detail::invalid_argument("outward_normal: the " + std::string(detail::name(shape_)) + " has no facet " +
                             std::to_string(facet));
  return outward_normals_[static_cast<std::size_t>(facet)];
}

template <class T, int Dim>
const typename ReferenceElement<T, Dim>::Point& ReferenceElement<T, Dim>::facet_normal(int facet) const {
  if (facet < 0 || facet >= static_cast<int>(facet_normals_.size()))
    detail::invalid_argument("facet_normal: the " + std::string(detail::name(shape_)) + " has no facet " +
                             std::to_string(facet));
  return facet_normals_[static_cast<std::size_t>(facet)];
}

template <class T, int Dim>
int ReferenceElement<T, Dim>::num_symmetries() const noexcept {
  return static_cast<int>(symmetry_maps_.size());
}

template <class T, int Dim>
Indices ReferenceElement<T, Dim>::symmetry(int s) const noexcept {
  FE_ASSERT(s >= 0 && s < num_symmetries());
  return Indices(detail::symmetry(shape_, s), num_vertices(shape_));
}

template <class T, int Dim>
const AffineMap<T, Dim, Dim>& ReferenceElement<T, Dim>::symmetry_map(int s) const {
  if (s < 0 || s >= num_symmetries())
    detail::invalid_argument("symmetry_map: the " + std::string(detail::name(shape_)) + " has no symmetry " +
                             std::to_string(s));
  return symmetry_maps_[static_cast<std::size_t>(s)];
}

template <class T, int Dim>
const ReferenceElement<T, Dim>& reference_element(Shape shape) {
  if (dimension(shape) != Dim)
    detail::invalid_argument("reference_element: the " + std::string(detail::name(shape)) + " has dimension " +
                             std::to_string(dimension(shape)) + ", not " + std::to_string(Dim));
  // One instance per shape of dimension Dim.
  if (is_simplex(shape)) {
    static const ReferenceElement<T, Dim> simplex(shape);
    return simplex;
  }
  if (shape == Shape::prism) {
    static const ReferenceElement<T, Dim> prism(shape);
    return prism;
  }
  if (shape == Shape::pyramid) {
    static const ReferenceElement<T, Dim> pyramid(shape);
    return pyramid;
  }
  static const ReferenceElement<T, Dim> cube(shape);
  return cube;
}

}  // namespace fe
