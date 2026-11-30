#pragma once
/// \file
/// Internal: data shared by all the handles on one element, and the element cache.
///
/// Every element is first built in long double (the "master", compiled in the library), then converted to the
/// working type T: the tables are cast and the kernel is rebuilt for T from its description.

#include <array>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "fe/elements/detail/kernels.hpp"
#include "fe/elements/family.hpp"

namespace fe::detail {

template <class T, int Dim>
struct ElementData {
  ElementKey key{Family::Lagrange, Shape::point, 0, {}};
  MapType map_type = MapType::identity;
  int size = 0;
  int value_size = 1;
  /// DOFs owned by each sub-entity: [entity dimension][index].
  std::array<std::vector<std::vector<int>>, 4> entity_dofs;
  PointMatrix<T, Dim> dof_points;
  PointMatrix<T, Dim> dof_directions;
  /// Traces on the sub-entities of dimension 0 to Dim - 1 (empty for DG).
  std::array<std::vector<Trace>, 4> traces;
  std::vector<int> lexicographic;
  PointMatrix<T, Dim> interpolation_points;
  Matrix<T> interpolation_matrix;
  /// [entity dimension][index][orientation]; identity of the owned size for vertices and for the element itself.
  std::array<std::vector<std::vector<Matrix<T>>>, 4> transformations;
  KernelSpec spec;
  std::shared_ptr<const Kernel<T, Dim>> kernel;
  /// Basis = coefficients * kernel functions; empty when the kernel functions are the basis.
  Matrix<T> coefficients;

  void evaluate(Quantity quantity, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const {
    if (coefficients.size() == 0) {
      kernel->evaluate(quantity, direction, x, out);
      return;
    }
    if (quantity == Quantity::partial) {
      // Through the gradient, so that partial derivatives equal its components exactly (a product of another size
      // may round differently).
      thread_local std::vector<T> gradient;
      gradient.resize(static_cast<std::size_t>(coefficients.rows() * Dim * x.cols()));
      Eigen::Map<Matrix<T>> g(gradient.data(), coefficients.rows(), Dim * x.cols());
      evaluate(Quantity::gradient, 0, x, g);
      for (Eigen::Index q = 0; q < x.cols(); ++q) out.col(q) = g.col(Dim * q + direction);
      return;
    }
    thread_local std::vector<T> buffer;
    buffer.resize(static_cast<std::size_t>(coefficients.cols() * out.cols()));
    Eigen::Map<Matrix<T>> scratch(buffer.data(), coefficients.cols(), out.cols());
    kernel->evaluate(quantity, direction, x, scratch);
    out.noalias() = coefficients * scratch;
  }
};

/// Master data of an element, built in long double and cached. Defined in the library for Dim = 0 to 3.
template <int Dim>
std::shared_ptr<const ElementData<long double, Dim>> master(const ElementKey& normalized_key);

/// Element data for T, from the cache.
template <class T, int Dim>
std::shared_ptr<const ElementData<T, Dim>> element_data(const ElementKey& key) {
  const ElementKey normalized = normalize(key);
  if constexpr (std::is_same_v<T, long double>) {
    return master<Dim>(normalized);
  } else {
    static std::mutex mutex;
    static std::unordered_map<ElementKey, std::shared_ptr<const ElementData<T, Dim>>> cache;
    {
      std::lock_guard<std::mutex> lock(mutex);
      const auto it = cache.find(normalized);
      if (it != cache.end()) return it->second;
    }
    // Built outside the lock: building an element may need other elements.
    const ElementData<long double, Dim>& m = *master<Dim>(normalized);
    auto data = std::make_shared<ElementData<T, Dim>>();
    data->key = m.key;
    data->map_type = m.map_type;
    data->size = m.size;
    data->value_size = m.value_size;
    data->entity_dofs = m.entity_dofs;
    data->dof_points = m.dof_points.template cast<T>();
    data->dof_directions = m.dof_directions.template cast<T>();
    data->traces = m.traces;
    data->lexicographic = m.lexicographic;
    data->interpolation_points = m.interpolation_points.template cast<T>();
    data->interpolation_matrix = m.interpolation_matrix.template cast<T>();
    for (std::size_t d = 0; d < 4; ++d) {
      data->transformations[d].resize(m.transformations[d].size());
      for (std::size_t i = 0; i < m.transformations[d].size(); ++i)
        for (const Matrix<long double>& t : m.transformations[d][i]) data->transformations[d][i].push_back(t.template cast<T>());
    }
    data->spec = m.spec;
    data->kernel = make_kernel<T, Dim>(m.spec);
    data->coefficients = m.coefficients.template cast<T>();
    std::lock_guard<std::mutex> lock(mutex);
    return cache.emplace(normalized, std::move(data)).first->second;
  }
}

/// Mixed meshes: conversion of the DOFs of a sub-entity to another point family (see FiniteElement::dof_conversion).
template <int Dim>
Matrix<long double> master_conversion(const ElementKey& key, int entity_dim, int index, NodeFamily target);

/// Derivative operators between families.
enum class Derivative : std::uint8_t { gradient, rotated_gradient, scalar_curl, curl, divergence };

/// Exact matrix of a derivative operator from one element to another (see derivative_matrix).
template <int Dim>
Matrix<long double> master_derivative(const ElementKey& from, const ElementKey& to, Derivative derivative);

}  // namespace fe::detail
