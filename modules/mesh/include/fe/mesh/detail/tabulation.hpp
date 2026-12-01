#pragma once
/// \file
/// Internal: bases of the elements of a mesh tabulated at the points of quadrature rules, and per-thread scratch
/// memory of the geometry functions.

#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/elements/scalar_element.hpp"
#include "fe/reference/quadrature.hpp"

namespace fe::detail {

/// Values (size x n) and gradients (size x (Dim n)) of the basis of an element at the points of a rule.
template <class T>
struct Tabulation {
  Matrix<T> values;
  Matrix<T> gradients;
};

/// Tables of the kinds of cells of a mesh at the points of the rules used with them, computed on first use. A rule of
/// module 0 never changes and lives until the end of the program, so its address identifies its points. Thread-safe.
template <class T, int Dim>
class TabulationCache {
 public:
  TabulationCache() = default;
  /// Copy (Mesh::clone): the tables are immutable and shared.
  TabulationCache(const TabulationCache& other) {
    std::shared_lock<std::shared_mutex> lock(other.mutex_);
    tables_ = other.tables_;
  }
  TabulationCache(TabulationCache&& other) noexcept : tables_(std::move(other.tables_)) {}
  TabulationCache& operator=(TabulationCache&& other) noexcept {
    if (this != &other) tables_ = std::move(other.tables_);
    return *this;
  }
  TabulationCache& operator=(const TabulationCache&) = delete;
  ~TabulationCache() = default;

  /// Basis of `element` (the element of kind `kind`) at the points of `rule`.
  const Tabulation<T>& get(int kind, const ScalarElement<T, Dim>& element, const QuadratureRule<T, Dim>& rule) const {
    const Key key{kind, &rule};
    {
      std::shared_lock<std::shared_mutex> lock(mutex_);
      const auto found = tables_.find(key);
      if (found != tables_.end()) return *found->second;
    }
    auto table = std::make_shared<Tabulation<T>>();
    table->values = element.bf(rule.points());
    table->gradients = element.grad_bf(rule.points());
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const auto inserted = tables_.emplace(key, std::move(table));  // keeps the first one if another thread was faster
    return *inserted.first->second;
  }

 private:
  struct Key {
    int kind;
    const void* rule;
    friend bool operator==(const Key& a, const Key& b) noexcept { return a.kind == b.kind && a.rule == b.rule; }
  };
  struct KeyHash {
    std::size_t operator()(const Key& key) const noexcept {
      return std::hash<const void*>()(key.rule) ^ (std::hash<int>()(key.kind) * 0x9e3779b97f4a7c15ULL);
    }
  };

  mutable std::shared_mutex mutex_;
  mutable std::unordered_map<Key, std::shared_ptr<const Tabulation<T>>, KeyHash> tables_;
};

/// Per-thread scratch memory of the geometry functions: buffers that only grow.
template <class T>
struct GeometryScratch {
  std::vector<T> coordinates, values, gradients, hessians;

  /// Start of a buffer of at least `size` values.
  static T* take(std::vector<T>& buffer, Index size) {
    if (buffer.size() < static_cast<std::size_t>(size)) buffer.resize(static_cast<std::size_t>(size));
    return buffer.data();
  }
};

/// Scratch memory of the calling thread.
template <class T>
GeometryScratch<T>& geometry_scratch() {
  thread_local GeometryScratch<T> scratch;
  return scratch;
}

}  // namespace fe::detail
