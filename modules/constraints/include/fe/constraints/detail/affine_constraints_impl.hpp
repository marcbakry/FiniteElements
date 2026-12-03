#pragma once
/// \file
/// Implementation of AffineConstraints (included by affine_constraints.hpp).

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace fe {
namespace detail {

template <class T>
const ResolvedConstraints<T>& ConstraintsAccess::resolved(const AffineConstraints<T>& constraints,
                                                          const char* function) {
  if (!constraints.closed_)
    invalid_argument(std::string(function) + ": the constraints are not closed (call AffineConstraints::close())");
  return constraints.resolved_;
}

}  // namespace detail

template <class T>
AffineConstraints<T>::AffineConstraints(Index num_dofs) {
  if (num_dofs < 0)
    detail::invalid_argument("AffineConstraints: negative number of unknowns " + std::to_string(num_dofs));
  resolved_.index.assign(static_cast<std::size_t>(num_dofs), 0);
}

template <class T>
void AffineConstraints<T>::check_dof(Index dof, const char* function) const {
  if (dof < 0 || dof >= num_dofs())
    detail::invalid_argument(std::string("AffineConstraints::") + function + ": unknown " + std::to_string(dof) +
                             " out of range (" + std::to_string(num_dofs()) + " unknowns)");
}

template <class T>
typename AffineConstraints<T>::Line& AffineConstraints<T>::line_of(Index dof) {
  closed_ = false;
  Index& position = resolved_.index[static_cast<std::size_t>(dof)];
  if (position < 0) return lines_[static_cast<std::size_t>(-position - 1)];
  lines_.push_back(Line{dof, T(0), {}});
  position = -static_cast<Index>(lines_.size());
  return lines_.back();
}

template <class T>
void AffineConstraints<T>::constrain(Index dof, T value) {
  check_dof(dof, "constrain");
  Line& line = line_of(dof);
  line.value = value;
  line.terms.clear();
}

template <class T>
void AffineConstraints<T>::constrain(Index dof, const std::vector<std::pair<Index, T>>& terms, T value) {
  check_dof(dof, "constrain");
  for (const auto& [master, coefficient] : terms) {
    check_dof(master, "constrain");
    if (master == dof)
      detail::invalid_argument("AffineConstraints::constrain: unknown " + std::to_string(dof) +
                               " cannot be one of its own masters");
  }
  Line& line = line_of(dof);
  line.value = value;
  line.terms = terms;
}

template <class T>
bool AffineConstraints<T>::is_constrained(Index dof) const {
  check_dof(dof, "is_constrained");
  return resolved_.index[static_cast<std::size_t>(dof)] < 0;
}

template <class T>
const std::vector<Index>& AffineConstraints<T>::free_dofs() const {
  return detail::ConstraintsAccess::resolved(*this, "AffineConstraints::free_dofs").free;
}

template <class T>
void AffineConstraints<T>::close() {
  if (closed_) return;
  std::vector<Index>& index = resolved_.index;
  const std::size_t m = lines_.size();

  // 1. The lines in increasing order of their unknowns.
  std::sort(lines_.begin(), lines_.end(), [](const Line& a, const Line& b) { return a.dof < b.dof; });
  std::vector<Index> dofs(m);
  for (std::size_t k = 0; k < m; ++k) {
    dofs[k] = lines_[k].dof;
    index[static_cast<std::size_t>(dofs[k])] = -static_cast<Index>(k) - 1;
  }

  // 2. The lines that each line depends on (its constrained masters), and an order in which they can be resolved.
  std::vector<Index> offsets(m + 1, 0);
  std::vector<Index> dependencies;
  for (std::size_t k = 0; k < m; ++k) {
    for (const auto& term : lines_[k].terms) {
      const Index position = index[static_cast<std::size_t>(term.first)];
      if (position < 0) dependencies.push_back(-position - 1);
    }
    offsets[k + 1] = static_cast<Index>(dependencies.size());
  }
  const std::vector<Index> order = detail::resolution_order(offsets, dependencies, dofs);

  // 3. Each line, after the lines it depends on: its free masters, plus the resolved lines of its constrained masters
  //    times their coefficients. Repeated masters are merged and zero coefficients dropped.
  std::vector<std::vector<std::pair<Index, T>>> terms(m);
  std::vector<T> values(m);
  std::vector<std::pair<Index, T>> buffer;
  for (const Index k : order) {
    const Line& line = lines_[static_cast<std::size_t>(k)];
    T value = line.value;
    buffer.clear();
    for (const auto& [master, coefficient] : line.terms) {
      const Index position = index[static_cast<std::size_t>(master)];
      if (position >= 0) {
        buffer.emplace_back(master, coefficient);
      } else {
        const std::size_t j = static_cast<std::size_t>(-position - 1);
        value += coefficient * values[j];
        for (const auto& [resolved_master, c] : terms[j]) buffer.emplace_back(resolved_master, coefficient * c);
      }
    }
    std::sort(buffer.begin(), buffer.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<Index, T>>& merged = terms[static_cast<std::size_t>(k)];
    for (std::size_t b = 0; b < buffer.size();) {
      std::pair<Index, T> sum = buffer[b];
      for (++b; b < buffer.size() && buffer[b].first == sum.first; ++b) sum.second += buffer[b].second;
      if (sum.second != T(0)) merged.push_back(sum);
    }
    values[static_cast<std::size_t>(k)] = value;
  }

  // 4. The resolved lines in the order of their unknowns.
  resolved_.offsets.assign(1, 0);
  resolved_.masters.clear();
  resolved_.coefficients.clear();
  for (std::size_t k = 0; k < m; ++k) {
    for (const auto& [master, coefficient] : terms[k]) {
      resolved_.masters.push_back(master);
      resolved_.coefficients.push_back(coefficient);
    }
    resolved_.offsets.push_back(static_cast<Index>(resolved_.masters.size()));
  }
  resolved_.dofs = std::move(dofs);
  resolved_.values = std::move(values);

  // 5. The free unknowns, numbered in increasing order.
  resolved_.free.clear();
  resolved_.free.reserve(index.size() - m);
  for (std::size_t d = 0; d < index.size(); ++d) {
    if (index[d] < 0) continue;
    index[d] = static_cast<Index>(resolved_.free.size());
    resolved_.free.push_back(static_cast<Index>(d));
  }
  closed_ = true;
}

}  // namespace fe
