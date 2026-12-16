#pragma once
/// \file
/// The symmetry of the boundary operators: the terms and the integrals that are the transposes of each other. It saves
/// half of the integrals of the close cells, and half of the blocks of an H-matrix.

#include <algorithm>
#include <vector>

#include "fe/bem/boundary_operator.hpp"

namespace fe::detail {

/// True if two terms have the kernel and the product of each other's transpose: with M the matrix of a term
/// (ProductEntry), M_b(y, x) = M_a(x, y)^T, the normals being swapped.
template <class Scalar, class T, int SpaceDim>
bool are_transposed(const BemTerm<Scalar, T, SpaceDim>& a, const BemTerm<Scalar, T, SpaceDim>& b) {
  if (a.test_normal != b.trial_normal || a.trial_normal != b.test_normal || a.entries.size() != b.entries.size())
    return false;
  double sign = 0;  // K_b(y, x) = sign K_a(x, y)^T
  if (a.info.symmetric && a.kernel->equals(*b.kernel)) {
    sign = 1;
  } else if (a.kernel->odd() && a.kernel->equals(*b.kernel)) {
    sign = -1;
  } else if (const auto ga = a.kernel->green(), gb = b.kernel->green(); ga && gb && ga->wavenumber == gb->wavenumber) {
    if (ga->part == KernelPart::normal_x && gb->part == KernelPart::normal_y) sign = 1;
    if (ga->part == KernelPart::normal_y && gb->part == KernelPart::normal_x) sign = 1;
  }
  if (sign == 0) return false;
  return std::all_of(a.entries.begin(), a.entries.end(), [&](const ProductEntry& e) {
    // The entry (r, c) of a matrix kernel is the entry (c, r) of its transpose; an odd one is a vector, turned over.
    const int source = sign > 0 ? e.source / a.kernel_rows + a.kernel_cols * (e.source % a.kernel_rows) : e.source;
    return std::any_of(b.entries.begin(), b.entries.end(), [&](const ProductEntry& f) {
      return f.alpha == e.beta && f.beta == e.alpha && f.source == source && f.sign == sign * e.sign;
    });
  });
}

/// True if the items are the transposes of each other, one by one (an item may be its own transpose).
template <class Item, class Transposed>
bool pair_up(std::vector<const Item*> items, Transposed&& transposed) {
  while (!items.empty()) {
    const Item* const a = items.back();
    const auto b = std::find_if(items.begin(), items.end(), [&](const Item* other) { return transposed(*a, *other); });
    if (b == items.end()) return false;
    if (*b != a) items.erase(b);
    items.pop_back();
  }
  return true;
}

/// True if the block (test, trial) of an operator, or the whole operator with -1 and -1, is a symmetric matrix: the
/// same fields on both sides, and terms that are the transposes of each other.
template <class Scalar, class Model>
bool is_symmetric(const BoundaryOperator<Scalar, Model>& op, int test, int trial) {
  const bool whole = test < 0;
  if (whole && op.num_tests() != op.num_trials()) return false;
  for (int f = 0; f < (whole ? op.num_tests() : 1); ++f) {
    const auto &a = op.test(whole ? f : test), &b = op.trial(whole ? f : trial);
    if (a.space != b.space || a.copies != b.copies || a.basis != b.basis) return false;
  }
  const auto fields_fit = [&](const auto& a, const auto& b) {
    return a.test_op == b.trial_op && a.trial_op == b.test_op && a.coefficient == b.coefficient &&
           (!whole || (a.test == b.trial && a.trial == b.test));
  };
  const auto of_block = [&](const auto& terms) {
    std::vector<const std::decay_t<decltype(terms[0])>*> list;
    for (const auto& t : terms)
      if (whole || (t.test == test && t.trial == trial)) list.push_back(&t);
    return list;
  };
  return pair_up(of_block(op.terms()),
                 [&](const auto& a, const auto& b) { return fields_fit(a, b) && are_transposed(a, b); }) &&
         pair_up(of_block(op.local_terms()), fields_fit);
}

}  // namespace fe::detail
