// Non-template code of module 5: the sparsity pattern.

#include <algorithm>

#include "fe/assembly/detail/storage.hpp"

namespace fe::detail {

SparsityPattern::SparsityPattern(Index rows, Index cols)
    : cols_(cols), rows_(static_cast<std::size_t>(rows)), merged_(static_cast<std::size_t>(rows), 0) {}

void SparsityPattern::add(Span<Index> rows, Span<Index> cols) {
  for (const Index i : rows) {
    const std::size_t r = static_cast<std::size_t>(i);
    std::vector<Index>& row = rows_[r];
    row.insert(row.end(), cols.begin(), cols.end());
    if (row.size() > 2 * merged_[r] + 64) merge(r);
  }
}

void SparsityPattern::merge(std::size_t i) {
  std::vector<Index>& row = rows_[i];
  std::sort(row.begin(), row.end());
  row.erase(std::unique(row.begin(), row.end()), row.end());
  merged_[i] = row.size();
}

void SparsityPattern::compress() {
  for (std::size_t i = 0; i < rows_.size(); ++i) {
    merge(i);
    rows_[i].shrink_to_fit();
  }
}

Index SparsityPattern::nonzeros() const noexcept {
  Index total = 0;
  for (const std::vector<Index>& row : rows_) total += static_cast<Index>(row.size());
  return total;
}

}  // namespace fe::detail
