#pragma once
/// \file
/// Implementation of the templates of storage.hpp (included by it), and their precompiled instantiations.

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace fe {
namespace detail {

template <class Scalar, int Options, class I>
void set_pattern(Eigen::SparseMatrix<Scalar, Options, I>& A, const SparsityPattern& p, const char* where) {
  const Index nnz = p.nonzeros();
  if (nnz > static_cast<Index>(std::numeric_limits<I>::max()))
    invalid_argument(std::string(where) + ": the pattern has " + std::to_string(nnz) +
                     " entries, more than the storage index of the sparse matrix can count");
  A.resize(p.rows(), p.cols());
  A.resizeNonZeros(nnz);
  I* outer = A.outerIndexPtr();
  I* inner = A.innerIndexPtr();
  std::fill(A.valuePtr(), A.valuePtr() + nnz, Scalar(0));
  if constexpr ((Options & Eigen::RowMajor) != 0) {
    Index k = 0;
    outer[0] = 0;
    for (Index i = 0; i < p.rows(); ++i) {
      for (const Index j : p.row(i)) inner[k++] = static_cast<I>(j);
      outer[i + 1] = static_cast<I>(k);
    }
  } else {
    // Columns from the rows: counting, then filling in increasing rows, so each column is sorted.
    std::vector<Index> start(static_cast<std::size_t>(p.cols()) + 1, 0);
    for (Index i = 0; i < p.rows(); ++i)
      for (const Index j : p.row(i)) ++start[static_cast<std::size_t>(j) + 1];
    for (std::size_t j = 0; j < static_cast<std::size_t>(p.cols()); ++j) start[j + 1] += start[j];
    for (std::size_t j = 0; j <= static_cast<std::size_t>(p.cols()); ++j) outer[j] = static_cast<I>(start[j]);
    for (Index i = 0; i < p.rows(); ++i)
      for (const Index j : p.row(i)) inner[start[static_cast<std::size_t>(j)]++] = static_cast<I>(i);
  }
}

template <class Scalar, class I>
CompressedSink<Scalar, I>::CompressedSink(const Compressed<Scalar, I>& a) : a_(a) {
  for (Index p = 0; p < a_.outer_size && sorted_; ++p)
    for (Index k = a_.begin(p) + 1; k < a_.end(p); ++k)
      if (a_.inner[k - 1] >= a_.inner[k]) {
        sorted_ = false;
        break;
      }
}

template <class Scalar, class I>
Index CompressedSink<Scalar, I>::find(Index i, Index j) const {
  const Index p = a_.row_major ? i : j;
  const I q = static_cast<I>(a_.row_major ? j : i);
  const I* begin = a_.inner + a_.begin(p);
  const I* end = a_.inner + a_.end(p);
  const I* at = sorted_ ? std::lower_bound(begin, end, q) : std::find(begin, end, q);
  return at != end && *at == q ? static_cast<Index>(at - a_.inner) : Index(-1);
}

}  // namespace detail
}  // namespace fe

#if FE_EXTERN_TEMPLATES
namespace fe::detail {
#define FE_DECLARE_ASSEMBLY_STORAGE(Scalar)                                                                   \
  extern template void set_pattern<Scalar, Eigen::ColMajor, int>(Eigen::SparseMatrix<Scalar, Eigen::ColMajor, int>&, \
                                                                 const SparsityPattern&, const char*);       \
  extern template void set_pattern<Scalar, Eigen::RowMajor, int>(Eigen::SparseMatrix<Scalar, Eigen::RowMajor, int>&, \
                                                                 const SparsityPattern&, const char*);       \
  extern template class CompressedSink<Scalar, int>;
FE_FOR_EACH_SCALAR(FE_DECLARE_ASSEMBLY_STORAGE)
FE_FOR_EACH_COMPLEX(FE_DECLARE_ASSEMBLY_STORAGE)
#undef FE_DECLARE_ASSEMBLY_STORAGE
}  // namespace fe::detail
#endif
