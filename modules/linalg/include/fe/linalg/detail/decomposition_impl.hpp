#pragma once
/// \file
/// Implementation of Decomposition.

#include <fstream>
#include <string>
#include <utility>

namespace fe {

template <class S>
Decomposition<S>::Decomposition(DenseMatrix<S>&& A, Factorization kind, const MatrixOptions& options)
    : kind_(kind), size_(A.rows()) {
  factors_ = std::make_unique<detail::DenseFactors<S>>(std::move(A), kind, options);
}

template <class S>
Decomposition<S>::Decomposition(HMatrix<S>&& A, Factorization kind, const MatrixOptions& options)
    : kind_(kind), size_(A.rows()) {
  factors_ = std::make_unique<detail::HFactors<S>>(std::move(A), kind, options);
}

template <class S>
Decomposition<S>::Decomposition(BlockMatrix<S>&& A, Factorization kind, const MatrixOptions& options)
    : kind_(kind), size_(A.rows()) {
  if (detail::HFactors<S>::needed(A, kind))
    factors_ = std::make_unique<detail::HFactors<S>>(std::move(A), kind, options);
  else
    factors_ = std::make_unique<detail::BlockFactors<S>>(std::move(A), kind, options);
}

template <class S>
void Decomposition<S>::check(const char* where) const {
  if (!factors_) detail::invalid_argument(std::string(where) + ": the decomposition is empty (moved from)");
}

template <class S>
void Decomposition<S>::solve(MatrixOut<S> B, int threads) const {
  const char* where = "Decomposition::solve";
  check(where);
  const int count = detail::worker_count(threads, where);
  if (B.rows() != size_)
    detail::invalid_argument(std::string(where) + ": B has " + std::to_string(B.rows()) + " rows for a matrix of " +
                             std::to_string(size_));
  factors_->solve(B, count);
}

template <class S>
void Decomposition<S>::save(const std::filesystem::path& file) const {
  const char* where = "Decomposition::save";
  check(where);
  std::ofstream out = detail::open_output(file, where);
  FileInfo info;
  info.kind = StoredKind::decomposition;
  info.scalar = detail::scalar_kind<S>();
  info.rows = info.cols = size_;
  info.factorization = kind_;
  detail::write_header(out, info);
  factors_->save(out);
  detail::check_written(out, file, where);
}

template <class S>
Decomposition<S> Decomposition<S>::load(const std::filesystem::path& file, const MemoryOptions& memory) {
  const char* where = "Decomposition::load";
  std::ifstream in = detail::open_input(file, where);
  const FileInfo info =
      detail::read_header(in, file, StoredKind::decomposition, detail::scalar_kind<S>(), where);
  detail::check_sizes(info.rows, info.cols, where);
  if (info.rows != info.cols) detail::invalid_argument(std::string(where) + ": " + file.string() + " is damaged");
  const auto tag = static_cast<detail::FactorsTag>(detail::read_integer(in));
  Decomposition result;
  result.kind_ = info.factorization;
  result.size_ = info.rows;
  switch (tag) {
    case detail::FactorsTag::dense:
      result.factors_ = std::make_unique<detail::DenseFactors<S>>(in, info, memory);
      return result;
    case detail::FactorsTag::block:
      result.factors_ = std::make_unique<detail::BlockFactors<S>>(in, info, memory);
      return result;
    case detail::FactorsTag::hierarchical:
      result.factors_ = std::make_unique<detail::HFactors<S>>(in, info, memory);
      return result;
  }
  detail::invalid_argument(std::string(where) + ": " + file.string() + " holds factors of an unknown format");
}

}  // namespace fe
