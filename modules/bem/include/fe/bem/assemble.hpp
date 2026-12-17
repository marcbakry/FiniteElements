#pragma once
/// \file
/// The assembly of boundary operators into the storages of module linalg.

#include <complex>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/block_assembly.hpp"
#include "fe/bem/detail/operator_generator.hpp"
#include "fe/bem/detail/symmetry.hpp"
#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/hmatrix.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

/// Assembles an operator (rows() x cols()) into a storage, with the rule of module 5: an empty storage is sized and
/// filled; a filled one is added into and must have the size of the operator.
/// - Matrix<Scalar>: in RAM. An empty one is refused with std::runtime_error, before allocating, when it does not fit
///   in the budget of options.memory.
/// - DenseMatrix<Scalar>: an empty one is in RAM or on disk as the budget decides (linalg's rule of the builds); on
///   disk, the operator is assembled by panels of columns in RAM.
/// - HMatrix<Scalar>: one H-matrix, every field in one cluster tree, which options.clusters describes: the points are
///   the centres of the supports of the functions, and the radii their half-sizes. The rows and the columns share their
///   tree when they have the same fields. The blocks far apart are compressed as options.hierarchical says, and are
///   zero where every kernel has decayed below its tolerance `negligible`. A filled one must have the trees that the
///   operator builds with these options, and each block of the sum is truncated to the tolerance. Half of the blocks of
///   a symmetric operator are computed: the assembly recognizes it, and does not read options.hierarchical.symmetric.
/// The pairs of cells are integrated as the operator's BemQuadrature says, on options.threads threads, and the result
/// is the same bits for any number of threads. The blocks whose fields have the same spaces share their integrals.
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, Matrix<Scalar>& A, const MatrixOptions& options = {});
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, DenseMatrix<Scalar>& A, const MatrixOptions& options = {});
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, HMatrix<Scalar>& A, const MatrixOptions& options = {});
/// One block per pair (test field, trial field), in the format formats[test x num_trials() + trial], dense or
/// hierarchical; a single entry gives the format of every block. A block without term is zero. Each field has a cluster
/// tree of its own for its hierarchical blocks. The new dense blocks are in RAM or on disk as the budget decides for all
/// of them at once, then each new hierarchical block in turn, with what is left of the budget. A filled block matrix
/// must have the blocks of the operator: its dense and hierarchical blocks are added into, in their format, and its
/// zero blocks become blocks of the format asked for where the operator has terms. Throws std::invalid_argument, before
/// writing anything, for another number of formats, other blocks, another format for a block with terms, a sparse block
/// or a block of the user there, and a hierarchical block with other trees than those of options.clusters.
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, BlockMatrix<Scalar>& A, const std::vector<Format>& formats,
              const MatrixOptions& options = {});

/// The block (test, trial) of an operator as a generator of module linalg, or the whole operator with -1 and -1: for an
/// H-matrix on trees of the user, or a block of the user in a block matrix. It integrates the entries that it is asked
/// for each time, and tells where the kernels that decay are negligible. The operator must outlive it. An H-matrix built
/// from it only knows a symmetric block when its options say so (HOptions::symmetric). Throws std::invalid_argument for
/// a field out of range.
template <class Scalar, class Model>
std::shared_ptr<const MatrixGenerator<Scalar>> block_generator(const BoundaryOperator<Scalar, Model>& op, int test = -1,
                                                               int trial = -1);

namespace detail {

/// The RAM for the panels of an assembly whose new storage takes `bytes` of the budget (0 for one on disk, or one that
/// was there before): half of what is left, and at least an eighth of the budget.
inline std::uint64_t panel_memory(std::uint64_t budget, std::uint64_t bytes) {
  return std::max(budget > bytes ? (budget - bytes) / 2 : 0, budget / 8);
}

/// Throws unless the storage has the size of the operator.
template <class Scalar, class Model>
void check_operator_size(const BoundaryOperator<Scalar, Model>& op, Index rows, Index cols) {
  if (rows != op.rows() || cols != op.cols())
    invalid_argument("assemble: the matrix is " + size_text(rows, cols) + " for an operator of " +
                     size_text(op.rows(), op.cols()));
}

}  // namespace detail

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, Matrix<Scalar>& A, const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  std::uint64_t bytes = 0;
  if (A.size() == 0) {
    bytes = detail::storage_bytes(op.rows(), op.cols(), sizeof(Scalar));
    if (bytes > budget)
      throw std::runtime_error("fe: assemble: the " + detail::size_text(op.rows(), op.cols()) + " matrix (" +
                               detail::bytes_text(bytes) + ") does not fit in the memory budget of " +
                               detail::bytes_text(budget) + "; assemble into a DenseMatrix, which can go to disk");
    A.setZero(op.rows(), op.cols());
  } else {
    detail::check_operator_size(op, A.rows(), A.cols());
  }
  detail::assemble_blocks(
      op, [](int, int) { return true; },
      [&](int i, int j) {
        detail::BemSink<Scalar> sink;
        sink.stride = A.rows();
        sink.data = A.data() + op.row_offset(i) + op.col_offset(j) * A.rows();
        return sink;
      },
      detail::panel_memory(budget, bytes), threads);
}

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, DenseMatrix<Scalar>& A, const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  std::uint64_t bytes = 0;
  if (A.rows() == 0 && A.cols() == 0) {
    bytes = detail::storage_bytes(op.rows(), op.cols(), sizeof(Scalar));
    const bool disk = !detail::no_entries(op.rows(), op.cols()) &&
                      detail::goes_out_of_core(options.memory, bytes, budget, where);
    A = detail::DenseAccess<Scalar>::zeros(op.rows(), op.cols(), disk, options.memory.folder);
  } else {
    detail::check_operator_size(op, A.rows(), A.cols());
  }
  detail::assemble_blocks(
      op, [](int, int) { return true; },
      [&](int i, int j) { return detail::BemSink<Scalar>::of(A, op.row_offset(i), op.col_offset(j)); },
      detail::panel_memory(budget, A.in_core() ? bytes : 0), threads);
}

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, HMatrix<Scalar>& A, const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  const bool empty = A.rows() == 0 && A.cols() == 0;
  if (!empty) detail::check_operator_size(op, A.rows(), A.cols());
  const detail::OperatorGenerator<Scalar, Model> generator(op, -1, -1, threads);
  const auto [rows, cols] = detail::trees_of(generator, options.clusters);
  if (!empty && !detail::HAccess<Scalar>::has_trees(A, *rows, *cols))
    detail::invalid_argument("assemble: the H-matrix does not have the cluster trees that the operator builds");
  MatrixOptions build = options;
  build.hierarchical.symmetric = detail::is_symmetric(op, -1, -1);
  HMatrix<Scalar> H(rows, cols, generator, build);
  if (empty)
    A = std::move(H);
  else
    add(Scalar(1), H, A, options);
}

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, BlockMatrix<Scalar>& A, const std::vector<Format>& formats,
              const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  const int n = op.num_tests(), m = op.num_trials();
  if (formats.size() != 1 && formats.size() != static_cast<std::size_t>(n) * static_cast<std::size_t>(m))
    detail::invalid_argument("assemble: " + std::to_string(formats.size()) + " formats for " + detail::size_text(n, m) +
                             " blocks: give one for all the blocks, or one per block");
  const bool empty = A.block_rows() == 0 && A.block_cols() == 0;
  bool same = empty || (A.block_rows() == n && A.block_cols() == m);
  for (int i = 0; same && !empty && i < n; ++i) same = A.row_size(i) == op.row_size(i);
  for (int j = 0; same && !empty && j < m; ++j) same = A.col_size(j) == op.col_size(j);
  if (!same) detail::invalid_argument("assemble: the block matrix does not have the blocks of the operator");

  // The blocks to create: those with terms that are zero so far; and the cluster trees of the hierarchical blocks, one
  // per field, the fields with the same functions sharing theirs.
  using Functions = detail::FieldFunctions<typename Model::Real, Model::space_dim>;
  using Tree = std::shared_ptr<const ClusterTree<typename Model::Real>>;
  struct FieldTree {
    const typename BoundaryOperator<Scalar, Model>::Field* field;
    Tree tree;
  };
  std::vector<FieldTree> trees;
  const auto tree_of = [&](const auto& field) {
    for (const FieldTree& t : trees)
      if (t.field->space == field.space && t.field->copies == field.copies && t.field->basis == field.basis)
        return t.tree;
    Functions functions;
    functions.add(field);
    trees.push_back({&field, functions.tree(options.clusters)});
    return trees.back().tree;
  };
  std::vector<char> terms(static_cast<std::size_t>(n) * static_cast<std::size_t>(m), 0);
  const auto at = [&](int i, int j) {
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j);
  };
  for (const auto& t : op.terms()) terms[at(t.test, t.trial)] = 1;
  for (const auto& t : op.local_terms()) terms[at(t.test, t.trial)] = 1;
  std::vector<std::pair<int, int>> created, hierarchical;
  std::uint64_t bytes = 0;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < m; ++j) {
      if (!terms[at(i, j)]) continue;
      const std::string block = "assemble: the block (" + std::to_string(i) + ", " + std::to_string(j) + ")";
      const Format now = empty ? Format::zero : A.format(i, j);
      if (now == Format::dense) continue;
      if (now == Format::user || now == Format::sparse)
        detail::invalid_argument(block + " is sparse or defined by the user: it cannot be added into");
      const Format wanted = formats.size() == 1 ? formats[0] : formats[at(i, j)];
      if (now == Format::hierarchical) {
        if (!detail::HAccess<Scalar>::has_trees(A.hierarchical(i, j), *tree_of(op.test(i)), *tree_of(op.trial(j))))
          detail::invalid_argument(block + " does not have the cluster trees that the operator builds");
        hierarchical.emplace_back(i, j);
        continue;
      }
      if (wanted == Format::hierarchical) {
        hierarchical.emplace_back(i, j);
        continue;
      }
      if (wanted != Format::dense)
        detail::invalid_argument(block + " has terms: its format must be dense or hierarchical");
      created.emplace_back(i, j);
      bytes += detail::storage_bytes(op.row_size(i), op.col_size(j), sizeof(Scalar));
    }
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  const bool disk = bytes > 0 && detail::goes_out_of_core(options.memory, bytes, budget, where);
  if (empty) {
    std::vector<Index> rows, cols;
    for (int i = 0; i < n; ++i) rows.push_back(op.row_size(i));
    for (int j = 0; j < m; ++j) cols.push_back(op.col_size(j));
    A = BlockMatrix<Scalar>(std::move(rows), std::move(cols));
  }
  for (const auto& [i, j] : created)
    A.put(i, j, detail::DenseAccess<Scalar>::zeros(op.row_size(i), op.col_size(j), disk, options.memory.folder));
  detail::assemble_blocks(
      op,
      [&](int i, int j) {
        return std::find(hierarchical.begin(), hierarchical.end(), std::make_pair(i, j)) == hierarchical.end();
      },
      [&](int i, int j) {
        return detail::BemSink<Scalar>::of(detail::BlockAccess<Scalar>::block(A, i, j).dense, 0, 0);
      },
      detail::panel_memory(budget, disk ? 0 : bytes), threads);
  MatrixOptions rest = options;
  std::uint64_t held = disk ? 0 : bytes;
  for (const auto& [i, j] : hierarchical) {
    rest.memory.budget = std::max<std::uint64_t>(budget > held ? budget - held : 0, 1);
    rest.hierarchical.symmetric = detail::is_symmetric(op, i, j);
    const detail::OperatorGenerator<Scalar, Model> generator(op, i, j, threads);
    HMatrix<Scalar> block(tree_of(op.test(i)), tree_of(op.trial(j)), generator, rest);
    auto& to = detail::BlockAccess<Scalar>::block(A, i, j);
    if (to.format == Format::hierarchical) {
      add(Scalar(1), block, to.hierarchical, rest);
    } else {
      if (block.in_core()) held += block.memory();
      A.put(i, j, std::move(block));
    }
  }
}

template <class Scalar, class Model>
std::shared_ptr<const MatrixGenerator<Scalar>> block_generator(const BoundaryOperator<Scalar, Model>& op, int test,
                                                               int trial) {
  if (test < -1 || test >= op.num_tests() || trial < -1 || trial >= op.num_trials())
    detail::invalid_argument("block_generator: no block (" + std::to_string(test) + ", " + std::to_string(trial) +
                             ") in an operator of " + detail::size_text(op.num_tests(), op.num_trials()) + " blocks");
  return std::make_shared<const detail::OperatorGenerator<Scalar, Model>>(op, test, trial, 1);
}

}  // namespace fe

/// Calls MACRO(Scalar, T, SpaceDim, Medium) for each precompiled operator: the built-in media of real and complex
/// coefficients, real and complex operators, float and double, in 2D and 3D.
#define FE_FOR_EACH_BEM_OPERATOR_OF(MACRO, T, DIM)                                                    \
  MACRO(T, T, DIM, Medium<T>)                                                                           \
  MACRO(std::complex<T>, T, DIM, Medium<T>)                                                             \
  MACRO(T, T, DIM, Medium<std::complex<T>>)                                                             \
  MACRO(std::complex<T>, T, DIM, Medium<std::complex<T>>)
#define FE_FOR_EACH_BEM_OPERATOR(MACRO)                                                                  \
  FE_FOR_EACH_BEM_OPERATOR_OF(MACRO, float, 2) FE_FOR_EACH_BEM_OPERATOR_OF(MACRO, float, 3)          \
  FE_FOR_EACH_BEM_OPERATOR_OF(MACRO, double, 2) FE_FOR_EACH_BEM_OPERATOR_OF(MACRO, double, 3)

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_BEM_OPERATOR(S, T, DIM, M)                                                           \
  extern template class BoundaryOperator<S, BemModel<T, DIM, M>>;                                       \
  extern template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&, \
                                                        Matrix<S>&, const MatrixOptions&);              \
  extern template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&, \
                                                        DenseMatrix<S>&, const MatrixOptions&);         \
  extern template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&, \
                                                        HMatrix<S>&, const MatrixOptions&);             \
  extern template void assemble<S, BemModel<T, DIM, M>>(const BoundaryOperator<S, BemModel<T, DIM, M>>&, \
                                                        BlockMatrix<S>&, const std::vector<Format>&,    \
                                                        const MatrixOptions&);                          \
  extern template std::shared_ptr<const MatrixGenerator<S>> block_generator<S, BemModel<T, DIM, M>>(    \
      const BoundaryOperator<S, BemModel<T, DIM, M>>&, int, int);
FE_FOR_EACH_BEM_OPERATOR(FE_DECLARE_BEM_OPERATOR)
#undef FE_DECLARE_BEM_OPERATOR
}  // namespace fe
#endif
