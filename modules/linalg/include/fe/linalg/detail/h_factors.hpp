#pragma once
/// \file
/// The factors of a hierarchical matrix, or of a block matrix whose unknowns have clusters, which becomes one H-matrix
/// whose root has a son per block. h_elimination.hpp computes them in place, and h_triangular.hpp solves with them.

#include <algorithm>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/detail/block_factors.hpp"
#include "fe/linalg/detail/dense_factors.hpp"
#include "fe/linalg/detail/h_elimination.hpp"
#include "fe/linalg/detail/h_leaves.hpp"
#include "fe/linalg/hmatrix.hpp"

namespace fe::detail {

template <class S>
class HFactors final : public Factors<S> {
 public:
  using Block = HBlock<S>;

  /// Takes the blocks of A (which becomes empty) and factorises them in place.
  HFactors(HMatrix<S>&& A, Factorization kind, const MatrixOptions& options);
  HFactors(BlockMatrix<S>&& A, Factorization kind, const MatrixOptions& options);
  /// Reads factors written by save(), after the header and the tag.
  HFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory);

  void solve(MatrixOut<S> B, int threads) const override;
  void save(std::ostream& out) const override;

  /// True if a block matrix has clusters, or if its decomposition reads a hierarchical block.
  static bool needed(const BlockMatrix<S>& A, Factorization kind);
  const Block* root() const noexcept { return root_.get(); }

 private:
  /// The right sides that a thread solves at once, at most.
  static constexpr Index right_side_piece = 16;

  void factor(const MatrixOptions& options, Index small, std::uint64_t budget, int threads);
  /// A block of zeros at (i, j), without sons.
  static std::unique_ptr<Block> zero_block(Index i, Index j, Index m, Index n);
  /// Cholesky and LDL^T: releases the blocks above the diagonal.
  static void drop_upper(Block& diagonal);
  static void shift(Block& b, Index i, Index j);
  static void save_tree(std::ostream& out, const Block& b);
  static std::unique_ptr<Block> load_tree(std::istream& in, Index i, Index j, Index m, Index n);
  /// True if the diagonal blocks of a block are square, and their leaves dense, as the solves need.
  static bool triangular(const Block& diagonal);

  Factorization kind_ = Factorization::lu;
  Index n_ = 0;
  IndexVector order_;                                ///< the index of the matrix at each position
  std::unique_ptr<Block> root_;                      ///< null for a matrix without rows
  std::vector<std::unique_ptr<ScratchFile>> files_;  ///< those of the blocks on disk
  std::vector<Index> pivots_;                        ///< LU: the interchanges of each diagonal leaf
  Vector<S> diagonal_;                               ///< LDL^T: D
};

template <class S>
bool HFactors<S>::needed(const BlockMatrix<S>& A, Factorization kind) {
  for (const auto& tree : BlockAccess<S>::clusters(A))
    if (tree) return true;
  for (int i = 0; i < A.block_rows(); ++i)
    for (int j = 0; j < A.block_cols(); ++j)
      if ((kind == Factorization::lu || i >= j) && A.format(i, j) == Format::hierarchical) return true;
  return false;
}

template <class S>
std::unique_ptr<HBlock<S>> HFactors<S>::zero_block(Index i, Index j, Index m, Index n) {
  auto block = std::make_unique<Block>();
  block->i = i, block->j = j, block->m = m, block->n = n;
  block->admissible = true;
  block->factors.u.resize(m, 0), block->factors.v.resize(n, 0);
  return block;
}

template <class S>
void HFactors<S>::drop_upper(Block& d) {
  if (!d.split()) return;
  for (int p = 0; p < d.down; ++p) {
    drop_upper(d.son(p, p));
    for (int q = p + 1; q < d.across; ++q) {
      auto& son =
          d.sons[static_cast<std::size_t>(p) * static_cast<std::size_t>(d.across) + static_cast<std::size_t>(q)];
      son = zero_block(son->i, son->j, son->m, son->n);
    }
  }
}

template <class S>
void HFactors<S>::shift(Block& b, Index i, Index j) {
  b.i += i, b.j += j;
  for (const auto& son : b.sons) shift(*son, i, j);
}

template <class S>
HFactors<S>::HFactors(HMatrix<S>&& A, Factorization kind, const MatrixOptions& options) : kind_(kind) {
  const char* where = "Decomposition";
  using Access = HAccess<S>;
  const int threads = worker_count(options.threads, where);
  check_hierarchical(options.hierarchical, where);
  n_ = A.rows();
  if (A.rows() != A.cols() || (n_ > 0 && !ClusterAccess::same(*Access::rows(A), *Access::cols(A))))
    invalid_argument(std::string(where) + ": the H-matrix (" + size_text(A.rows(), A.cols()) +
                     ") must be square, with the same clusters for its rows and its columns");
  const std::uint64_t budget = read_budget(options.memory, where);
  if (n_ == 0) return;
  order_ = ClusterAccess::order(*Access::rows(A));
  const Index small = Access::small_blocks(A);
  auto [root, file] = Access::release(std::move(A));
  root_ = std::move(root);
  if (file) files_.push_back(std::move(file));
  factor(options, small, budget, threads);
}

template <class S>
HFactors<S>::HFactors(BlockMatrix<S>&& A, Factorization kind, const MatrixOptions& options) : kind_(kind) {
  const std::string where = "Decomposition";
  using Access = HAccess<S>;
  using Tree = ClusterTree<RealOf<S>>;
  const int threads = worker_count(options.threads, where.c_str()), n = A.block_rows();
  check_hierarchical(options.hierarchical, where);
  const std::uint64_t budget = read_budget(options.memory, where.c_str());
  const auto used = [&](int i, int j) { return kind_ == Factorization::lu || i >= j; };
  const auto at = [n](int i, int j) {
    return static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j);
  };
  bool square = n == A.block_cols();
  for (int k = 0; square && k < n; ++k) square = A.row_size(k) == A.col_size(k);
  if (!square)
    invalid_argument(where +
                     ": the block matrix must have square diagonal blocks (the same sizes for its row and "
                     "column blocks)");
  for (int k = 0; k < n; ++k)
    if (A.format(k, k) == Format::zero && A.row_size(k) > 0)
      throw std::runtime_error("fe: Decomposition: the diagonal block " + std::to_string(k) +
                               " is zero, and the block decomposition does not pivot across blocks; order the blocks "
                               "so that the diagonal blocks are invertible");

  // The clusters of the rows k, which are those of the columns k, or a single one; and the index at each position.
  std::vector<std::shared_ptr<const Tree>> trees(static_cast<std::size_t>(n));
  const auto set_tree = [&](int k, const std::shared_ptr<const Tree>& tree) {
    if (!tree || tree->size() == 0) return;
    auto& known = trees[static_cast<std::size_t>(k)];
    if (known && !ClusterAccess::same(*known, *tree))
      invalid_argument(where + ": the unknowns " + std::to_string(k) +
                       " have several cluster trees: the hierarchical blocks of row " + std::to_string(k) +
                       " and of column " + std::to_string(k) +
                       ", and BlockMatrix::set_clusters, must give the same one");
    known = tree;
  };
  for (int k = 0; k < n; ++k) set_tree(k, BlockAccess<S>::clusters(A)[static_cast<std::size_t>(k)]);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      if (used(i, j) && A.format(i, j) == Format::hierarchical) {
        set_tree(i, Access::rows(A.hierarchical(i, j)));
        set_tree(j, Access::cols(A.hierarchical(i, j)));
      }
  n_ = A.rows();
  order_.resize(n_);
  Index small = 0;
  std::vector<std::vector<Cluster>> clusters(static_cast<std::size_t>(n));
  std::vector<IndexVector> orders(static_cast<std::size_t>(n));
  for (int k = 0; k < n; ++k) {
    const Index size = A.row_size(k);
    const auto& tree = trees[static_cast<std::size_t>(k)];
    Cluster whole;
    whole.size = size;
    clusters[static_cast<std::size_t>(k)] = tree ? ClusterAccess::clusters(*tree) : std::vector<Cluster>{whole};
    IndexVector& order = orders[static_cast<std::size_t>(k)];
    order = tree ? ClusterAccess::order(*tree) : IndexVector(IndexVector::LinSpaced(size, 0, size - 1));
    order_.segment(A.row_offset(k), size) = order.array() + A.row_offset(k);
    if (tree) small = std::max(small, ClusterAccess::largest_leaf(*tree));
  }

  // The blocks that are not zero, or that receive products.
  std::vector<char> filled(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) filled[at(i, j)] = used(i, j) && A.format(i, j) != Format::zero;
  for (int k = 0; k < n; ++k)
    for (int i = k + 1; i < n; ++i)
      for (int j = k + 1; j < n; ++j)
        if (used(i, j) && filled[at(i, k)] && filled[kind_ == Factorization::lu ? at(k, j) : at(j, k)])
          filled[at(i, j)] = 1;

  // The block tree: the hierarchical blocks, and the others cut along the clusters. The sparse blocks and the zero ones
  // have the blocks of an H-matrix when their rows and their columns have clusters; the others have dense leaves only.
  struct NewBlock {
    int i, j;
    std::vector<Block*> leaves;  ///< those that the decomposition reads
  };
  std::vector<NewBlock> cut;
  std::uint64_t held = 0, created = 0;  // bytes: the ranks of the new low-rank leaves are not known
  HOptions dense_leaves;
  dense_leaves.admissible = [](const Box&, const Box&) { return false; };
  root_ = std::make_unique<Block>();
  root_->m = root_->n = n_;
  root_->kind = HKind::split;
  root_->down = root_->across = n;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      auto& source = BlockAccess<S>::block(A, i, j);
      std::unique_ptr<Block> block;
      if (filled[at(i, j)] && source.format == Format::hierarchical) {
        if (source.hierarchical.in_core()) held += source.hierarchical.memory();
        auto [tree, file] = Access::release(std::move(source.hierarchical));
        block = std::move(tree);  // null without rows or columns
        if (file) files_.push_back(std::move(file));
      } else if (filled[at(i, j)]) {
        const auto &rows = clusters[static_cast<std::size_t>(i)], &cols = clusters[static_cast<std::size_t>(j)];
        const bool low_rank = (source.format == Format::sparse || source.format == Format::zero) &&
                              trees[static_cast<std::size_t>(i)] && trees[static_cast<std::size_t>(j)];
        if (low_rank && rows[0].box.lower.size() != cols[0].box.lower.size())
          invalid_argument(where + ": the points of the clusters of the unknowns " + std::to_string(i) + " and " +
                           std::to_string(j) + " do not have the same number of coordinates");
        NewBlock parts{i, j, {}};
        block = block_tree<S>(rows, 0, cols, 0, low_rank ? options.hierarchical : dense_leaves, nullptr, parts.leaves);
        if (i == j && kind_ != Factorization::lu)
          parts.leaves.erase(std::remove_if(parts.leaves.begin(), parts.leaves.end(),
                                            [](const Block* leaf) { return leaf->i < leaf->j; }),
                             parts.leaves.end());
        for (const Block* leaf : parts.leaves)
          if (!leaf->admissible) created += storage_bytes(leaf->m, leaf->n, sizeof(S));
        cut.push_back(std::move(parts));
      }
      if (!block) block = zero_block(0, 0, A.row_size(i), A.col_size(j));
      root_->sons.push_back(std::move(block));
    }

  // The entries of the new blocks, which go on disk when they do not fit with the blocks in RAM.
  ScratchFile* disk = nullptr;
  if (created > 0 && goes_out_of_core(options.memory, held + created, budget, where.c_str())) {
    files_.push_back(std::make_unique<ScratchFile>(0, options.memory.folder));
    disk = files_.back().get();
  }
  for (const auto& [i, j, leaves] : cut) {
    for (Block* leaf : leaves) {
      leaf->file = disk;
      leaf->factors.u.resize(leaf->m, 0), leaf->factors.v.resize(leaf->n, 0);
    }
    auto& source = BlockAccess<S>::block(A, i, j);
    const IndexVector &rows = orders[static_cast<std::size_t>(i)], &cols = orders[static_cast<std::size_t>(j)];
    if (source.format == Format::user) fill_leaves<S>(leaves, *source.user, rows, cols, threads);
    if (source.format == Format::dense) fill_leaves<S>(leaves, source.dense, rows, cols);
    if (source.format == Format::sparse)
      fill_leaves<S>(leaves, source.sparse, rows, cols, options.hierarchical, threads);
    source = {};
  }
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) shift(root_->son(i, j), A.row_offset(i), A.col_offset(j));
  A = BlockMatrix<S>();
  if (n_ == 0) {
    root_.reset();
    return;
  }
  factor(options, small, budget, threads);
}

template <class S>
void HFactors<S>::factor(const MatrixOptions& options, Index small, std::uint64_t budget, int threads) {
  if (kind_ != Factorization::lu) drop_upper(*root_);
  if (kind_ == Factorization::lu) pivots_.assign(static_cast<std::size_t>(n_), 0);
  if (kind_ == Factorization::ldlt) diagonal_ = Vector<S>::Zero(n_);
  LeafCache<S> cache(budget / 2);
  HElimination<S>(kind_, options.hierarchical, small, cache, order_, pivots_, diagonal_).run(*root_, threads);
}

template <class S>
void HFactors<S>::solve(MatrixOut<S> B, int threads) const {
  if (n_ == 0 || B.cols() == 0) return;
  Matrix<S> X = B(order_, Eigen::placeholders::all);
  const auto solve_columns = [&](DenseRef<S> Y, int count) {
    LeafCache<S> cache(panel_bytes);
    const HTriangular<S> triangular(kind_, pivots_, diagonal_, cache, count);
    triangular.forward(*root_, Y);
    if (kind_ == Factorization::ldlt) triangular.divide(*root_, Y);
    triangular.backward(*root_, Y);
  };
  // The threads share the right sides when there is work for half of them: a solve alone is mostly sequential. On disk,
  // each block is read once for all the right sides.
  if (files_.empty() && 2 * X.cols() >= threads) {
    const Index piece = std::clamp<Index>((X.cols() + threads - 1) / threads, 1, right_side_piece);
    parallel_for(piece_count(X.cols(), piece), threads,
                 [&](Index p) { solve_columns(X.middleCols(p * piece, std::min(piece, X.cols() - p * piece)), 0); });
  } else {
    solve_columns(X, threads);
  }
  B(order_, Eigen::placeholders::all) = X;
}

// --- files ---

template <class S>
void HFactors<S>::save_tree(std::ostream& out, const Block& b) {
  for (const Index value : {b.m, b.n, static_cast<Index>(b.kind), b.rank, Index(b.down), Index(b.across)})
    write_integer(out, value);
  for (const auto& son : b.sons) save_tree(out, *son);
}

template <class S>
void HFactors<S>::save(std::ostream& out) const {
  write_integer(out, static_cast<std::int64_t>(FactorsTag::hierarchical));
  write_raw(out, order_.data(), static_cast<std::uint64_t>(n_) * sizeof(Index));
  if (kind_ == Factorization::lu) write_raw(out, pivots_.data(), static_cast<std::uint64_t>(n_) * sizeof(Index));
  if (kind_ == Factorization::ldlt) write_raw(out, diagonal_.data(), static_cast<std::uint64_t>(n_) * sizeof(S));
  if (!root_) return;
  save_tree(out, *root_);
  for_each_leaf<const Block>(*root_, [&](const Block& leaf) {
    if (leaf.zero()) return;
    const auto write = [&](const LowRankFactors<S>& f) {
      write_raw(out, f.u.data(), static_cast<std::uint64_t>(f.u.size()) * sizeof(S));
      write_raw(out, f.v.data(), static_cast<std::uint64_t>(f.v.size()) * sizeof(S));
    };
    if (leaf.file)
      write(read_factors(leaf));
    else
      write(leaf.factors);
  });
}

/// Reads the block at (i, j), which must have the size m x n (any size if m or n is negative); null for a damaged file.
template <class S>
std::unique_ptr<HBlock<S>> HFactors<S>::load_tree(std::istream& in, Index i, Index j, Index m, Index n) {
  auto b = std::make_unique<Block>();
  b->i = i, b->j = j;
  b->m = read_integer(in), b->n = read_integer(in);
  const std::int64_t kind = read_integer(in), rank = read_integer(in), down = read_integer(in),
                     across = read_integer(in);
  if (!in || b->m < 0 || b->n < 0 || (m >= 0 && b->m != m) || (n >= 0 && b->n != n) || kind < 0 || kind > 2 ||
      rank < 0 || rank > std::max(b->m, b->n))
    return nullptr;
  b->kind = static_cast<HKind>(kind);
  b->rank = b->kind == HKind::low_rank ? static_cast<Index>(rank) : 0;
  if (!b->split()) return b;
  if (down < 1 || across < 1 || down > b->m + 1 || across > b->n + 1) return nullptr;
  b->down = static_cast<int>(down), b->across = static_cast<int>(across);
  Index y = i;
  for (int p = 0; p < b->down; ++p) {
    Index x = j, height = -1;
    for (int q = 0; q < b->across; ++q) {
      auto son = load_tree(in, y, x, height, p == 0 ? Index(-1) : b->son(0, q).n);
      if (!son) return nullptr;
      height = son->m;
      x += son->n;
      b->sons.push_back(std::move(son));
    }
    if (x != j + b->n) return nullptr;
    y += height;
  }
  return y == i + b->m ? std::move(b) : nullptr;
}

template <class S>
bool HFactors<S>::triangular(const Block& d) {
  if (d.m != d.n) return false;
  if (!d.split()) return d.kind == HKind::dense || d.m == 0;
  bool good = d.down == d.across;
  for (int p = 0; good && p < d.down; ++p) good = triangular(d.son(p, p));
  return good;
}

template <class S>
HFactors<S>::HFactors(std::istream& in, const FileInfo& info, const MemoryOptions& memory)
    : kind_(info.factorization), n_(info.rows) {
  const std::string where = "Decomposition::load";
  const auto check = [&](bool good) {
    if (!good) invalid_argument(where + ": the file is damaged");
  };
  const std::uint64_t budget = read_budget(memory, where.c_str()), entries = static_cast<std::uint64_t>(n_);
  order_.resize(n_);
  read_raw(in, order_.data(), entries * sizeof(Index));
  std::vector<char> seen(static_cast<std::size_t>(n_), 0);
  for (const Index k : order_) {
    check(k >= 0 && k < n_ && !seen[static_cast<std::size_t>(k)]);
    seen[static_cast<std::size_t>(k)] = 1;
  }
  if (kind_ == Factorization::lu) {
    pivots_.resize(static_cast<std::size_t>(n_));
    read_raw(in, pivots_.data(), entries * sizeof(Index));
  } else if (kind_ == Factorization::ldlt) {
    diagonal_.resize(n_);
    read_raw(in, diagonal_.data(), entries * sizeof(S));
  }
  if (n_ == 0) return;
  root_ = load_tree(in, 0, 0, n_, n_);
  check(root_ && triangular(*root_));
  std::uint64_t bytes = 0;
  for_each_leaf<const Block>(*root_, [&](const Block& leaf) {
    bytes += leaf.bytes();
    if (leaf.i == leaf.j && kind_ == Factorization::lu)  // the interchanges stay inside the diagonal leaves
      for (Index k = 0; k < std::min(leaf.m, leaf.n); ++k)
        check(pivots_[static_cast<std::size_t>(leaf.i + k)] >= k &&
              pivots_[static_cast<std::size_t>(leaf.i + k)] < leaf.m);
  });
  if (goes_out_of_core(memory, bytes, budget, where.c_str()))
    files_.push_back(std::make_unique<ScratchFile>(0, memory.folder));
  for_each_leaf(*root_, [&](Block& leaf) {
    if (!files_.empty()) leaf.file = files_.front().get();
    const HKind kind = leaf.kind;
    LowRankFactors<S> f;
    f.u.resize(leaf.m, kind == HKind::dense ? leaf.n : leaf.rank);
    if (kind == HKind::low_rank) f.v.resize(leaf.n, leaf.rank);
    read_raw(in, f.u.data(), static_cast<std::uint64_t>(f.u.size()) * sizeof(S));
    read_raw(in, f.v.data(), static_cast<std::uint64_t>(f.v.size()) * sizeof(S));
    store(leaf, kind, std::move(f));
  });
}

}  // namespace fe::detail
