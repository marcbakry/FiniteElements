#pragma once
/// \file
/// Implementation of HMatrix: the block tree, the build of the leaves, the products with vectors, and the files.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/file_format.hpp"
#include "fe/linalg/detail/threads.hpp"
#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

inline void check_hierarchical(const HOptions& options, const std::string& where) {
  if (!(options.tolerance >= 0 && options.tolerance < 1) || !(options.negligible >= 0 && options.negligible < 1))
    invalid_argument(where + ": the tolerances of the H-matrices must be in [0, 1)");
  if (!(options.eta >= 0)) invalid_argument(where + ": HOptions::eta must not be negative");
  if (options.max_rank < 0) invalid_argument(where + ": HOptions::max_rank must not be negative");
}

inline bool is_admissible(const Box& rows, const Box& cols, const HOptions& options) {
  if (options.admissible) return options.admissible(rows, cols);
  const double d = distance(rows, cols);
  return d > 0 && std::min(diameter(rows), diameter(cols)) <= options.eta * d;
}

/// The block tree of two cluster trees: a block is a leaf when it is negligible, admissible, or between two clusters
/// without sons. Every leaf is zero; those that are not negligible are added to `leaves`.
template <class S>
std::unique_ptr<HBlock<S>> block_tree(const std::vector<Cluster>& rows, int r, const std::vector<Cluster>& cols, int c,
                                      const HOptions& options, const MatrixGenerator<S>* generator,
                                      std::vector<HBlock<S>*>& leaves) {
  const Cluster& a = rows[static_cast<std::size_t>(r)];
  const Cluster& b = cols[static_cast<std::size_t>(c)];
  auto block = std::make_unique<HBlock<S>>();
  block->i = a.first, block->j = b.first, block->m = a.size, block->n = b.size;
  block->admissible = is_admissible(a.box, b.box, options);
  if (generator && generator->negligible(a.box, b.box, options.negligible > 0 ? options.negligible : options.tolerance))
    return block;
  if (block->admissible || (a.leaf() && b.leaf())) {
    leaves.push_back(block.get());
    return block;
  }
  block->kind = HKind::split;
  block->down = a.leaf() ? 1 : 2;
  block->across = b.leaf() ? 1 : 2;
  for (int p = 0; p < block->down; ++p)
    for (int q = 0; q < block->across; ++q)
      block->sons.push_back(block_tree<S>(rows, a.leaf() ? r : a.sons[static_cast<std::size_t>(p)], cols,
                                          b.leaf() ? c : b.sons[static_cast<std::size_t>(q)], options, generator,
                                          leaves));
  return block;
}

/// The blocks of a file, read in the order of block_tree, without their factors; null for a damaged file.
template <class S>
std::unique_ptr<HBlock<S>> read_block_tree(std::istream& in, const std::vector<Cluster>& rows, int r,
                                           const std::vector<Cluster>& cols, int c) {
  const Cluster& a = rows[static_cast<std::size_t>(r)];
  const Cluster& b = cols[static_cast<std::size_t>(c)];
  auto block = std::make_unique<HBlock<S>>();
  block->i = a.first, block->j = b.first, block->m = a.size, block->n = b.size;
  const std::int64_t code = read_integer(in);
  if (code < 0 || code > 5) return nullptr;
  block->kind = static_cast<HKind>(code % 3);
  block->admissible = code >= 3;
  if (block->kind == HKind::low_rank) {
    block->rank = read_integer(in);
    if (block->rank < 0 || block->rank > std::max(a.size, b.size)) return nullptr;
  }
  if (!block->split()) return block;
  if (a.leaf() && b.leaf()) return nullptr;
  block->down = a.leaf() ? 1 : 2;
  block->across = b.leaf() ? 1 : 2;
  for (int p = 0; p < block->down; ++p)
    for (int q = 0; q < block->across; ++q) {
      block->sons.push_back(read_block_tree<S>(in, rows, a.leaf() ? r : a.sons[static_cast<std::size_t>(p)], cols,
                                               b.leaf() ? c : b.sons[static_cast<std::size_t>(q)]));
      if (!block->sons.back()) return nullptr;
    }
  return block;
}

template <class S>
void write_block_tree(std::ostream& out, const HBlock<S>& b) {
  write_integer(out, static_cast<std::int64_t>(b.kind) + (b.admissible ? 3 : 0));
  if (b.kind == HKind::low_rank) write_integer(out, b.rank);
  for (const auto& son : b.sons) write_block_tree(out, *son);
}

/// A copy of a tree of blocks, without the factors.
template <class S>
std::unique_ptr<HBlock<S>> copy_block_tree(const HBlock<S>& b) {
  auto copy = std::make_unique<HBlock<S>>();
  copy->i = b.i, copy->j = b.j, copy->m = b.m, copy->n = b.n;
  copy->kind = b.kind, copy->admissible = b.admissible;
  copy->down = b.down, copy->across = b.across, copy->rank = b.rank;
  for (const auto& son : b.sons) copy->sons.push_back(copy_block_tree(*son));
  return copy;
}

/// A block of a generator's matrix, in the order of the trees, for the approximations of low_rank.hpp.
template <class S>
class GeneratorBlock {
 public:
  GeneratorBlock(const MatrixGenerator<S>& generator, const IndexVector& rows, const IndexVector& cols,
                 const HBlock<S>& b)
      : generator_(generator), rows_(rows.segment(b.i, b.m)), cols_(cols.segment(b.j, b.n)) {}
  /// Row i and column j, written by the generator into `out`, which has their size.
  void row(Index i, Vector<S>& out) const {
    Eigen::Map<Matrix<S>> values(out.data(), 1, cols_.size());
    generator_.entries(rows_.segment(i, 1), cols_, values);
    check(out);
  }
  void col(Index j, Vector<S>& out) const {
    generator_.entries(rows_, cols_.segment(j, 1), out);
    check(out);
  }
  /// The entries between some rows and some columns.
  void entries(const IndexVector& rows, const IndexVector& cols, Matrix<S>& out) const {
    const IndexVector i = rows_(rows), j = cols_(cols);
    generator_.entries(i, j, out);
    check(out);
  }
  void dense(Matrix<S>& out) const {
    out.resize(rows_.size(), cols_.size());
    generator_.entries(rows_, cols_, out);
    check(out);
  }

 private:
  template <class Values>
  static void check(const Values& values) {
    if (!values.allFinite()) invalid_argument("HMatrix: the generator gives an entry that is not finite");
  }
  const MatrixGenerator<S>& generator_;
  Eigen::Ref<const IndexVector> rows_, cols_;
};

/// Computes the factors of a leaf: the form it takes, and false if its largest rank was reached before the tolerance.
template <class S>
bool build_leaf(const GeneratorBlock<S>& block, const HBlock<S>& leaf, const HOptions& options, HKind& kind,
                LowRankFactors<S>& f) {
  const Index m = leaf.m, n = leaf.n;
  bool accurate = true;
  const auto build_dense = [&] {
    kind = HKind::dense;
    f = LowRankFactors<S>();  // releases the crosses first
    block.dense(f.u);
  };
  if (!leaf.admissible) {
    build_dense();
    return true;
  }
  kind = HKind::low_rank;
  const Index paying = (m * n - 1) / (m + n);  // the largest rank that takes less memory than the matrix
  const Index limit = options.max_rank > 0 ? std::min<Index>(paying, options.max_rank) : paying;
  if (options.method == LowRank::svd) {
    Matrix<S> matrix;
    block.dense(matrix);
    f = truncated_svd<S>(matrix, options.tolerance, 0);
    if (f.rank() > limit && limit < paying) {
      f.u.conservativeResize(m, limit), f.v.conservativeResize(n, limit);
      return false;
    }
    if (f.rank() > limit) f.u = std::move(matrix), f.v.resize(0, 0), kind = HKind::dense;
    return true;
  }
  // The criterion of ACA is an estimate: before a recompression, which removes the excess, it is taken three times
  // lower.
  const double stop = options.recompress ? options.tolerance / 3 : options.tolerance;
  const CrossResult result =
      options.method == LowRank::aca ? aca<S>(m, n, block, stop, limit, f) : aca_plus<S>(m, n, block, stop, limit, f);
  if (result == CrossResult::rank_limit) {
    if (limit == paying) {  // the crosses cost as much as the matrix: its own compression may still pay
      build_dense();
      if (!options.recompress) return true;
      LowRankFactors<S> compressed = compress<S>(f.u, options.tolerance, options.max_rank);
      if (low_rank_pays(m, n, compressed.rank())) kind = HKind::low_rank, f = std::move(compressed);
      return true;
    }
    accurate = false;
  }
  if (options.recompress) truncate(f, options.tolerance, options.max_rank);
  return accurate;
}

/// A leaf to compute, and the one that is its transpose in a symmetric matrix, or null.
template <class S>
struct LeafTask {
  HBlock<S>*leaf, *transpose;
};

/// The leaves to compute, in the order of the list. In a symmetric matrix, those below the diagonal go with their
/// transposes above it, except where a rule of the user cuts the two sides in different blocks.
template <class S>
std::vector<LeafTask<S>> leaf_tasks(const std::vector<HBlock<S>*>& leaves, bool symmetric) {
  std::map<std::pair<Index, Index>, HBlock<S>*> below;  // by their first row and column
  if (symmetric)
    for (HBlock<S>* leaf : leaves)
      if (leaf->i > leaf->j) below.emplace(std::make_pair(leaf->i, leaf->j), leaf);
  std::vector<LeafTask<S>> tasks;
  for (HBlock<S>* leaf : leaves) {
    if (leaf->i > leaf->j) continue;
    const auto twin = below.find({leaf->j, leaf->i});
    const bool found = twin != below.end() && twin->second->m == leaf->n && twin->second->n == leaf->m;
    tasks.push_back({leaf, found ? twin->second : nullptr});
    if (found) below.erase(twin);
  }
  for (HBlock<S>* leaf : leaves)
    if (leaf->i > leaf->j && (!symmetric || below.count({leaf->i, leaf->j}) > 0)) tasks.push_back({leaf, nullptr});
  return tasks;
}

/// The factors of the transpose of a leaf: (U V^H)^T = conj(V) conj(U)^H.
template <class S>
LowRankFactors<S> transposed(const LowRankFactors<S>& f, HKind kind) {
  LowRankFactors<S> t;
  if (kind == HKind::dense)
    t.u = f.u.transpose();
  else
    t.u = f.v.conjugate(), t.v = f.u.conjugate();
  return t;
}

/// The bytes of the blocks to build, from the ranks of a sample of the low-rank ones: at most 32, spread over the list,
/// which is sorted by size. Each of the others counts with the larger rank of the two samples around it.
template <class S>
std::uint64_t estimated_bytes(const std::vector<HBlock<S>*>& leaves, const IndexVector& rows, const IndexVector& cols,
                              const MatrixGenerator<S>& generator, const HOptions& options, int threads) {
  std::uint64_t entries = 0;
  std::vector<const HBlock<S>*> admissible;
  for (const HBlock<S>* leaf : leaves)
    if (leaf->admissible)
      admissible.push_back(leaf);
    else
      entries += static_cast<std::uint64_t>(leaf->m * leaf->n);
  const Index n = static_cast<Index>(admissible.size()), samples = std::min<Index>(32, n);
  if (samples > 0) {
    const auto position = [&](Index k) { return samples == 1 ? 0 : k * (n - 1) / (samples - 1); };
    std::vector<Index> ranks(static_cast<std::size_t>(samples), 0);
    parallel_for(samples, threads, [&](Index k) {
      const HBlock<S>& leaf = *admissible[static_cast<std::size_t>(position(k))];
      HKind kind = HKind::low_rank;
      LowRankFactors<S> f;
      build_leaf(GeneratorBlock<S>(generator, rows, cols, leaf), leaf, options, kind, f);
      ranks[static_cast<std::size_t>(k)] = kind == HKind::dense ? leaf.m * leaf.n / (leaf.m + leaf.n) + 1 : f.rank();
    });
    for (Index k = 0, next = 0; k < n; ++k) {
      while (position(next) < k) ++next;
      const Index rank = std::max(ranks[static_cast<std::size_t>(next)],
                                  ranks[static_cast<std::size_t>(std::max<Index>(next - 1, 0))]);
      const HBlock<S>& leaf = *admissible[static_cast<std::size_t>(k)];
      entries += static_cast<std::uint64_t>(std::min(leaf.m * leaf.n, rank * (leaf.m + leaf.n)));
    }
  }
  return entries * sizeof(S);
}

/// y += alpha times the sum of op(leaf) x over some leaves, x and y being in the order of the trees. The low-rank blocks
/// meet x first, then every piece of rows of y receives its blocks in the order of the list: the result does not depend
/// on the number of threads. x and y may be rows of the same matrix if the rows read are not those written.
template <class S>
void multiply_leaves(const std::vector<const HBlock<S>*>& leaves, const std::vector<const LowRankFactors<S>*>& factors,
                     BlockOp op, S alpha, ConstDenseRef<S> x, DenseRef<S> y, int threads) {
  const bool plain = op == BlockOp::none;
  // The rows of x that a leaf reads, and those of y that it writes: the first one, and their number.
  const auto read = [&](const HBlock<S>& b) { return plain ? std::make_pair(b.j, b.n) : std::make_pair(b.i, b.m); };
  const auto written = [&](const HBlock<S>& b) { return plain ? std::make_pair(b.i, b.m) : std::make_pair(b.j, b.n); };
  const std::size_t count = leaves.size();
  const Index columns = x.cols();
  std::vector<Index> offset(count + 1, 0);  // of the products of the low-rank blocks with x, in t
  std::vector<std::size_t> tasks{0};        // the first leaf of each task: about 2^16 multiply-adds
  Index work = 0;
  for (std::size_t k = 0; k < count; ++k) {
    offset[k + 1] = offset[k] + leaves[k]->rank;
    work += leaves[k]->rank * read(*leaves[k]).second * columns;
    if (work > (Index(1) << 16) || k + 1 == count) tasks.push_back(k + 1), work = 0;
  }
  Matrix<S> t(offset[count], columns);
  parallel_for(static_cast<Index>(tasks.size()) - 1, threads, [&](Index task) {
    for (std::size_t k = tasks[static_cast<std::size_t>(task)]; k < tasks[static_cast<std::size_t>(task) + 1]; ++k) {
      if (leaves[k]->rank == 0) continue;
      const auto [i, m] = read(*leaves[k]);
      auto out = t.middleRows(offset[k], leaves[k]->rank);
      const auto in = x.middleRows(i, m);
      if (plain)
        out.noalias() = alpha * factors[k]->v.adjoint() * in;
      else if (op == BlockOp::adjoint)
        out.noalias() = alpha * factors[k]->u.adjoint() * in;
      else
        out.noalias() = alpha * factors[k]->u.transpose() * in;
    }
  });
  // The leaves of each piece of rows.
  const Index pieces = piece_count(y.rows(), row_piece);
  std::vector<std::vector<std::size_t>> of_piece(static_cast<std::size_t>(pieces));
  for (std::size_t k = 0; k < count; ++k) {
    const auto [i, m] = written(*leaves[k]);
    for (Index p = i / row_piece; p * row_piece < i + m; ++p) of_piece[static_cast<std::size_t>(p)].push_back(k);
  }
  parallel_for(pieces, threads, [&](Index p) {
    const Index begin = p * row_piece, end = std::min<Index>(begin + row_piece, y.rows());
    for (const std::size_t k : of_piece[static_cast<std::size_t>(p)]) {
      const HBlock<S>& leaf = *leaves[k];
      const auto [i, m] = written(leaf);
      const Index first = std::max(begin, i), h = std::min(end, i + m) - first;
      auto target = y.middleRows(first, h);
      if (leaf.kind == HKind::dense) {
        const auto in = x.middleRows(read(leaf).first, read(leaf).second);
        if (plain)
          target.noalias() += alpha * factors[k]->u.middleRows(first - i, h) * in;
        else if (op == BlockOp::adjoint)
          target.noalias() += alpha * factors[k]->u.middleCols(first - i, h).adjoint() * in;
        else
          target.noalias() += alpha * factors[k]->u.middleCols(first - i, h).transpose() * in;
      } else {
        const auto in = t.middleRows(offset[k], leaf.rank);
        if (plain)
          target.noalias() += factors[k]->u.middleRows(first - i, h) * in;
        else if (op == BlockOp::adjoint)
          target.noalias() += factors[k]->v.middleRows(first - i, h) * in;
        else
          target.noalias() += factors[k]->v.middleRows(first - i, h).conjugate() * in;
      }
    }
  });
}

/// The same for leaves in RAM or on disk: those on disk are read once, in the order of their positions, by batches of at
/// most panel_bytes, or one block.
template <class S>
void multiply_blocks(std::vector<const HBlock<S>*> leaves, BlockOp op, S alpha, ConstDenseRef<S> x, DenseRef<S> y,
                     int threads) {
  leaves.erase(std::remove_if(leaves.begin(), leaves.end(), [](const HBlock<S>* leaf) { return leaf->zero(); }),
               leaves.end());
  const auto on_disk = std::stable_partition(leaves.begin(), leaves.end(), [](const auto* leaf) { return !leaf->file; });
  std::sort(on_disk, leaves.end(), [](const auto* a, const auto* b) {
    return std::make_pair(a->file, a->position) < std::make_pair(b->file, b->position);
  });
  std::vector<const LowRankFactors<S>*> factors;
  std::vector<const HBlock<S>*> batch(leaves.begin(), on_disk);
  for (const HBlock<S>* leaf : batch) factors.push_back(&leaf->factors);
  if (!batch.empty()) multiply_leaves<S>(batch, factors, op, alpha, x, y, threads);
  for (auto next = on_disk; next != leaves.end();) {
    std::vector<LowRankFactors<S>> held;
    std::uint64_t bytes = 0;
    batch.clear(), factors.clear();
    while (next != leaves.end() && (batch.empty() || bytes + (*next)->bytes() <= panel_bytes)) {
      bytes += (*next)->bytes();
      held.push_back(read_factors(**next));
      batch.push_back(*next++);
    }
    for (const LowRankFactors<S>& f : held) factors.push_back(&f);
    multiply_leaves<S>(batch, factors, op, alpha, x, y, threads);
  }
}

/// The operations on H-matrices that need their blocks.
template <class S>
struct HAccess {
  using Tree = ClusterTree<RealOf<S>>;
  using Block = HBlock<S>;

  static Block* root(HMatrix<S>& A) { return A.root_.get(); }
  /// The blocks of an H-matrix and the scratch file of their factors (null in RAM), which leave the matrix empty.
  static std::pair<std::unique_ptr<Block>, std::unique_ptr<ScratchFile>> release(HMatrix<S>&& A) {
    std::pair<std::unique_ptr<Block>, std::unique_ptr<ScratchFile>> parts(std::move(A.root_), std::move(A.file_));
    A = HMatrix<S>();
    return parts;
  }
  static const Block* root(const HMatrix<S>& A) { return A.root_.get(); }
  static const std::shared_ptr<const Tree>& rows(const HMatrix<S>& A) { return A.rows_; }
  static const std::shared_ptr<const Tree>& cols(const HMatrix<S>& A) { return A.cols_; }
  /// True if a matrix has these trees, or trees with the same clusters.
  static bool has_trees(const HMatrix<S>& A, const Tree& rows, const Tree& cols) {
    return A.rows_ && ClusterAccess::same(*A.rows_, rows) && ClusterAccess::same(*A.cols_, cols);
  }
  static bool same_trees(const HMatrix<S>& A, const HMatrix<S>& B) {
    return B.rows_ && has_trees(A, *B.rows_, *B.cols_);
  }
  /// The size of the largest leaf of the trees, whose blocks the arithmetic handles as dense ones.
  static Index small_blocks(const HMatrix<S>& A) {
    return std::max(ClusterAccess::largest_leaf(*A.rows_), ClusterAccess::largest_leaf(*A.cols_));
  }

  /// A matrix of zeros with the blocks of two trees; `leaves` receives those that are not negligible.
  static HMatrix<S> zeros(std::shared_ptr<const Tree> rows, std::shared_ptr<const Tree> cols, const HOptions& options,
                          const MatrixGenerator<S>* generator, std::vector<Block*>& leaves) {
    HMatrix<S> A;
    A.rows_ = std::move(rows);
    A.cols_ = std::move(cols);
    if (A.rows() > 0 && A.cols() > 0)
      A.root_ = block_tree<S>(ClusterAccess::clusters(*A.rows_), 0, ClusterAccess::clusters(*A.cols_), 0, options,
                              generator, leaves);
    return A;
  }
  /// Puts a matrix whose leaves have no factors yet on disk.
  static void to_disk(HMatrix<S>& A, const std::filesystem::path& folder) {
    if (!A.root_) return;
    A.file_ = std::make_unique<ScratchFile>(0, folder);
    for_each_leaf(*A.root_, [&](Block& leaf) { leaf.file = A.file_.get(); });
  }
  static std::vector<const Block*> leaves(const HMatrix<S>& A) {
    std::vector<const Block*> list;
    if (A.root_) for_each_leaf<const Block>(*A.root_, [&](const Block& leaf) { list.push_back(&leaf); });
    return list;
  }

  static HMatrix<S> build(std::shared_ptr<const Tree> rows, std::shared_ptr<const Tree> cols,
                          const MatrixGenerator<S>& generator, const MatrixOptions& options, const char* where) {
    const int threads = worker_count(options.threads, where);
    check_hierarchical(options.hierarchical, where);
    if (!rows || !cols) invalid_argument(std::string(where) + ": a cluster tree is null");
    if (rows->size() != generator.rows() || cols->size() != generator.cols())
      invalid_argument(std::string(where) + ": the cluster trees have " + size_text(rows->size(), cols->size()) +
                       " indices for a generator of " + size_text(generator.rows(), generator.cols()));
    const bool symmetric = options.hierarchical.symmetric;
    if (symmetric && !ClusterAccess::same(*rows, *cols))
      invalid_argument(std::string(where) + ": the rows and the columns of a symmetric matrix must have the same clusters");
    const std::uint64_t budget = read_budget(options.memory, where);
    std::vector<Block*> list;
    HMatrix<S> A = zeros(std::move(rows), std::move(cols), options.hierarchical, &generator, list);
    const auto larger = [](const Block* a, const Block* b) { return a->m * a->n > b->m * b->n; };
    std::stable_sort(list.begin(), list.end(), larger);
    const IndexVector& row_order = ClusterAccess::order(*A.rows_);
    const IndexVector& col_order = ClusterAccess::order(*A.cols_);
    std::uint64_t bytes = storage_bytes(A.rows(), A.cols(), sizeof(S));
    if (bytes > budget && options.memory.residence != Residence::out_of_core)
      bytes = estimated_bytes(list, row_order, col_order, generator, options.hierarchical, threads);
    if (A.root_ && goes_out_of_core(options.memory, bytes, budget, where)) to_disk(A, options.memory.folder);
    std::vector<LeafTask<S>> tasks = leaf_tasks(list, symmetric);
    // The largest first, so that the last tasks of the parallel loop are short.
    std::stable_sort(tasks.begin(), tasks.end(),
                     [&](const LeafTask<S>& a, const LeafTask<S>& b) { return larger(a.leaf, b.leaf); });
    std::atomic<Index> limited{0};
    parallel_for(static_cast<Index>(tasks.size()), threads, [&](Index k) {
      const auto& [leaf, transpose] = tasks[static_cast<std::size_t>(k)];
      HKind kind = HKind::low_rank;
      LowRankFactors<S> f;
      if (!build_leaf(GeneratorBlock<S>(generator, row_order, col_order, *leaf), *leaf, options.hierarchical, kind, f))
        limited += transpose ? 2 : 1;
      if (transpose) store(*transpose, kind, transposed(f, kind));
      store(*leaf, kind, std::move(f));
    });
    if (limited > 0)
      warn(std::string(where) + ": " + std::to_string(limited.load()) + " blocks out of " +
           std::to_string(list.size()) + " reached the largest rank (" + std::to_string(options.hierarchical.max_rank) +
           ") before the tolerance");
    return A;
  }

  /// A copy, on disk in `folder` or in RAM, as the caller's build decided.
  static HMatrix<S> copy(const HMatrix<S>& A, bool disk, const std::filesystem::path& folder) {
    HMatrix<S> B;
    B.rows_ = A.rows_;
    B.cols_ = A.cols_;
    if (!A.root_) return B;
    B.root_ = copy_block_tree(*A.root_);
    if (disk) to_disk(B, folder);
    const std::vector<const Block*> from = leaves(A);
    std::size_t k = 0;
    for_each_leaf(*B.root_, [&](Block& to) {
      const Block& leaf = *from[k++];
      store(to, leaf.kind, leaf.file ? read_factors(leaf) : LowRankFactors<S>(leaf.factors));
    });
    return B;
  }

  static void save(const HMatrix<S>& A, std::ostream& out) {
    write_integer(out, A.rows_ ? (A.rows_ == A.cols_ ? 1 : 2) : 0);  // the number of trees
    if (!A.rows_) return;
    ClusterAccess::save(*A.rows_, out);
    if (A.rows_ != A.cols_) ClusterAccess::save(*A.cols_, out);
    if (!A.root_) return;
    write_block_tree(out, *A.root_);
    for (const Block* leaf : leaves(A)) {
      const auto write = [&](const LowRankFactors<S>& f) {
        write_raw(out, f.u.data(), static_cast<std::uint64_t>(f.u.size()) * sizeof(S));
        write_raw(out, f.v.data(), static_cast<std::uint64_t>(f.v.size()) * sizeof(S));
      };
      if (leaf->zero()) continue;
      if (leaf->file)
        write(read_factors(*leaf));
      else
        write(leaf->factors);
    }
  }
  /// Reads an m x n matrix; disk(bytes) tells whether its blocks go on disk, in `folder`. Throws std::invalid_argument,
  /// with the message `damaged`, for a damaged file.
  template <class Decision>
  static HMatrix<S> load(std::istream& in, Index m, Index n, Decision&& disk, const std::filesystem::path& folder,
                         const std::string& damaged) {
    HMatrix<S> A;
    const std::int64_t trees = read_integer(in);
    if (trees == 0 && m == 0 && n == 0) return A;
    if (trees == 1 || trees == 2) A.rows_ = ClusterAccess::load<RealOf<S>>(in, m);
    if (A.rows_) A.cols_ = trees == 1 ? A.rows_ : ClusterAccess::load<RealOf<S>>(in, n);
    if (!A.rows_ || !A.cols_ || A.cols_->size() != n) invalid_argument(damaged);
    if (m == 0 || n == 0) return A;
    A.root_ = read_block_tree<S>(in, ClusterAccess::clusters(*A.rows_), 0, ClusterAccess::clusters(*A.cols_), 0);
    if (!A.root_) invalid_argument(damaged);
    if (disk(A.memory())) to_disk(A, folder);
    for_each_leaf(*A.root_, [&](Block& leaf) {
      const HKind kind = leaf.kind;
      LowRankFactors<S> f;
      f.u.resize(leaf.m, kind == HKind::dense ? leaf.n : leaf.rank);
      if (kind == HKind::low_rank) f.v.resize(leaf.n, leaf.rank);
      read_raw(in, f.u.data(), static_cast<std::uint64_t>(f.u.size()) * sizeof(S));
      read_raw(in, f.v.data(), static_cast<std::uint64_t>(f.v.size()) * sizeof(S));
      store(leaf, kind, std::move(f));
    });
    return A;
  }
};

}  // namespace detail

template <class S>
HMatrix<S>::HMatrix(std::shared_ptr<const Tree> rows, std::shared_ptr<const Tree> cols,
                    const MatrixGenerator<S>& generator, const MatrixOptions& options)
    : HMatrix(detail::HAccess<S>::build(std::move(rows), std::move(cols), generator, options, "HMatrix")) {}

template <class S>
HMatrix<S> HMatrix<S>::copy(const MemoryOptions& options) const {
  const char* where = "HMatrix::copy";
  const std::uint64_t budget = detail::read_budget(options, where), bytes = memory();
  return detail::HAccess<S>::copy(*this, bytes > 0 && detail::goes_out_of_core(options, bytes, budget, where),
                                  options.folder);
}

template <class S>
void HMatrix<S>::multiply(S alpha, Eigen::Ref<const Matrix<S>> X, S beta, MatrixOut<S> Y, int threads) const {
  const char* where = "HMatrix::multiply";
  const int count = detail::worker_count(threads, where);
  if (X.rows() != cols() || Y.rows() != rows() || X.cols() != Y.cols())
    detail::invalid_argument(std::string(where) + ": X is " + detail::size_text(X.rows(), X.cols()) + " and Y is " +
                             detail::size_text(Y.rows(), Y.cols()) + " for a " + detail::size_text(rows(), cols()) +
                             " matrix");
  if (detail::views_overlap(X, Y)) detail::invalid_argument(std::string(where) + ": X and Y overlap");
  if (!root_ || X.cols() == 0) {
    detail::scale_rows<S>(Y, beta, count);
    return;
  }
  const IndexVector& row_order = detail::ClusterAccess::order(*rows_);
  const IndexVector& col_order = detail::ClusterAccess::order(*cols_);
  const Matrix<S> x = X(col_order, Eigen::placeholders::all);
  Matrix<S> y = Matrix<S>::Zero(rows(), X.cols());
  detail::multiply_blocks<S>(detail::HAccess<S>::leaves(*this), detail::BlockOp::none, S(1), x, y, count);
  detail::parallel_for(detail::piece_count(rows(), detail::row_piece), count, [&](Index p) {
    const Index first = p * detail::row_piece, last = std::min(first + detail::row_piece, rows());
    for (Index c = 0; c < Y.cols(); ++c)
      for (Index i = first; i < last; ++i) {
        S& value = Y(row_order[i], c);
        value = beta == S(0) ? S(alpha * y(i, c)) : S(alpha * y(i, c) + beta * value);
      }
  });
}

template <class S>
void HMatrix<S>::scale(S alpha) {
  if (!root_ || alpha == S(1)) return;
  detail::for_each_leaf(*root_, [&](detail::HBlock<S>& leaf) {
    if (leaf.zero()) return;
    if (alpha == S(0)) {
      detail::store(leaf, detail::HKind::low_rank, {Matrix<S>(leaf.m, 0), Matrix<S>(leaf.n, 0)});
      return;
    }
    detail::LowRankFactors<S> f = leaf.file ? detail::read_factors(leaf) : std::move(leaf.factors);
    f.u *= alpha;
    detail::store(leaf, leaf.kind, std::move(f));
  });
}

template <class S>
std::uint64_t HMatrix<S>::memory() const noexcept {
  std::uint64_t bytes = 0;
  if (root_) detail::for_each_leaf<const detail::HBlock<S>>(*root_, [&](const auto& leaf) { bytes += leaf.bytes(); });
  return bytes;
}

template <class S>
double HMatrix<S>::compression() const noexcept {
  return root_ ? double(memory()) / (double(rows()) * double(cols()) * double(sizeof(S))) : 0.0;
}

template <class S>
void HMatrix<S>::save(const std::filesystem::path& file) const {
  const char* where = "HMatrix::save";
  std::ofstream out = detail::open_output(file, where);
  FileInfo info;
  info.kind = StoredKind::hierarchical;
  info.scalar = detail::scalar_kind<S>();
  info.rows = rows();
  info.cols = cols();
  detail::write_header(out, info);
  detail::HAccess<S>::save(*this, out);
  detail::check_written(out, file, where);
}

template <class S>
HMatrix<S> HMatrix<S>::load(const std::filesystem::path& file, const MemoryOptions& memory) {
  const char* where = "HMatrix::load";
  std::ifstream in = detail::open_input(file, where);
  const FileInfo info = detail::read_header(in, file, StoredKind::hierarchical, detail::scalar_kind<S>(), where);
  detail::check_sizes(info.rows, info.cols, where);
  const std::uint64_t budget = detail::read_budget(memory, where);
  return detail::HAccess<S>::load(
      in, info.rows, info.cols,
      [&](std::uint64_t bytes) { return bytes > 0 && detail::goes_out_of_core(memory, bytes, budget, where); },
      memory.folder, std::string(where) + ": " + file.string() + " is damaged");
}

template <class S>
Eigen::SparseMatrix<S> dense_leaves(const HMatrix<S>& A, int threads) {
  using detail::ClusterAccess;
  using Access = detail::HAccess<S>;
  using Block = detail::HBlock<S>;
  const char* where = "dense_leaves";
  const int count = detail::worker_count(threads, where);
  Eigen::SparseMatrix<S> N(A.rows(), A.cols());
  std::vector<const Block*> blocks;
  for (const Block* leaf : Access::leaves(A))
    if (leaf->kind == detail::HKind::dense && leaf->m > 0 && leaf->n > 0) blocks.push_back(leaf);
  if (blocks.empty()) return N;
  const IndexVector &row = ClusterAccess::order(*Access::rows(A)), &col = ClusterAccess::order(*Access::cols(A));

  // The columns of a cluster without sons cross the same blocks, so they have the same rows, which are sorted once.
  struct Columns {
    Index first = 0, size = 0;
    std::vector<const Block*> blocks;
    Index rows = 0;         ///< of all these blocks
    std::vector<int> place;  ///< among the sorted rows, of those of the blocks one after the other
  };
  std::vector<Columns> clusters;
  for (const detail::Cluster& c : ClusterAccess::clusters(*Access::cols(A)))
    if (c.leaf() && c.size > 0) clusters.push_back({c.first, c.size, {}, 0, {}});
  std::sort(clusters.begin(), clusters.end(), [](const Columns& a, const Columns& b) { return a.first < b.first; });
  /// Where the rows of a block are in `place`, for each cluster of its columns from `cluster` on.
  struct Parts {
    std::size_t cluster = 0;
    std::vector<Index> at;
  };
  std::vector<Parts> parts(blocks.size());
  for (std::size_t k = 0; k < blocks.size(); ++k) {
    const Block& b = *blocks[k];
    const auto found = std::lower_bound(clusters.begin(), clusters.end(), b.j,
                                        [](const Columns& c, Index j) { return c.first < j; });
    parts[k].cluster = static_cast<std::size_t>(found - clusters.begin());
    for (auto c = found; c != clusters.end() && c->first < b.j + b.n; ++c) {
      parts[k].at.push_back(c->rows);
      c->blocks.push_back(&b);
      c->rows += b.m;
    }
  }

  // The pattern.
  Index entries = 0;
  for (const Columns& c : clusters) entries += c.rows * c.size;
  if (entries > std::numeric_limits<int>::max())
    throw std::runtime_error("fe: dense_leaves: the dense blocks have " + std::to_string(entries) +
                             " entries, and the indices of Eigen::SparseMatrix stop at 2^31 - 1");
  int* const start = N.outerIndexPtr();
  for (const Columns& c : clusters)
    for (Index j = c.first; j < c.first + c.size; ++j) start[col[j] + 1] = static_cast<int>(c.rows);
  for (Index j = 0; j < A.cols(); ++j) start[j + 1] += start[j];
  N.resizeNonZeros(entries);
  detail::parallel_for(static_cast<Index>(clusters.size()), count, [&](Index k) {
    Columns& c = clusters[static_cast<std::size_t>(k)];
    std::vector<std::pair<int, int>> sorted;  // the rows, and their places before the sort
    sorted.reserve(static_cast<std::size_t>(c.rows));
    for (const Block* b : c.blocks)
      for (Index i = b->i; i < b->i + b->m; ++i)
        sorted.emplace_back(static_cast<int>(row[i]), static_cast<int>(sorted.size()));
    std::sort(sorted.begin(), sorted.end());
    c.place.resize(sorted.size());
    for (std::size_t i = 0; i < sorted.size(); ++i)
      c.place[static_cast<std::size_t>(sorted[i].second)] = static_cast<int>(i);
    for (Index j = c.first; j < c.first + c.size; ++j) {
      int* const inner = N.innerIndexPtr() + start[col[j]];
      for (std::size_t i = 0; i < sorted.size(); ++i) inner[i] = sorted[i].first;
    }
  });

  // The entries: each block is read once.
  detail::LeafCache<S> cache(0);
  detail::parallel_for(static_cast<Index>(blocks.size()), count, [&](Index k) {
    const Block& b = *blocks[static_cast<std::size_t>(k)];
    const Parts& part = parts[static_cast<std::size_t>(k)];
    const auto f = cache.read(b);
    for (std::size_t p = 0; p < part.at.size(); ++p) {
      const Columns& c = clusters[part.cluster + p];
      const int* const place = c.place.data() + part.at[p];
      for (Index j = c.first; j < c.first + c.size; ++j) {
        S* const out = N.valuePtr() + start[col[j]];
        const S* const in = f.u().col(j - b.j).data();
        for (Index i = 0; i < b.m; ++i) out[place[i]] = in[i];
      }
    }
  });
  return N;
}

}  // namespace fe
