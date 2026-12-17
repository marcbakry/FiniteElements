#pragma once
/// \file
/// The blocks of an H-matrix: the block tree, and the factors of its leaves in RAM or in a scratch file.

#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/disk.hpp"
#include "fe/linalg/detail/low_rank.hpp"

namespace fe::detail {

enum class HKind : std::uint8_t {
  split,    ///< the blocks of its sons
  dense,    ///< a leaf: the matrix, in factors.u
  low_rank  ///< a leaf: U V^H; zero when its rank is 0
};

/// A block of an H-matrix: the rows and columns at the positions i, ..., i + m - 1 and j, ..., j + n - 1 of the trees.
/// A split block has a son for each pair of sons of its two clusters, a cluster without sons counting as its own son.
/// So two blocks with the same cluster have the same parts of it, whatever their other cluster.
template <class S>
struct HBlock {
  Index i = 0, j = 0, m = 0, n = 0;
  HKind kind = HKind::low_rank;
  bool admissible = false;  ///< a leaf that takes the low-rank form when it pays
  int down = 0, across = 0;
  std::vector<std::unique_ptr<HBlock>> sons;  ///< down x across, row by row
  Index rank = 0;                             ///< of a low-rank leaf
  LowRankFactors<S> factors;                  ///< of a leaf in RAM
  ScratchFile* file = nullptr;                ///< of a leaf on disk: u then v, at `position`
  std::uint64_t position = 0, capacity = 0;

  const HBlock& son(int p, int q) const {
    return *sons[static_cast<std::size_t>(p) * static_cast<std::size_t>(across) + static_cast<std::size_t>(q)];
  }
  HBlock& son(int p, int q) {
    return *sons[static_cast<std::size_t>(p) * static_cast<std::size_t>(across) + static_cast<std::size_t>(q)];
  }
  bool split() const noexcept { return kind == HKind::split; }
  bool zero() const noexcept { return kind == HKind::low_rank && rank == 0; }
  /// The entries that a leaf stores.
  Index entries() const noexcept { return kind == HKind::dense ? m * n : kind == HKind::low_rank ? rank * (m + n) : 0; }
  std::uint64_t bytes() const noexcept { return static_cast<std::uint64_t>(entries()) * sizeof(S); }
};

/// Calls f(leaf) for the leaves of a tree of blocks, in the order of its sons.
template <class Block, class F>
void for_each_leaf(Block& b, F&& f) {
  if (!b.split()) {
    f(b);
    return;
  }
  for (auto& son : b.sons) for_each_leaf(*son, f);
}

/// Reads the factors of a leaf on disk.
template <class S>
LowRankFactors<S> read_factors(const HBlock<S>& b) {
  LowRankFactors<S> f;
  if (b.kind == HKind::dense) {
    f.u.resize(b.m, b.n);
    b.file->read(b.position, f.u.data(), b.bytes());
  } else {
    f.u.resize(b.m, b.rank), f.v.resize(b.n, b.rank);
    const std::uint64_t first = static_cast<std::uint64_t>(f.u.size()) * sizeof(S);
    b.file->read(b.position, f.u.data(), first);
    b.file->read(b.position + first, f.v.data(), b.bytes() - first);
  }
  return f;
}

/// Gives a leaf its form and its factors, in RAM or on disk as the leaf is. A range of the file is used again when the
/// new factors fit in it.
template <class S>
void store(HBlock<S>& b, HKind kind, LowRankFactors<S>&& f) {
  b.kind = kind;
  b.rank = kind == HKind::low_rank ? f.rank() : 0;
  if (!b.file) {
    b.factors = std::move(f);
    return;
  }
  if (b.bytes() > b.capacity) {
    b.capacity = b.bytes();
    b.position = b.file->allocate(b.capacity);
  }
  const std::uint64_t first = static_cast<std::uint64_t>(f.u.size()) * sizeof(S);
  b.file->write(b.position, f.u.data(), first);
  if (kind == HKind::low_rank) b.file->write(b.position + first, f.v.data(), b.bytes() - first);
}

/// The leaves that one operation reads: those in RAM as they are, and those on disk through a cache, since the
/// arithmetic reads a block many times. Thread-safe. The leaves must not change meanwhile.
template <class S>
class LeafCache {
 public:
  /// The factors of a leaf, which a leaf on disk keeps alive.
  class Leaf {
   public:
    explicit Leaf(const LowRankFactors<S>& f) : factors_(&f) {}
    explicit Leaf(std::shared_ptr<const LowRankFactors<S>> f) : held_(std::move(f)), factors_(held_.get()) {}
    const Matrix<S>& u() const { return factors_->u; }
    const Matrix<S>& v() const { return factors_->v; }

   private:
    std::shared_ptr<const LowRankFactors<S>> held_;
    const LowRankFactors<S>* factors_;
  };

  /// Keeps at most about `bytes`, the most recent ones.
  explicit LeafCache(std::uint64_t bytes) : limit_(bytes) {}

  Leaf read(const HBlock<S>& b) {
    if (!b.file) return Leaf(b.factors);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto found = entries_.find(&b);
      if (found != entries_.end()) {
        order_.splice(order_.begin(), order_, found->second.place);
        return Leaf(found->second.factors);
      }
    }
    const auto factors = std::make_shared<const LowRankFactors<S>>(read_factors(b));
    std::lock_guard<std::mutex> lock(mutex_);
    if (b.bytes() <= limit_ && entries_.find(&b) == entries_.end()) {
      order_.push_front(&b);
      entries_.emplace(&b, Entry{factors, order_.begin()});
      used_ += b.bytes();
      while (used_ > limit_) {
        used_ -= order_.back()->bytes();
        entries_.erase(order_.back());
        order_.pop_back();
      }
    }
    return Leaf(factors);
  }

 private:
  struct Entry {
    std::shared_ptr<const LowRankFactors<S>> factors;
    typename std::list<const HBlock<S>*>::iterator place;
  };
  std::mutex mutex_;
  std::uint64_t limit_, used_ = 0;
  std::list<const HBlock<S>*> order_;  ///< the most recent first
  std::unordered_map<const HBlock<S>*, Entry> entries_;
};

/// Y += alpha op(A) X, on the calling thread, for a block A whose leaves are read through `cache`. X and Y have the rows
/// of its clusters.
template <class S>
void apply_block(LeafCache<S>& cache, BlockOp op, S alpha, const HBlock<S>& a, ConstDenseRef<S> X, DenseRef<S> Y) {
  if (a.split()) {
    for (const auto& son : a.sons) {
      const Index i = son->i - a.i, j = son->j - a.j;
      if (op == BlockOp::none)
        apply_block<S>(cache, op, alpha, *son, X.middleRows(j, son->n), Y.middleRows(i, son->m));
      else
        apply_block<S>(cache, op, alpha, *son, X.middleRows(i, son->m), Y.middleRows(j, son->n));
    }
    return;
  }
  if (a.zero()) return;
  const typename LeafCache<S>::Leaf f = cache.read(a);
  if (a.kind == HKind::dense) {
    switch (op) {
      case BlockOp::none:
        Y.noalias() += alpha * f.u() * X;
        return;
      case BlockOp::adjoint:
        Y.noalias() += alpha * f.u().adjoint() * X;
        return;
      case BlockOp::transpose:
        Y.noalias() += alpha * f.u().transpose() * X;
        return;
    }
  }
  Matrix<S> t;
  switch (op) {
    case BlockOp::none:  // U (V^H X)
      t.noalias() = alpha * f.v().adjoint() * X;
      Y.noalias() += f.u() * t;
      return;
    case BlockOp::adjoint:  // V (U^H X)
      t.noalias() = alpha * f.u().adjoint() * X;
      Y.noalias() += f.v() * t;
      return;
    case BlockOp::transpose:  // conj(V) (U^T X)
      t.noalias() = alpha * f.u().transpose() * X;
      Y.noalias() += f.v().conjugate() * t;
      return;
  }
}

}  // namespace fe::detail
