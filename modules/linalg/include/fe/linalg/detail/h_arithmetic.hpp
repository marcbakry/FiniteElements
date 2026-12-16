#pragma once
/// \file
/// The arithmetic of the H-matrices, by accumulated updates (S. Boerm, 2017): a block of the result collects all its
/// contributions in one low-rank matrix, kept truncated, and a list of products whose two factors are both split. Going
/// down to its sons, it gives them their parts of the first and the products of the sons of the second, which add up in
/// turn. So a contribution of large blocks is truncated once per level instead of once per small block, and the sons
/// are independent tasks.

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/detail/h_blocks.hpp"
#include "fe/linalg/detail/tasks.hpp"
#include "fe/linalg/hmatrix.hpp"

namespace fe::detail {

/// What an m x n block of a result is to receive: dense + sum + the products.
template <class S>
struct HUpdate {
  /// alpha A B, both split.
  struct Product {
    S alpha;
    const HBlock<S>* a;
    const HBlock<S>* b;
  };
  Index m = 0, n = 0;
  bool in_dense = false;  ///< collects in `dense`, as the small blocks and the dense leaves do, instead of `sum`
  Matrix<S> dense;        ///< empty for zero
  LowRankFactors<S> sum;  ///< rank 0 for zero
  std::vector<Product> products;
  bool empty() const noexcept { return dense.size() == 0 && sum.rank() == 0 && products.empty(); }
};

/// The operations of one call: their tolerance, and the cache of the blocks on disk that they read.
template <class S>
class HArithmetic {
 public:
  using Block = HBlock<S>;
  using Update = HUpdate<S>;
  using Leaf = typename LeafCache<S>::Leaf;

  /// `small`: the size of the clusters whose blocks collect their updates in a dense matrix, that of the leaves.
  HArithmetic(const HOptions& options, Index small, LeafCache<S>& cache)
      : tolerance_(options.tolerance), max_rank_(options.max_rank), small_(small), cache_(cache) {}

  Update update(Index m, Index n) const {
    Update w;
    w.m = m, w.n = n;
    w.in_dense = std::min(m, n) <= small_;
    w.sum.u.resize(m, 0), w.sum.v.resize(n, 0);
    return w;
  }

  /// An empty update of a block of the result: a dense leaf collects in a dense matrix, so that nothing is truncated.
  Update update(const Block& c) const {
    Update w = update(c.m, c.n);
    w.in_dense = w.in_dense || c.kind == HKind::dense;
    return w;
  }

  /// Y += alpha A X, or alpha A^H X, for a block A; X and Y have the rows of its clusters.
  void apply(bool adjoint, S alpha, const Block& a, ConstDenseRef<S> X, DenseRef<S> Y) const {
    if (a.split()) {
      for (const auto& son : a.sons) {
        const Index i = son->i - a.i, j = son->j - a.j;
        if (adjoint)
          apply(true, alpha, *son, X.middleRows(i, son->m), Y.middleRows(j, son->n));
        else
          apply(false, alpha, *son, X.middleRows(j, son->n), Y.middleRows(i, son->m));
      }
      return;
    }
    if (a.zero()) return;
    const Leaf f = cache_.read(a);
    if (a.kind == HKind::dense) {
      if (adjoint)
        Y.noalias() += alpha * f.u().adjoint() * X;
      else
        Y.noalias() += alpha * f.u() * X;
    } else if (adjoint) {
      const Matrix<S> t = alpha * f.u().adjoint() * X;
      Y.noalias() += f.v() * t;
    } else {
      const Matrix<S> t = alpha * f.v().adjoint() * X;
      Y.noalias() += f.u() * t;
    }
  }

  /// w += U V^H.
  void add_factors(Update& w, Matrix<S>&& U, Matrix<S>&& V) const {
    if (U.cols() == 0) return;
    if (w.in_dense) {
      if (w.dense.size() == 0) w.dense = Matrix<S>::Zero(w.m, w.n);
      w.dense.noalias() += U * V.adjoint();
      return;
    }
    const bool first = w.sum.rank() == 0;
    append(w.sum, std::move(U), std::move(V));
    if (!first) truncate(w.sum, tolerance_, max_rank_);  // a term alone loses nothing
  }
  /// w += D.
  void add_dense(Update& w, Matrix<S>&& D) const {
    if (!w.in_dense) {
      LowRankFactors<S> f = compress<S>(D, tolerance_, max_rank_);
      add_factors(w, std::move(f.u), std::move(f.v));
    } else if (w.dense.size() == 0) {
      w.dense = std::move(D);
    } else {
      w.dense += D;
    }
  }

  /// w += alpha B, for a block B of the same clusters.
  void add_block(Update& w, S alpha, const Block& b) const {
    if (b.zero()) return;
    if (!b.split()) {
      const Leaf f = cache_.read(b);
      if (b.kind == HKind::dense)
        add_dense(w, alpha * f.u());
      else
        add_factors(w, alpha * f.u(), Matrix<S>(f.v()));
      return;
    }
    std::vector<Update> parts;
    for (const auto& son : b.sons) {
      parts.push_back(update(son->m, son->n));
      add_block(parts.back(), alpha, *son);
    }
    merge(w, parts, b.down, b.across);
  }

  /// w += alpha A B, the columns of A and the rows of B being the same cluster. The product of two split blocks joins
  /// the list of w; in the others, one factor is low rank or has few rows or columns.
  void add_product(Update& w, S alpha, const Block& a, const Block& b) const {
    if (a.zero() || b.zero()) return;
    if (a.split() && b.split()) {
      w.products.push_back({alpha, &a, &b});
      return;
    }
    const Index m = a.m, q = a.n, n = b.n;
    const auto times_b = [&](S factor, ConstDenseRef<S> X) {  // (factor X^H B)^H
      Matrix<S> out = Matrix<S>::Zero(n, X.cols());
      apply(true, Eigen::numext::conj(factor), b, X, out);
      return out;
    };
    const auto a_times = [&](S factor, ConstDenseRef<S> X) {
      Matrix<S> out = Matrix<S>::Zero(m, X.cols());
      apply(false, factor, a, X, out);
      return out;
    };
    if (a.kind == HKind::low_rank) {
      const Leaf f = cache_.read(a);
      add_factors(w, Matrix<S>(f.u()), times_b(alpha, f.v()));
    } else if (b.kind == HKind::low_rank) {
      const Leaf f = cache_.read(b);
      add_factors(w, a_times(alpha, f.u()), Matrix<S>(f.v()));
    } else if (a.kind == HKind::dense) {
      const Leaf f = cache_.read(a);
      if (w.in_dense)
        add_dense(w, times_b(alpha, f.u().adjoint()).adjoint());
      else if (q <= m)
        add_factors(w, Matrix<S>(f.u()), times_b(alpha, Matrix<S>::Identity(q, q)));
      else
        add_factors(w, Matrix<S>::Identity(m, m), times_b(alpha, f.u().adjoint()));
    } else {
      const Leaf f = cache_.read(b);
      if (w.in_dense)
        add_dense(w, a_times(alpha, f.u()));
      else if (q <= n)
        add_factors(w, a_times(alpha, Matrix<S>::Identity(q, q)), f.u().adjoint());
      else
        add_factors(w, a_times(alpha, f.u()), Matrix<S>::Identity(n, n));
    }
  }

  /// Adds an update to a block C of the same clusters. The parts of the sons of a split block go to the queue, or are
  /// done at once without one.
  void apply_update(Update&& w, Block& c, TaskQueue* queue) const {
    if (w.empty()) return;
    if (!c.split()) {
      collect(w);
      add_to_leaf(w, c);
      return;
    }
    for (auto& son : c.sons) {
      auto part = std::make_shared<Update>(update(*son));
      const Index i = son->i - c.i, j = son->j - c.j;
      if (w.dense.size() > 0) add_dense(*part, w.dense.block(i, j, son->m, son->n));
      if (w.sum.rank() > 0) {
        if (part->in_dense) {
          add_factors(*part, w.sum.u.middleRows(i, son->m), w.sum.v.middleRows(j, son->n));
        } else {
          part->sum.u = w.sum.u.middleRows(i, son->m);
          part->sum.v = w.sum.v.middleRows(j, son->n);
        }
      }
      const int p = static_cast<int>(&son - c.sons.data()) / c.across,
                q = static_cast<int>(&son - c.sons.data()) % c.across;
      for (const auto& product : w.products)
        for (int k = 0; k < product.a->across; ++k)
          add_product(*part, product.alpha, product.a->son(p, k), product.b->son(k, q));
      if (part->empty()) continue;
      if (queue)
        queue->spawn([this, part, target = son.get(), queue] { apply_update(std::move(*part), *target, queue); });
      else
        apply_update(std::move(*part), *son, nullptr);
    }
  }

 private:
  /// f <- [f.u U] [f.v V]^H.
  static void append(LowRankFactors<S>& f, Matrix<S>&& U, Matrix<S>&& V) {
    if (f.rank() == 0) {
      f.u = std::move(U), f.v = std::move(V);
      return;
    }
    const Index k = f.rank();
    f.u.conservativeResize(Eigen::NoChange, k + U.cols());
    f.v.conservativeResize(Eigen::NoChange, k + V.cols());
    f.u.rightCols(U.cols()) = U;
    f.v.rightCols(V.cols()) = V;
  }

  /// w += the matrix of down x across parts, without products, given row by row.
  void merge(Update& w, std::vector<Update>& parts, int down, int across) const {
    Matrix<S> U, V;
    Index rank = 0;
    if (!w.in_dense) {
      for (Update& part : parts) {
        if (part.in_dense && part.dense.size() > 0) part.sum = compress<S>(part.dense, tolerance_, max_rank_);
        rank += part.sum.rank();
      }
      U = Matrix<S>::Zero(w.m, rank), V = Matrix<S>::Zero(w.n, rank);
    } else if (w.dense.size() == 0) {
      w.dense = Matrix<S>::Zero(w.m, w.n);
    }
    Index i = 0, first = 0;
    for (int p = 0; p < down; ++p) {
      Index j = 0;
      for (int q = 0; q < across; ++q) {
        Update& part = parts[static_cast<std::size_t>(p * across + q)];
        if (w.in_dense) {
          if (part.dense.size() > 0) w.dense.block(i, j, part.m, part.n) += part.dense;
          if (part.sum.rank() > 0) w.dense.block(i, j, part.m, part.n).noalias() += part.sum.u * part.sum.v.adjoint();
        } else {
          U.block(i, first, part.m, part.sum.rank()) = part.sum.u;
          V.block(j, first, part.n, part.sum.rank()) = part.sum.v;
          first += part.sum.rank();
        }
        j += part.n;
      }
      i += parts[static_cast<std::size_t>(p * across)].m;
    }
    if (!w.in_dense) add_factors(w, std::move(U), std::move(V));
  }

  /// Computes the products of an update that stays in one block.
  void collect(Update& w) const {
    while (!w.products.empty()) {
      const std::vector<typename Update::Product> products = std::move(w.products);
      w.products.clear();
      const int down = products[0].a->down, across = products[0].b->across;
      const auto add_products = [&](Update& part, int p, int q) {
        for (const auto& product : products)
          for (int k = 0; k < product.a->across; ++k)
            add_product(part, product.alpha, product.a->son(p, k), product.b->son(k, q));
      };
      if (down == 1 && across == 1) {  // the same clusters: only the middle one is split
        add_products(w, 0, 0);
        continue;
      }
      std::vector<Update> parts;
      for (int p = 0; p < down; ++p)
        for (int q = 0; q < across; ++q) {
          parts.push_back(update(products[0].a->son(p, 0).m, products[0].b->son(0, q).n));
          add_products(parts.back(), p, q);
          collect(parts.back());
        }
      merge(w, parts, down, across);
    }
  }

  /// c += w, for a leaf and an update without products. A leaf stays low rank while it pays, but for the small blocks that
  /// are not admissible, which are dense as soon as they are not zero.
  void add_to_leaf(Update& w, Block& c) const {
    LowRankFactors<S> f = c.file ? read_factors(c) : std::move(c.factors);
    if (c.kind == HKind::dense || (!c.admissible && std::min(c.m, c.n) <= small_)) {
      FE_ASSERT(w.in_dense && (c.zero() || c.kind == HKind::dense));
      Matrix<S> D = std::move(w.dense);
      if (!c.zero()) D += f.u;
      if ((D.array() == S(0)).all())  // A - A, for instance
        store(c, HKind::low_rank, {Matrix<S>(c.m, 0), Matrix<S>(c.n, 0)});
      else
        store(c, HKind::dense, {std::move(D), Matrix<S>()});
      return;
    }
    if (w.dense.size() > 0) {
      const RealOf<S> size = w.dense.norm();
      if (f.rank() > 0) w.dense.noalias() += f.u * f.v.adjoint();
      f = compress<S>(w.dense, tolerance_, max_rank_, rounding_noise<S>(2 * size));
    } else {
      if (f.rank() == 0) f.u.resize(c.m, 0), f.v.resize(c.n, 0);
      append(f, std::move(w.sum.u), std::move(w.sum.v));
      truncate(f, tolerance_, max_rank_);
    }
    if (low_rank_pays(c.m, c.n, f.rank()))
      store(c, HKind::low_rank, std::move(f));
    else
      store(c, HKind::dense, {f.u * f.v.adjoint(), Matrix<S>()});
  }

  double tolerance_;
  int max_rank_;
  Index small_;
  LeafCache<S>& cache_;
};

}  // namespace fe::detail

namespace fe {

template <class S>
void add(detail::undeduced_t<S> alpha, const HMatrix<S>& B, HMatrix<S>& A, const MatrixOptions& options) {
  using Access = detail::HAccess<S>;
  using Block = detail::HBlock<S>;
  const std::string where = "add";
  const int threads = detail::worker_count(options.threads, where.c_str());
  detail::check_hierarchical(options.hierarchical, where);
  if (&A == &B) detail::invalid_argument(where + ": A and B are the same H-matrix; use scale");
  if (!Access::same_trees(A, B))
    detail::invalid_argument(where + ": the two H-matrices do not have the same cluster trees");
  if (!Access::root(A) || alpha == S(0)) return;
  detail::LeafCache<S> cache(detail::read_budget(options.memory, where.c_str()) / 2);
  const detail::HArithmetic<S> arithmetic(options.hierarchical, Access::small_blocks(A), cache);
  detail::TaskQueue queue;
  // Where both are split, the sons are added apart.
  const std::function<void(Block&, const Block&)> add_blocks = [&](Block& a, const Block& b) {
    if (a.split() && b.split()) {
      for (std::size_t k = 0; k < a.sons.size(); ++k)
        if (!b.sons[k]->zero()) queue.spawn([&add_blocks, &a, &b, k] { add_blocks(*a.sons[k], *b.sons[k]); });
      return;
    }
    detail::HUpdate<S> w = arithmetic.update(a);
    arithmetic.add_block(w, alpha, b);
    arithmetic.apply_update(std::move(w), a, &queue);
  };
  queue.spawn([&] { add_blocks(*Access::root(A), *Access::root(B)); });
  queue.run(threads);
}

template <class S>
void multiply(detail::undeduced_t<S> alpha, const HMatrix<S>& A, const HMatrix<S>& B, detail::undeduced_t<S> beta,
              HMatrix<S>& C, const MatrixOptions& options) {
  using Access = detail::HAccess<S>;
  const std::string where = "multiply";
  const int threads = detail::worker_count(options.threads, where.c_str());
  detail::check_hierarchical(options.hierarchical, where);
  if (&C == &A || &C == &B) detail::invalid_argument(where + ": C is one of the factors");
  if (!Access::rows(A) || !Access::rows(B)) detail::invalid_argument(where + ": a factor is empty");
  if (!detail::ClusterAccess::same(*Access::cols(A), *Access::rows(B)))
    detail::invalid_argument(where + ": the columns of A and the rows of B do not have the same cluster tree");
  const std::uint64_t budget = detail::read_budget(options.memory, where.c_str());
  if (!Access::rows(C)) {
    std::vector<detail::HBlock<S>*> leaves;
    C = Access::zeros(Access::rows(A), Access::cols(B), options.hierarchical, nullptr, leaves);
    if (detail::goes_out_of_core(options.memory, A.memory() + B.memory(), budget, where.c_str()))
      Access::to_disk(C, options.memory.folder);
  } else {
    if (!detail::ClusterAccess::same(*Access::rows(A), *Access::rows(C)) ||
        !detail::ClusterAccess::same(*Access::cols(B), *Access::cols(C)))
      detail::invalid_argument(where + ": C does not have the row tree of A and the column tree of B");
    C.scale(beta);
  }
  if (!Access::root(C) || !Access::root(A) || alpha == S(0)) return;
  detail::LeafCache<S> cache(budget / 2);
  const detail::HArithmetic<S> arithmetic(options.hierarchical,
                                          std::max(Access::small_blocks(A), Access::small_blocks(B)), cache);
  detail::TaskQueue queue;
  queue.spawn([&] {
    detail::HUpdate<S> w = arithmetic.update(*Access::root(C));
    arithmetic.add_product(w, alpha, *Access::root(A), *Access::root(B));
    arithmetic.apply_update(std::move(w), *Access::root(C), &queue);
  });
  queue.run(threads);
}

}  // namespace fe
