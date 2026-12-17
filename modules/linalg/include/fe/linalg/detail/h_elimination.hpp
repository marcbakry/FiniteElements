#pragma once
/// \file
/// The decompositions of the H-matrices as a graph of tasks (R. Kriemann, 2013), with accumulated updates (S. Boerm and
/// S. Christophersen, 2017).
///
/// Each block C is the target of one task, which computes C - (sum of the products L_ik U_kj that reach it), then its
/// factor if C is a leaf:
/// - on the diagonal, the dense factorization of the leaf, with the interchanges of LU inside it;
/// - below the diagonal, C U_jj^-1 (LU), C L_jj^-H (Cholesky) or C L_jj^-T D_j^-1 (LDL^T);
/// - above the diagonal (LU), L_ii^-1 P_i C.
/// A low-rank leaf U V^H only needs a solve on U or on V. For Cholesky and LDL^T, the products are L_ik L_jk^H and
/// L_ik D_k L_jk^T, and nothing is done above the diagonal.
///
/// The products of a split block whose two factors are split go down to its sons. The others are added up in the block,
/// truncated, and the sons take their parts of the sum. So a task waits for that of its father, for the factors of its
/// products, and for the diagonal block of its solve. Every block is written once, by its task, after everything it
/// reads: the results have the same bits for any number of threads.

#include <atomic>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/linalg/detail/h_arithmetic.hpp"
#include "fe/linalg/detail/h_triangular.hpp"
#include "fe/linalg/detail/task_graph.hpp"

namespace fe::detail {

template <class S>
class HElimination {
 public:
  using Block = HBlock<S>;

  /// `pivots` (LU) and `diagonal` (LDL^T) have the size of the matrix; the decomposition fills them (HTriangular).
  /// `small`: HArithmetic. `order`: the index at each position, for the messages.
  HElimination(Factorization kind, const HOptions& options, Index small, LeafCache<S>& cache, const IndexVector& order,
               std::vector<Index>& pivots, Vector<S>& diagonal)
      : kind_(kind),
        arithmetic_(options, small, cache,
                    kind == Factorization::lu         ? BlockOp::none
                    : kind == Factorization::cholesky ? BlockOp::adjoint
                                                      : BlockOp::transpose,
                    diagonal.data()),
        triangular_(kind, pivots, diagonal, cache),
        order_(order),
        pivots_(pivots),
        diagonal_(diagonal) {}

  /// Factorises the matrix of a block tree, whose diagonal blocks are those of the same clusters. Throws
  /// std::runtime_error for a singular diagonal leaf (or one that is not positive definite, for Cholesky), and
  /// std::invalid_argument when a diagonal block is a leaf between two clusters that other blocks split.
  void run(Block& root, int threads) {
    visit(root, Place::diagonal, root, -1, {});
    finished_.clear();
    graph_.run(threads, [this](int task) {
      const int step = step_of_[static_cast<std::size_t>(task)];
      if (step >= 0) execute(steps_[static_cast<std::size_t>(step)]);
    });
  }
  /// The tasks and the products of the last run.
  std::size_t tasks() const noexcept { return graph_.size(); }
  std::size_t products() const noexcept { return products_.size(); }

 private:
  using Update = HUpdate<S>;
  using Product = std::pair<const Block*, const Block*>;
  enum class Place { diagonal, lower, upper };

  /// The task of a block.
  struct Step {
    Block* block;
    const Block* diagonal;  ///< that of its solve
    Place place;
    int father;                           ///< its step, -1 for the root
    std::size_t first_product, products;  ///< those that the block adds up itself
    Update rest;                          ///< of a split block: what its sons take
    std::atomic<int> waiting{0};          ///< the sons that have not taken their part yet
    Step(Block& b, const Block& d, Place p, int f, std::size_t first) noexcept
        : block(&b), diagonal(&d), place(p), father(f), first_product(first), products(0) {}
  };

  /// Adds the tasks of a block and of its sons, in the order of a sequential elimination. `products`: those that reach
  /// the block. The factors of a product, and the diagonal block D, come before in this order.
  void visit(Block& c, Place place, const Block& D, int father, const std::vector<Product>& products) {
    const int index = static_cast<int>(steps_.size()), task = add_task(index);
    steps_.emplace_back(c, D, place, father, products_.size());
    if (father >= 0) {
      graph_.precede(steps_task_[static_cast<std::size_t>(father)], task);
      ++steps_[static_cast<std::size_t>(father)].waiting;
    }
    steps_task_.push_back(task);
    std::vector<Product> split;  // the products that go down
    for (const Product& product : products) {
      if (c.split() && product.first->split() && product.second->split()) {
        split.push_back(product);
        continue;
      }
      products_.push_back(product);
      wait_for(*product.first, task);
      if (product.first != product.second) wait_for(*product.second, task);
    }
    steps_.back().products = products_.size() - steps_.back().first_product;
    if (!c.split()) {
      if (place != Place::diagonal) wait_for(D, task);
      finished_[&c] = task;
      return;
    }
    if ((place == Place::lower && !D.split() && c.across > 1) || (place == Place::upper && !D.split() && c.down > 1))
      invalid_argument(
          "Decomposition: the admissibility of the H-matrix makes one block of a diagonal block that the "
          "others cut: the blocks between a cluster and itself must not be admissible");
    std::vector<int> sons;
    const auto visit_son = [&](int p, int q) {
      Block& son = c.son(p, q);
      std::vector<Product> list;
      for (const Product& product : split)
        for (int k = 0; k < product.first->across; ++k)
          list.emplace_back(&product.first->son(p, k), &arithmetic_.second_son(*product.second, k, q));
      switch (place) {
        case Place::diagonal:  // C_pq - sum over k < min(p, q) of C_pk C_kq
          for (int k = 0; k < std::min(p, q); ++k) list.emplace_back(&c.son(p, k), &arithmetic_.second_son(c, k, q));
          if (p == q)
            visit(son, Place::diagonal, son, index, list);
          else if (p > q)
            visit(son, Place::lower, c.son(q, q), index, list);
          else
            visit(son, Place::upper, c.son(p, p), index, list);
          break;
        case Place::lower:  // X_pq D_qq = C_pq - sum over k < q of X_pk D_kq
          if (D.split())
            for (int k = 0; k < q; ++k) list.emplace_back(&c.son(p, k), &arithmetic_.second_son(D, k, q));
          visit(son, place, D.split() ? D.son(q, q) : D, index, list);
          break;
        case Place::upper:  // D_pp X_pq = C_pq - sum over k < p of D_pk X_kq
          if (D.split())
            for (int k = 0; k < p; ++k) list.emplace_back(&D.son(p, k), &c.son(k, q));
          visit(son, place, D.split() ? D.son(p, p) : D, index, list);
          break;
      }
      sons.push_back(finished_.at(&son));
    };
    if (place == Place::diagonal) {
      for (int k = 0; k < c.down; ++k) {
        visit_son(k, k);
        for (int j = k + 1; j < c.across && kind_ == Factorization::lu; ++j) visit_son(k, j);
        for (int i = k + 1; i < c.down; ++i) visit_son(i, k);
      }
    } else if (place == Place::lower) {
      for (int q = 0; q < c.across; ++q)
        for (int p = 0; p < c.down; ++p) visit_son(p, q);
    } else {
      for (int p = 0; p < c.down; ++p)
        for (int q = 0; q < c.across; ++q) visit_son(p, q);
    }
    const int end = add_task(-1);  // the end of the sons is that of the block
    for (const int son : sons) graph_.precede(son, end);
    finished_[&c] = end;
  }

  int add_task(int step) {
    step_of_.push_back(step);
    return graph_.add();
  }
  void wait_for(const Block& b, int task) { graph_.precede(finished_.at(&b), task); }

  void execute(Step& step) {
    Block& c = *step.block;
    Update w = arithmetic_.update(c);
    if (step.father >= 0) {
      Step& father = steps_[static_cast<std::size_t>(step.father)];
      arithmetic_.add_part(w, father.rest, *father.block, c);
      if (--father.waiting == 0) father.rest = Update();
    }
    for (std::size_t k = 0; k < step.products; ++k) {
      const Product& product = products_[step.first_product + k];
      arithmetic_.add_product(w, S(-1), *product.first, *product.second);
    }
    if (c.split()) {
      step.rest = std::move(w);
      return;
    }
    arithmetic_.collect(w);
    auto [kind, f] = arithmetic_.updated(w, c);
    const bool zero = kind == HKind::low_rank && f.rank() == 0;
    switch (step.place) {
      case Place::diagonal:
        factor(c, kind, f);
        break;
      case Place::lower:
        if (zero) break;
        if (kind == HKind::low_rank) {
          triangular_.right_adjoint(*step.diagonal, f.v);
        } else {
          Matrix<S> adjoint = f.u.adjoint();
          triangular_.right_adjoint(*step.diagonal, adjoint);
          f.u = adjoint.adjoint();
        }
        break;
      case Place::upper:
        if (!zero) triangular_.forward(*step.diagonal, f.u);
        break;
    }
    store(c, kind, std::move(f));
  }

  /// Factorises a diagonal leaf, which becomes dense.
  void factor(const Block& c, HKind& kind, LowRankFactors<S>& f) {
    if (kind == HKind::low_rank) {
      f.u = (f.u * f.v.adjoint()).eval();
      f.v.resize(0, 0);
      kind = HKind::dense;
    }
    try {
      if (kind_ == Factorization::lu)
        lu_panel<S>(f.u, pivots_.data() + c.i, 0, 1);
      else if (kind_ == Factorization::cholesky)
        cholesky_block<S>(f.u, 0, 1);
      else
        ldlt_block<S>(f.u, diagonal_.segment(c.i, c.m), 0, 1);
    } catch (const std::runtime_error&) {
      throw std::runtime_error(
          "fe: Decomposition: the diagonal block of " + std::to_string(c.m) + " rows with row " +
          std::to_string(order_[c.i]) +
          (kind_ == Factorization::cholesky ? " is not positive definite" : " is singular") +
          ", in a hierarchical matrix, whose pivots stay inside the blocks of the leaves of its cluster tree");
    }
  }

  Factorization kind_;
  HArithmetic<S> arithmetic_;
  HTriangular<S> triangular_;
  const IndexVector& order_;
  std::vector<Index>& pivots_;
  Vector<S>& diagonal_;

  TaskGraph graph_;
  std::deque<Step> steps_;
  std::vector<int> steps_task_;                     ///< the task of each step
  std::vector<int> step_of_;                        ///< the step of each task, -1 for the end of a split block
  std::vector<Product> products_;                   ///< those of the steps, one after the other
  std::unordered_map<const Block*, int> finished_;  ///< the task that ends each block, while the graph is built
};

}  // namespace fe::detail
