#pragma once
/// \file
/// The leaves of a block tree take the entries of a matrix of another format: of a generator, dense or sparse. The
/// decompositions cut so the blocks of a block matrix along the clusters of its hierarchical ones.

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/h_blocks.hpp"
#include "fe/linalg/detail/sparse.hpp"
#include "fe/linalg/detail/threads.hpp"
#include "fe/linalg/generator.hpp"

namespace fe::detail {

/// Fills the leaves, which become dense, with the entries of a generator. `rows` and `cols`: the index of the matrix at
/// each position of the trees.
template <class S>
void fill_leaves(const std::vector<HBlock<S>*>& leaves, const MatrixGenerator<S>& source, const IndexVector& rows,
                 const IndexVector& cols, int threads) {
  parallel_for(static_cast<Index>(leaves.size()), threads, [&](Index k) {
    HBlock<S>& leaf = *leaves[static_cast<std::size_t>(k)];
    Matrix<S> D(leaf.m, leaf.n);
    source.entries(rows.segment(leaf.i, leaf.m), cols.segment(leaf.j, leaf.n), D);
    store(leaf, HKind::dense, {std::move(D), Matrix<S>()});
  });
}

/// The same with a dense matrix, whose columns are read once, in the order of the leaves.
template <class S>
void fill_leaves(const std::vector<HBlock<S>*>& leaves, const DenseMatrix<S>& source, const IndexVector& rows,
                 const IndexVector& cols) {
  std::map<Index, std::vector<HBlock<S>*>> by_columns;  // the leaves of the same columns
  for (HBlock<S>* leaf : leaves) by_columns[leaf->j].push_back(leaf);
  Matrix<S> panel;
  for (const auto& [position, column] : by_columns) {
    panel.resize(source.rows(), column.front()->n);
    for (Index c = 0; c < panel.cols(); ++c) source.read(0, cols[position + c], panel.col(c));
    for (HBlock<S>* leaf : column)
      store(*leaf, HKind::dense, {panel(rows.segment(leaf->i, leaf->m), Eigen::placeholders::all), Matrix<S>()});
  }
}

/// The same with a sparse matrix. A leaf without entry is zero, and an admissible leaf is low rank when its rows, or
/// its columns, with entries are few enough: it is then truncated as `options` says. The others are dense.
template <class S>
void fill_leaves(const std::vector<HBlock<S>*>& leaves, const Eigen::SparseMatrix<S>& source, const IndexVector& rows,
                 const IndexVector& cols, const HOptions& options, int threads) {
  using Permutation = Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>;
  const Permutation P(rows.template cast<int>()), Q(cols.template cast<int>());
  const Eigen::SparseMatrix<S> A = P.transpose() * source * Q;  // in the order of the trees
  parallel_for(static_cast<Index>(leaves.size()), threads, [&](Index k) {
    HBlock<S>& leaf = *leaves[static_cast<std::size_t>(k)];
    const auto for_each_entry = [&](auto&& f) {
      for (Index j = 0; j < leaf.n; ++j) {
        const auto [begin, end] = places_in_column(A, leaf.j + j, leaf.i, leaf.i + leaf.m);
        for (Index e = begin; e < end; ++e) f(A.innerIndexPtr()[e] - leaf.i, j, A.valuePtr()[e]);
      }
    };
    // The rows and the columns with entries, numbered from 1.
    std::vector<Index> row(static_cast<std::size_t>(leaf.m), 0), col(static_cast<std::size_t>(leaf.n), 0);
    Index down = 0, across = 0;
    for_each_entry([&](Index i, Index j, const S&) {
      if (Index& number = row[static_cast<std::size_t>(i)]; number == 0) number = ++down;
      if (Index& number = col[static_cast<std::size_t>(j)]; number == 0) number = ++across;
    });
    const Index rank = std::min(down, across);
    if (rank > 0 && !(leaf.admissible && low_rank_pays(leaf.m, leaf.n, rank))) {
      Matrix<S> D = Matrix<S>::Zero(leaf.m, leaf.n);
      for_each_entry([&](Index i, Index j, const S& value) { D(i, j) += value; });
      store(leaf, HKind::dense, {std::move(D), Matrix<S>()});
      return;
    }
    // The sum over the columns j with entries of a_j e_j^H, or over the rows i of e_i conj(a_i)^H.
    LowRankFactors<S> f{Matrix<S>::Zero(leaf.m, rank), Matrix<S>::Zero(leaf.n, rank)};
    for_each_entry([&](Index i, Index j, const S& value) {
      const Index number = (across <= down ? col[static_cast<std::size_t>(j)] : row[static_cast<std::size_t>(i)]) - 1;
      if (across <= down)
        f.u(i, number) += value, f.v(j, number) = S(1);
      else
        f.u(i, number) = S(1), f.v(j, number) += Eigen::numext::conj(value);
    });
    truncate(f, options.tolerance, options.max_rank);
    store(leaf, HKind::low_rank, std::move(f));
  });
}

}  // namespace fe::detail
