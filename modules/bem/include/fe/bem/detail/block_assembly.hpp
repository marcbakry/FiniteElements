#pragma once
/// \file
/// The assembly of every block of a boundary operator into its storage: the blocks between the same two spaces go
/// through one GroupAssembler, the local terms are added, and the bases of the fields are applied. A block without
/// basis whose storage is in RAM is assembled in place. The others go through matrices in the numbering of the spaces,
/// by panels of trial functions that fit in the memory given: B_test^T A B_trial, or a storage on disk.

#include <algorithm>
#include <cstdint>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/assembly_impl.hpp"
#include "fe/linalg/dense_matrix.hpp"

namespace fe::detail {

/// Where a block of an operator is added: a view in RAM, or a region of a matrix on disk.
template <class Scalar>
struct BemSink {
  Scalar* data = nullptr;  ///< in RAM: the first entry of the block, with the stride of its columns
  Index stride = 0;
  DenseMatrix<Scalar>* disk = nullptr;  ///< on disk: the matrix, and the first entry of the block in it
  Index row = 0, col = 0;

  static BemSink of(DenseMatrix<Scalar>& A, Index row, Index col) {
    BemSink sink;
    if (A.in_core()) {
      sink.stride = A.rows();
      sink.data = A.matrix().data() + row + col * A.rows();
    } else {
      sink.disk = &A;
      sink.row = row;
      sink.col = col;
    }
    return sink;
  }
  /// Adds `values` at (r, c) of the block.
  void add(Index r, Index c, const Eigen::Ref<const Matrix<Scalar>>& values) const {
    if (disk)
      disk->add(row + r, col + c, values);
    else
      Eigen::Map<Matrix<Scalar>, 0, Eigen::OuterStride<>>(data + r + c * stride, values.rows(), values.cols(),
                                                          Eigen::OuterStride<>(stride)) += values;
  }
};

/// Calls f(i, j, value) for the contributions of the cells of the common mesh of two fields to a local term, between the
/// functions i and j of their spaces (one copy).
template <class Scalar, class T, int SpaceDim, class F>
void for_each_local(const BoundaryField<T, SpaceDim>& tf, const BoundaryField<T, SpaceDim>& sf,
                    const LocalTerm<Scalar>& term, F&& f) {
  constexpr int Dim = SpaceDim - 1;
  const Mesh<T, Dim, SpaceDim>& mesh = tf.space->mesh();
  CellValues<T, Dim, SpaceDim> tv(*tf.space), sv(*sf.space);
  OperatorList tl, sl;
  tl.add(term.test_op);
  sl.add(term.trial_op);
  CellData<T, SpaceDim> td, sd;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    // On a curved cell the measure is not a polynomial: a few degrees more bring its error below 1e-7.
    const int order = mesh.cell_orders(c)[0];
    const int degree = polynomial_degree(*tf.space) + polynomial_degree(*sf.space) + 2 * order + 4 * (order - 1);
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), degree);
    tv.reinit(c, rule);
    sv.reinit(c, rule);
    fill_values(tv, tl, td);
    fill_values(sv, sl, sd);
    sd.weigh(sv.weights());
    const OperatorValues<T>& a = td.values[0];
    const OperatorValues<T>& b = sd.values[0];
    Matrix<T> local = Matrix<T>::Zero(static_cast<Index>(td.dofs.size()), static_cast<Index>(sd.dofs.size()));
    for (int comp = 0; comp < a.components; ++comp)
      local.noalias() += a.component(comp) * b.component(comp).transpose();
    for (std::size_t j = 0; j < sd.dofs.size(); ++j)
      for (std::size_t i = 0; i < td.dofs.size(); ++i)
        f(td.dofs[i], sd.dofs[j], term.coefficient * Scalar(local(static_cast<Index>(i), static_cast<Index>(j))));
  }
}

/// Adds the columns of the trial functions [first, last) of a local term into `target`.
template <class Scalar, class T, int SpaceDim>
void assemble_local(const BoundaryField<T, SpaceDim>& tf, const BoundaryField<T, SpaceDim>& sf,
                    const LocalTerm<Scalar>& term, Index first, Index last, const GroupTarget<Scalar>& target) {
  for_each_local(tf, sf, term, [&](Index i, Index j, const Scalar& value) {
    if (j < first || j >= last) return;
    for (int copy = 0; copy < tf.copies; ++copy)
      target.data[copy * target.copy_rows + i + target.stride * (copy * target.copy_cols + j - first)] += value;
  });
}

/// Adds B_test^T X B_trial to a block, X holding the columns of the trial functions [first, last) of each copy in the
/// numbering of the spaces (a field without basis counts as the identity).
template <class Scalar, class T, int SpaceDim>
void add_panel(const Matrix<Scalar>& X, const BoundaryField<T, SpaceDim>& tf, const BoundaryField<T, SpaceDim>& sf,
               Index first, Index last, const BemSink<Scalar>& sink) {
  const Index width = last - first, n_t = tf.space->num_dofs();
  Matrix<Scalar> reduced;
  if (tf.basis) {
    const Eigen::SparseMatrix<Scalar> Bt = tf.basis->transpose().template cast<Scalar>();
    reduced.resize(tf.copies * Bt.rows(), X.cols());
    for (int ct = 0; ct < tf.copies; ++ct)
      reduced.middleRows(ct * Bt.rows(), Bt.rows()).noalias() = Bt * X.middleRows(ct * n_t, n_t);
  }
  const Matrix<Scalar>& Y = tf.basis ? reduced : X;
  if (!sf.basis) {
    for (int cs = 0; cs < sf.copies; ++cs)
      sink.add(0, cs * sf.space->num_dofs() + first, Y.middleCols(cs * width, width));
    return;
  }
  // The columns of the basis that meet the panel, gathered by runs of consecutive ones.
  const Index m_s = sf.basis->cols();
  Matrix<Scalar> run(Y.rows(), std::max<Index>(1, std::min(m_s, sf.copies * width)));
  Index begin = 0, count = 0;
  const auto flush = [&]() {
    if (count > 0) sink.add(0, begin, run.leftCols(count));
    count = 0;
  };
  for (int cs = 0; cs < sf.copies; ++cs)
    for (Index c = 0; c < m_s; ++c) {
      const Index column = cs * m_s + c;
      bool meets = false;
      for (typename Eigen::SparseMatrix<T>::InnerIterator it(*sf.basis, static_cast<int>(c)); it; ++it) {
        if (it.index() < first || it.index() >= last) continue;
        if (!meets) {
          if (count == run.cols() || begin + count != column) flush();
          if (count == 0) begin = column;
          run.col(count++).setZero();
          meets = true;
        }
        run.col(count - 1) += Scalar(it.value()) * Y.col(cs * width + it.index() - first);
      }
    }
  flush();
}

/// Adds the blocks of an operator that wanted(test, trial) accepts into sink(test, trial), a BemSink, called for those
/// that have terms. The matrices in the numbering of the spaces, for the bases and the storages on disk, use about
/// `memory` bytes.
template <class Scalar, class Model, class Wanted, class Sink>
void assemble_blocks(const BoundaryOperator<Scalar, Model>& op, Wanted&& wanted, Sink&& sink, std::uint64_t memory,
                     int threads) {
  using T = typename Model::Real;
  constexpr int SpaceDim = Model::space_dim;
  using Field = BoundaryField<T, SpaceDim>;
  struct Block {
    int test, trial;
    std::vector<const BemTerm<Scalar, T, SpaceDim>*> terms;
    std::vector<const LocalTerm<Scalar>*> locals;
  };
  // The blocks with terms, grouped by spaces and copies, in the order of the blocks.
  std::vector<std::vector<Block>> groups;
  const auto alike = [](const Field& a, const Field& b) { return a.space == b.space && a.copies == b.copies; };
  for (int i = 0; i < op.num_tests(); ++i)
    for (int j = 0; j < op.num_trials(); ++j) {
      if (!wanted(i, j)) continue;
      Block block{i, j, {}, {}};
      for (const auto& t : op.terms())
        if (t.test == i && t.trial == j) block.terms.push_back(&t);
      for (const auto& t : op.local_terms())
        if (t.test == i && t.trial == j) block.locals.push_back(&t);
      if (block.terms.empty() && block.locals.empty()) continue;
      const auto group = std::find_if(groups.begin(), groups.end(), [&](const std::vector<Block>& g) {
        return alike(op.test(g[0].test), op.test(i)) && alike(op.trial(g[0].trial), op.trial(j));
      });
      if (group == groups.end())
        groups.push_back({std::move(block)});
      else
        group->push_back(std::move(block));
    }
  const auto same_locals = [](const Block& a, const Block& b) {
    return std::equal(a.locals.begin(), a.locals.end(), b.locals.begin(), b.locals.end(),
                      [](const LocalTerm<Scalar>* p, const LocalTerm<Scalar>* q) {
                        return p->test_op == q->test_op && p->trial_op == q->trial_op &&
                               p->coefficient == q->coefficient;
                      });
  };

  for (const std::vector<Block>& group : groups) {
    const Field& test = op.test(group[0].test);
    const Field& trial = op.trial(group[0].trial);
    GroupAssembler<Scalar, Model> assembler(test, trial, op.quadrature(), threads);
    // A matrix of the group in the numbering of the spaces: in place for one block, or a panel for all the blocks that
    // have the same terms between other bases.
    struct Part {
      int combination;
      bool in_place;
      std::vector<std::pair<const Block*, BemSink<Scalar>>> blocks;
      Matrix<Scalar> panel;
    };
    std::vector<Part> parts;
    bool integrals = false, bases = false;
    Index panels = 0;
    for (const Block& block : group) {
      const int combination = assembler.add_block(block.terms);
      const BemSink<Scalar> to = sink(block.test, block.trial);
      const bool basis = op.test(block.test).basis || op.trial(block.trial).basis;
      const bool in_place = !basis && !to.disk;
      integrals = integrals || !block.terms.empty();
      bases = bases || basis;
      const auto part = std::find_if(parts.begin(), parts.end(), [&](const Part& p) {
        return !in_place && !p.in_place && p.combination == combination && same_locals(*p.blocks[0].first, block);
      });
      if (part != parts.end()) {
        part->blocks.emplace_back(&block, to);
        continue;
      }
      parts.push_back({combination, in_place, {{&block, to}}, {}});
      if (!in_place) ++panels;
    }
    if (integrals) assembler.prepare();

    const Index n_t = test.space->num_dofs(), n_s = trial.space->num_dofs(), rows = test.copies * n_t;
    Index width = std::max<Index>(1, n_s);
    if (panels > 0) {
      const std::uint64_t per_function = storage_bytes(rows, trial.copies * (panels + (bases ? 2 : 0)), sizeof(Scalar));
      width = std::max<Index>(
          1, static_cast<Index>(std::min<std::uint64_t>(static_cast<std::uint64_t>(width),
                                                        memory / std::max<std::uint64_t>(1, per_function))));
    }
    std::vector<GroupTarget<Scalar>> targets(parts.size());
    for (Index first = 0; first < n_s; first += width) {
      const Index last = std::min(n_s, first + width);
      for (std::size_t k = 0; k < parts.size(); ++k) {
        Part& part = parts[k];
        if (part.in_place) {
          const BemSink<Scalar>& to = part.blocks[0].second;
          targets[k] = {part.combination, to.data + first * to.stride, to.stride, n_t, n_s};
        } else {
          part.panel.setZero(rows, trial.copies * (last - first));
          targets[k] = {part.combination, part.panel.data(), rows, n_t, last - first};
        }
      }
      if (integrals) assembler.run(first, last, targets);
      for (std::size_t k = 0; k < parts.size(); ++k) {
        const Part& part = parts[k];
        for (const LocalTerm<Scalar>* t : part.blocks[0].first->locals)
          assemble_local(test, trial, *t, first, last, targets[k]);
        if (part.in_place) continue;
        for (const auto& [block, to] : part.blocks)
          add_panel(part.panel, op.test(block->test), op.trial(block->trial), first, last, to);
      }
    }
  }
}

}  // namespace fe::detail
