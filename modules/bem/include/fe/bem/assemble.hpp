#pragma once
/// \file
/// The assembly of boundary operators into the storages of module linalg.

#include <complex>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/assembly_impl.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/options.hpp"

namespace fe {

/// Assembles an operator (rows() x cols()) into a storage, with the rule of module 5: an empty storage is sized and
/// filled; a filled one is added into and must have the size of the operator.
/// - Matrix<Scalar>: in RAM. An empty one is refused with std::runtime_error, before allocating, when it does not fit
///   in the budget of options.memory.
/// - DenseMatrix<Scalar>: an empty one is in RAM or on disk as the budget decides (linalg's rule of the builds); on
///   disk, the operator is assembled by panels of columns in RAM, each written once.
/// The pairs of cells are integrated as the operator's BemQuadrature says, on options.threads threads, and the result
/// is the same bits for any number of threads.
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, Matrix<Scalar>& A, const MatrixOptions& options = {});
template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, DenseMatrix<Scalar>& A, const MatrixOptions& options = {});

namespace detail {

/// Adds a local term over the common mesh of its fields into `target`.
template <class Scalar, class Model>
void assemble_local(const BoundaryOperator<Scalar, Model>& op, const LocalTerm<Scalar>& term,
                    ColumnTarget<Scalar>& target) {
  using T = typename Model::Real;
  constexpr int SpaceDim = Model::space_dim;
  constexpr int Dim = SpaceDim - 1;
  const BoundaryField<T, SpaceDim>& tf = op.test(term.test);
  const BoundaryField<T, SpaceDim>& sf = op.trial(term.trial);
  const Mesh<T, Dim, SpaceDim>& mesh = tf.space->mesh();
  CellValues<T, Dim, SpaceDim> tv(*tf.space), sv(*sf.space);
  OperatorList tl, sl;
  tl.add(term.test_op);
  sl.add(term.trial_op);
  CellData<T, SpaceDim> td, sd;
  const Index n_t = tf.space->num_dofs(), n_s = sf.space->num_dofs();
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const int degree = tf.space->orders()[0] + sf.space->orders()[0] + 2 * mesh.cell_orders(c)[0];
    const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), degree);
    tv.reinit(c, rule);
    sv.reinit(c, rule);
    fill_values(tv, tl, td);
    fill_values(sv, sl, sd);
    const Vector<T> w = tv.weights();
    const OperatorValues<T>& a = td.values[0];
    const OperatorValues<T>& b = sd.values[0];
    Matrix<T> local = Matrix<T>::Zero(static_cast<Index>(td.dofs.size()), static_cast<Index>(sd.dofs.size()));
    for (int comp = 0; comp < a.components; ++comp)
      local.noalias() += a.component(comp) * w.asDiagonal() * b.component(comp).transpose();
    for (int copy = 0; copy < tf.copies; ++copy)
      for (std::size_t j = 0; j < sd.dofs.size(); ++j) {
        const Index col = target.col0 + copy * n_s + sd.dofs[j];
        if (col < target.first || col >= target.last) continue;
        for (std::size_t i = 0; i < td.dofs.size(); ++i)
          target.out(target.row0 + copy * n_t + td.dofs[i], col - target.first) +=
              term.coefficient * Scalar(local(static_cast<Index>(i), static_cast<Index>(j)));
      }
  }
}

/// Adds the columns [first, last) of the operator into out (rows() x (last - first)).
template <class Scalar, class Model>
void assemble_columns(const BoundaryOperator<Scalar, Model>& op, Index first, Index last, MatrixOut<Scalar> out,
                      int threads) {
  using T = typename Model::Real;
  constexpr int SpaceDim = Model::space_dim;
  for (int i = 0; i < op.num_tests(); ++i)
    for (int j = 0; j < op.num_trials(); ++j) {
      std::vector<const BemTerm<Scalar, T, SpaceDim>*> terms;
      for (const auto& t : op.terms())
        if (t.test == i && t.trial == j) terms.push_back(&t);
      std::vector<const LocalTerm<Scalar>*> locals;
      for (const auto& t : op.local_terms())
        if (t.test == i && t.trial == j) locals.push_back(&t);
      if (terms.empty() && locals.empty()) continue;
      const Index c0 = op.col_offset(j), c1 = c0 + op.col_size(j);
      if (c1 <= first || c0 >= last) continue;
      const BoundaryField<T, SpaceDim>& tf = op.test(i);
      const BoundaryField<T, SpaceDim>& sf = op.trial(j);
      const auto add_block = [&](ColumnTarget<Scalar>& target) {
        if (!terms.empty()) BlockAssembler<Scalar, Model>(op, i, j, terms, threads).run(target);
        for (const LocalTerm<Scalar>* t : locals) assemble_local(op, *t, target);
      };
      if (!tf.basis && !sf.basis) {
        ColumnTarget<Scalar> target{first, last, out, op.row_offset(i), c0};
        add_block(target);
        continue;
      }
      // A basis: the block in the numbering of the spaces, then B_test^T A B_trial for every pair of copies.
      const Index nt = tf.space->num_dofs(), ns = sf.space->num_dofs();
      Matrix<Scalar> space_block = Matrix<Scalar>::Zero(tf.copies * nt, sf.copies * ns);
      ColumnTarget<Scalar> target{0, sf.copies * ns, space_block, 0, 0};
      add_block(target);
      const Index mt = tf.basis ? tf.basis->cols() : nt, ms = sf.basis ? sf.basis->cols() : ns;
      for (int ct = 0; ct < tf.copies; ++ct)
        for (int cs = 0; cs < sf.copies; ++cs) {
          Matrix<Scalar> b = space_block.block(ct * nt, cs * ns, nt, ns);
          if (tf.basis) b = Matrix<Scalar>(tf.basis->transpose().template cast<Scalar>() * b);
          if (sf.basis) b = Matrix<Scalar>(b * sf.basis->template cast<Scalar>());
          for (Index col = 0; col < ms; ++col) {
            const Index global = c0 + cs * ms + col;
            if (global < first || global >= last) continue;
            out.block(op.row_offset(i) + ct * mt, global - first, mt, 1) += b.col(col);
          }
        }
    }
}

}  // namespace detail

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, Matrix<Scalar>& A, const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  if (A.size() == 0) {
    const std::uint64_t bytes = detail::storage_bytes(op.rows(), op.cols(), sizeof(Scalar));
    const std::uint64_t budget = detail::read_budget(options.memory, where);
    if (bytes > budget)
      throw std::runtime_error("fe: assemble: the " + detail::size_text(op.rows(), op.cols()) + " matrix (" +
                               detail::bytes_text(bytes) + ") does not fit in the memory budget of " +
                               detail::bytes_text(budget) + "; assemble into a DenseMatrix, which can go to disk");
    A.setZero(op.rows(), op.cols());
  } else if (A.rows() != op.rows() || A.cols() != op.cols()) {
    detail::invalid_argument(std::string(where) + ": the matrix is " + detail::size_text(A.rows(), A.cols()) +
                             " for an operator of " + detail::size_text(op.rows(), op.cols()));
  }
  detail::assemble_columns<Scalar, Model>(op, 0, op.cols(), A, threads);
}

template <class Scalar, class Model>
void assemble(const BoundaryOperator<Scalar, Model>& op, DenseMatrix<Scalar>& A, const MatrixOptions& options) {
  const char* where = "assemble";
  const int threads = detail::worker_count(options.threads, where);
  const std::uint64_t budget = detail::read_budget(options.memory, where);
  if (A.rows() == 0 && A.cols() == 0) {
    const std::uint64_t bytes = detail::storage_bytes(op.rows(), op.cols(), sizeof(Scalar));
    const bool disk = !detail::no_entries(op.rows(), op.cols()) &&
                      detail::goes_out_of_core(options.memory, bytes, budget, where);
    A = detail::DenseAccess<Scalar>::zeros(op.rows(), op.cols(), disk, options.memory.folder);
  } else if (A.rows() != op.rows() || A.cols() != op.cols()) {
    detail::invalid_argument(std::string(where) + ": the matrix is " + detail::size_text(A.rows(), A.cols()) +
                             " for an operator of " + detail::size_text(op.rows(), op.cols()));
  }
  if (A.in_core()) {
    detail::assemble_columns<Scalar, Model>(op, 0, op.cols(), A.matrix(), threads);
    return;
  }
  // On disk: panels of columns that fit in half the budget, each assembled in RAM and added once.
  const std::uint64_t column = std::max<std::uint64_t>(1, detail::storage_bytes(op.rows(), 1, sizeof(Scalar)));
  const Index width = std::max<Index>(1, std::min<Index>(op.cols(), static_cast<Index>(budget / 2 / column)));
  Matrix<Scalar> panel;
  for (Index first = 0; first < op.cols(); first += width) {
    const Index last = std::min(op.cols(), first + width);
    panel.setZero(op.rows(), last - first);
    detail::assemble_columns<Scalar, Model>(op, first, last, panel, threads);
    A.add(0, first, panel);
  }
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
                                                        DenseMatrix<S>&, const MatrixOptions&);
FE_FOR_EACH_BEM_OPERATOR(FE_DECLARE_BEM_OPERATOR)
#undef FE_DECLARE_BEM_OPERATOR
}  // namespace fe
#endif
