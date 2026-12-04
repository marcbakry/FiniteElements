#pragma once
/// \file
/// Assembly of forms into matrices and right sides.
///
/// Every function writes into storage given by the user and adds to what it holds. An empty storage is first sized and
/// given its pattern, so the same call returns a new matrix and refills an allocated one:
/// - fe::Matrix<Scalar>&: dense; empty (no entry): sized and set to zero;
/// - Eigen::SparseMatrix<Scalar, Options, I>&, CSC or CSR: empty (no stored entry): sized, given the sparsity pattern of
///   the forms, compressed; otherwise it must have the right size and hold every entry that the forms reach (checked
///   before anything is added; the message names a missing entry). To refill it, set its values to zero with
///   A.coeffs().setZero();
/// - Eigen::Map<Eigen::SparseMatrix<Scalar, Options, I>>: the CSR or CSC arrays of the user, which must already hold the
///   pattern (inner indices sorted or not);
/// - std::vector<Eigen::Triplet<Scalar, I>>&: appended to, every entry of every local matrix (duplicates kept);
/// - blocks, std::vector<fe::Matrix<Scalar>>& or std::vector<Eigen::SparseMatrix<Scalar, Options, I>>&: empty, the
///   vector becomes R x S blocks, block (r, s) at position r S + s, R and S the numbers of fields of the test and trial
///   spaces (one for a plain space); block (r, s) holds the rows of field r and the columns of field s, at their
///   positions inside the fields. Each block follows the rules above.
/// - right sides, fe::Matrix<Scalar>&: one matrix, rows of the test space, columns() columns; empty: sized and set to
///   zero.
///
/// Threads: with AssemblyOptions::threads other than 1, the cells and facets are split among the threads in rounds;
/// each thread computes its local matrices into its own buffer, and the buffers are added in the order of the cells,
/// so the result is the same for any number of threads. The callables of the forms are then called from several
/// threads at once.
///
/// Constraints (module 4) can be applied during assembly: each entry of a local matrix is condensed as it is added, so
/// the storage never holds the constrained rows. With ConstraintMethod::reduction, the storage and the right sides are
/// those of the free unknowns, num_free rows, free unknown r being constraints.free_dofs()[r]; with
/// ConstraintMethod::elimination, they keep the size and the numbering of the space. The result equals assembling, then
/// calling module 4's reduce and reduce_rhs, or eliminate, up to rounding. An empty sparse storage gets the pattern of
/// the condensed system, with the couplings that the masters create (and the diagonal of every constrained unknown for
/// the elimination). Blocks are those of the fields, in the numbering of the output.

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/assembly/forms.hpp"
#include "fe/constraints/affine_constraints.hpp"

namespace fe {

struct AssemblyOptions {
  /// Threads that share the cells: 1 by default; 0 for std::thread::hardware_concurrency().
  int threads = 1;
};

/// How constraints are applied during assembly.
enum class ConstraintMethod {
  reduction,    ///< the system of the free unknowns, C^H A C and C^H (B - A g), as module 4's reduce and reduce_rhs
  elimination,  ///< size and numbering kept, as module 4's eliminate
};

/// A bilinear form alone, into any storage (rectangular when the spaces differ). The spaces may live on different
/// meshes, such as a multiplier on the boundary and a volume space, when the form has terms on derived meshes only
/// (forms.hpp); fe/assembly/system.hpp assembles such forms into one system. Throws std::invalid_argument for a
/// storage of the wrong size or without an entry that the form reaches, a negative number of threads, and an interior
/// facet term on a junction of three cells or more.
template <class Scalar, class TestSpace, class TrialSpace, class Storage>
void assemble(const BilinearForm<Scalar, TestSpace, TrialSpace>& a, Storage&& A, const AssemblyOptions& options = {});

/// A linear form alone: B has the rows of the test space and l.columns() columns.
template <class Scalar, class TestSpace>
void assemble(const LinearForm<Scalar, TestSpace>& l, Matrix<Scalar>& B, const AssemblyOptions& options = {});

/// A square system and its right sides, in one pass over the cells when the two forms have the same degree (two
/// passes otherwise). Throws std::invalid_argument also if l is not on the test space of a (the same object).
template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l, Storage&& A,
              Matrix<Scalar>& B, const AssemblyOptions& options = {});

/// The same with constraints applied during assembly: A and B are those of module 4's reduce and reduce_rhs, or of its
/// eliminate, applied to the system of the forms. For the elimination, the diagonal of each constrained unknown is the
/// sum of its diagonal entries in this call, or, where that is zero, the mean of the moduli of the non-zero diagonal
/// entries of this call (1 if there is none), and d_i g_i is added to its right sides. Several calls into the same
/// storage add up: exactly for the reduction, and for the elimination as long as no call replaces a zero diagonal (the
/// solution is the same in any case, x_i = g_i). Throws std::invalid_argument also if the constraints are not closed
/// or do not have the unknowns of the space.
template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Storage&& A, Matrix<Scalar>& B,
              const AssemblyOptions& options = {});

/// A matrix with constraints and without right sides, for eigenvalue problems and homogeneous constraints: the values
/// g of the constraints are not used.
template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const AffineConstraints<Scalar>& constraints,
              ConstraintMethod method, Storage&& A, const AssemblyOptions& options = {});

/// The right sides with constraints, without the matrix: the B that assemble(a, l, constraints, method, A, B) gives,
/// with the same bits, for a solve without a matrix (fe/assembly/matrix_free.hpp). The local matrices of a are computed
/// only when a value g of the constraints is not zero, for the lifting -A g and, with the elimination, for the diagonal
/// d_i of the terms d_i g_i. B is sized and set to zero when it is empty, and added to otherwise. Throws as that
/// overload.
template <class Scalar, class Space>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Matrix<Scalar>& B,
              const AssemblyOptions& options = {});

}  // namespace fe

#include "fe/assembly/detail/assembler.hpp"
#include "fe/assembly/detail/constrained.hpp"

namespace fe {
namespace detail {

/// The scalar of a storage, and whether the type is one.
template <class S>
struct StorageTraits {
  static constexpr bool valid = false;
  static constexpr bool view = false;
  using Scalar = void;
};
template <class X>
struct StorageTraits<Matrix<X>> {
  static constexpr bool valid = true;
  static constexpr bool view = false;
  using Scalar = X;
};
template <class X, int O, class I>
struct StorageTraits<Eigen::SparseMatrix<X, O, I>> {
  static constexpr bool valid = true;
  static constexpr bool view = false;
  using Scalar = X;
};
template <class X, int O, class I, int MapOptions, class Stride>
struct StorageTraits<Eigen::Map<Eigen::SparseMatrix<X, O, I>, MapOptions, Stride>> {
  static constexpr bool valid = true;
  static constexpr bool view = true;
  using Scalar = X;
};
template <class X, class I>
struct StorageTraits<std::vector<Eigen::Triplet<X, I>>> {
  static constexpr bool valid = true;
  static constexpr bool view = false;
  using Scalar = X;
};
template <class X>
struct StorageTraits<std::vector<Matrix<X>>> {
  static constexpr bool valid = true;
  static constexpr bool view = false;
  using Scalar = X;
};
template <class X, int O, class I>
struct StorageTraits<std::vector<Eigen::SparseMatrix<X, O, I>>> {
  static constexpr bool valid = true;
  static constexpr bool view = false;
  using Scalar = X;
};

template <class Scalar, class Storage>
constexpr void check_storage() {
  using Traits = StorageTraits<std::remove_cv_t<std::remove_reference_t<Storage>>>;
  static_assert(Traits::valid,
                "assemble: the storage must be an fe::Matrix, an Eigen::SparseMatrix, an Eigen::Map of one, a "
                "std::vector of Eigen::Triplet, or a std::vector of fe::Matrix or of Eigen::SparseMatrix (blocks)");
  static_assert(std::is_same_v<typename Traits::Scalar, Scalar>,
                "assemble: the scalar type of the storage must be the Scalar of the forms");
  static_assert(Traits::view || (std::is_lvalue_reference_v<Storage> &&
                                 !std::is_const_v<std::remove_reference_t<Storage>>),
                "assemble: the storage must be a modifiable lvalue (only an Eigen::Map may be a temporary)");
}

}  // namespace detail

template <class Scalar, class TestSpace, class TrialSpace, class Storage>
void assemble(const BilinearForm<Scalar, TestSpace, TrialSpace>& a, Storage&& A, const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  const detail::Assembler<Scalar, TestSpace, TrialSpace> engine(&a, nullptr, options.threads, where);
  auto sink = detail::matrix_sink(A, engine, where);
  detail::NoSink none;
  engine.run(sink, none);
}

template <class Scalar, class TestSpace>
void assemble(const LinearForm<Scalar, TestSpace>& l, Matrix<Scalar>& B, const AssemblyOptions& options) {
  const char* where = "assemble";
  const detail::Assembler<Scalar, TestSpace, TestSpace> engine(nullptr, &l, options.threads, where);
  detail::prepare_dense(B, engine.rows(), engine.columns(), "the right sides", where);
  detail::NoSink none;
  engine.run(none, B);
}

template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l, Storage&& A,
              Matrix<Scalar>& B, const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  if (&a.test() != &l.test())
    detail::invalid_argument(std::string(where) +
                             ": the linear form is not on the test space of the bilinear form (the same object)");
  if (a.degree() != l.degree()) {
    assemble(a, std::forward<Storage>(A), options);
    assemble(l, B, options);
    return;
  }
  const detail::Assembler<Scalar, Space, Space> engine(&a, &l, options.threads, where);
  // The right sides are checked before the matrix gets its pattern, so that nothing is written if either is wrong.
  if (B.size() != 0) detail::prepare_dense(B, engine.rows(), engine.columns(), "the right sides", where);
  auto sink = detail::matrix_sink(A, engine, where);
  detail::prepare_dense(B, engine.rows(), engine.columns(), "the right sides", where);
  engine.run(sink, B);
}

template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Storage&& A, Matrix<Scalar>& B,
              const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  if (&a.test() != &l.test())
    detail::invalid_argument(std::string(where) +
                             ": the linear form is not on the test space of the bilinear form (the same object)");
  using Traits = detail::SpaceTraits<Space>;
  const detail::ConstraintMap<Scalar> map(constraints, method == ConstraintMethod::reduction, true, where);
  detail::check_constrained_sizes(map.num_dofs(), Traits::num_dofs(a.test()), Traits::num_dofs(a.trial()), where);
  // The matrix pass, then the right sides in the same pass or in a second one when the degrees differ.
  const bool together = a.degree() == l.degree();
  const detail::Assembler<Scalar, Space, Space> engine(&a, together ? &l : nullptr, options.threads, where);
  const detail::ConstrainedEngine<detail::Assembler<Scalar, Space, Space>, Scalar> view{&engine, &map};
  if (B.size() != 0) detail::prepare_dense(B, map.size(), l.columns(), "the right sides", where);
  detail::ConstrainedSink<Scalar, decltype(detail::matrix_sink(A, view, where))> sink(detail::matrix_sink(A, view, where),
                                                                                     map, &B);
  detail::prepare_dense(B, map.size(), l.columns(), "the right sides", where);
  detail::ConstrainedRhs<Scalar> rhs{&B, &map};
  if (together) {
    engine.run(sink, rhs);
  } else {
    detail::NoSink none;
    engine.run(sink, none);
    const detail::Assembler<Scalar, Space, Space> second(nullptr, &l, options.threads, where);
    second.run(none, rhs);
  }
  sink.finish();
}

template <class Scalar, class Space, class Storage>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const AffineConstraints<Scalar>& constraints,
              ConstraintMethod method, Storage&& A, const AssemblyOptions& options) {
  detail::check_storage<Scalar, Storage>();
  const char* where = "assemble";
  using Traits = detail::SpaceTraits<Space>;
  const detail::ConstraintMap<Scalar> map(constraints, method == ConstraintMethod::reduction, false, where);
  detail::check_constrained_sizes(map.num_dofs(), Traits::num_dofs(a.test()), Traits::num_dofs(a.trial()), where);
  const detail::Assembler<Scalar, Space, Space> engine(&a, nullptr, options.threads, where);
  const detail::ConstrainedEngine<detail::Assembler<Scalar, Space, Space>, Scalar> view{&engine, &map};
  detail::ConstrainedSink<Scalar, decltype(detail::matrix_sink(A, view, where))> sink(detail::matrix_sink(A, view, where),
                                                                                     map, nullptr);
  detail::NoSink none;
  engine.run(sink, none);
  sink.finish();
}

namespace detail {
/// A storage that discards the entries of the matrix (the right sides with constraints, without the matrix).
struct NoEntries {
  template <class Scalar>
  void add_entry(Index, Index, const Scalar&) {}
};
}  // namespace detail

template <class Scalar, class Space>
void assemble(const BilinearForm<Scalar, Space, Space>& a, const LinearForm<Scalar, Space>& l,
              const AffineConstraints<Scalar>& constraints, ConstraintMethod method, Matrix<Scalar>& B,
              const AssemblyOptions& options) {
  const char* where = "assemble";
  if (&a.test() != &l.test())
    detail::invalid_argument(std::string(where) +
                             ": the linear form is not on the test space of the bilinear form (the same object)");
  using Traits = detail::SpaceTraits<Space>;
  const detail::ConstraintMap<Scalar> map(constraints, method == ConstraintMethod::reduction, true, where);
  detail::check_constrained_sizes(map.num_dofs(), Traits::num_dofs(a.test()), Traits::num_dofs(a.trial()), where);
  // The passes of the overload with the matrix, whose entries are discarded: the right sides come in the same order,
  // so they have the same bits. Without values g, the matrix adds nothing to the right sides, and the engine skips the
  // local matrices (NoSink).
  const bool lifting = map.values();
  const bool together = a.degree() == l.degree();
  const detail::Assembler<Scalar, Space, Space> engine(&a, together ? &l : nullptr, options.threads, where);
  detail::prepare_dense(B, map.size(), l.columns(), "the right sides", where);
  detail::ConstrainedRhs<Scalar> rhs{&B, &map};
  detail::NoSink none;
  detail::ConstrainedSink<Scalar, detail::NoEntries> sink(detail::NoEntries{}, map, &B);
  if (together) {
    if (lifting)
      engine.run(sink, rhs);
    else
      engine.run(none, rhs);
  } else {
    if (lifting) engine.run(sink, none);
    const detail::Assembler<Scalar, Space, Space> second(nullptr, &l, options.threads, where);
    second.run(none, rhs);
  }
  if (lifting) sink.finish();
}

}  // namespace fe
