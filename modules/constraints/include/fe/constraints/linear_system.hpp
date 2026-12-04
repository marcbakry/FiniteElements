#pragma once
/// \file
/// Affine constraints applied to an assembled linear system A X = B, A square (symmetric or not) and B holding one or
/// several right sides as its columns. With the constraints written x = C x_r + g (see AffineConstraints), two methods
/// are available.
///
/// - Reduction: reduce() and reduce_rhs() build the system of the free unknowns, C^H A C X_r = C^H (B - A g), and
///   expand() rebuilds every unknown, X = C X_r + g. A and B are left unchanged. C^H is the conjugate transpose of C,
///   which is C^T for real scalars. Multiplying by C^H adds the equation of a constrained unknown, times the conjugate
///   of each coefficient, to the equations of its masters, which is what the variational form requires whether or not
///   A is symmetric; for a Dirichlet line, which has no master, it drops the equation.
/// - Elimination: eliminate() keeps the size and the numbering of the system and modifies A and B in place, and
///   distribute() completes the constrained unknowns of the solution.
///
/// Both give the same solution. A symmetric A with real coefficients gives symmetric reduced and eliminated matrices,
/// and a Hermitian A gives Hermitian ones whatever the coefficients.
///
/// Complex scalars (std::complex<float> or std::complex<double>, precompiled like float and double): the test functions
/// of the constrained space are combined with the conjugates of the coefficients, as the Hermitian product of complex
/// problems requires. For a Floquet-Bloch condition x_j = exp(i theta) x_k, this gives the equations of the
/// quasi-periodic problem, and C^T would not: with C^T, the equation of the 1D periodic chain at x_0 would couple
/// exp(i theta) x_{n-1}, instead of exp(-i theta) x_{n-1}, which is x_{-1}. The matrices assembled from real basis
/// functions are the same for a sesquilinear and a bilinear form, so the rule holds for both.
///
/// The dense matrices and vectors are Eigen::Ref behind detail::NoDeduction: T comes from the constraints, so a plain
/// fe::Matrix<T> or fe::Vector<T> (or a block of one) can be passed, a vector being a matrix of one column.
///
/// The matrix A may also be sparse, in three formats: an Eigen::SparseMatrix of either storage order, an Eigen::Map of
/// one over the user's own CSR (RowMajor) or CSC (ColMajor) arrays, and a std::vector of Eigen::Triplet. The right
/// sides and the solutions stay dense. Every format accepts repeated entries at the same position (their sum is the
/// entry) and, for the compressed arrays, inner indices in any order within a row or a column; merge_duplicates()
/// merges them when a solver needs it.

#include <functional>
#include <vector>

#include <Eigen/SparseCore>

#include "fe/constraints/affine_constraints.hpp"

namespace fe {

namespace detail {
/// The Eigen::SparseMatrix with the scalar, the storage order and the index type of a compressed sparse matrix.
template <class Derived>
using SparseOf = Eigen::SparseMatrix<typename Derived::Scalar, Derived::IsRowMajor ? Eigen::RowMajor : Eigen::ColMajor,
                                     typename Derived::StorageIndex>;
}  // namespace detail

// --- Method 1: reduction (A and B unchanged) ---

/// C^H A C, the matrix of the free unknowns: num_free x num_free, free unknown r being constraints.free_dofs()[r].
/// Throws std::invalid_argument if the constraints are not closed or if A is not num_dofs() x num_dofs().
template <class T>
Matrix<T> reduce(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A);
/// Sparse A: an Eigen::SparseMatrix, or an Eigen::Map of one over CSR or CSC arrays (const or not). The result is a
/// SparseMatrix of the same storage order and index type, its repeated entries summed, so that its outerIndexPtr(),
/// innerIndexPtr() and valuePtr() are CSR or CSC arrays again.
template <class T, class Derived>
detail::SparseOf<Derived> reduce(const AffineConstraints<T>& constraints, const Eigen::SparseCompressedBase<Derived>& A);
/// Triplets: the triplets of C^H A C, in the numbering of the free unknowns. Repeated entries stay repeated, as
/// Eigen's setFromTriplets() sums them.
template <class T, class I>
std::vector<Eigen::Triplet<T, I>> reduce(const AffineConstraints<T>& constraints,
                                         const std::vector<Eigen::Triplet<T, I>>& A);

/// C^H (B - A g), the right sides of the free unknowns, written into Br (num_free x B.cols(), which must not overlap
/// B). A is the original matrix; it is read only where g is not zero. Throws std::invalid_argument if the constraints
/// are not closed or for wrong sizes.
template <class T>
void reduce_rhs(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br);
/// Allocating version: num_free x B.cols(). A result of one column converts to fe::Vector<T>.
template <class T>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B);
/// Sparse A (as for reduce): the same right sides.
template <class T, class Derived>
void reduce_rhs(const AffineConstraints<T>& constraints, const Eigen::SparseCompressedBase<Derived>& A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br);
template <class T, class Derived>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, const Eigen::SparseCompressedBase<Derived>& A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B);
/// Triplets A: the same right sides.
template <class T, class I>
void reduce_rhs(const AffineConstraints<T>& constraints, const std::vector<Eigen::Triplet<T, I>>& A,
                detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B, detail::NoDeduction<MatrixOut<T>> Br);
template <class T, class I>
Matrix<T> reduce_rhs(const AffineConstraints<T>& constraints, const std::vector<Eigen::Triplet<T, I>>& A,
                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>> B);

/// C X_r + g, every unknown from the free ones, written into X (num_dofs() x Xr.cols(), which must not overlap Xr):
/// the full solution, to write to a file for example. Throws std::invalid_argument if the constraints are not closed or
/// for wrong sizes.
template <class T>
void expand(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> Xr,
            detail::NoDeduction<MatrixOut<T>> X);
/// Allocating version: num_dofs() x Xr.cols(). A result of one column converts to fe::Vector<T>.
template <class T>
Matrix<T> expand(const AffineConstraints<T>& constraints, detail::NoDeduction<Eigen::Ref<const Matrix<T>>> Xr);

// --- Method 2: elimination in place (size and numbering kept) ---

/// Modifies A (num_dofs() x num_dofs()) and the right sides B (num_dofs() x k, any k >= 0) in place. On the free rows
/// and columns, A becomes C^H A C and B becomes C^H (B - A g), as in the reduction. The row and the column of each
/// constrained unknown i become zero except the diagonal, which keeps the value d_i = A_ii, or the mean of the absolute
/// values (moduli for complex scalars) of the non-zero diagonal entries of A if A_ii is zero (1 if there is none), and
/// B_i becomes d_i g_i. After the solve, x_i = g_i, and distribute() adds the masters' contribution. The columns are
/// cleared as well as the rows, so the free unknowns do not depend on d_i. For an eigenvalue problem, each constrained
/// unknown adds an eigenvalue d_i(A) / d_i(M): use the reduction there. Throws std::invalid_argument if the constraints
/// are not closed or for wrong sizes.
template <class T>
void eliminate(const AffineConstraints<T>& constraints, detail::NoDeduction<MatrixOut<T>> A,
               detail::NoDeduction<MatrixOut<T>> B);
/// Eigen::SparseMatrix A. The pattern is kept: the cleared entries stay as explicit zeros. A constraint with masters
/// moves the entries of its row and its column to the rows and columns of its masters, and every constrained unknown
/// needs its diagonal entry; the entries of these positions that the pattern lacks are inserted (as zeros, before the
/// values are moved), and the matrix is then compressed.
template <class T, int Options, class I>
void eliminate(const AffineConstraints<T>& constraints, Eigen::SparseMatrix<T, Options, I>& A,
               detail::NoDeduction<MatrixOut<T>> B);
/// Eigen::Map over the user's CSR (RowMajor) or CSC (ColMajor) arrays: only the values change. Throws
/// std::invalid_argument, before changing A or B, if the pattern lacks a position that the constraints need (an entry
/// moved to the masters, or the diagonal entry of a constrained unknown); the SparseMatrix version or the reduction
/// then apply.
template <class T, int Options, class I>
void eliminate(const AffineConstraints<T>& constraints, Eigen::Map<Eigen::SparseMatrix<T, Options, I>> A,
               detail::NoDeduction<MatrixOut<T>> B);
/// Triplets A: the triplets of the constrained rows and columns are removed, their values moved to the masters are
/// appended, and one diagonal triplet (i, i, d_i) per constrained unknown i is appended last.
template <class T, class I>
void eliminate(const AffineConstraints<T>& constraints, std::vector<Eigen::Triplet<T, I>>& A,
               detail::NoDeduction<MatrixOut<T>> B);

/// x_i = sum_k c_ik x_k + g_i for every constrained unknown i, in each column of X (num_dofs() x k), after the solve
/// of an eliminated system. It changes nothing on an exact solution of a system whose constraints have no master.
/// Throws std::invalid_argument if the constraints are not closed or if X does not have num_dofs() rows.
template <class T>
void distribute(const AffineConstraints<T>& constraints, detail::NoDeduction<MatrixOut<T>> X);

// --- Repeated entries ---

/// Sorts the triplets by row, then by column, and merges the triplets of the same position into one with
/// op(earlier, later), in their order in the vector (op = std::plus sums them).
template <class T, class I, class Op = std::plus<T>>
void merge_duplicates(std::vector<Eigen::Triplet<T, I>>& entries, Op op = {});
/// Compressed arrays: sorts the inner indices of each row (CSR) or column (CSC), merges the repeated ones with
/// op(earlier, later) and compacts the arrays, outer index array included. Returns the new number of entries; a Map
/// built afterwards must use it. Throws std::invalid_argument, before changing anything, if an inner index is out of
/// range.
template <class T, int Options, class I, class Op = std::plus<T>>
Index merge_duplicates(Eigen::Map<Eigen::SparseMatrix<T, Options, I>> A, Op op = {});

}  // namespace fe

#include "fe/constraints/detail/linear_system_impl.hpp"
#include "fe/constraints/detail/sparse_system_impl.hpp"

// The sparse formats precompiled for float, double, std::complex<float> and std::complex<double>: Eigen::SparseMatrix
// and Eigen::Map of either storage order with Eigen's default index type int, and triplets with int indices. The other
// index types are instantiated where used.
namespace fe {
namespace detail {
template <class T>
using CscMatrix = Eigen::SparseMatrix<T, Eigen::ColMajor, int>;
template <class T>
using CsrMatrix = Eigen::SparseMatrix<T, Eigen::RowMajor, int>;
template <class T>
using CscMap = Eigen::Map<CscMatrix<T>>;
template <class T>
using CsrMap = Eigen::Map<CsrMatrix<T>>;
}  // namespace detail
}  // namespace fe
#define FE_LINEAR_SYSTEM_COMPRESSED(PREFIX, T, S)                                                                      \
  PREFIX template detail::SparseOf<S> reduce<T, S>(const AffineConstraints<T>&, const Eigen::SparseCompressedBase<S>&); \
  PREFIX template void reduce_rhs<T, S>(const AffineConstraints<T>&, const Eigen::SparseCompressedBase<S>&,           \
                                        detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,                            \
                                        detail::NoDeduction<MatrixOut<T>>);                                          \
  PREFIX template Matrix<T> reduce_rhs<T, S>(const AffineConstraints<T>&, const Eigen::SparseCompressedBase<S>&,      \
                                             detail::NoDeduction<Eigen::Ref<const Matrix<T>>>);
#define FE_LINEAR_SYSTEM_SPARSE(PREFIX, T)                                                                            \
  FE_LINEAR_SYSTEM_COMPRESSED(PREFIX, T, detail::CscMatrix<T>)                                                        \
  FE_LINEAR_SYSTEM_COMPRESSED(PREFIX, T, detail::CsrMatrix<T>)                                                        \
  FE_LINEAR_SYSTEM_COMPRESSED(PREFIX, T, detail::CscMap<T>)                                                           \
  FE_LINEAR_SYSTEM_COMPRESSED(PREFIX, T, detail::CsrMap<T>)                                                           \
  PREFIX template std::vector<Eigen::Triplet<T, int>> reduce<T, int>(const AffineConstraints<T>&,                    \
                                                                     const std::vector<Eigen::Triplet<T, int>>&);     \
  PREFIX template void reduce_rhs<T, int>(const AffineConstraints<T>&, const std::vector<Eigen::Triplet<T, int>>&,   \
                                          detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,                          \
                                          detail::NoDeduction<MatrixOut<T>>);                                        \
  PREFIX template Matrix<T> reduce_rhs<T, int>(const AffineConstraints<T>&,                                           \
                                               const std::vector<Eigen::Triplet<T, int>>&,                           \
                                               detail::NoDeduction<Eigen::Ref<const Matrix<T>>>);                    \
  PREFIX template void eliminate<T, Eigen::ColMajor, int>(const AffineConstraints<T>&, detail::CscMatrix<T>&,        \
                                                          detail::NoDeduction<MatrixOut<T>>);                        \
  PREFIX template void eliminate<T, Eigen::RowMajor, int>(const AffineConstraints<T>&, detail::CsrMatrix<T>&,        \
                                                          detail::NoDeduction<MatrixOut<T>>);                        \
  PREFIX template void eliminate<T, Eigen::ColMajor, int>(const AffineConstraints<T>&, detail::CscMap<T>,            \
                                                          detail::NoDeduction<MatrixOut<T>>);                        \
  PREFIX template void eliminate<T, Eigen::RowMajor, int>(const AffineConstraints<T>&, detail::CsrMap<T>,            \
                                                          detail::NoDeduction<MatrixOut<T>>);                        \
  PREFIX template void eliminate<T, int>(const AffineConstraints<T>&, std::vector<Eigen::Triplet<T, int>>&,          \
                                         detail::NoDeduction<MatrixOut<T>>);                                         \
  PREFIX template void merge_duplicates<T, int, std::plus<T>>(std::vector<Eigen::Triplet<T, int>>&, std::plus<T>);   \
  PREFIX template Index merge_duplicates<T, Eigen::ColMajor, int, std::plus<T>>(detail::CscMap<T>, std::plus<T>);    \
  PREFIX template Index merge_duplicates<T, Eigen::RowMajor, int, std::plus<T>>(detail::CsrMap<T>, std::plus<T>);

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_LINEAR_SYSTEM_SPARSE(T) FE_LINEAR_SYSTEM_SPARSE(extern, T)
FE_FOR_EACH_SCALAR(FE_DECLARE_LINEAR_SYSTEM_SPARSE)
FE_FOR_EACH_COMPLEX(FE_DECLARE_LINEAR_SYSTEM_SPARSE)
#undef FE_DECLARE_LINEAR_SYSTEM_SPARSE
#define FE_DECLARE_LINEAR_SYSTEM(T)                                                                                   \
  extern template Matrix<T> reduce<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>); \
  extern template void reduce_rhs<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,   \
                                     detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,                                \
                                     detail::NoDeduction<MatrixOut<T>>);                                              \
  extern template Matrix<T> reduce_rhs<T>(const AffineConstraints<T>&,                                                \
                                          detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,                           \
                                          detail::NoDeduction<Eigen::Ref<const Matrix<T>>>);                          \
  extern template void expand<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>,       \
                                 detail::NoDeduction<MatrixOut<T>>);                                                  \
  extern template Matrix<T> expand<T>(const AffineConstraints<T>&, detail::NoDeduction<Eigen::Ref<const Matrix<T>>>); \
  extern template void eliminate<T>(const AffineConstraints<T>&, detail::NoDeduction<MatrixOut<T>>,                  \
                                    detail::NoDeduction<MatrixOut<T>>);                                               \
  extern template void distribute<T>(const AffineConstraints<T>&, detail::NoDeduction<MatrixOut<T>>);
FE_FOR_EACH_SCALAR(FE_DECLARE_LINEAR_SYSTEM)
FE_FOR_EACH_COMPLEX(FE_DECLARE_LINEAR_SYSTEM)
#undef FE_DECLARE_LINEAR_SYSTEM
}  // namespace fe
#endif
