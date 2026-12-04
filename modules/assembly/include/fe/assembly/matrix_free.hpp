#pragma once
/// \file
/// Products with the matrix of a bilinear form without storing the matrix.
///
/// apply visits the cells and facets that the terms of the form reach, as the assembly does, and adds the local product
/// of each to Y instead of adding its local matrix to a storage. The values of the spaces are placed on the points of
/// the rules as for the assembly, with the same Jacobians, Piola transforms, normals and engineering shears. For an
/// operator term, the integral of (A_test v)^T K (A_trial u), the product is computed at the points without the local
/// matrix: the trial operator applied to the entries of X at the DOFs of the cell, times the weight and K at each
/// point, then the test operator. A kernel fills its local matrix, as in the assembly, and its product with those
/// entries is added. The functions keep nothing between two calls: the values of the cells are computed again at each
/// product.
///
/// The functions add to Y and d, as assemble adds to its storage. Threads: with AssemblyOptions::threads other than 1,
/// the threads share the cells and facets in rounds, as for the assembly; the local products are added in the order of
/// the cells, so the result is the same for any number of threads, to the bit.
///
/// The functions throw std::invalid_argument before they write anything if X or Y does not have the right number of
/// rows, if X and Y do not have the same number of columns, if X and Y overlap, if d does not have one entry per DOF,
/// if the test and trial spaces of diagonal are not the same object, if the number of threads is negative, and for an
/// interior facet term on a junction of three cells or more.

#include "fe/assembly/assemble.hpp"

namespace fe {

/// Y += A X, A being the matrix of the bilinear form a (rows: the DOFs of the test space, columns: those of the trial
/// space), computed cell by cell without storing A. X has the rows of the trial space and Y those of the test space,
/// with the same number of columns. Both are views, so a vector, a matrix, a column or a block of either is passed
/// without copy; they must not overlap. The spaces may live on different meshes, as for assemble(a, A).
template <class Scalar, class TestSpace, class TrialSpace>
void apply(const BilinearForm<Scalar, TestSpace, TrialSpace>& a,
           detail::NonDeduced<Eigen::Ref<const Matrix<Scalar>>> X, detail::NonDeduced<MatrixOut<Scalar>> Y,
           const AssemblyOptions& options = {});

/// d += the diagonal of A, one entry per DOF, for a form whose test and trial spaces are the same object. The diagonal
/// is that of the matrix that assemble(a, A) builds: it is computed from the local matrices, at about the cost of an
/// assembly.
template <class Scalar, class Space>
void diagonal(const BilinearForm<Scalar, Space, Space>& a, detail::NonDeduced<Eigen::Ref<Vector<Scalar>>> d,
              const AssemblyOptions& options = {});

}  // namespace fe

#include "fe/assembly/detail/matrix_free_impl.hpp"
