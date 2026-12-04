#pragma once
/// \file
/// The errors of a discrete function: the L2 norm, over the cells of a domain, of A u_h - A u, with A an operator of
/// the forms, u_h the function of coefficients x in a space or in a field of a product, and A u given by the user.
///
/// At each point x_q of the rule of a cell, A u_h(x_q) is the matrix of the operator at that point, built as the forms
/// build it for their test functions (with the same Jacobians, Piola transforms, normals and engineering shears), times
/// the coefficients of the DOFs of the cell. The square of the error of the cell is the sum over its points of the
/// weight times |A u_h(x_q) - A u(x_q)|^2, and the norm is the square root of the sum over the cells. The library does
/// not differentiate the function of the user: for the operator grad, the user gives grad u.
///
/// The arguments follow the forms (forms.hpp):
/// - op is any operator of fe::Operator that applies to the space or the field, with the checks of LinearForm::add; on
///   a field with copies, the components follow one another copy after copy;
/// - domain is the mesh of the space or a mesh derived from it by boundary() or entities(), as for the operator terms;
///   the rule is that of degree `degree` on its cells, and `colors` selects its cells, all of them when it is empty;
/// - exact gives A u as the datum of a linear form: a number for an operator of 1 component, a matrix with the
///   components of the operator as rows and 1 column, or a function f(x, values) or f(cell, x, values) that writes one
///   row per component at each point, cell being the cell of the domain. The rows are set to zero before each call,
///   and a function must be callable as const, since several threads call it at once;
/// - x holds every DOF of the space or of the product, constrained or not, and is read through a view, without copy.
///   Its scalar type is T or std::complex<T>, T that of the space; a complex x takes a complex datum (or a number), and
///   the norm of the complex difference is real.
///
/// Threads: with AssemblyOptions::threads other than 1, the threads share the cells. Each cell has its own square, and
/// the squares are summed in the order of the cells, so the result is the same for any number of threads, to the bit.
///
/// The functions throw std::invalid_argument before computing anything if x does not have one entry per DOF, if the
/// field is out of range, if the operator does not apply, if the domain is neither the mesh of the space nor derived
/// from it, if a number or a matrix does not have the components of the operator, if `squares` does not have one entry
/// per cell of the domain, and if the degree or the number of threads is negative.

#include <complex>
#include <vector>

#include "fe/assembly/assemble.hpp"

namespace fe {

/// The L2 norm over the cells of `domain` of A u_h - A u, A being `op` and u_h the function of coefficients x in
/// `space`.
template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
             Operator op, const Domain& domain, F&& exact, int degree, const std::vector<int>& colors = {},
             const AssemblyOptions& options = {});
template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const FunctionSpace<T, Dim, SpaceDim>& space,
             detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, Operator op, const Domain& domain,
             F&& exact, int degree, const std::vector<int>& colors = {}, const AssemblyOptions& options = {});

/// The same on field `field` of a product, as add(field, op, ...) of the forms: x holds every DOF of the product.
template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const ProductSpace<T, Dim, SpaceDim>& product, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
             int field, Operator op, const Domain& domain, F&& exact, int degree,
             const std::vector<int>& colors = {}, const AssemblyOptions& options = {});
template <class T, int Dim, int SpaceDim, class Domain, class F>
T error_norm(const ProductSpace<T, Dim, SpaceDim>& product,
             detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, int field, Operator op,
             const Domain& domain, F&& exact, int degree, const std::vector<int>& colors = {},
             const AssemblyOptions& options = {});

/// The squares of the errors of the cells: entry c of `squares` becomes the rule applied to |A u_h - A u|^2 on cell c
/// of the domain, 0 for a cell whose colour is not selected. `squares` has one entry per cell of the domain, and the
/// sum of its entries in the order of the cells is the square of error_norm with the same arguments.
template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const FunctionSpace<T, Dim, SpaceDim>& space, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
                 Operator op, const Domain& domain, F&& exact, int degree,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> squares, const std::vector<int>& colors = {},
                 const AssemblyOptions& options = {});
template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const FunctionSpace<T, Dim, SpaceDim>& space,
                 detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, Operator op, const Domain& domain,
                 F&& exact, int degree, detail::NonDeduced<Eigen::Ref<Vector<T>>> squares,
                 const std::vector<int>& colors = {}, const AssemblyOptions& options = {});
template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const ProductSpace<T, Dim, SpaceDim>& product, detail::NonDeduced<Eigen::Ref<const Vector<T>>> x,
                 int field, Operator op, const Domain& domain, F&& exact, int degree,
                 detail::NonDeduced<Eigen::Ref<Vector<T>>> squares, const std::vector<int>& colors = {},
                 const AssemblyOptions& options = {});
template <class T, int Dim, int SpaceDim, class Domain, class F>
void cell_errors(const ProductSpace<T, Dim, SpaceDim>& product,
                 detail::NonDeduced<Eigen::Ref<const Vector<std::complex<T>>>> x, int field, Operator op,
                 const Domain& domain, F&& exact, int degree, detail::NonDeduced<Eigen::Ref<Vector<T>>> squares,
                 const std::vector<int>& colors = {}, const AssemblyOptions& options = {});

}  // namespace fe

#include "fe/assembly/detail/errors_impl.hpp"
