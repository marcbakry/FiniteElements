#pragma once
/// \file
/// Orthogonal polynomials: Jacobi polynomials, Gauss-Jacobi rules, and orthonormal bases on the reference elements.

#include <cstdint>

#include "fe/reference/config.hpp"
#include "fe/reference/shape.hpp"
#include "fe/reference/types.hpp"

namespace fe {

/// Jacobi polynomials P_0 ... P_n^(alpha,beta) on [-1, 1], or their first or second derivatives, at the points x:
/// out is (n+1) x x.size(). Requires n >= 0, alpha > -1, beta > -1 and derivative = 0, 1 or 2
/// (std::invalid_argument otherwise). Legendre polynomials are alpha = beta = 0.
template <class T>
void jacobi(int n, T alpha, T beta, Eigen::Ref<const Vector<T>> x, MatrixOut<T> out, int derivative = 0);

/// Gauss-Jacobi rule with n >= 1 points on [-1, 1] for the weight (1-x)^alpha (1+x)^beta, exact up to degree
/// 2n-1. Points in increasing order. Computed in long double (Golub-Welsch, then Newton iterations).
template <class T>
void gauss_jacobi(int n, T alpha, T beta, Vector<T>& points, Vector<T>& weights);

/// Gauss-Lobatto-Jacobi rule with n >= 2 points on [-1, 1], including -1 and 1, for the weight
/// (1-x)^alpha (1+x)^beta, exact up to degree 2n-3. Points in increasing order. Computed in long double.
template <class T>
void gauss_lobatto_jacobi(int n, T alpha, T beta, Vector<T>& points, Vector<T>& weights);

/// Polynomial spaces.
enum class PolynomialSpace : std::uint8_t {
  total_degree,  ///< P_p, on every shape
  tensor         ///< Q_p, one degree per direction: line, quadrangle, hexahedron; the Lagrange space on the prism
                 ///< (P_p of the triangle times P_p of the line) and on the pyramid (rational space, see below)
};

/// Number of orthonormal polynomials of a space on a shape. Throws std::invalid_argument for invalid degrees (see
/// orthonormal_polynomials()).
int orthonormal_size(Shape shape, Orders degrees, PolynomialSpace space);

/// Orthonormal polynomials on a reference element, at the points x: products of Legendre polynomials (line,
/// quadrangle, hexahedron), Dubiner polynomials (triangle, tetrahedron), Dubiner polynomials of (x, y) times Legendre
/// polynomials of z (prism), or collapsed Jacobi products (pyramid). They are normalised so that the mean value of
/// phi_i phi_j over the element is delta_ij, hence phi_0 = 1.
///
/// Degrees: one per direction for the tensor space on the line, the quadrangle and the hexahedron, a single one
/// otherwise; simplices only have the total-degree space. On the prism, the tensor space is P_p of the triangle
/// times P_p of the line. On the pyramid, it is the rational space of Bergot, Cohen and Durufle: with a = x/(1-z),
/// b = y/(1-z), the functions P_i(2a-1) P_j(2b-1) (1-z)^max(i,j) P_k^(2max(i,j)+2,0)(2z-1) for i, j <= p and
/// k <= p - max(i,j). At the apex, its first derivatives are their limits along the axis x = y = 0, and its second
/// derivatives throw std::invalid_argument (they are unbounded) for p >= 1.
///
/// Ordering, with (i, j, k) the degrees in the successive (collapsed, on simplices and pyramids) coordinates: tensor
/// space with i varying fastest, then j, then k (on the prism, the triangle index of the Dubiner polynomial, then k);
/// total-degree space by increasing total degree, then by increasing j (2D), or by increasing k and then j (3D).
///
/// Output layout: derivative = 0, out is size x n; derivative = 1, size x (Dim*n), column Dim*q + a holds the
/// derivative along x_a at point q; derivative = 2, size x (Dim*Dim*n), column Dim*Dim*q + Dim*a + b holds the
/// second derivative along x_a and x_b.
template <class T, int Dim>
void orthonormal_polynomials(Shape shape, Orders degrees, PolynomialSpace space, PointsIn<T, Dim> x,
                             MatrixOut<T> out, int derivative = 0);

}  // namespace fe

#include "fe/reference/detail/polynomials_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_POLYNOMIALS(T)                                                                    \
  extern template void jacobi<T>(int, T, T, Eigen::Ref<const Vector<T>>, MatrixOut<T>, int); \
  extern template void gauss_jacobi<T>(int, T, T, Vector<T>&, Vector<T>&);                    \
  extern template void gauss_lobatto_jacobi<T>(int, T, T, Vector<T>&, Vector<T>&);
FE_FOR_EACH_SCALAR(FE_DECLARE_POLYNOMIALS)
#undef FE_DECLARE_POLYNOMIALS
#define FE_DECLARE_ORTHONORMAL(T, Dim)                                                                        \
  extern template void orthonormal_polynomials<T, Dim>(Shape, Orders, PolynomialSpace, PointsIn<T, Dim>, \
                                                       MatrixOut<T>, int);
FE_FOR_EACH_SCALAR_AND_DIM(FE_DECLARE_ORTHONORMAL)
#undef FE_DECLARE_ORTHONORMAL
}  // namespace fe
#endif
