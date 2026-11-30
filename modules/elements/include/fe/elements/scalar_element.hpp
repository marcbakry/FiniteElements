#pragma once
/// \file
/// Scalar elements: Lagrange, DG and DG_points.

#include "fe/elements/finite_element.hpp"

namespace fe {

/// Lagrange, DG and DG_points. Output layouts: values, partial derivatives and Laplacians size x n; gradients
/// size x (Dim*n), column Dim*q + a for point q; Hessians size x (Dim*Dim*n), column Dim*Dim*q + Dim*a + b.
template <class T, int Dim>
class ScalarElement final : public FiniteElement<T, Dim> {
 public:
  /// Throws std::invalid_argument for an invalid key or a family that is not scalar.
  ScalarElement(Family family, Shape shape, Orders degrees, ElementOptions options = {})
      : ScalarElement(ElementKey{family, shape, degrees, options}) {}
  explicit ScalarElement(const ElementKey& key) : FiniteElement<T, Dim>(checked(key)) {}

  void bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { evaluate(detail::Quantity::value, 0, x, out); }
  void grad_bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { evaluate(detail::Quantity::gradient, 0, x, out); }
  void partial_bf(int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const {
    check_direction(direction);
    evaluate(detail::Quantity::partial, direction, x, out);
  }
  void hessian_bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { evaluate(detail::Quantity::hessian, 0, x, out); }
  void laplacian_bf(PointsIn<T, Dim> x, MatrixOut<T> out) const { evaluate(detail::Quantity::laplacian, 0, x, out); }

  // Allocating overloads
  Matrix<T> bf(PointsIn<T, Dim> x) const { return allocate(detail::Quantity::value, 0, x, 1); }
  Matrix<T> grad_bf(PointsIn<T, Dim> x) const { return allocate(detail::Quantity::gradient, 0, x, Dim); }
  Matrix<T> partial_bf(int direction, PointsIn<T, Dim> x) const {
    check_direction(direction);
    return allocate(detail::Quantity::partial, direction, x, 1);
  }
  Matrix<T> hessian_bf(PointsIn<T, Dim> x) const { return allocate(detail::Quantity::hessian, 0, x, Dim * Dim); }
  Matrix<T> laplacian_bf(PointsIn<T, Dim> x) const { return allocate(detail::Quantity::laplacian, 0, x, 1); }

 private:
  static const ElementKey& checked(const ElementKey& key) {
    if (!detail::is_scalar(key.family))
      detail::invalid_argument(std::string("ScalarElement: ") + detail::name(key.family) + " is not a scalar family");
    return key;
  }
  static void check_direction(int direction) {
    if (direction < 0 || direction >= Dim) detail::invalid_argument("partial_bf: invalid direction " + std::to_string(direction));
  }
  void evaluate(detail::Quantity q, int direction, PointsIn<T, Dim> x, MatrixOut<T> out) const {
    FE_ASSERT(out.rows() == this->size());
    this->data_->evaluate(q, direction, x, out);
  }
  Matrix<T> allocate(detail::Quantity q, int direction, PointsIn<T, Dim> x, Eigen::Index width) const {
    Matrix<T> out(this->size(), width * x.cols());
    this->data_->evaluate(q, direction, x, out);
    return out;
  }
};

}  // namespace fe

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_SCALAR_ELEMENT(T, Dim) extern template class ScalarElement<T, Dim>;
FE_FOR_EACH_SCALAR_AND_DIM(FE_DECLARE_SCALAR_ELEMENT)
#undef FE_DECLARE_SCALAR_ELEMENT
}  // namespace fe
#endif
