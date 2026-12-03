#include "fe/reference/polynomials.hpp"

#include <string>

namespace fe {
namespace detail {

std::array<int, 3> polynomial_degrees(Shape shape, const Orders& degrees, PolynomialSpace space) {
  const int dim = dimension(shape);
  const std::string where = std::string("orthonormal polynomials on the ") + name(shape) + ": ";
  if (degrees.size() != 1 && degrees.size() != dim)
    invalid_argument(where + "give one degree, or one per direction");
  if (space == PolynomialSpace::tensor && (shape == Shape::triangle || shape == Shape::tetrahedron))
    invalid_argument(where + "the tensor space only exists on the line, the quadrangle, the hexahedron, the prism and "
                             "the pyramid");
  if (!degrees.isotropic() && space == PolynomialSpace::total_degree)
    invalid_argument(where + "the total-degree space P_p has a single degree");
  if (!degrees.isotropic() && !is_tensor(shape)) invalid_argument(where + "this shape takes a single degree");
  std::array<int, 3> p{degrees[0], degrees[0], degrees[0]};
  for (int d = 0; d < dim; ++d) p[d] = degrees[d];
  for (int d = 0; d < 3; ++d)
    if (p[d] < 0) invalid_argument(where + "negative degree");
  return p;
}

}  // namespace detail

int orthonormal_size(Shape shape, Orders degrees, PolynomialSpace space) {
  const std::array<int, 3> p = detail::polynomial_degrees(shape, degrees, space);
  const bool tensor = space == PolynomialSpace::tensor;
  switch (shape) {
    case Shape::point:
      return 1;
    case Shape::line:
      return p[0] + 1;
    case Shape::triangle:
      return (p[0] + 1) * (p[0] + 2) / 2;
    case Shape::quadrangle:
      return tensor ? (p[0] + 1) * (p[1] + 1) : (p[0] + 1) * (p[0] + 2) / 2;
    case Shape::tetrahedron:
      return (p[0] + 1) * (p[0] + 2) * (p[0] + 3) / 6;
    case Shape::prism:
      return tensor ? (p[0] + 1) * (p[0] + 1) * (p[0] + 2) / 2 : (p[0] + 1) * (p[0] + 2) * (p[0] + 3) / 6;
    case Shape::pyramid:
      return tensor ? (p[0] + 1) * (p[0] + 2) * (2 * p[0] + 3) / 6 : (p[0] + 1) * (p[0] + 2) * (p[0] + 3) / 6;
    default:
      return tensor ? (p[0] + 1) * (p[1] + 1) * (p[2] + 1) : (p[0] + 1) * (p[0] + 2) * (p[0] + 3) / 6;
  }
}

}  // namespace fe
