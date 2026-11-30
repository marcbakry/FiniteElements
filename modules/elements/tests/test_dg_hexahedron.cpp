// DG (orthonormal modal basis) on the hexahedron.
#include "element_checks.hpp"

namespace {
template <class T>
class DGHexahedron : public ::testing::Test {};
TYPED_TEST_SUITE(DGHexahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGHexahedron, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 4; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 3>(fe::Shape::hexahedron, p, fe::PolynomialSpace::tensor, (p + 1) * (p + 1) * (p + 1), fe::test::tensor_monomials(3, {p, p, p}));
    fe::test::check_dg<T, 3>(fe::Shape::hexahedron, p, fe::PolynomialSpace::total_degree, (p + 1) * (p + 2) * (p + 3) / 6, fe::test::total_degree_monomials(3, p));
  }
  fe::test::check_dg<T, 3>(fe::Shape::hexahedron, {1, 2, 3}, fe::PolynomialSpace::tensor, 24, fe::test::tensor_monomials(3, {1, 2, 3}));
}
