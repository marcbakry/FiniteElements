// DG (orthonormal modal basis) on the quadrangle.
#include "element_checks.hpp"

namespace {
template <class T>
class DGQuadrangle : public ::testing::Test {};
TYPED_TEST_SUITE(DGQuadrangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGQuadrangle, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 6; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 2>(fe::Shape::quadrangle, p, fe::PolynomialSpace::tensor, (p + 1) * (p + 1), fe::test::tensor_monomials(2, {p, p, p}));
    fe::test::check_dg<T, 2>(fe::Shape::quadrangle, p, fe::PolynomialSpace::total_degree, (p + 1) * (p + 2) / 2, fe::test::total_degree_monomials(2, p));
  }
  fe::test::check_dg<T, 2>(fe::Shape::quadrangle, {2, 4}, fe::PolynomialSpace::tensor, 15, fe::test::tensor_monomials(2, {2, 4, 0}));
}
