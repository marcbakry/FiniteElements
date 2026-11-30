// DG (orthonormal modal basis) on the triangle.
#include "element_checks.hpp"

namespace {
template <class T>
class DGTriangle : public ::testing::Test {};
TYPED_TEST_SUITE(DGTriangle, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGTriangle, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 7; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 2>(fe::Shape::triangle, p, fe::PolynomialSpace::total_degree, (p + 1) * (p + 2) / 2, fe::test::total_degree_monomials(2, p));
  }
}
