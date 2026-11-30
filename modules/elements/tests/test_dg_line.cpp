// DG (orthonormal modal basis) on the line.
#include "element_checks.hpp"

namespace {
template <class T>
class DGLine : public ::testing::Test {};
TYPED_TEST_SUITE(DGLine, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGLine, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 8; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 1>(fe::Shape::line, p, fe::PolynomialSpace::tensor, p + 1, fe::test::total_degree_monomials(1, p));
  }
}
