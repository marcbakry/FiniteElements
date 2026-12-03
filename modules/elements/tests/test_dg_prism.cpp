// DG (orthonormal modal basis) on the prism: the tensor space by default, P_p with total_degree.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPrism : public ::testing::Test {};
TYPED_TEST_SUITE(DGPrism, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPrism, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 4; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 3>(fe::Shape::prism, p, fe::PolynomialSpace::tensor, (p + 1) * (p + 1) * (p + 2) / 2,
                             fe::test::prism_monomials(p));
    fe::test::check_dg<T, 3>(fe::Shape::prism, p, fe::PolynomialSpace::total_degree, (p + 1) * (p + 2) * (p + 3) / 6,
                             fe::test::total_degree_monomials(3, p));
  }
}

TYPED_TEST(DGPrism, DefaultSpace) {
  using T = TypeParam;
  const fe::ScalarElement<T, 3> e(fe::Family::DG, fe::Shape::prism, 2);
  EXPECT_EQ(e.key().options.space, fe::PolynomialSpace::tensor);
  EXPECT_EQ(e.size(), 18);
}
