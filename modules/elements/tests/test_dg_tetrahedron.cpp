// DG (orthonormal modal basis) on the tetrahedron.
#include "element_checks.hpp"

namespace {
template <class T>
class DGTetrahedron : public ::testing::Test {};
TYPED_TEST_SUITE(DGTetrahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGTetrahedron, GenericChecks) {
  using T = TypeParam;
  for (int p = 0; p <= 5; ++p) {
    SCOPED_TRACE("p = " + std::to_string(p));
    fe::test::check_dg<T, 3>(fe::Shape::tetrahedron, p, fe::PolynomialSpace::total_degree, (p + 1) * (p + 2) * (p + 3) / 6, fe::test::total_degree_monomials(3, p));
  }
}
