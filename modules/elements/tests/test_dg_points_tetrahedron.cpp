// DG_points (discontinuous Lagrange) on the tetrahedron.
#include "element_checks.hpp"

namespace {
template <class T>
class DGPointsTetrahedron : public ::testing::Test {};
TYPED_TEST_SUITE(DGPointsTetrahedron, fe::test::Scalars);
}  // namespace

TYPED_TEST(DGPointsTetrahedron, GenericChecks) {
  using T = TypeParam;
  for (fe::NodeFamily nodes : {fe::NodeFamily::equispaced_open, fe::NodeFamily::equispaced})
    for (int p = (nodes == fe::NodeFamily::gauss_lobatto ? 1 : 0); p <= 4; ++p) {
      SCOPED_TRACE("p = " + std::to_string(p));
      fe::test::check_dg_points<T, 3>(fe::Shape::tetrahedron, p, nodes, (p + 1) * (p + 2) * (p + 3) / 6, fe::test::total_degree_monomials(3, p));
    }
}
