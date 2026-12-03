// Keys, normalisation, errors and the element cache.
#include "element_checks.hpp"

TEST(ElementKey, Normalisation) {
  const fe::ElementKey key = fe::normalize({fe::Family::Lagrange, fe::Shape::quadrangle, {3, 3}, {}});
  EXPECT_EQ(key.orders, fe::Orders(3));
  EXPECT_EQ(key.options.nodes, fe::NodeFamily::equispaced);
  EXPECT_EQ(key.options.space, fe::PolynomialSpace::tensor);
  const fe::ElementKey dg = fe::normalize({fe::Family::DG_points, fe::Shape::triangle, 2, {}});
  EXPECT_EQ(dg.options.nodes, fe::NodeFamily::equispaced_open);
  EXPECT_EQ(dg.options.space, fe::PolynomialSpace::total_degree);
  const fe::ElementKey rt = fe::normalize({fe::Family::RT_points, fe::Shape::tetrahedron, 1, {}});
  EXPECT_EQ(rt.options.nodes, fe::NodeFamily::equispaced_open);
  const fe::ElementKey modal = fe::normalize({fe::Family::DG, fe::Shape::hexahedron, 2, {}});
  EXPECT_EQ(modal.options.nodes, fe::NodeFamily::standard);
  EXPECT_EQ(std::hash<fe::ElementKey>()(key), std::hash<fe::ElementKey>()(fe::normalize(key)));
}

TEST(ElementKey, InvalidKeys) {
  using fe::Family;
  using fe::Shape;
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::triangle, 0, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::BDM, Shape::triangle, 0, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::RT, Shape::line, 1, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::triangle, {1, 2}, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::BDM, Shape::quadrangle, {1, 2}, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::triangle, 2, {fe::NodeFamily::gauss_lobatto}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::RT, Shape::triangle, 2, {fe::NodeFamily::gauss}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::line, 2, {fe::NodeFamily::gauss}}), std::invalid_argument);
  // Prisms and pyramids have no vector family and a single order.
  EXPECT_THROW(fe::normalize({Family::N1, Shape::pyramid, 1, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::pyramid, 2, {fe::NodeFamily::gauss_lobatto}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::RT, Shape::prism, 1, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::prism, {1, 1, 2}, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::Lagrange, Shape::prism, 2, {fe::NodeFamily::gauss_lobatto}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({Family::DG_points, Shape::prism, 2, {fe::NodeFamily::gauss}}), std::invalid_argument);
}

TEST(Elements, WrongClassThrows) {
  EXPECT_THROW((fe::ScalarElement<double, 2>(fe::Family::RT, fe::Shape::triangle, 1)), std::invalid_argument);
  EXPECT_THROW((fe::HdivElement<double, 2>(fe::Family::Lagrange, fe::Shape::triangle, 1)), std::invalid_argument);
  EXPECT_THROW((fe::HcurlElement<double, 3>(fe::Family::RT, fe::Shape::tetrahedron, 1)), std::invalid_argument);
  EXPECT_THROW((fe::ScalarElement<double, 2>(fe::Family::Lagrange, fe::Shape::tetrahedron, 1)), std::invalid_argument);
}

TEST(Elements, HandlesShareTheirData) {
  const fe::ScalarElement<double, 2> a(fe::Family::Lagrange, fe::Shape::triangle, 4);
  const fe::ScalarElement<double, 2> b(fe::Family::Lagrange, fe::Shape::triangle, 4);
  const fe::ScalarElement<double, 2> c = a;
  EXPECT_EQ(&a.interpolation_matrix(), &b.interpolation_matrix());
  EXPECT_EQ(&a.dof_points(), &c.dof_points());
}

TEST(Elements, InvalidSubEntities) {
  const fe::ScalarElement<double, 2> e(fe::Family::Lagrange, fe::Shape::triangle, 2);
  EXPECT_THROW(e.entity_dofs(1, 3), std::invalid_argument);
  EXPECT_THROW(e.entity_dofs(3, 0), std::invalid_argument);
  EXPECT_THROW(e.trace(2, 0), std::invalid_argument);
  EXPECT_THROW(e.dof_transformation(1, 0, 2), std::invalid_argument);
  EXPECT_THROW(e.dof_conversion(0, 0, fe::NodeFamily::equispaced), std::invalid_argument);
  EXPECT_EQ(e.dof_transformation(0, 1, 0).rows(), 1);
}

TEST(ElementKey, Serendipity) {
  const fe::ElementKey key = fe::normalize({fe::Family::Serendipity, fe::Shape::hexahedron, 3, {}});
  EXPECT_EQ(key.options.nodes, fe::NodeFamily::equispaced);
  EXPECT_EQ(key.options.space, fe::PolynomialSpace::total_degree);
  EXPECT_EQ(fe::normalize({fe::Family::Serendipity, fe::Shape::quadrangle, 2, {fe::NodeFamily::gauss_lobatto}}).options.nodes,
            fe::NodeFamily::gauss_lobatto);
  EXPECT_THROW(fe::normalize({fe::Family::Serendipity, fe::Shape::tetrahedron, 2, {}}), std::invalid_argument);
  EXPECT_THROW(fe::normalize({fe::Family::Serendipity, fe::Shape::hexahedron, 2, {fe::NodeFamily::padua}}), std::invalid_argument);
  EXPECT_THROW((fe::HcurlElement<double, 2>(fe::Family::Serendipity, fe::Shape::quadrangle, 2)), std::invalid_argument);
}
