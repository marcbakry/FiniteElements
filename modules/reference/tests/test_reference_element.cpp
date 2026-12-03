#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

#include "fe/reference/reference_element.hpp"
#include "fe_test_helpers.hpp"

namespace {

using fe::Shape;
using Lists = std::vector<std::vector<int>>;

template <class T>
class ReferenceElementTest : public ::testing::Test {};
TYPED_TEST_SUITE(ReferenceElementTest, fe::test::Scalars);

std::vector<int> as_vector(fe::Indices indices) { return {indices.begin(), indices.end()}; }

/// Edges (dim = 1) and faces (dim = 2) listed in the project 0 spec.
Lists expected_entities(Shape shape, int dim) {
  switch (shape) {
    case Shape::triangle:
      return {{1, 2}, {0, 2}, {0, 1}};
    case Shape::quadrangle:
      return {{0, 1}, {3, 2}, {0, 3}, {1, 2}};
    case Shape::tetrahedron:
      if (dim == 1) return {{2, 3}, {1, 3}, {1, 2}, {0, 3}, {0, 2}, {0, 1}};
      return {{1, 2, 3}, {0, 2, 3}, {0, 1, 3}, {0, 1, 2}};
    case Shape::hexahedron:
      if (dim == 1) return {{0, 1}, {3, 2}, {4, 5}, {7, 6}, {0, 3}, {1, 2}, {4, 7}, {5, 6}, {0, 4}, {1, 5}, {3, 7}, {2, 6}};
      return {{0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    case Shape::prism:
      if (dim == 1) return {{1, 2}, {0, 2}, {0, 1}, {4, 5}, {3, 5}, {3, 4}, {0, 3}, {1, 4}, {2, 5}};
      return {{0, 1, 2}, {3, 4, 5}, {1, 2, 5, 4}, {0, 2, 5, 3}, {0, 1, 4, 3}};
    case Shape::pyramid:
      if (dim == 1) return {{0, 1}, {3, 2}, {0, 3}, {1, 2}, {0, 4}, {1, 4}, {2, 4}, {3, 4}};
      return {{0, 1, 2, 3}, {0, 1, 4}, {3, 2, 4}, {0, 3, 4}, {1, 2, 4}};
    default:
      return {};
  }
}

/// sqrt(det(J^T J)): ratio between the measure of a sub-entity and that of its reference element.
template <class Derived>
typename Derived::Scalar gram(const Eigen::MatrixBase<Derived>& jacobian) {
  return std::sqrt((jacobian.transpose() * jacobian).determinant());
}

/// The map of every sub-entity of dimension EDim sends the vertices of its reference element to its vertices.
template <class T, int Dim, int EDim = 0>
void check_entity_maps(const fe::ReferenceElement<T, Dim>& element) {
  if constexpr (EDim <= Dim) {
    for (int i = 0; i < element.num_entities(EDim); ++i) {
      const auto& sub = fe::reference_element<T, EDim>(element.entity_shape(EDim, i));
      const auto& map = element.template entity_map<EDim>(i);
      const fe::Indices vertices = element.entity_vertices(EDim, i);
      ASSERT_EQ(vertices.size(), sub.vertices().cols());
      for (int j = 0; j < vertices.size(); ++j) {
        Eigen::Matrix<T, Dim, 1> x = map.origin;
        if constexpr (EDim > 0) x += map.jacobian * sub.vertices().col(j);
        EXPECT_LT((x - element.vertices().col(vertices[j])).norm(), fe::test::tolerance<T>());
      }
    }
    check_entity_maps<T, Dim, EDim + 1>(element);
  }
}

template <class T, int Dim>
void check_element(Shape shape, T measure, const std::vector<int>& counts, int num_symmetries) {
  SCOPED_TRACE(fe::detail::name(shape));
  using Point = Eigen::Matrix<T, Dim, 1>;
  const T tol = fe::test::tolerance<T>();
  const auto& element = fe::reference_element<T, Dim>(shape);
  EXPECT_EQ(element.shape(), shape);
  EXPECT_EQ(&element, (&fe::reference_element<T, Dim>(shape)));
  const int nv = fe::num_vertices(shape);
  ASSERT_EQ(element.vertices().cols(), nv);
  EXPECT_NEAR(element.measure(), measure, tol);
  if constexpr (Dim > 0) EXPECT_LT((element.centroid() - element.vertices().rowwise().mean()).norm(), tol);

  // Topology
  for (int d = 0; d <= Dim; ++d) EXPECT_EQ(element.num_entities(d), counts[static_cast<std::size_t>(d)]);
  for (int v = 0; v < nv; ++v) {
    EXPECT_EQ(as_vector(element.entity_vertices(0, v)), std::vector<int>{v});
    EXPECT_EQ(element.entity_shape(0, v), Shape::point);
  }
  EXPECT_EQ(element.entity_shape(Dim, 0), shape);
  EXPECT_EQ(element.entity_vertices(Dim, 0).size(), nv);
  for (int d = 1; d < Dim; ++d) {
    const Lists expected = expected_entities(shape, d);
    ASSERT_EQ(element.num_entities(d), static_cast<int>(expected.size()));
    for (int i = 0; i < element.num_entities(d); ++i)
      EXPECT_EQ(as_vector(element.entity_vertices(d, i)), expected[static_cast<std::size_t>(i)]);
  }
  // Simplices: sub-entity i of dimension Dim - 1 lies opposite vertex i.
  if (fe::is_simplex(shape) && Dim >= 2)
    for (int i = 0; i < element.num_entities(Dim - 1); ++i)
      for (int v : element.entity_vertices(Dim - 1, i)) EXPECT_NE(v, i);
  // The edges of a face keep the orientation they have in the element.
  if constexpr (Dim == 3) {
    std::set<std::vector<int>> edges;
    for (int e = 0; e < element.num_entities(1); ++e) edges.insert(as_vector(element.entity_vertices(1, e)));
    for (int f = 0; f < element.num_entities(2); ++f) {
      const std::vector<int> face = as_vector(element.entity_vertices(2, f));
      const auto& reference = fe::reference_element<T, 2>(element.entity_shape(2, f));
      for (int e = 0; e < reference.num_entities(1); ++e) {
        const fe::Indices local = reference.entity_vertices(1, e);
        const std::vector<int> edge{face[static_cast<std::size_t>(local[0])], face[static_cast<std::size_t>(local[1])]};
        EXPECT_EQ(edges.count(edge), 1u) << "face " << f << ", edge " << e;
      }
    }
  }

  // Geometry
  check_entity_maps<T, Dim>(element);
  if constexpr (Dim >= 1) {
    for (int f = 0; f < element.num_entities(Dim - 1); ++f) {
      const auto& map = element.template entity_map<Dim - 1>(f);
      const auto& sub = fe::reference_element<T, Dim - 1>(element.entity_shape(Dim - 1, f));
      const Point& n = element.facet_normal(f);
      const Point& u = element.outward_normal(f);
      T facet_measure = T(1);
      Point facet_centroid = map.origin;
      if constexpr (Dim >= 2) {
        facet_measure = gram(map.jacobian) * sub.measure();
        facet_centroid += map.jacobian * sub.centroid();
      }
      EXPECT_NEAR(n.norm(), facet_measure, tol);
      EXPECT_NEAR(u.norm(), T(1), tol);
      EXPECT_GT(u.dot(facet_centroid - element.centroid()), T(0));
      EXPECT_NEAR(std::abs(n.dot(u)), n.norm(), tol);
      Eigen::Matrix<T, Dim, Dim> frame;
      frame.col(0) = n;
      if constexpr (Dim >= 2)
        for (int a = 0; a + 1 < Dim; ++a) frame.col(a + 1) = map.jacobian.col(a);
      EXPECT_GT(frame.determinant(), T(0)) << "facet " << f;
    }
  }
  EXPECT_THROW(element.facet_normal(100), std::invalid_argument);

  for (int v = 0; v < nv; ++v) EXPECT_TRUE(element.contains(element.vertices().col(v), tol));
  EXPECT_TRUE(element.contains(element.centroid(), T(0)));
  if constexpr (Dim >= 1) {
    Point outside = element.centroid();
    outside(0) = T(-0.1);
    EXPECT_FALSE(element.contains(outside, T(1e-3)));
    EXPECT_EQ(element.contains(Point::Constant(T(0.9)), T(1e-3)), fe::detail::is_tensor(shape));
  }

  fe::Matrix<T> lambda(Dim + 1, nv);
  if (fe::is_simplex(shape)) {
    element.barycentric(element.vertices(), lambda);
    EXPECT_TRUE(fe::test::near_identity(lambda, tol));
  } else {
    EXPECT_THROW(element.barycentric(element.vertices(), lambda), std::invalid_argument);
  }

  // Symmetries
  ASSERT_EQ(element.num_symmetries(), num_symmetries);
  std::set<std::vector<int>> permutations;
  for (int s = 0; s < num_symmetries; ++s) {
    const std::vector<int> p = as_vector(element.symmetry(s));
    EXPECT_TRUE(permutations.insert(p).second) << "symmetry " << s << " is repeated";
    const auto& map = element.symmetry_map(s);
    for (int j = 0; j < nv; ++j) {
      Point x = map.origin;
      if constexpr (Dim > 0) x += map.jacobian * element.vertices().col(j);
      EXPECT_LT((x - element.vertices().col(p[static_cast<std::size_t>(j)])).norm(), tol);
    }
    if constexpr (Dim > 0) EXPECT_NEAR(std::abs(map.jacobian.determinant()), T(1), tol);
  }
  std::vector<int> identity(static_cast<std::size_t>(nv));
  for (int v = 0; v < nv; ++v) identity[static_cast<std::size_t>(v)] = v;
  EXPECT_EQ(as_vector(element.symmetry(0)), identity);
  for (const auto& a : permutations)
    for (const auto& b : permutations) {
      std::vector<int> composed(static_cast<std::size_t>(nv));
      for (std::size_t j = 0; j < composed.size(); ++j) composed[j] = a[static_cast<std::size_t>(b[j])];
      EXPECT_EQ(permutations.count(composed), 1u);
    }
  EXPECT_THROW(element.symmetry_map(num_symmetries), std::invalid_argument);
}

}  // namespace

TYPED_TEST(ReferenceElementTest, Point) { check_element<TypeParam, 0>(Shape::point, TypeParam(1), {1}, 1); }

TYPED_TEST(ReferenceElementTest, Line) { check_element<TypeParam, 1>(Shape::line, TypeParam(1), {2, 1}, 2); }

TYPED_TEST(ReferenceElementTest, Triangle) {
  check_element<TypeParam, 2>(Shape::triangle, TypeParam(0.5), {3, 3, 1}, 6);
}

TYPED_TEST(ReferenceElementTest, Quadrangle) {
  check_element<TypeParam, 2>(Shape::quadrangle, TypeParam(1), {4, 4, 1}, 8);
}

TYPED_TEST(ReferenceElementTest, Tetrahedron) {
  check_element<TypeParam, 3>(Shape::tetrahedron, TypeParam(1) / TypeParam(6), {4, 6, 4, 1}, 24);
}

TYPED_TEST(ReferenceElementTest, Hexahedron) {
  check_element<TypeParam, 3>(Shape::hexahedron, TypeParam(1), {8, 12, 6, 1}, 48);
}

TYPED_TEST(ReferenceElementTest, Prism) {
  check_element<TypeParam, 3>(Shape::prism, TypeParam(0.5), {6, 9, 5, 1}, 12);
}

TYPED_TEST(ReferenceElementTest, Pyramid) {
  check_element<TypeParam, 3>(Shape::pyramid, TypeParam(1) / TypeParam(3), {5, 8, 5, 1}, 8);
}

TYPED_TEST(ReferenceElementTest, OneInstancePerShape) {
  using T = TypeParam;
  const Shape shapes[] = {Shape::tetrahedron, Shape::hexahedron, Shape::prism, Shape::pyramid};
  for (Shape a : shapes) {
    EXPECT_EQ((fe::reference_element<T, 3>(a).shape()), a);
    for (Shape b : shapes)
      if (a != b) EXPECT_NE((&fe::reference_element<T, 3>(a)), (&fe::reference_element<T, 3>(b)));
  }
  EXPECT_FALSE(fe::is_simplex(Shape::prism));
  EXPECT_FALSE(fe::is_simplex(Shape::pyramid));
  EXPECT_FALSE(fe::detail::is_tensor(Shape::prism));
  EXPECT_FALSE(fe::detail::is_tensor(Shape::pyramid));
  EXPECT_EQ(fe::num_vertices(Shape::prism), 6);
  EXPECT_EQ(fe::num_vertices(Shape::pyramid), 5);
  EXPECT_EQ(fe::dimension(Shape::prism), 3);
  EXPECT_EQ(fe::dimension(Shape::pyramid), 3);
}

TYPED_TEST(ReferenceElementTest, ContainsOnThePrismAndThePyramid) {
  using T = TypeParam;
  using Point = Eigen::Matrix<T, 3, 1>;
  const T tol = T(1e-3);
  const auto& prism = fe::reference_element<T, 3>(Shape::prism);
  EXPECT_TRUE(prism.contains(Point(T(0.4), T(0.5), T(0.9)), tol));
  EXPECT_FALSE(prism.contains(Point(T(0.6), T(0.5), T(0.5)), tol));
  EXPECT_FALSE(prism.contains(Point(T(0.2), T(0.2), T(1.1)), tol));
  const auto& pyramid = fe::reference_element<T, 3>(Shape::pyramid);
  EXPECT_TRUE(pyramid.contains(Point(T(0.5), T(0.5), T(0.5)), tol));
  EXPECT_TRUE(pyramid.contains(Point(T(0.9), T(0.9), T(0)), tol));
  EXPECT_FALSE(pyramid.contains(Point(T(0.6), T(0.2), T(0.5)), tol));
  EXPECT_FALSE(pyramid.contains(Point(T(0.2), T(0.6), T(0.5)), tol));
  EXPECT_FALSE(pyramid.contains(Point(T(0), T(0), T(1.1)), tol));
  Eigen::Matrix<T, 4, 5> lambda;
  EXPECT_THROW(pyramid.barycentric(pyramid.vertices(), lambda), std::invalid_argument);
}

TYPED_TEST(ReferenceElementTest, FacetNormalsOfTheTriangleAndTheTetrahedron) {
  using T = TypeParam;
  const T tol = fe::test::tolerance<T>();
  const auto& triangle = fe::reference_element<T, 2>(Shape::triangle);
  EXPECT_LT((triangle.facet_normal(0) - Eigen::Matrix<T, 2, 1>(1, 1)).norm(), tol);   // edge (1,2), outward
  EXPECT_LT((triangle.facet_normal(1) - Eigen::Matrix<T, 2, 1>(1, 0)).norm(), tol);   // edge (0,2), inward
  EXPECT_LT((triangle.facet_normal(2) - Eigen::Matrix<T, 2, 1>(0, -1)).norm(), tol);  // edge (0,1), outward
  const auto& tetrahedron = fe::reference_element<T, 3>(Shape::tetrahedron);
  EXPECT_LT((tetrahedron.facet_normal(0) - Eigen::Matrix<T, 3, 1>(0.5, 0.5, 0.5)).norm(), tol);
  EXPECT_LT((tetrahedron.facet_normal(3) - Eigen::Matrix<T, 3, 1>(0, 0, 0.5)).norm(), tol);
  EXPECT_LT((tetrahedron.outward_normal(3) - Eigen::Matrix<T, 3, 1>(0, 0, -1)).norm(), tol);
}

TYPED_TEST(ReferenceElementTest, InvalidArguments) {
  using T = TypeParam;
  EXPECT_THROW((fe::reference_element<T, 2>(Shape::tetrahedron)), std::invalid_argument);
  EXPECT_THROW((fe::reference_element<T, 3>(Shape::quadrangle)), std::invalid_argument);
  const auto& triangle = fe::reference_element<T, 2>(Shape::triangle);
  EXPECT_THROW(triangle.template entity_map<1>(3), std::invalid_argument);
  EXPECT_THROW(triangle.outward_normal(-1), std::invalid_argument);
}
