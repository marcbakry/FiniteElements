#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <set>
#include <stdexcept>

#include "fe/reference/orientation.hpp"
#include "fe_test_helpers.hpp"

namespace {

using fe::Index;
using fe::Shape;

template <class T>
class OrientationMapTest : public ::testing::Test {};
TYPED_TEST_SUITE(OrientationMapTest, fe::test::Scalars);

/// Checks that the map of an orientation sends local vertex j to the vertex at its canonical position.
template <class T, int EDim, std::size_t N>
void check_map(Shape shape, int orientation, const std::array<int, N>& position) {
  const auto& map = fe::orientation_map<T, EDim>(shape, orientation);
  const auto& vertices = fe::reference_element<T, EDim>(shape).vertices();
  for (std::size_t j = 0; j < N; ++j) {
    Eigen::Matrix<T, EDim, 1> x = map.origin;
    if constexpr (EDim > 0) x += map.jacobian * vertices.col(static_cast<Eigen::Index>(j));
    EXPECT_LT((x - vertices.col(position[j])).norm(), fe::test::tolerance<T>()) << "orientation " << orientation;
  }
}

}  // namespace

TEST(Orientation, NumOrientations) {
  EXPECT_EQ(fe::num_orientations(Shape::point), 1);
  EXPECT_EQ(fe::num_orientations(Shape::line), 2);
  EXPECT_EQ(fe::num_orientations(Shape::triangle), 6);
  EXPECT_EQ(fe::num_orientations(Shape::quadrangle), 8);
  EXPECT_EQ(fe::num_orientations(Shape::tetrahedron), 24);
  EXPECT_EQ(fe::num_orientations(Shape::hexahedron), 48);
  EXPECT_EQ(fe::num_orientations(Shape::prism), 12);
  EXPECT_EQ(fe::num_orientations(Shape::pyramid), 8);
  EXPECT_EQ(fe::num_orientations(Shape::prism), fe::detail::num_symmetries(Shape::prism));
  EXPECT_EQ(fe::num_orientations(Shape::pyramid), fe::detail::num_symmetries(Shape::pyramid));
}

TEST(Orientation, Edge) {
  const Index forward[2] = {3, 7};
  const Index backward[2] = {7, 3};
  EXPECT_EQ(fe::orientation(Shape::line, forward), 0);
  EXPECT_EQ(fe::orientation(Shape::line, backward), 1);
  const Index point[1] = {12};
  EXPECT_EQ(fe::orientation(Shape::point, point), 0);
}

TEST(Orientation, ExampleOfTheApiSample) {
  // Edge 0 = (1, 2) of a triangle whose vertices have the global numbers {17, 5, 42}.
  const Index cell[3] = {17, 5, 42};
  const Index edge[2] = {cell[1], cell[2]};
  EXPECT_EQ(fe::orientation(Shape::line, edge), 0);
}

TEST(Orientation, InvalidArguments) {
  const Index repeated[3] = {4, 9, 4};
  EXPECT_THROW(fe::orientation(Shape::triangle, repeated), std::invalid_argument);
  const Index cell[4] = {1, 2, 3, 4};
  EXPECT_THROW(fe::orientation(Shape::tetrahedron, cell), std::invalid_argument);
  const Index prism[6] = {1, 2, 3, 4, 5, 6};
  EXPECT_THROW(fe::orientation(Shape::prism, prism), std::invalid_argument);
  EXPECT_THROW(fe::orientation(Shape::pyramid, prism), std::invalid_argument);
  EXPECT_THROW((fe::orientation_map<double, 2>(Shape::triangle, 6)), std::invalid_argument);
  EXPECT_THROW((fe::orientation_map<double, 1>(Shape::triangle, 0)), std::invalid_argument);
}

TYPED_TEST(OrientationMapTest, Line) {
  check_map<TypeParam, 1>(Shape::line, 0, std::array<int, 2>{0, 1});
  check_map<TypeParam, 1>(Shape::line, 1, std::array<int, 2>{1, 0});
  check_map<TypeParam, 0>(Shape::point, 0, std::array<int, 1>{0});
}

TYPED_TEST(OrientationMapTest, TriangleAllPermutations) {
  std::array<Index, 3> g{10, 20, 30};
  std::set<int> seen;
  do {
    const int o = fe::orientation(Shape::triangle, g.data());
    seen.insert(o);
    // Canonical order: increasing global numbers.
    std::array<int, 3> position{};
    for (std::size_t j = 0; j < 3; ++j)
      position[j] = static_cast<int>(std::count_if(g.begin(), g.end(), [&](Index other) { return other < g[j]; }));
    check_map<TypeParam, 2>(Shape::triangle, o, position);
    if (std::is_sorted(g.begin(), g.end())) EXPECT_EQ(o, 0);
  } while (std::next_permutation(g.begin(), g.end()));
  EXPECT_EQ(seen.size(), 6u);
  EXPECT_EQ(*seen.begin(), 0);
  EXPECT_EQ(*seen.rbegin(), 5);
}

TYPED_TEST(OrientationMapTest, QuadrangleAllPermutations) {
  std::array<Index, 4> g{10, 20, 30, 40};
  std::set<int> seen;
  do {
    const int o = fe::orientation(Shape::quadrangle, g.data());
    seen.insert(o);
    // Canonical order: the smallest number, then its neighbour with the smaller number, then around the face.
    const int first = static_cast<int>(std::min_element(g.begin(), g.end()) - g.begin());
    const int next = (first + 1) % 4, previous = (first + 3) % 4;
    const int second = g[static_cast<std::size_t>(next)] < g[static_cast<std::size_t>(previous)] ? next : previous;
    const int fourth = second == next ? previous : next;
    const std::array<int, 4> order{first, second, (first + 2) % 4, fourth};
    std::array<int, 4> position{};
    for (int k = 0; k < 4; ++k) position[static_cast<std::size_t>(order[static_cast<std::size_t>(k)])] = k;
    check_map<TypeParam, 2>(Shape::quadrangle, o, position);
  } while (std::next_permutation(g.begin(), g.end()));
  EXPECT_EQ(seen.size(), 8u);
  check_map<TypeParam, 2>(Shape::quadrangle, 0, std::array<int, 4>{0, 1, 2, 3});
}
