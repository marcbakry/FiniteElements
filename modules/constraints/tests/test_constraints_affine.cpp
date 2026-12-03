// Tests of the class AffineConstraints (module 4, phase 1): adding lines, the last one winning, chains resolved by
// close(), merged masters, cycles, reopening, the free unknowns, the edge cases and the errors. The resolved lines are
// read through expand(): x = C x_r + g.

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "constraints_test_helpers.hpp"

namespace fe {
namespace {

template <class T>
class ConstraintsAffine : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsAffine, test::Scalars);

/// True if calling f throws std::invalid_argument whose message contains `part`.
template <class F>
bool throws_with(F&& f, const std::string& part) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return std::string(e.what()).find(part) != std::string::npos;
  }
  return false;
}

TYPED_TEST(ConstraintsAffine, Queries) {
  using T = TypeParam;
  AffineConstraints<T> c(6);
  EXPECT_EQ(c.num_dofs(), 6);
  EXPECT_EQ(c.num_constrained(), 0);
  EXPECT_FALSE(c.closed());
  c.constrain(4, T(2));
  c.constrain(1, {{3, T(1)}});
  EXPECT_EQ(c.num_constrained(), 2);
  EXPECT_TRUE(c.is_constrained(4));
  EXPECT_TRUE(c.is_constrained(1));
  EXPECT_FALSE(c.is_constrained(0));
  EXPECT_FALSE(c.closed());
  c.close();
  EXPECT_TRUE(c.closed());
  EXPECT_EQ(c.free_dofs(), (std::vector<Index>{0, 2, 3, 5}));
  // Restricting a full vector with Eigen's indexing.
  Vector<T> x(6);
  x << 10, 11, 12, 13, 14, 15;
  const Vector<T> xr = x(c.free_dofs());
  EXPECT_EQ(xr(1), T(12));
  EXPECT_EQ(xr(3), T(15));
}

TYPED_TEST(ConstraintsAffine, LastOneWins) {
  using T = TypeParam;
  AffineConstraints<T> c(4);
  c.constrain(2, T(1));
  c.constrain(2, T(5));             // replaces x_2 = 1
  c.constrain(1, {{0, T(2)}}, T(1));
  c.constrain(1, T(-3));            // a Dirichlet line replaces a line with a master
  c.constrain(3, T(7));
  c.constrain(3, {{0, T(1)}});      // and the other way round
  c.close();
  EXPECT_EQ(c.num_constrained(), 3);
  const auto [g, matrix] = test::probe(c);
  EXPECT_EQ(g(2, 0), T(5));
  EXPECT_EQ(g(1, 0), T(-3));
  EXPECT_EQ(matrix(1, 0), T(0));
  EXPECT_EQ(g(3, 0), T(0));
  EXPECT_EQ(matrix(3, 0), T(1));  // x_3 = x_0
}

TYPED_TEST(ConstraintsAffine, Chains) {
  using T = TypeParam;
  // x_1 = x_2 + 1, x_2 = 2 x_3 - 1, x_3 = 5: x_2 = 9 and x_1 = 10, whatever the order of the calls.
  AffineConstraints<T> c(6);
  c.constrain(1, {{2, T(1)}}, T(1));
  c.constrain(3, T(5));
  c.constrain(2, {{3, T(2)}}, T(-1));
  // x_0 = 3 x_4 + x_1: a free master and a chain; x_5 = x_0 - 3 x_4: the free master cancels.
  c.constrain(0, {{4, T(3)}, {1, T(1)}});
  c.constrain(5, {{0, T(1)}, {4, T(-3)}});
  c.close();
  EXPECT_EQ(c.free_dofs(), (std::vector<Index>{4}));
  const auto [g, matrix] = test::probe(c);
  EXPECT_EQ(g(3, 0), T(5));
  EXPECT_EQ(g(2, 0), T(9));
  EXPECT_EQ(g(1, 0), T(10));
  EXPECT_EQ(g(0, 0), T(10));
  EXPECT_EQ(matrix(0, 0), T(3));
  EXPECT_EQ(g(5, 0), T(10));
  EXPECT_EQ(matrix(5, 0), T(0));  // dropped
  EXPECT_EQ(matrix(4, 0), T(1));  // a free unknown is itself
}

TYPED_TEST(ConstraintsAffine, MergedMasters) {
  using T = TypeParam;
  // Repeated masters are summed: x_0 = x_1 + 2 x_1 - 3 x_1 + 4 = 4, and x_2 = x_1 + x_1 = 2 x_1.
  AffineConstraints<T> c(3);
  c.constrain(0, {{1, T(1)}, {1, T(2)}, {1, T(-3)}}, T(4));
  c.constrain(2, {{1, T(1)}, {1, T(1)}});
  c.close();
  const Matrix<T> x = expand(c, Matrix<T>::Constant(1, 1, T(7)));
  EXPECT_EQ(x(0, 0), T(4));
  EXPECT_EQ(x(1, 0), T(7));
  EXPECT_EQ(x(2, 0), T(14));
}

TYPED_TEST(ConstraintsAffine, Cycles) {
  using T = TypeParam;
  AffineConstraints<T> two(4);
  two.constrain(1, {{2, T(1)}});
  two.constrain(2, {{1, T(1)}});
  EXPECT_TRUE(throws_with([&] { two.close(); }, "cycle"));
  EXPECT_FALSE(two.closed());
  // Replacing one line of the cycle makes the constraints valid.
  two.constrain(2, T(3));
  two.close();
  EXPECT_EQ(test::probe(two).first(1, 0), T(3));

  AffineConstraints<T> three(5);
  three.constrain(0, {{4, T(1)}});  // not in the cycle, but depends on it
  three.constrain(4, {{2, T(1)}});
  three.constrain(2, {{3, T(1)}});
  three.constrain(3, {{4, T(1)}});
  EXPECT_TRUE(throws_with([&] { three.close(); }, "unknowns"));
  try {
    three.close();
  } catch (const std::invalid_argument& e) {
    const std::string message = e.what();
    EXPECT_NE(message.find('2'), std::string::npos);
    EXPECT_NE(message.find('3'), std::string::npos);
    EXPECT_NE(message.find('4'), std::string::npos);
  }
}

TYPED_TEST(ConstraintsAffine, Reopening) {
  using T = TypeParam;
  // The lines are kept as given: x_1 = x_2 follows a later change of x_2.
  AffineConstraints<T> c(3);
  c.constrain(1, {{2, T(1)}});
  c.constrain(2, T(5));
  c.close();
  EXPECT_EQ(test::probe(c).first(1, 0), T(5));
  c.constrain(2, T(7));
  EXPECT_FALSE(c.closed());
  EXPECT_THROW(c.free_dofs(), std::invalid_argument);
  EXPECT_THROW(expand(c, Matrix<T>(1, 1)), std::invalid_argument);
  c.close();
  EXPECT_EQ(test::probe(c).first(1, 0), T(7));
  // A new constrained unknown changes the free ones.
  c.constrain(0, T(-1));
  c.close();
  EXPECT_TRUE(c.free_dofs().empty());
  EXPECT_EQ(test::probe(c).first(0, 0), T(-1));
  c.close();  // closing twice changes nothing
  EXPECT_TRUE(c.closed());
}

TYPED_TEST(ConstraintsAffine, EdgeCases) {
  using T = TypeParam;
  AffineConstraints<T> empty(0);
  empty.close();
  EXPECT_TRUE(empty.free_dofs().empty());
  EXPECT_EQ(expand(empty, Matrix<T>(0, 2)).rows(), 0);

  AffineConstraints<T> unconstrained(3);
  unconstrained.close();
  EXPECT_EQ(unconstrained.free_dofs(), (std::vector<Index>{0, 1, 2}));

  AffineConstraints<T> all(3);
  for (Index d = 0; d < 3; ++d) all.constrain(d, static_cast<T>(d + 1));
  all.close();
  EXPECT_TRUE(all.free_dofs().empty());
  const Matrix<T> x = expand(all, Matrix<T>(0, 1));
  EXPECT_EQ(x(2, 0), T(3));

  // Moving keeps the constraints.
  AffineConstraints<T> moved(std::move(all));
  EXPECT_TRUE(moved.closed());
  EXPECT_EQ(moved.num_constrained(), 3);
}

TYPED_TEST(ConstraintsAffine, Errors) {
  using T = TypeParam;
  EXPECT_TRUE(throws_with([] { AffineConstraints<T> c(-1); }, "negative"));
  AffineConstraints<T> c(3);
  EXPECT_TRUE(throws_with([&] { c.constrain(3, T(1)); }, "out of range"));
  EXPECT_TRUE(throws_with([&] { c.constrain(-1); }, "out of range"));
  EXPECT_TRUE(throws_with([&] { c.constrain(0, {{3, T(1)}}); }, "out of range"));
  EXPECT_TRUE(throws_with([&] { c.constrain(1, {{0, T(1)}, {1, T(2)}}); }, "own masters"));
  EXPECT_TRUE(throws_with([&] { c.is_constrained(5); }, "out of range"));
  EXPECT_TRUE(throws_with([&] { c.free_dofs(); }, "not closed"));
  EXPECT_EQ(c.num_constrained(), 0);  // nothing was added by the failed calls
}

}  // namespace
}  // namespace fe
