#include <gtest/gtest.h>

#include <initializer_list>
#include <stdexcept>

#include "fe/reference/types.hpp"

TEST(Orders, SameOrderInEveryDirection) {
  const fe::Orders orders = 3;
  EXPECT_EQ(orders.size(), 1);
  EXPECT_TRUE(orders.isotropic());
  EXPECT_EQ(orders[0], 3);
  EXPECT_EQ(orders[1], 3);
  EXPECT_EQ(orders[2], 3);
}

TEST(Orders, OnePerDirection) {
  const fe::Orders orders{2, 3};
  EXPECT_EQ(orders.size(), 2);
  EXPECT_FALSE(orders.isotropic());
  EXPECT_EQ(orders[0], 2);
  EXPECT_EQ(orders[1], 3);
  EXPECT_TRUE((fe::Orders{4, 4, 4}).isotropic());
  EXPECT_EQ(orders, (fe::Orders{2, 3}));
  EXPECT_NE(orders, fe::Orders(2));
}

TEST(Orders, InvalidNumberOfOrders) {
  EXPECT_THROW((fe::Orders{1, 2, 3, 4}), std::invalid_argument);
  EXPECT_THROW(fe::Orders(std::initializer_list<int>{}), std::invalid_argument);
}

TEST(Indices, View) {
  const int data[] = {4, 5, 6};
  const fe::Indices indices(data, 3);
  EXPECT_EQ(indices.size(), 3);
  EXPECT_EQ(indices[1], 5);
  int sum = 0;
  for (int i : indices) sum += i;
  EXPECT_EQ(sum, 15);
  EXPECT_EQ(fe::Indices().size(), 0);
}
