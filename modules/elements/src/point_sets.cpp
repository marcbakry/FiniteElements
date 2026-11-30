// Points of the total-degree space P_m on the quadrangle and the hexahedron (see point_sets.hpp).

#include "point_sets.hpp"

#include <array>
#include <cmath>

namespace fe::detail {
namespace {

const R pi = 3.141592653589793238462643383279502884L;

/// cos(j pi / n), written sin((n - 2 j) pi / (2 n)) so that symmetric points are exact opposites and the middle point
/// is exactly 0.
R chebyshev(int j, int n) { return std::sin(R(n - 2 * j) * pi / R(2 * n)); }

/// Padua points of the first family on [-1, 1]^2; the centre for m = 0.
std::vector<std::array<R, 2>> padua(int m) {
  if (m == 0) return {{R(0), R(0)}};
  std::vector<std::array<R, 2>> points;
  for (int j = 0; j <= m; ++j)
    for (int k = 0; k <= m + 1; ++k)
      if ((j + k) % 2 == 1) points.push_back({chebyshev(j, m), chebyshev(k, m + 1)});
  return points;
}

/// Chebyshev-Lobatto points cos(i pi / m) in Leja order: first 1, then each point maximising the product of its
/// distances to the points already taken. Ties (equal products up to a relative 1e-12, which happens for symmetric
/// pairs) go to the larger point.
std::vector<R> leja_chebyshev_lobatto(int m) {
  if (m == 0) return {R(0)};
  std::vector<R> t;
  for (int i = 0; i <= m; ++i) t.push_back(chebyshev(i, m));  // decreasing, t[0] = 1
  std::vector<bool> taken(t.size(), false);
  std::vector<R> order{t[0]};
  taken[0] = true;
  while (order.size() < t.size()) {
    std::size_t best = t.size();
    R best_score = 0;
    for (std::size_t i = 0; i < t.size(); ++i) {
      if (taken[i]) continue;
      R score = 1;
      for (R s : order) score *= std::abs(t[i] - s);
      // Candidates come in decreasing order, so a tie keeps the larger point found first.
      if (best == t.size() || score > best_score * (1 + R(1e-12))) {
        best = i;
        best_score = score;
      }
    }
    taken[best] = true;
    order.push_back(t[best]);
  }
  return order;
}

}  // namespace

template <int Dim>
std::vector<RPoint<Dim>> total_degree_points(int m, bool open) {
  const auto map = [&](R xi) {
    const R x = (1 + xi) / 2;
    return open ? (1 + R(m) * x) / R(m + 2) : x;
  };
  std::vector<RPoint<Dim>> points;
  if constexpr (Dim == 2) {
    for (const auto& p : padua(m)) points.push_back(RPoint<2>(map(p[0]), map(p[1])));
  } else if constexpr (Dim == 3) {
    const std::vector<R> heights = leja_chebyshev_lobatto(m);
    for (int j = 0; j <= m; ++j)
      for (const auto& p : padua(m - j))
        points.push_back(RPoint<3>(map(p[0]), map(p[1]), map(heights[static_cast<std::size_t>(j)])));
  }
  return points;
}

template std::vector<RPoint<2>> total_degree_points<2>(int, bool);
template std::vector<RPoint<3>> total_degree_points<3>(int, bool);

}  // namespace fe::detail
