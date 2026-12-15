// quadrature.cpp -- Gauss-Jacobi rules (Golub-Welsch nodes, Newton-polished, Christoffel weights),
// generalized Gauss rules for log singularities (tabulated), simplex and box rules.
#include "internal.hpp"
#include "log_rules.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>

namespace fe::detail::singular {
namespace {

// P_m^{(a,b)}(x) by the three-term recurrence.
double jacobi_value(int m, double a, double b, double x) {
  double p0 = 1.0, p1 = m == 0 ? 1.0 : 0.5 * (a - b) + 0.5 * (a + b + 2.0) * x;
  if (m == 0) p0 = 0.0;
  for (int k = 2; k <= m; ++k) {
    const double c = 2.0 * k + a + b;
    const double a1 = 2.0 * k * (k + a + b) * (c - 2.0);
    const double a2 = (c - 1.0) * (a * a - b * b);
    const double a3 = (c - 2.0) * (c - 1.0) * c;
    const double a4 = 2.0 * (k + a - 1.0) * (k + b - 1.0) * c;
    const double p2 = ((a2 + a3 * x) * p1 - a4 * p0) / a1;
    p0 = p1;
    p1 = p2;
  }
  return p1;
}
// P_n^{(a,b)}(x) and its derivative.
void jacobi_eval(int n, double a, double b, double x, double& p, double& dp) {
  p = jacobi_value(n, a, b, x);
  dp = n == 0 ? 0.0 : 0.5 * (n + a + b + 1.0) * jacobi_value(n - 1, a + 1.0, b + 1.0, x);
}

Rule1D compute_gauss_jacobi(int n, double a, double b) {
  if (n < 1) throw std::invalid_argument("fe: singular integration: a Gauss rule needs at least one point");
  if (!(a > -1.0 && b > -1.0)) throw std::invalid_argument("fe: singular integration: Gauss-Jacobi exponents must exceed -1");
  // Jacobi matrix of the monic recurrence on [-1, 1]
  Eigen::VectorXd diag(n), off(std::max(n - 1, 0));
  for (int k = 0; k < n; ++k) {
    const double c = 2.0 * k + a + b;
    diag(k) = (k == 0) ? (b - a) / (a + b + 2.0) : (b * b - a * a) / (c * (c + 2.0));
  }
  for (int k = 1; k < n; ++k) {
    const double c = 2.0 * k + a + b;
    double beta;
    if (k == 1)
      beta = 4.0 * (1.0 + a) * (1.0 + b) / ((2.0 + a + b) * (2.0 + a + b) * (3.0 + a + b));
    else
      beta = 4.0 * k * (k + a) * (k + b) * (k + a + b) / (c * c * (c + 1.0) * (c - 1.0));
    off(k - 1) = std::sqrt(beta);
  }
  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
  es.computeFromTridiagonal(diag, off, Eigen::ComputeEigenvectors);
  const double log_mu0 = (a + b + 1.0) * std::log(2.0) + std::lgamma(a + 1.0) + std::lgamma(b + 1.0) - std::lgamma(a + b + 2.0);
  const double mu0 = std::exp(log_mu0);
  Rule1D r;
  r.x.resize(static_cast<std::size_t>(n));
  r.w.resize(static_cast<std::size_t>(n));
  for (int j = 0; j < n; ++j) {
    double x = es.eigenvalues()(j);
    double w_gw = mu0 * es.eigenvectors()(0, j) * es.eigenvectors()(0, j);
    // Newton polish of the node
    double p = 0, dp = 0;
    for (int it = 0; it < 3; ++it) {
      jacobi_eval(n, a, b, x, p, dp);
      if (dp == 0) break;
      const double dx = p / dp;
      x -= dx;
      if (std::abs(dx) < 1e-17) break;
    }
    // Christoffel function: w = 1 / sum_k p_k(x)^2 over the orthonormal polynomials of the same
    // Jacobi matrix (a sum of positive terms, so no cancellation anywhere on [-1, 1])
    double q0 = 0.0, q1 = 1.0 / std::sqrt(mu0), sum = q1 * q1;
    for (int k = 0; k + 1 < n; ++k) {
      const double q2 = ((x - diag(k)) * q1 - (k > 0 ? off(k - 1) : 0.0) * q0) / off(k);
      q0 = q1;
      q1 = q2;
      sum += q1 * q1;
    }
    double w = 1.0 / sum;
    if (!std::isfinite(w) || std::abs(w - w_gw) > 1e-6 * std::abs(w_gw) + 1e-300) w = w_gw;  // safety
    // map to [0,1] with weight (1-t)^a t^b
    r.x[static_cast<std::size_t>(j)] = 0.5 * (1.0 + x);
    r.w[static_cast<std::size_t>(j)] = w / std::exp((a + b + 1.0) * std::log(2.0));
  }
  return r;
}

std::mutex g_cache_mutex;

}  // namespace

const Rule1D& gauss01(int n, double a, double b) {
  static std::map<std::tuple<int, double, double>, std::unique_ptr<Rule1D>> cache;
  const auto key = std::make_tuple(n, a, b);
  {
    std::lock_guard<std::mutex> lock(g_cache_mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
  }
  auto r = std::make_unique<Rule1D>(compute_gauss_jacobi(n, a, b));
  std::lock_guard<std::mutex> lock(g_cache_mutex);
  auto& slot = cache[key];
  if (!slot) slot = std::move(r);
  return *slot;
}

const Rule1D& log01(int n) {
  static const std::vector<Rule1D> table = [] {
    std::vector<Rule1D> t(logrules::kMaxNodes / 2);
    std::size_t off = 0;
    for (std::size_t m = 1; m <= t.size(); ++m) {
      Rule1D& r = t[m - 1];
      r.x.assign(logrules::kNodes + off, logrules::kNodes + off + 2 * m);
      r.w.assign(logrules::kWeights + off, logrules::kWeights + off + 2 * m);
      off += 2 * m;
    }
    return t;
  }();
  const int m = std::min(std::max((n + 1) / 2, 1), logrules::kMaxNodes / 2);
  return table[static_cast<std::size_t>(m - 1)];
}

const RuleND& simplex_rule(int m, int n) {
  static std::map<std::pair<int, int>, std::unique_ptr<RuleND>> cache;
  static std::mutex mutex;
  const auto key = std::make_pair(m, n);
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
  }
  auto R = std::make_unique<RuleND>();
  if (m == 0) {
    R->x.resize(1, 0);
    R->w = VecX::Ones(1);
  } else {
    std::vector<const Rule1D*> g(static_cast<std::size_t>(m));
    for (int j = 0; j < m; ++j) g[static_cast<std::size_t>(j)] = &gauss01(n, double(j), 0.0);  // a_{j+1}: weight (1-t)^j
    Index q = 1;
    for (int j = 0; j < m; ++j) q *= n;
    R->x.resize(q, m);
    R->w.resize(q);
    std::vector<int> idx(static_cast<std::size_t>(m), 0);
    for (Index k = 0; k < q; ++k) {
      Index t = k;
      for (int j = 0; j < m; ++j) {
        idx[static_cast<std::size_t>(j)] = static_cast<int>(t % n);
        t /= n;
      }
      // x_m = a_m, x_j = a_j * prod_{i > j} (1 - a_i)
      double w = 1.0, tail = 1.0;
      for (int j = m - 1; j >= 0; --j) {
        const Rule1D& r = *g[static_cast<std::size_t>(j)];
        const double aj = r.x[static_cast<std::size_t>(idx[static_cast<std::size_t>(j)])];
        R->x(k, j) = aj * tail;
        tail *= (1.0 - aj);
        w *= r.w[static_cast<std::size_t>(idx[static_cast<std::size_t>(j)])];
      }
      R->w(k) = w;
    }
  }
  std::lock_guard<std::mutex> lock(mutex);
  auto& slot = cache[key];
  if (!slot) slot = std::move(R);
  return *slot;
}

const RuleND& box_rule(int m, int n) {
  static std::map<std::pair<int, int>, std::unique_ptr<RuleND>> cache;
  static std::mutex mutex;
  const auto key = std::make_pair(m, n);
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = cache.find(key);
    if (it != cache.end()) return *it->second;
  }
  auto R = std::make_unique<RuleND>();
  const Rule1D& g = gauss01(n);
  Index q = 1;
  for (int j = 0; j < m; ++j) q *= n;
  R->x.resize(q, m);
  R->w.resize(q);
  for (Index k = 0; k < q; ++k) {
    Index t = k;
    double w = 1.0;
    for (int j = 0; j < m; ++j) {
      const auto i = static_cast<std::size_t>(t % n);
      t /= n;
      R->x(k, j) = g.x[i];
      w *= g.w[i];
    }
    R->w(k) = w;
  }
  std::lock_guard<std::mutex> lock(mutex);
  auto& slot = cache[key];
  if (!slot) slot = std::move(R);
  return *slot;
}

}  // namespace fe::detail::singular
