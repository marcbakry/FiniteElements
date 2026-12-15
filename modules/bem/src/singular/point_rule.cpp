// point_rule.cpp -- the rule of a cell for a point close to it, around the closest point u* of the cell. The metric of
// the cell at u* maps the reference cell to a polygon of the plane, where the distance to the point is about
// sqrt(delta^2 + rho^2), rho the distance to u*. The polar coordinates (rho, theta) cancel the peak of the kernels:
// - along the rays, rho = delta sinh(s) on [0, delta], then geometric pieces, where the integrand is smooth;
// - around u*, one piece per edge of the polygon, in the variable v with tan(theta) = sinh(v), in which the length of
// the
//   rays to the edge, d cosh(v), is smooth even when u* is close to the edge.
// Adapted from singint (M. Bakry, MIT licence).
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace fe::detail::singular {
namespace {

/// The nodes on a ray [0, R] and the weights of the integral of f(rho) rho^pow d rho, for f that varies on the scale of
/// sqrt(delta^2 + rho^2).
struct Ray {
  const Rule1D& gauss;
  double delta;
  int pow;
  std::vector<double> rho, weight;

  void add(double node, double w) {
    rho.push_back(node);
    weight.push_back(pow == 0 ? w : w * node);
  }
  void set(double R) {
    constexpr double growth = 4;  // of the geometric pieces
    rho.clear();
    weight.clear();
    const double first = std::min(R, delta), top = std::asinh(first / delta);
    for (std::size_t j = 0; j < gauss.x.size(); ++j) {
      const double s = top * gauss.x[j];
      add(delta * std::sinh(s), gauss.w[j] * top * delta * std::cosh(s));
    }
    if (R <= first * (1 + 1e-12)) return;
    const int pieces = std::max(1, static_cast<int>(std::ceil(std::log(R / first) / std::log(growth) - 1e-12)));
    const double ratio = std::pow(R / first, 1.0 / pieces);
    double a = first;
    for (int k = 0; k < pieces; ++k) {
      const double b = k + 1 == pieces ? R : a * ratio;
      for (std::size_t j = 0; j < gauss.x.size(); ++j) add(a + (b - a) * gauss.x[j], (b - a) * gauss.w[j]);
      a = b;
    }
  }
};

}  // namespace

PointRule point_rule(const GeoView& g, const Projection& foot, int n) {
  const RefShape& shape = ref_shape(g.shape);
  Ray ray{gauss01(n), std::max(foot.dist, 1e-300), g.D - 1, {}, {}};
  MatX y, dF;
  g.eval(foot.u.transpose(), y, dF);
  std::vector<double> u, w;  // the nodes one after the other
  if (g.D == 1) {
    const double length = dF.row(0).norm();
    for (const double direction : {-1.0, 1.0}) {
      const double R = length * (direction > 0 ? 1.0 - foot.u(0) : foot.u(0));
      if (!(R > 1e-15 * length)) continue;
      ray.set(R);
      for (std::size_t j = 0; j < ray.rho.size(); ++j) {
        u.push_back(std::min(1.0, std::max(0.0, foot.u(0) + direction * ray.rho[j] / length)));
        w.push_back(ray.weight[j] / length);
      }
    }
  } else {
    // The metric J^T J = L^T L; a degenerate one is made invertible.
    const MatX J = jac_row(dF, 0, g.N, 2);
    Eigen::Matrix2d metric = J.transpose() * J;
    metric.diagonal().array() += 1e-14 * metric.trace();
    const Eigen::Matrix2d L = metric.llt().matrixU(), inverse = L.inverse();
    const Eigen::Vector2d centre = foot.u;
    constexpr double longest = 2;  // piece in v
    for (int k = 0; k < shape.nv; ++k) {
      const Eigen::Vector2d a = L * (shape.V.col(k) - centre), b = L * (shape.V.col((k + 1) % shape.nv) - centre);
      const double edge = (b - a).norm();
      const Eigen::Vector2d along = (b - a) / edge;
      const double d = a.x() * along.y() - a.y() * along.x();  // from the centre to the line of the edge
      if (!(d > 1e-14 * edge)) continue;                       // the centre is on this edge
      const Eigen::Vector2d normal = (a - a.dot(along) * along) / d;
      const double first = std::asinh(a.dot(along) / d), last = std::asinh(b.dot(along) / d);
      const int pieces = std::max(1, static_cast<int>(std::ceil((last - first) / longest - 1e-9)));
      for (int p = 0; p < pieces; ++p)
        for (std::size_t i = 0; i < ray.gauss.x.size(); ++i) {
          const double v = first + (last - first) * (p + ray.gauss.x[i]) / pieces, cosh = std::cosh(v);
          const Eigen::Vector2d direction = inverse * ((normal + std::sinh(v) * along) / cosh);
          const double weight = (last - first) / pieces * ray.gauss.w[i] / cosh * inverse.determinant();
          ray.set(d * cosh);
          for (std::size_t j = 0; j < ray.rho.size(); ++j) {
            // Into the closed cell, out of which the rounding may take the nodes on its edges.
            double s = std::max(0.0, centre(0) + ray.rho[j] * direction(0));
            double t = std::max(0.0, centre(1) + ray.rho[j] * direction(1));
            if (shape.simplex) {
              const double sum = std::max(1.0, s + t);
              s /= sum, t /= sum;
            } else {
              s = std::min(1.0, s), t = std::min(1.0, t);
            }
            u.push_back(s);
            u.push_back(t);
            w.push_back(weight * ray.weight[j]);
          }
        }
    }
  }
  PointRule rule;
  rule.u = Eigen::Map<const MatX>(u.data(), g.D, static_cast<Index>(w.size()));
  rule.w = Eigen::Map<const VecX>(w.data(), static_cast<Index>(w.size()));
  return rule;
}

}  // namespace fe::detail::singular
