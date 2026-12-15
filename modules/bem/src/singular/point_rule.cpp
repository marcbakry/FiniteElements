// point_rule.cpp -- the rule for one (target, cell) pair: closest point, classification (self / near / far /
// negligible), polar rules in metric coordinates on lines and surfaces, far rules, and x - y without cancellation.
// Adapted from singint (M. Bakry, MIT licence).
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace fe::detail::singular {

bool metric_factor(const GeoView& g, const VecX& u, MatX& L) {
  MatX Y, dF;
  g.eval(u.transpose(), Y, dF);
  const MatX A = jac_row(dF, 0, g.N, g.D);
  MatX G = A.transpose() * A;
  Eigen::LLT<MatX> llt(G);
  if (llt.info() == Eigen::Success) {
    L = llt.matrixU();
    const double mx = L.diagonal().cwiseAbs().maxCoeff(), mn = L.diagonal().cwiseAbs().minCoeff();
    if (mn > 1e-7 * mx && mx > 0) return true;
  }
  const double tr = std::max(G.trace() / g.D, 1e-300);
  G.diagonal().array() += 1e-10 * tr;
  L = G.llt().matrixU();
  return false;
}

void far_nodes(const RefShape& rs, int n, MatX& U, VecX& W) {
  const RuleND& r = reference_rule(rs.simplex, rs.D, n);
  U = r.x;
  W = r.w;
}

int far_order(const RuleParameters& p, double delta, double h) {
  // The kernel part of the error ~ rho^(-2n), rho = b + sqrt(b^2 + 1), b = 2 delta / h: keep the
  // preset's rho^(-2 n_far) at c_far. The element's own part (|J_F| and the basis on a curved or
  // stretched element) does not shrink with the distance: never below n_far_min (a P2 panel with
  // aspect ratio 8 needs 6, 9 and 12 points per direction for 1e-6, 1e-9 and 1e-12, however far).
  auto lr = [](double t) {
    const double b = 2.0 * t;
    return std::log(b + std::sqrt(b * b + 1.0));
  };
  if (!(h > 0)) return p.n_far;
  const double ratio = std::max(delta / h, p.c_far);
  const int n = static_cast<int>(std::ceil(p.n_far * lr(p.c_far) / lr(ratio) - 1e-9));
  return std::min(p.n_far, std::max(std::max(1, p.n_far_min), n));
}

namespace {

Angular angular_spec(const Settings& s, bool self) {
  Angular a;
  a.n_u = s.p.n_u;
  a.l_u = s.p.l_u;
  a.cut_at_foot = self && s.alpha > 1.0;
  a.p_len = s.p_len();
  return a;
}

Radial radial_spec(const Settings& s, bool self, double delta, int pow) {
  Radial r;
  r.self = self;
  r.n = self ? s.p.n_s : s.p.n_g;
  r.alpha = s.alpha;
  r.pow = pow;
  r.delta = delta;
  r.sigma = s.p.sigma;
  r.p_len = s.p_len();
  r.log = s.log;
  r.first = s.log_piece;
  return r;
}

// truncation radius of the rays (decaying kernels), in metric units
double truncation(const Settings& s, bool self, double delta) {
  const double re = s.rho_eps();
  if (!std::isfinite(re)) return kInf;
  if (self) return re;
  return std::sqrt((delta + re) * (delta + re) - delta * delta);
}

// The polar rules return offsets from the centre us (dU), not the nodes us + dU themselves.
void polar1d(const VecX& us, const MatX& L, bool self, double delta, const Settings& s, MatX& U, VecX& W) {
  const double l = L(0, 0);
  const Radial rad = radial_spec(s, self, delta, 0);
  const double rmax = truncation(s, self, delta);
  std::vector<double> rho, wr;
  std::vector<double> uu, ww;
  for (int dir = -1; dir <= 1; dir += 2) {
    const double R = std::min(l * (dir > 0 ? 1.0 - us(0) : us(0)), rmax);
    if (!(R > 1e-15 * l)) continue;
    rad.nodes(R, rho, wr);
    for (std::size_t j = 0; j < rho.size(); ++j) {
      uu.push_back(dir * rho[j] / l);
      ww.push_back(wr[j] / l);
    }
  }
  U.resize(static_cast<Index>(uu.size()), 1);
  W.resize(static_cast<Index>(ww.size()));
  for (std::size_t j = 0; j < uu.size(); ++j) U(static_cast<Index>(j), 0) = uu[j], W(static_cast<Index>(j)) = ww[j];
}

void polar2(const RefShape& rs, const VecX& us, const MatX& L, bool self, double delta, const Settings& s, MatX& U,
            VecX& W) {
  std::vector<Eigen::Vector2d> poly;
  for (int v = 0; v < rs.nv; ++v) poly.push_back(L * (rs.V.col(v) - us));
  Angular ang = angular_spec(s, self);
  ang.rho_max = truncation(s, self, delta);
  const Radial rad = radial_spec(s, self, delta, 1);
  std::vector<Eigen::Vector2d> pts;
  std::vector<double> w;
  polar2d(poly, ang, rad, pts, w);
  const MatX Li = L.inverse();
  const double detL = L.determinant();
  U.resize(static_cast<Index>(pts.size()), 2);
  W.resize(static_cast<Index>(pts.size()));
  for (std::size_t k = 0; k < pts.size(); ++k) {
    U.row(static_cast<Index>(k)) = (Li * pts[k]).transpose();
    W(static_cast<Index>(k)) = w[k] / detL;
  }
}

}  // namespace

bool polar_nodes(const GeoView& g, const VecX& u_star, bool self, double delta, const Settings& s, MatX& U, VecX& W,
                 MatX& dU) {
  const RefShape& rs = ref_shape(g.shape);
  MatX L;
  const bool ok = metric_factor(g, u_star, L);
  if (rs.D == 1)
    polar1d(u_star, L, self, delta, s, dU, W);
  else
    polar2(rs, u_star, L, self, delta, s, dU, W);
  U = dU.rowwise() + u_star.transpose();
  // nodes on the boundary up to rounding: into the closed element, and their offsets with them
  for (Index k = 0; k < U.rows(); ++k) {
    const VecX uk = U.row(k).transpose();
    if (tight_count(rs, uk, 0.0) > 0) {
      U.row(k) = clamp_into(rs, uk).transpose();
      dU.row(k) = U.row(k) - u_star.transpose();
    }
  }
  return ok;
}

void finish_rule(const GeoView& g, RuleD& R, const VecX* u_center) {
  const Index q = R.u.rows();
  R.weight.resize(q);
  R.J.resize(q);
  R.r.resize(q);
  if (q == 0) {
    R.y.resize(0, g.N);
    R.dF.resize(0, g.N * g.D);
    R.d.resize(0, g.N);
    return;
  }
  g.eval(R.u, R.y, R.dF);
  for (Index k = 0; k < q; ++k) {
    R.J(k) = measure_of(jac_row(R.dF, k, g.N, g.D));
    if (!(R.J(k) > 0)) R.converged = false;
    R.weight(k) = R.w(k) * R.J(k);
  }
  if (u_center) {
    if (R.du.rows() != q) R.du = R.u.rowwise() - u_center->transpose();
    MatX dy;
    g.diff(*u_center, R.du, dy);
    const VecX x0 = g.y_at(u_center->transpose()).row(0).transpose();
    const VecX off = R.x - x0;  // zero for a self target
    R.d = (-dy).rowwise() + off.transpose();
  } else {
    R.d = (-R.y).rowwise() + R.x.transpose();
  }
  R.r = R.d.rowwise().norm();
}

RuleD point_rule(const GeoView& g, const VecX& x, const std::optional<VecX>& x_hat, const Settings& s) {
  const RefShape& rs = ref_shape(g.shape);
  RuleD R;
  R.alpha = s.alpha;
  R.x = x;
  R.h = g.size();
  R.u_star = rs.centroid;
  auto empty = [&](Regime reg) {
    R.regime = reg;
    R.u.resize(0, rs.D);
    R.w.resize(0);
    finish_rule(g, R, nullptr);
    return R;
  };
  // far or out of range by the bounding ball, without a closest point
  if (!x_hat) {
    VecX c;
    double rad;
    g.ball(c, rad);
    const double lower = (x - c).norm() - rad;
    if (lower > s.rho_eps()) {
      R.delta = lower;
      return empty(Regime::negligible);
    }
    if (lower >= s.p.c_far * R.h * (1 + 1e-9) && s.far_allowed(R.h)) {
      R.delta = lower;
      R.regime = Regime::far;
      far_nodes(rs, far_order(s.p, lower, R.h), R.u, R.w);
      finish_rule(g, R, nullptr);
      return R;
    }
  }
  if (x_hat) {
    if (x_hat->size() != rs.D) throw std::invalid_argument("fe: singular integration: x_hat has the wrong dimension");
    R.u_star = clamp_into(rs, *x_hat);
    R.delta = 0;
    R.location = location_of(rs, R.u_star);
  } else {
    const Projection pj = closest_point(g, x);
    R.u_star = pj.u;
    R.delta = pj.dist;
    R.location = pj.location;
    R.converged = pj.converged;
  }
  if (R.delta > s.rho_eps()) return empty(Regime::negligible);
  const double eps = s.single ? 1.2e-7 : 2.3e-16;
  const double self_threshold = std::max(s.p.self_factor * s.tol * R.h, 8.0 * eps * (x.cwiseAbs().maxCoeff() + R.h));
  if (x_hat || R.delta <= self_threshold) {
    R.regime = Regime::self;
    R.x = g.y_at(R.u_star.transpose()).row(0).transpose();
    R.delta = 0;
    if (!polar_nodes(g, R.u_star, true, 0.0, s, R.u, R.w, R.du)) R.converged = false;
    finish_rule(g, R, &R.u_star);
  } else if (R.delta < s.p.c_far * R.h || !s.far_allowed(R.h)) {
    R.regime = Regime::near;
    if (!polar_nodes(g, R.u_star, false, R.delta, s, R.u, R.w, R.du)) R.converged = false;
    finish_rule(g, R, &R.u_star);
  } else {
    R.regime = Regime::far;
    far_nodes(rs, far_order(s.p, R.delta, R.h), R.u, R.w);
    finish_rule(g, R, nullptr);
  }
  return R;
}

}  // namespace fe::detail::singular
