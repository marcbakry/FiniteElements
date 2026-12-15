// projection.cpp -- closest point of an element to x: Newton (Gauss-Newton plus the
// curvature term from differences of DF) with steps truncated at the boundary and backtracking, then
// the same on the facets that stop it, recursively.
// F is never evaluated outside the closed reference element.
#include "internal.hpp"

#include <algorithm>

namespace fe::detail::singular {
namespace {

struct FaceMap {
  int dim = 0;
  bool simplex = true;
  VecX o;  // D
  MatX M;  // D x dim
};

struct Cand {
  VecX u;
  double d2 = kInf;
  bool converged = true;
};

class Projector {
 public:
  Projector(const GeoView& g, const VecX& x) : g_(g), x_(x) {}

  double d2_of(const VecX& r) const { return r.squaredNorm(); }

  void eval(const VecX& u, VecX& y, MatX& J) const {
    MatX Y, dF;
    g_.eval(u.transpose(), Y, dF);
    y = Y.row(0).transpose();
    J = jac_row(dF, 0, g_.N, g_.D);
  }

  // Gauss-Newton step on the face at s (u = o + M s): returns the step in s.
  VecX gn_step(const FaceMap& f, const VecX& y, const MatX& J) const {
    const MatX A = J * f.M;  // N x dim
    const VecX r = x_ - y;
    MatX H = A.transpose() * A;
    const VecX grad = A.transpose() * r;
    const double tr = H.trace() / std::max<Index>(1, H.rows());
    H.diagonal().array() += 1e-14 * tr + 1e-300;
    return H.ldlt().solve(grad);
  }

  // Newton step on the face at s: the Gauss-Newton matrix minus the curvature term
  // sum_i r_i d2y_i/ds2, from central differences of the Jacobian (one-sided on the boundary of the
  // face); the Gauss-Newton step when that matrix is not positive definite. Gauss-Newton alone
  // converges only linearly, at the rate distance / radius of curvature: slowly when a curved element
  // is seen from about its radius of curvature.
  VecX newton_step(const FaceMap& f, const VecX& s, const VecX& y, const MatX& J) const {
    const int m = f.dim;
    const VecX r = x_ - y;
    if (m == 0 || r.squaredNorm() == 0) return gn_step(f, y, J);
    const RefShape& rs = ref_shape(f.dim, f.simplex);
    constexpr double eta = 1e-5;
    auto inside = [&](const VecX& t) { return ((rs.A * t - rs.b).array() <= 0.0).all(); };
    std::vector<int> fwd(static_cast<std::size_t>(m)), bwd(static_cast<std::size_t>(m));
    std::vector<VecX> probes;
    for (int j = 0; j < m; ++j) {
      VecX sp = s, sm = s;
      sp(j) += eta, sm(j) -= eta;
      fwd[static_cast<std::size_t>(j)] = inside(sp) ? static_cast<int>(probes.size()) : -1;
      if (inside(sp)) probes.push_back(f.o + f.M * sp);
      bwd[static_cast<std::size_t>(j)] = inside(sm) ? static_cast<int>(probes.size()) : -1;
      if (inside(sm)) probes.push_back(f.o + f.M * sm);
    }
    if (probes.empty()) return gn_step(f, y, J);
    MatX P(static_cast<Index>(probes.size()), g_.D), Yp, dFp;
    for (std::size_t k = 0; k < probes.size(); ++k) P.row(static_cast<Index>(k)) = probes[k].transpose();
    g_.eval(P, Yp, dFp);
    const MatX A = J * f.M;
    MatX C = MatX::Zero(m, m);
    for (int j = 0; j < m; ++j) {
      const int a = fwd[static_cast<std::size_t>(j)], b = bwd[static_cast<std::size_t>(j)];
      MatX dJ;
      if (a >= 0 && b >= 0)
        dJ = (jac_row(dFp, a, g_.N, g_.D) - jac_row(dFp, b, g_.N, g_.D)) / (2 * eta);
      else if (a >= 0)
        dJ = (jac_row(dFp, a, g_.N, g_.D) - J) / eta;
      else if (b >= 0)
        dJ = (J - jac_row(dFp, b, g_.N, g_.D)) / eta;
      else
        return gn_step(f, y, J);
      C.row(j) = r.transpose() * (dJ * f.M);
    }
    const MatX H = A.transpose() * A - 0.5 * (C + C.transpose());
    const VecX grad = A.transpose() * r;
    Eigen::LLT<MatX> llt(H);
    if (llt.info() != Eigen::Success) return gn_step(f, y, J);
    const VecX step = llt.solve(grad);
    if (!step.allFinite()) return gn_step(f, y, J);
    return step;
  }

  Cand descend(const FaceMap& f, VecX s, int reentries) const {
    const RefShape& rs = ref_shape(f.dim, f.simplex);
    VecX u = f.o + f.M * s, y;
    MatX J;
    eval(u, y, J);
    double d2 = d2_of(x_ - y);
    if (f.dim == 0) return {u, d2, true};
    bool converged = false;
    for (int it = 0; it < 60 && d2 > 0; ++it) {
      VecX step = newton_step(f, s, y, J);
      // a step along a face it lies on (a target on an edge seen from a seed on that edge) must not
      // be stopped by rounding noise in its outward components: drop those
      for (int pass = 0; pass < 2; ++pass)
        for (Index j = 0; j < rs.A.rows(); ++j) {
          if (rs.A.row(j).dot(s) < rs.b(j) - 1e-12) continue;
          const double a = rs.A.row(j).dot(step), an = rs.A.row(j).norm();
          if (a > 0 && a <= 1e-9 * an * step.norm()) step -= (a / (an * an)) * rs.A.row(j).transpose();
        }
      const double tmax = max_step(rs, s, step);
      if (tmax <= 1e-14) {  // stopped by the boundary: the facets below take over
        converged = true;
        break;
      }
      double t = tmax;
      VecX s_new, u_new, y_new;
      MatX J_new;
      double d2_new = kInf;
      for (int bt = 0; bt < 50; ++bt) {
        s_new = clamp_into(rs, s + t * step);
        u_new = f.o + f.M * s_new;
        eval(u_new, y_new, J_new);
        d2_new = d2_of(x_ - y_new);
        if (d2_new <= d2) break;
        t *= 0.5;
      }
      if (!(d2_new <= d2)) {  // no decrease along the Gauss-Newton direction: at a minimum up to rounding
        converged = true;
        break;
      }
      const double move = (s_new - s).norm();
      s = s_new, u = u_new, y = y_new, J = J_new;
      const double prev = d2;
      d2 = d2_new;
      if (move < 1e-15 * (1.0 + s.norm()) || (t >= 1.0 && step.norm() < 1e-14) || d2 == 0.0 ||
          (prev - d2 <= 1e-30 * prev && move < 1e-12)) {
        converged = true;
        break;
      }
    }
    Cand best{u, d2, converged};
    // facets that stop the Gauss-Newton direction: minimise on them
    const VecX step = gn_step(f, y, J);
    for (Index j = 0; j < rs.A.rows(); ++j) {
      if (rs.A.row(j).dot(s) < rs.b(j) - 1e-12) continue;            // not tight
      if (!(rs.A.row(j).dot(step) > 1e-14 * (1.0 + step.norm()))) continue;  // the step goes inward
      const Face& fc = rs.facets[static_cast<std::size_t>(j)];
      FaceMap sub;
      sub.dim = fc.dim;
      sub.simplex = fc.simplex;
      sub.o = f.o + f.M * fc.o;
      sub.M = f.M * fc.M;
      VecX sigma = VecX::Zero(fc.dim);
      if (fc.dim > 0) sigma = fc.M.colPivHouseholderQr().solve(s - fc.o);
      Cand c = descend(sub, clamp_into(ref_shape(fc.dim, fc.simplex), sigma), 0);
      if (c.d2 < best.d2) best = c;
    }
    // the facet minimum may still lead back inside: one more descent from there
    if (reentries > 0 && best.d2 < d2 && f.dim > 0) {
      VecX sb = f.M.colPivHouseholderQr().solve(best.u - f.o);
      Cand c = descend(f, clamp_into(rs, sb), reentries - 1);
      if (c.d2 < best.d2) best = c;
    }
    return best;
  }

 private:
  const GeoView& g_;
  const VecX& x_;
};

MatX seeds(const RefShape& rs) {
  const int D = rs.D;
  const int m = D == 1 ? 8 : D == 2 ? 4 : 3;
  std::vector<VecX> pts;
  if (D == 1) {
    for (int i = 0; i <= m; ++i) pts.push_back(VecX::Constant(1, double(i) / m));
  } else if (D == 2) {
    for (int i = 0; i <= m; ++i)
      for (int j = 0; j <= m; ++j)
        if (!rs.simplex || i + j <= m) pts.push_back((VecX(2) << double(i) / m, double(j) / m).finished());
  } else {
    for (int i = 0; i <= m; ++i)
      for (int j = 0; j <= m; ++j)
        for (int k = 0; k <= m; ++k)
          if (!rs.simplex || i + j + k <= m)
            pts.push_back((VecX(3) << double(i) / m, double(j) / m, double(k) / m).finished());
  }
  pts.push_back(rs.centroid);
  MatX P(static_cast<Index>(pts.size()), D);
  for (std::size_t k = 0; k < pts.size(); ++k) P.row(static_cast<Index>(k)) = pts[k].transpose();
  return P;
}

}  // namespace

Projection closest_point(const GeoView& g, const VecX& x) {
  const RefShape& rs = ref_shape(g.shape);
  Projector pr(g, x);
  const MatX P = seeds(rs);
  const MatX Y = g.y_at(P);
  std::vector<std::pair<double, Index>> order;
  for (Index k = 0; k < P.rows(); ++k) order.emplace_back(pr.d2_of(x - Y.row(k).transpose()), k);
  std::sort(order.begin(), order.end());
  FaceMap whole;
  whole.dim = rs.D;
  whole.simplex = rs.simplex;
  whole.o = VecX::Zero(rs.D);
  whole.M = MatX::Identity(rs.D, rs.D);
  Cand best;
  const int starts = std::min<int>(2, static_cast<int>(order.size()));
  for (int k = 0; k < starts; ++k) {
    if (k > 0 && (P.row(order[static_cast<std::size_t>(k)].second) - P.row(order[0].second)).norm() < 1e-12) continue;
    Cand c = pr.descend(whole, P.row(order[static_cast<std::size_t>(k)].second).transpose(), 1);
    if (c.d2 < best.d2) best = c;
  }
  Projection out;
  out.u = clamp_into(rs, best.u);
  out.dist = std::sqrt(std::max(0.0, best.d2));
  out.location = location_of(rs, out.u);
  out.converged = best.converged;
  return out;
}

}  // namespace fe::detail::singular
