// polar.cpp -- radial rules on a ray and the polar rule over a polygon (laplace_integration_final.md
// step 4; helmholtz_complex_wavenumber.md for the truncation radius and the oscillation pieces).
#include "internal.hpp"

#include <algorithm>
#include <cmath>

namespace fe::detail::singular {
namespace {

void gauss_piece(const Rule1D& g, double a, double b, std::vector<double>& t, std::vector<double>& w) {
  for (int j = 0; j < g.size(); ++j) {
    t.push_back(a + (b - a) * g.x[static_cast<std::size_t>(j)]);
    w.push_back((b - a) * g.w[static_cast<std::size_t>(j)]);
  }
}

// [a, b] cut into equal pieces no longer than len
int pieces(double a, double b, double len) {
  if (!(std::isfinite(len)) || len <= 0) return 1;
  return std::max(1, static_cast<int>(std::ceil((b - a) / len - 1e-9)));
}

// [r0, R] in geometric pieces of ratio <= sigma, each cut into pieces no longer than len, with the
// Gauss rule g on each; weights carry rho^pow
void geometric_pieces(double r0, double R, double sigma, double len, const Rule1D& g, int pow,
                      std::vector<double>& rho, std::vector<double>& w) {
  std::vector<double> t, wt;
  const int K = std::max(1, static_cast<int>(std::ceil(std::log(R / r0) / std::log(sigma) - 1e-12)));
  for (int k = 0; k < K; ++k) {
    const double a = r0 * std::pow(R / r0, double(k) / K), b = (k + 1 == K) ? R : r0 * std::pow(R / r0, double(k + 1) / K);
    const int P = pieces(a, b, len);
    for (int i = 0; i < P; ++i) {
      t.clear(), wt.clear();
      gauss_piece(g, a + (b - a) * i / P, a + (b - a) * (i + 1) / P, t, wt);
      for (std::size_t j = 0; j < t.size(); ++j) {
        rho.push_back(t[j]);
        w.push_back(wt[j] * std::pow(t[j], pow));
      }
    }
  }
}

}  // namespace

void Radial::nodes(double R, std::vector<double>& rho, std::vector<double>& w) const {
  rho.clear();
  w.clear();
  if (!(R > 0)) return;
  const Rule1D& gl = gauss01(n);
  std::vector<double> t, wt;
  if (self && log) {
    // first piece: the generalized Gauss rule for p(rho) + q(rho) log rho with 2n nodes (p and q to
    // the degree 2n - 1 of the Gauss-Jacobi piece), exact on [0, R1] too since log(R1 t) = log R1 +
    // log t; then geometric pieces, for integrands that vary on the scale of the distance beyond it
    const double R1 = std::min(R, std::min(first, p_len));
    const Rule1D& gq = log01(2 * n);
    for (int j = 0; j < gq.size(); ++j) {
      const double r = R1 * gq.x[static_cast<std::size_t>(j)];
      rho.push_back(r);
      w.push_back(R1 * gq.w[static_cast<std::size_t>(j)] * std::pow(r, pow));
    }
    if (R > R1 * (1 + 1e-14)) geometric_pieces(R1, R, sigma, p_len, gl, pow, rho, w);
    return;
  }
  if (self) {
    // first piece: Gauss-Jacobi for rho^(pow - alpha), the weight carries rho^alpha back
    const double R1 = std::min(R, p_len);
    const Rule1D& gj = gauss01(n, 0.0, double(pow) - alpha);
    const double scale = std::pow(R1, double(pow) + 1.0);
    for (int j = 0; j < gj.size(); ++j) {
      const double tj = gj.x[static_cast<std::size_t>(j)];
      rho.push_back(R1 * tj);
      w.push_back(scale * gj.w[static_cast<std::size_t>(j)] * std::pow(tj, alpha));
    }
    if (R > R1 * (1 + 1e-14)) {
      const int K = pieces(R1, R, p_len);
      for (int k = 0; k < K; ++k) {
        const double a = R1 + (R - R1) * k / K, b = R1 + (R - R1) * (k + 1) / K;
        t.clear(), wt.clear();
        gauss_piece(gl, a, b, t, wt);
        for (std::size_t j = 0; j < t.size(); ++j) {
          rho.push_back(t[j]);
          w.push_back(wt[j] * std::pow(t[j], pow));
        }
      }
    }
    return;
  }
  // near: sinh piece rho = delta sinh(s) on [0, r0], then geometric pieces of ratio <= sigma
  const double dl = std::max(delta, 1e-300);
  const double r0 = std::min(R, dl);
  const int K0 = pieces(0.0, r0, p_len);
  for (int k = 0; k < K0; ++k) {
    const double a = std::asinh(r0 * k / K0 / dl), b = std::asinh(r0 * (k + 1) / K0 / dl);
    t.clear(), wt.clear();
    gauss_piece(gl, a, b, t, wt);
    for (std::size_t j = 0; j < t.size(); ++j) {
      const double r = dl * std::sinh(t[j]);
      rho.push_back(r);
      w.push_back(wt[j] * dl * std::cosh(t[j]) * std::pow(r, pow));
    }
  }
  if (R > r0 * (1 + 1e-12)) geometric_pieces(r0, R, sigma, p_len, gl, pow, rho, w);
}

void polar2d(const std::vector<Eigen::Vector2d>& poly, const Angular& ang, const Radial& rad,
             std::vector<Eigen::Vector2d>& pts, std::vector<double>& w) {
  const Rule1D& gu = gauss01(ang.n_u);
  const std::size_t nv = poly.size();
  std::vector<double> rho, wr, t, wt;
  const bool truncate = std::isfinite(ang.rho_max);
  for (std::size_t k = 0; k < nv; ++k) {
    const Eigen::Vector2d A = poly[k], Bv = poly[(k + 1) % nv];
    const Eigen::Vector2d e = Bv - A;
    const double le = e.norm();
    if (!(le > 0)) continue;
    const Eigen::Vector2d th = e / le;
    const double d = A.x() * th.y() - A.y() * th.x();  // distance from the centre to the edge line
    if (d <= 1e-14 * le) continue;                       // the centre lies on this edge
    const double lm = A.dot(th), lp = Bv.dot(th);
    const Eigen::Vector2d nf = (A - lm * th) / d;        // unit vector from the centre to the foot
    const double vm = std::asinh(lm / d), vp = std::asinh(lp / d);
    std::vector<double> br{vm, vp};
    auto add = [&](double v) {
      if (v > vm + 1e-14 && v < vp - 1e-14) br.push_back(v);
    };
    if (ang.cut_at_foot) add(0.0);
    double vc = kInf;  // rays with |v| > vc are truncated at rho_max
    if (truncate) {
      vc = ang.rho_max > d ? std::acosh(ang.rho_max / d) : 0.0;
      add(-vc), add(vc);
    }
    if (std::isfinite(ang.p_len) && ang.p_len > 0) {  // the ray length grows by p_len between cuts
      const double vmax = std::max(std::abs(vm), std::abs(vp));
      const double Rmax = std::min(d * std::cosh(vmax), truncate ? ang.rho_max : kInf);
      const int J = static_cast<int>(std::min(1e5, std::floor((Rmax - d) / ang.p_len)));
      for (int j = 1; j <= J; ++j) {
        const double v = std::acosh(1.0 + j * ang.p_len / d);
        add(-v), add(v);
      }
    }
    std::sort(br.begin(), br.end());
    for (std::size_t i = 0; i + 1 < br.size(); ++i) {
      const double a = br[i], b = br[i + 1];
      if (!(b - a > 1e-15)) continue;
      const double mid = 0.5 * (a + b);
      if (truncate && std::abs(mid) > vc) {
        // truncated rays: integrate in the polar angle phi = atan(sinh v), dphi = dv / cosh v
        const double pa = std::atan(std::sinh(a)), pb = std::atan(std::sinh(b));
        const int P = pieces(pa, pb, 0.5);
        for (int p = 0; p < P; ++p) {
          t.clear(), wt.clear();
          gauss_piece(gu, pa + (pb - pa) * p / P, pa + (pb - pa) * (p + 1) / P, t, wt);
          for (std::size_t j = 0; j < t.size(); ++j) {
            const Eigen::Vector2d eh = std::cos(t[j]) * nf + std::sin(t[j]) * th;
            rad.nodes(ang.rho_max, rho, wr);
            for (std::size_t m = 0; m < rho.size(); ++m) {
              pts.push_back(rho[m] * eh);
              w.push_back(wt[j] * wr[m]);
            }
          }
        }
      } else {
        const int P = pieces(a, b, ang.l_u);
        for (int p = 0; p < P; ++p) {
          t.clear(), wt.clear();
          gauss_piece(gu, a + (b - a) * p / P, a + (b - a) * (p + 1) / P, t, wt);
          for (std::size_t j = 0; j < t.size(); ++j) {
            const double ch = std::cosh(t[j]);
            const Eigen::Vector2d eh = (nf + std::sinh(t[j]) * th) / ch;
            const double R = std::min(d * ch, ang.rho_max);
            rad.nodes(R, rho, wr);
            for (std::size_t m = 0; m < rho.size(); ++m) {
              pts.push_back(rho[m] * eh);
              w.push_back(wt[j] / ch * wr[m]);
            }
          }
        }
      }
    }
  }
}

}  // namespace fe::detail::singular
