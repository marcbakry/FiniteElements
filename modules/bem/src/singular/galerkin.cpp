// galerkin.cpp -- double integrals over a pair of cells. Adapted from singint (M. Bakry, MIT licence).
//
// Touching pairs: both cells are reparametrised by a symmetry of their reference element so that the shared face
// (dimension k) is the canonical face {u' = 0}, with matching vertices. In relative coordinates z = (w' - w, u', v')
// (u = (w, u'), v = (w', v')) the singular set is z = 0; for fixed z the inner domain in w is a simplex or a box whose
// bounds are affine in z on each region where the same constraints are active. Each region is a polytope with the
// origin as a vertex: it is the union of the cones from the origin over its outer facets, cut into simplices and
// parallelotopes. Along the rays z = s g, a Gauss-Jacobi rule for s^(Zd - 1 - alpha) takes a power singularity, and a
// generalized Gauss rule exact for p(s) + q(s) log s takes a logarithm (lines in the plane). x - y comes from DF line
// integrals through the shared face, without cancellation, whose points the rule gives. The rules are placed on the
// cells once per configuration (the canonical rule, the two symmetries, the degree of the maps) and kept, with ids that
// name their points.
//
// The pairs that do not touch are integrated by the assembler (products of rules on the cells, subdivided when close):
// singint's rule for them, outer cells around the closest points with a polar point rule at each outer node, was
// measured at 27 s for a pair of nearly parallel cells, far too slow for the assembly of a boundary element matrix.
#include "internal.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <tuple>

namespace fe::detail::singular {
namespace {


// ----------------------------------------------------------------------------------------------
// Canonical reparametrisation of a touching pair
// ----------------------------------------------------------------------------------------------
struct Canon {
  int k = 0;
  const Symmetry* s1 = nullptr;
  const Symmetry* s2 = nullptr;
  Relation relation = Relation::common_vertex;
};

// vertices of the canonical face {u_k = ... = u_{D-1} = 0} of dimension k
std::vector<int> canonical_face(const RefShape& r, int k) {
  std::vector<int> out;
  for (int v = 0; v < r.nv; ++v) {
    bool on = true;
    for (int i = k; i < r.D; ++i)
      if (r.V(i, v) != 0.0) on = false;
    if (on) out.push_back(v);
  }
  return out;
}

int face_vertex_count(const RefShape& r, int k) { return r.simplex ? k + 1 : (1 << k); }

bool find_canonical(const RefShape& r1, const RefShape& r2, const Contact& c, Canon& out) {
  const auto& sym1 = symmetries(r1.D, r1.simplex);
  const auto& sym2 = symmetries(r2.D, r2.simplex);
  const int ns = static_cast<int>(c.shared_vertices.size());
  for (int k = std::min(r1.D, r2.D); k >= 0; --k) {
    if (face_vertex_count(r1, k) != ns || face_vertex_count(r2, k) != ns) continue;
    const std::vector<int> f1 = canonical_face(r1, k), f2 = canonical_face(r2, k);
    for (const Symmetry& a : sym1) {
      // every canonical face vertex of the test element must go to a shared vertex
      std::vector<int> partner(f1.size(), -1);
      bool ok = true;
      for (std::size_t i = 0; i < f1.size() && ok; ++i) {
        const int tv = a.perm[static_cast<std::size_t>(f1[i])];
        for (const auto& p : c.shared_vertices)
          if (p.first == tv) partner[i] = p.second;
        ok = partner[i] >= 0;
      }
      if (!ok) continue;
      for (const Symmetry& b : sym2) {
        bool match = true;
        for (std::size_t j = 0; j < f2.size() && match; ++j) {
          // the test's canonical vertex at the same face coordinates
          std::size_t i = 0;
          while (i < f1.size() && (r1.V.col(f1[i]).head(k) - r2.V.col(f2[j]).head(k)).norm() > 1e-12) ++i;
          match = i < f1.size() && b.perm[static_cast<std::size_t>(f2[j])] == partner[i];
        }
        if (match) {
          out.k = k;
          out.s1 = &a;
          out.s2 = &b;
          return true;
        }
      }
    }
  }
  return false;
}

// ----------------------------------------------------------------------------------------------
// Relative-coordinate configuration of (shape 1, shape 2, k): cells of the z-domain
// ----------------------------------------------------------------------------------------------
struct Affine {  // a0 + a . z
  double a0 = 0;
  VecX a;
  double at(const VecX& z) const { return a0 + a.dot(z); }
};

struct Cell {
  Piece piece;
  double det = 0;               // |det [g0, G]|
  bool inner_simplex = true;    // inner domain {w >= l, sum w <= M} or the box {l <= w <= U}
  std::vector<Affine> lower;    // l_m(z)
  std::vector<Affine> upper;    // U_m(z) (box) or the single M(z) (simplex)
};

struct Config {
  int k = 0, p = 0, q = 0, Zd = 0;
  std::vector<Cell> cells;
};

struct Group {                  // w-constraints with the same normal: n . w <= rho_i(z), active = min rho_i
  VecX normal;
  std::vector<Affine> rho;
};

// A cone piece that a wide angle sees from the origin: along it the integrand |A g|^-alpha has complex
// singularities close to the piece (at distance ~ dist / 2 for a piece of diameter 2 dist), and the
// angular Gauss rule converges slowly (a factor 6 per point on the hypotenuse of identical triangles).
// Bisect it, longest edge first, until diameter <= spread * distance of its affine hull: the pairs of
// sphere panels then gain a factor 13 per point. Only for pairs of lines and surfaces (dim E1 + dim E2
// <= 4): in 6 dimensions the pieces multiply (30 times the points of the unit-cube test at n_pair = 5)
// and the tetrahedra gain little (error 7e-6 -> 1e-6), the hexahedra nothing.
constexpr int kMaxRefinedDim = 4;

void refine_piece(const Piece& pc, double spread, std::vector<Piece>& out, int depth = 0) {
  const Index Zd = pc.g0.size(), m = pc.G.cols();
  if (m == 0 || depth > 12) {
    out.push_back(pc);
    return;
  }
  // distance from the origin to the affine hull g0 + span G
  const MatX Q = pc.G.householderQr().householderQ() * MatX::Identity(Zd, m);
  const double dist = (pc.g0 - Q * (Q.transpose() * pc.g0)).norm();
  if (pc.simplex) {
    std::vector<VecX> P{pc.g0};
    for (Index j = 0; j < m; ++j) P.push_back(pc.g0 + pc.G.col(j));
    double longest = 0;
    std::size_t a = 0, b = 1;
    for (std::size_t i = 0; i < P.size(); ++i)
      for (std::size_t j = i + 1; j < P.size(); ++j)
        if ((P[i] - P[j]).norm() > longest) longest = (P[i] - P[j]).norm(), a = i, b = j;
    if (longest <= spread * dist) {
      out.push_back(pc);
      return;
    }
    const VecX mid = 0.5 * (P[a] + P[b]);
    for (std::size_t drop : {a, b}) {
      std::vector<VecX> Q2 = P;
      Q2[drop] = mid;
      Piece c;
      c.simplex = true;
      c.g0 = Q2[0];
      c.G.resize(Zd, m);
      for (Index j = 0; j < m; ++j) c.G.col(j) = Q2[static_cast<std::size_t>(j) + 1] - Q2[0];
      refine_piece(c, spread, out, depth + 1);
    }
  } else {
    // parallelotope g0 + G t, t in [0,1]^m: its diameter is its longest diagonal
    Index jmax = 0;
    for (Index j = 1; j < m; ++j)
      if (pc.G.col(j).norm() > pc.G.col(jmax).norm()) jmax = j;
    double diam = 0;
    for (Index sgn = 0; sgn < (Index(1) << (m - 1)); ++sgn) {
      VecX d = pc.G.col(m - 1);
      for (Index j = 0; j + 1 < m; ++j) d += ((sgn >> j) & 1) ? VecX(-pc.G.col(j)) : VecX(pc.G.col(j));
      diam = std::max(diam, d.norm());
    }
    if (diam <= spread * dist) {
      out.push_back(pc);
      return;
    }
    Piece c = pc;
    c.G.col(jmax) *= 0.5;
    refine_piece(c, spread, out, depth + 1);
    c.g0 += c.G.col(jmax);
    refine_piece(c, spread, out, depth + 1);
  }
}

Config build_config(const RefShape& r1, const RefShape& r2, int k, double spread) {
  Config cf;
  cf.k = k;
  cf.p = r1.D - k;
  cf.q = r2.D - k;
  cf.Zd = k + cf.p + cf.q;
  const int Zd = cf.Zd, p = cf.p, q = cf.q;
  std::vector<VecX> pure_a;
  std::vector<double> pure_b;
  std::vector<Group> groups;
  auto add_w = [&](const VecX& nw, const Affine& rho) {
    for (auto& g : groups)
      if ((g.normal - nw).norm() < 1e-12) {
        g.rho.push_back(rho);
        return;
      }
    groups.push_back(Group{nw, {rho}});
  };
  for (Index j = 0; j < r1.A.rows(); ++j) {  // test: a_w . w + a_u . u' <= b
    const VecX aw = r1.A.row(j).head(k).transpose(), au = r1.A.row(j).tail(p).transpose();
    VecX row = VecX::Zero(Zd);
    row.segment(k, p) = au;
    if (aw.norm() == 0) {
      pure_a.push_back(row), pure_b.push_back(r1.b(j));
    } else {
      add_w(aw, Affine{r1.b(j), -row});
    }
  }
  for (Index j = 0; j < r2.A.rows(); ++j) {  // trial: a_w . (w + z_w) + a_v . v' <= b
    const VecX aw = r2.A.row(j).head(k).transpose(), av = r2.A.row(j).tail(q).transpose();
    VecX row = VecX::Zero(Zd);
    row.head(k) = aw;
    row.tail(q) = av;
    if (aw.norm() == 0) {
      pure_a.push_back(row), pure_b.push_back(r2.b(j));
    } else {
      add_w(aw, Affine{r2.b(j), -row});
    }
  }
  // which group bounds what
  std::vector<int> low(static_cast<std::size_t>(k), -1), up(static_cast<std::size_t>(k), -1);
  int sum = -1;
  for (std::size_t g = 0; g < groups.size(); ++g) {
    const VecX& n = groups[g].normal;
    int nz = 0, idx = -1;
    for (int m = 0; m < k; ++m)
      if (n(m) != 0) ++nz, idx = m;
    if (nz == 1 && n(idx) < 0) low[static_cast<std::size_t>(idx)] = static_cast<int>(g);
    else if (nz == 1 && n(idx) > 0) up[static_cast<std::size_t>(idx)] = static_cast<int>(g);
    else if (nz == k && (n - VecX::Ones(k)).norm() < 1e-12) sum = static_cast<int>(g);
    else throw std::logic_error("fe internal error: singular integration: unexpected inner constraint in a Galerkin configuration");
  }
  bool box = k > 0;
  for (int m = 0; m < k; ++m) {
    if (low[static_cast<std::size_t>(m)] < 0) throw std::logic_error("fe internal error: singular integration: inner domain without a lower bound");
    if (up[static_cast<std::size_t>(m)] < 0) box = false;
  }
  if (k > 0 && !box && sum < 0) throw std::logic_error("fe internal error: singular integration: inner domain is neither a simplex nor a box");
  // regions: one active constraint per group
  std::vector<int> active(groups.size(), 0);
  for (;;) {
    std::vector<VecX> A = pure_a;
    std::vector<double> b = pure_b;
    for (std::size_t g = 0; g < groups.size(); ++g) {
      const Affine& ra = groups[g].rho[static_cast<std::size_t>(active[g])];
      for (std::size_t i = 0; i < groups[g].rho.size(); ++i) {
        if (static_cast<int>(i) == active[g]) continue;
        const Affine& ri = groups[g].rho[i];
        A.push_back(ra.a - ri.a), b.push_back(ri.a0 - ra.a0);  // rho_a <= rho_i
      }
    }
    auto rho_of = [&](int g) { return groups[static_cast<std::size_t>(g)].rho[static_cast<std::size_t>(active[static_cast<std::size_t>(g)])]; };
    Cell proto;
    if (k > 0) {
      for (int m = 0; m < k; ++m) {  // l_m = -rho_low
        const Affine r = rho_of(low[static_cast<std::size_t>(m)]);
        proto.lower.push_back(Affine{-r.a0, -r.a});
      }
      if (box) {
        proto.inner_simplex = false;
        for (int m = 0; m < k; ++m) {
          const Affine r = rho_of(up[static_cast<std::size_t>(m)]);
          proto.upper.push_back(r);
          A.push_back(proto.lower[static_cast<std::size_t>(m)].a - r.a);  // l_m <= U_m
          b.push_back(r.a0 - proto.lower[static_cast<std::size_t>(m)].a0);
        }
      } else {
        proto.inner_simplex = true;
        const Affine r = rho_of(sum);
        proto.upper.push_back(r);
        VecX a = -r.a;
        double c = r.a0;
        for (int m = 0; m < k; ++m) a += proto.lower[static_cast<std::size_t>(m)].a, c -= proto.lower[static_cast<std::size_t>(m)].a0;
        A.push_back(a), b.push_back(c);  // sum l <= M
      }
    }
    Polytope P;
    P.A.resize(static_cast<Index>(A.size()), Zd);
    P.b.resize(static_cast<Index>(b.size()));
    for (std::size_t i = 0; i < A.size(); ++i) P.A.row(static_cast<Index>(i)) = A[i].transpose(), P.b(static_cast<Index>(i)) = b[i];
    if (enumerate_vertices(P)) {
      std::vector<Piece> pieces;
      for (const Piece& pc : outer_pieces(P)) {
        if (r1.D + r2.D <= kMaxRefinedDim && std::isfinite(spread))
          refine_piece(pc, spread, pieces);
        else
          pieces.push_back(pc);
      }
      for (const Piece& pc : pieces) {
        Cell c = proto;
        c.piece = pc;
        MatX Mg(Zd, Zd);
        Mg.col(0) = pc.g0;
        if (Zd > 1) Mg.rightCols(Zd - 1) = pc.G;
        c.det = std::abs(Mg.determinant());
        if (c.det > 1e-14) cf.cells.push_back(c);
      }
    }
    // next combination
    std::size_t g = 0;
    while (g < groups.size()) {
      if (++active[g] < static_cast<int>(groups[g].rho.size())) break;
      active[g] = 0;
      ++g;
    }
    if (g == groups.size()) break;
  }
  return cf;
}

const Config& config_of(const RefShape& r1, const RefShape& r2, int k, double spread) {
  static std::map<std::tuple<int, bool, int, bool, int, double>, std::unique_ptr<Config>> cache;
  static std::mutex mutex;
  const auto key = std::make_tuple(r1.D, r1.simplex, r2.D, r2.simplex, k, spread);
  std::lock_guard<std::mutex> lock(mutex);
  auto& slot = cache[key];
  if (!slot) slot = std::make_unique<Config>(build_config(r1, r2, k, spread));
  return *slot;
}

// Nodes in canonical coordinates for (configuration, n, alpha or log). Cached.
struct CanonRule {
  MatX u, v;  // canonical coordinates
  VecX w;
};

// The rule along the rays, on s in [0, 1], with the weights of s^(Zd - 1) times the kernel. One piece: Gauss-Jacobi for
// s^(Zd - 1 - alpha) (the kernel goes like s^-alpha) or a rule exact for p(s) + q(s) log s (a logarithm). A kernel that
// decays over a fraction of the cells gets `pieces` > 1 geometric pieces [0, 2^(1 - pieces)], ..., [1/2, 1]: the first
// one keeps the singular rule, scaled, and the others get Gauss-Legendre rules, so that the exponential is resolved
// on each piece at a cost that grows like the logarithm of the decay times the size of the cells.
struct RadialRule {
  std::vector<double> s, w;
};

RadialRule radial_rule(int n, double alpha, bool log, int Zd, int pieces) {
  RadialRule out;
  const double first = std::ldexp(1.0, 1 - pieces);
  const Rule1D& singular = log ? log01(n) : gauss01(n, 0.0, double(Zd) - 1.0 - alpha);
  for (int i = 0; i < singular.size(); ++i) {
    const double t = singular.x[static_cast<std::size_t>(i)], s = first * t;
    out.s.push_back(s);
    out.w.push_back(log ? first * singular.w[static_cast<std::size_t>(i)] * std::pow(s, double(Zd) - 1.0)
                        : std::pow(first, double(Zd) - alpha) * singular.w[static_cast<std::size_t>(i)] * std::pow(s, alpha));
  }
  const Rule1D& regular = gauss01(n);
  for (double lo = first; lo < 1.0; lo *= 2) {
    const double hi = 2 * lo;
    for (int i = 0; i < regular.size(); ++i) {
      const double s = lo + (hi - lo) * regular.x[static_cast<std::size_t>(i)];
      out.s.push_back(s);
      out.w.push_back((hi - lo) * regular.w[static_cast<std::size_t>(i)] * std::pow(s, double(Zd) - 1.0));
    }
  }
  return out;
}

// Shared pointers, so that clear_rule_cache can run while a rule is in use.
struct CanonCache {
  std::map<std::tuple<int, bool, int, bool, int, int, double, bool, double, int>, std::shared_ptr<const CanonRule>> rules;
  std::mutex mutex, build_mutex;
};

CanonCache& canon_cache() {
  static CanonCache cache;
  return cache;
}

std::shared_ptr<const CanonRule> canon_rule(const RefShape& r1, const RefShape& r2, int k, int n, double alpha,
                                            bool log, double spread, int pieces) {
  CanonCache& cache = canon_cache();
  const auto key = std::make_tuple(r1.D, r1.simplex, r2.D, r2.simplex, k, n, log ? 0.0 : alpha, log, spread, pieces);
  auto find = [&]() -> std::shared_ptr<const CanonRule> {
    std::lock_guard<std::mutex> lock(cache.mutex);
    auto it = cache.rules.find(key);
    return it != cache.rules.end() ? it->second : nullptr;
  };
  if (auto c = find()) return c;
  // One build at a time: threads that need the same rule wait for it instead of building copies
  // (a volume pair at the 1e-9 preset has 10 to 30 million nodes).
  std::lock_guard<std::mutex> build(cache.build_mutex);
  if (auto c = find()) return c;
  const Config& cf = config_of(r1, r2, k, spread);
  const int Zd = cf.Zd, p = cf.p, q = cf.q;
  // Along the rays: s^(Zd - 1) times the kernel, r^-alpha ~ s^-alpha or log r ~ log s.
  const RadialRule gs = radial_rule(n, alpha, log, Zd, pieces);
  std::vector<double> us, vs, ws;  // flat, one node after the other
  VecX w(k), u(k + p), v(k + q);
  for (const Cell& c : cf.cells) {
    const RuleND& rt = reference_rule(c.piece.simplex, Zd - 1, n);
    const RuleND& ri = reference_rule(c.inner_simplex, k, n);
    for (std::size_t i = 0; i < gs.s.size(); ++i) {
      const double s = gs.s[i];
      const double ws_ = gs.w[i] * c.det;
      for (Index j = 0; j < rt.x.rows(); ++j) {
        VecX g = c.piece.g0;
        if (Zd > 1) g += c.piece.G * rt.x.row(j).transpose();
        const VecX z = s * g;
        VecX l(k);
        for (int m = 0; m < k; ++m) l(m) = c.lower[static_cast<std::size_t>(m)].at(z);
        double jac = 1.0;
        VecX span(k);
        if (k > 0) {
          if (c.inner_simplex) {
            const double M = c.upper[0].at(z);
            const double len = std::max(0.0, M - l.sum());
            jac = std::pow(len, k);
            span.setConstant(len);
          } else {
            for (int m = 0; m < k; ++m) {
              span(m) = std::max(0.0, c.upper[static_cast<std::size_t>(m)].at(z) - l(m));
              jac *= span(m);
            }
          }
        }
        if (!(jac > 0)) continue;
        for (Index t = 0; t < ri.x.rows(); ++t) {
          for (int m = 0; m < k; ++m) w(m) = l(m) + span(m) * ri.x(t, m);
          u.head(k) = w;
          u.tail(p) = z.segment(k, p);
          v.head(k) = w + z.head(k);
          v.tail(q) = z.tail(q);
          const VecX uc = clamp_into(r1, u), vc = clamp_into(r2, v);
          us.insert(us.end(), uc.data(), uc.data() + uc.size());
          vs.insert(vs.end(), vc.data(), vc.data() + vc.size());
          ws.push_back(ws_ * rt.w(j) * ri.w(t) * jac);
        }
      }
    }
  }
  using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  const Index nodes = static_cast<Index>(ws.size());
  auto R = std::make_shared<CanonRule>();
  R->u = Eigen::Map<const RowMajor>(us.data(), nodes, r1.D);
  std::vector<double>().swap(us);  // free each flat copy as soon as it is converted
  R->v = Eigen::Map<const RowMajor>(vs.data(), nodes, r2.D);
  std::vector<double>().swap(vs);
  R->w = Eigen::Map<const VecX>(ws.data(), nodes);
  std::lock_guard<std::mutex> lock(cache.mutex);
  cache.rules[key] = R;
  return R;
}

// ----------------------------------------------------------------------------------------------
// The canonical rule placed on the two cells by their symmetries, in pieces of at most kPiece point pairs: small ones,
// whose buffers stay in the cache, and below the size from which the threads wait for each other in the allocator
// (kernel_piece in detail/assembly_impl.hpp)
// ----------------------------------------------------------------------------------------------
constexpr Index kPiece = 512;

// Moves every row of U into the closed reference element: clamp_into on a whole batch.
void clamp_rows(const RefShape& rs, MatX& U) {
  if (rs.simplex) {
    U = U.cwiseMax(0.0);
    for (Index i = 0; i < U.rows(); ++i) {
      const double sum = U.row(i).sum();
      if (sum > 1.0) U.row(i) /= sum;
    }
  } else {
    U = U.cwiseMax(0.0).cwiseMin(1.0);
  }
}

// Ids of the pieces: never given twice, so that the tables made under an id stay right after clear_rule_cache.
std::uint64_t next_id() {
  static std::atomic<std::uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

std::shared_ptr<const TouchingRule> place(const CanonRule& cr, const RefShape& r1, const RefShape& r2, const Canon& cn,
                                          int m) {
  const int k = cn.k;
  const Symmetry &s1 = *cn.s1, &s2 = *cn.s2;
  const Rule1D& gl = gauss01(m);
  auto rule = std::make_shared<TouchingRule>();
  rule->relation = cn.relation;
  const Index total = cr.w.size();
  for (Index b0 = 0; b0 < total; b0 += kPiece) {
    const Index nq = std::min(kPiece, total - b0);
    TouchingPiece P;
    P.u_id = next_id();
    P.v_id = next_id();
    P.p1_id = next_id();
    P.p2_id = next_id();
    P.u = (cr.u.middleRows(b0, nq) * s1.S.transpose()).rowwise() + s1.t.transpose();
    P.v = (cr.v.middleRows(b0, nq) * s2.S.transpose()).rowwise() + s2.t.transpose();
    clamp_rows(r1, P.u);
    clamp_rows(r2, P.v);
    P.w = cr.w.segment(b0, nq);
    // The nodes close to the singular set (|z| < 0.25), and their decomposition through the shared face: in canonical
    // coordinates, u = (w, u') and v = (w + z_w, v') with the shared face at u' = v' = 0, so b = (w, 0).
    for (Index i = 0; i < nq; ++i) {
      const Index c = b0 + i;
      const double zn = std::sqrt((cr.v.row(c).head(k) - cr.u.row(c).head(k)).squaredNorm() +
                                  cr.u.row(c).tail(r1.D - k).squaredNorm() + cr.v.row(c).tail(r2.D - k).squaredNorm());
      if (zn < 0.25) P.close.push_back(i);
    }
    const Index c = static_cast<Index>(P.close.size());
    MatX B1 = MatX::Zero(c, r1.D), B2 = MatX::Zero(c, r2.D), O1 = MatX::Zero(c, r1.D), O2(c, r2.D);
    for (Index j = 0; j < c; ++j) {
      const Index i = b0 + P.close[static_cast<std::size_t>(j)];
      B1.row(j).head(k) = cr.u.row(i).head(k);
      B2.row(j).head(k) = cr.u.row(i).head(k);
      O1.row(j).tail(r1.D - k) = cr.u.row(i).tail(r1.D - k);
      O2.row(j) = cr.v.row(i);
      O2.row(j).head(k) -= B1.row(j).head(k);
    }
    B1 = (B1 * s1.S.transpose()).rowwise() + s1.t.transpose();
    B2 = (B2 * s2.S.transpose()).rowwise() + s2.t.transpose();
    P.o1 = O1 * s1.S.transpose();
    P.o2 = O2 * s2.S.transpose();
    P.p1.resize(m * c, r1.D);
    P.p2.resize(m * c, r2.D);
    for (Index j = 0; j < c; ++j)
      for (int t = 0; t < m; ++t) {
        P.p1.row(m * j + t) = B1.row(j) + gl.x[static_cast<std::size_t>(t)] * P.o1.row(j);
        P.p2.row(m * j + t) = B2.row(j) + gl.x[static_cast<std::size_t>(t)] * P.o2.row(j);
      }
    clamp_rows(r1, P.p1);
    clamp_rows(r2, P.p2);
    P.s = Eigen::Map<const VecX>(gl.w.data(), m);
    rule->pieces.push_back(std::move(P));
  }
  return rule;
}

// The placed rules, per configuration: the canonical rule, the two symmetries and the points along the segments.
struct PlacedCache {
  using Key = std::tuple<int, bool, int, bool, int, int, double, bool, double, const Symmetry*, const Symmetry*, int, int>;
  std::map<Key, std::shared_ptr<const TouchingRule>> rules;
  std::shared_mutex mutex;
};

PlacedCache& placed_cache() {
  static PlacedCache cache;
  return cache;
}

}  // namespace

std::shared_ptr<const TouchingRule> touching_rule(const GeoView& g1, const GeoView& g2, const Contact& contact,
                                                  const Settings& s) {
  const Shape S1 = g1.shape, S2 = g2.shape;
  if (!contact.same_element && contact.shared_vertices.empty())
    throw std::invalid_argument("fe: singular integration: the pair rules are for touching cells");
  Canon cn;
  const RefShape& r1 = ref_shape(g1.shape);
  const RefShape& r2 = ref_shape(g2.shape);
  if (contact.same_element) {
    if (S1 != S2) throw std::invalid_argument("fe: singular integration: the same cell with two shapes");
    cn.k = r1.D;
    cn.s1 = &symmetries(r1.D, r1.simplex)[0];  // the identity comes first
    cn.s2 = cn.s1;
  } else if (!find_canonical(r1, r2, contact, cn)) {
    throw std::invalid_argument("fe: singular integration: the shared vertices are not a common face, edge or vertex of both cells");
  }
  cn.relation = (cn.k == r1.D && cn.k == r2.D && S1 == S2) ? Relation::identical
                : cn.k == 2                                 ? Relation::common_face
                : cn.k == 1                                 ? Relation::common_edge
                                                            : Relation::common_vertex;
  const int Zd = r1.D + r2.D - cn.k;
  // Between identical cells, a strong singularity (alpha = Zd) is a principal value, whose leading term cancels between
  // opposite rays: the rule is that of the next order.
  const double alpha = std::min(s.alpha, double(Zd) - 1.0);
  int n = s.n_pair[cn.relation == Relation::identical ? 0 : cn.relation == Relation::common_vertex ? 2 : 1];
  const double h = std::max(g1.size(), g2.size());

  // The integrand DF o along the segments from the shared face has degree order - 1: ceil(order / 2) Gauss points.
  const int m = std::max(1, (std::max(g1.order, g2.order) + 1) / 2);
  // A kernel that decays like exp(-r / ell) with ell below the size: radial pieces down to ell / h (radial_rule).
  const double decay = std::isfinite(s.ell) ? h / s.ell : 0;
  const int pieces = decay > 1 ? 1 + std::min(60, static_cast<int>(std::ceil(std::log2(decay)))) : 1;
  PlacedCache& cache = placed_cache();
  const PlacedCache::Key key(r1.D, r1.simplex, r2.D, r2.simplex, cn.k, n, s.log ? 0.0 : alpha, s.log, s.spread,
                             cn.s1, cn.s2, m, pieces);
  {
    std::shared_lock<std::shared_mutex> lock(cache.mutex);
    const auto found = cache.rules.find(key);
    if (found != cache.rules.end()) return found->second;
  }
  const std::shared_ptr<const CanonRule> canon = canon_rule(r1, r2, cn.k, n, alpha, s.log, s.spread, pieces);
  std::shared_ptr<const TouchingRule> rule = place(*canon, r1, r2, cn, m);
  std::unique_lock<std::shared_mutex> lock(cache.mutex);
  return cache.rules.emplace(key, std::move(rule)).first->second;  // the first one if another thread was faster
}

void clear_rule_cache() {
  {
    CanonCache& cache = canon_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    cache.rules.clear();
  }
  PlacedCache& cache = placed_cache();
  std::unique_lock<std::shared_mutex> lock(cache.mutex);
  cache.rules.clear();
}

}  // namespace fe::detail::singular
