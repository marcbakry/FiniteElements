// polytope.cpp -- small convex polytopes in dimension <= 6, for the relative-coordinate rules of
// Galerkin pairs: vertex enumeration from the H-representation, the facets that do not contain the
// origin, and their decomposition into simplices and parallelotopes (pulling triangulation).
#include "internal.hpp"

#include <algorithm>
#include <iterator>
#include <set>

namespace fe::detail::singular {
namespace {

void combinations(int m, int d, std::vector<int>& cur, int start, const std::function<void(const std::vector<int>&)>& f) {
  if (static_cast<int>(cur.size()) == d) {
    f(cur);
    return;
  }
  for (int j = start; j < m; ++j) {
    cur.push_back(j);
    combinations(m, d, cur, j + 1, f);
    cur.pop_back();
  }
}

int affine_dim(const std::vector<VecX>& pts) {
  if (pts.size() <= 1) return 0;
  MatX M(pts[0].size(), static_cast<Index>(pts.size()) - 1);
  for (std::size_t i = 1; i < pts.size(); ++i) M.col(static_cast<Index>(i) - 1) = pts[i] - pts[0];
  Eigen::FullPivLU<MatX> lu(M);
  lu.setThreshold(1e-10);
  return static_cast<int>(lu.rank());
}

// constraints tight at every vertex of the set
std::vector<int> common_tight(const Polytope& P, const std::vector<int>& vs) {
  std::vector<int> c = P.tight[static_cast<std::size_t>(vs[0])];
  for (std::size_t i = 1; i < vs.size(); ++i) {
    std::vector<int> t;
    const auto& ti = P.tight[static_cast<std::size_t>(vs[i])];
    std::set_intersection(c.begin(), c.end(), ti.begin(), ti.end(), std::back_inserter(t));
    c = t;
  }
  return c;
}

std::vector<VecX> points_of(const Polytope& P, const std::vector<int>& vs) {
  std::vector<VecX> p;
  for (int v : vs) p.push_back(P.vertices[static_cast<std::size_t>(v)]);
  return p;
}

// Is the face (vertex set vs, dimension k) a parallelotope? If so, its corner and edge vectors.
bool parallelotope(const Polytope& P, const std::vector<int>& vs, int k, VecX& g0, MatX& G) {
  if (k < 1 || static_cast<int>(vs.size()) != (1 << k)) return false;
  const VecX v0 = P.vertices[static_cast<std::size_t>(vs[0])];
  // neighbours of v0 along edges of the face: pairs whose common tight set has dimension k - 1 less
  std::vector<VecX> edges;
  for (std::size_t i = 1; i < vs.size(); ++i) {
    const std::vector<int> pair{vs[0], vs[i]};
    const std::vector<int> ct = common_tight(P, pair);
    // the segment is an edge iff the constraints tight at both cut out a 1-dimensional set
    MatX A(static_cast<Index>(ct.size()), P.A.cols());
    for (std::size_t r = 0; r < ct.size(); ++r) A.row(static_cast<Index>(r)) = P.A.row(ct[r]);
    Eigen::FullPivLU<MatX> lu(A);
    lu.setThreshold(1e-10);
    if (ct.empty() || P.A.cols() - lu.rank() == 1) edges.push_back(P.vertices[static_cast<std::size_t>(vs[i])] - v0);
  }
  if (static_cast<int>(edges.size()) != k) return false;
  // every corner v0 + sum of a subset of the edges must be a vertex of the face
  for (int mask = 0; mask < (1 << k); ++mask) {
    VecX p = v0;
    for (int j = 0; j < k; ++j)
      if (mask & (1 << j)) p += edges[static_cast<std::size_t>(j)];
    bool found = false;
    for (int v : vs)
      if ((P.vertices[static_cast<std::size_t>(v)] - p).norm() < 1e-9 * (1.0 + p.norm())) found = true;
    if (!found) return false;
  }
  g0 = v0;
  G.resize(v0.size(), k);
  for (int j = 0; j < k; ++j) G.col(j) = edges[static_cast<std::size_t>(j)];
  return true;
}

// Pulling triangulation of the face (vertex set vs, dimension k); each simplex as vertex lists.
void pull(const Polytope& P, const std::vector<int>& vs, int k, std::vector<std::vector<int>>& out) {
  if (static_cast<int>(vs.size()) == k + 1) {
    out.push_back(vs);
    return;
  }
  const int apex = vs[0];
  const std::vector<int> face_tight = common_tight(P, vs);
  std::set<std::vector<int>> seen;
  for (Index c = 0; c < P.A.rows(); ++c) {
    if (std::find(face_tight.begin(), face_tight.end(), static_cast<int>(c)) != face_tight.end()) continue;
    std::vector<int> sub;
    for (int v : vs) {
      const auto& t = P.tight[static_cast<std::size_t>(v)];
      if (std::binary_search(t.begin(), t.end(), static_cast<int>(c))) sub.push_back(v);
    }
    if (sub.empty() || std::find(sub.begin(), sub.end(), apex) != sub.end()) continue;
    if (affine_dim(points_of(P, sub)) != k - 1 || !seen.insert(sub).second) continue;
    std::vector<std::vector<int>> part;
    pull(P, sub, k - 1, part);
    for (auto& s : part) {
      s.insert(s.begin(), apex);
      out.push_back(s);
    }
  }
}

}  // namespace

bool enumerate_vertices(Polytope& P, double tol) {
  const int d = static_cast<int>(P.A.cols());
  const int m = static_cast<int>(P.A.rows());
  P.vertices.clear();
  P.tight.clear();
  if (m < d) return false;
  std::vector<int> cur;
  combinations(m, d, cur, 0, [&](const std::vector<int>& S) {
    MatX As(d, d);
    VecX bs(d);
    for (int i = 0; i < d; ++i) As.row(i) = P.A.row(S[static_cast<std::size_t>(i)]), bs(i) = P.b(S[static_cast<std::size_t>(i)]);
    Eigen::FullPivLU<MatX> lu(As);
    if (lu.rank() < d) return;
    const VecX z = lu.solve(bs);
    const double scale = 1.0 + z.cwiseAbs().maxCoeff();
    for (int j = 0; j < m; ++j)
      if (P.A.row(j).dot(z) > P.b(j) + tol * scale) return;
    for (const auto& v : P.vertices)
      if ((v - z).norm() < 1e-9 * scale) return;
    P.vertices.push_back(z);
  });
  for (const auto& z : P.vertices) {
    std::vector<int> t;
    const double scale = 1.0 + z.cwiseAbs().maxCoeff();
    for (int j = 0; j < m; ++j)
      if (std::abs(P.A.row(j).dot(z) - P.b(j)) <= 1e-9 * scale) t.push_back(j);
    P.tight.push_back(t);
  }
  return !P.vertices.empty() && affine_dim(P.vertices) == d;
}

std::vector<Piece> outer_pieces(const Polytope& P, double tol) {
  const int d = static_cast<int>(P.A.cols());
  std::vector<Piece> out;
  std::set<std::vector<int>> seen;
  for (Index c = 0; c < P.A.rows(); ++c) {
    if (std::abs(P.b(c)) <= tol) continue;  // through the origin
    std::vector<int> vs;
    for (std::size_t v = 0; v < P.vertices.size(); ++v) {
      const auto& t = P.tight[v];
      if (std::binary_search(t.begin(), t.end(), static_cast<int>(c))) vs.push_back(static_cast<int>(v));
    }
    if (vs.empty() || affine_dim(points_of(P, vs)) != d - 1 || !seen.insert(vs).second) continue;
    // a facet containing the origin (a vertex at 0) is not an outer facet
    bool has_origin = false;
    for (int v : vs)
      if (P.vertices[static_cast<std::size_t>(v)].norm() < 1e-12) has_origin = true;
    if (has_origin) continue;
    Piece pc;
    if (static_cast<int>(vs.size()) == d) {  // a simplex
      pc.simplex = true;
      pc.g0 = P.vertices[static_cast<std::size_t>(vs[0])];
      pc.G.resize(d, d - 1);
      for (int j = 1; j < d; ++j) pc.G.col(j - 1) = P.vertices[static_cast<std::size_t>(vs[static_cast<std::size_t>(j)])] - pc.g0;
      out.push_back(pc);
      continue;
    }
    if (parallelotope(P, vs, d - 1, pc.g0, pc.G)) {
      pc.simplex = false;
      out.push_back(pc);
      continue;
    }
    std::vector<std::vector<int>> simplices;
    pull(P, vs, d - 1, simplices);
    for (const auto& s : simplices) {
      Piece q;
      q.simplex = true;
      q.g0 = P.vertices[static_cast<std::size_t>(s[0])];
      q.G.resize(d, d - 1);
      for (int j = 1; j < d; ++j) q.G.col(j - 1) = P.vertices[static_cast<std::size_t>(s[static_cast<std::size_t>(j)])] - q.g0;
      out.push_back(q);
    }
  }
  return out;
}

}  // namespace fe::detail::singular
