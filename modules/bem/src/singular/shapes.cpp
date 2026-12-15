// shapes.cpp -- reference elements of dimension 0 to 3: vertices, H-representation, facets with an
// affine parametrisation, edges and affine symmetries.
#include "internal.hpp"

#include <algorithm>
#include <memory>
#include <numeric>

namespace fe::detail::singular {
namespace {

RefShape build(int D, bool simplex) {
  RefShape r;
  r.D = D;
  r.simplex = simplex || D <= 1;
  if (D == 0) {
    r.nv = 1;
    r.V = MatX::Zero(0, 1);
    r.A = MatX::Zero(0, 0);
    r.b = VecX::Zero(0);
    r.centroid = VecX::Zero(0);
    return r;
  }
  if (r.simplex) {
    r.nv = D + 1;
    r.V = MatX::Zero(D, D + 1);
    for (int i = 0; i < D; ++i) r.V(i, i + 1) = 1.0;
    r.A = MatX::Zero(D + 1, D);
    r.b = VecX::Zero(D + 1);
    for (int i = 0; i < D; ++i) r.A(i, i) = -1.0;  // -u_i <= 0
    r.A.row(D).setOnes();                           // sum u <= 1
    r.b(D) = 1.0;
  } else {
    r.nv = 1 << D;
    r.V = MatX::Zero(D, r.nv);
    // singint's order: square 0 (0,0) 1 (1,0) 2 (1,1) 3 (0,1); cube: the square at z = 0, then z = 1
    const int sq[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int v = 0; v < r.nv; ++v) {
      const int s = v % 4;
      r.V(0, v) = sq[s][0];
      r.V(1, v) = sq[s][1];
      if (D == 3) r.V(2, v) = v / 4;
    }
    r.A = MatX::Zero(2 * D, D);
    r.b = VecX::Zero(2 * D);
    for (int i = 0; i < D; ++i) {
      r.A(2 * i, i) = -1.0;  // -u_i <= 0
      r.A(2 * i + 1, i) = 1.0;
      r.b(2 * i + 1) = 1.0;  // u_i <= 1
    }
  }
  r.centroid = r.V.rowwise().mean();
  // facets: vertices tight on each row
  for (Index j = 0; j < r.A.rows(); ++j) {
    Face f;
    f.dim = D - 1;
    f.simplex = r.simplex;
    std::vector<int> vs;
    for (int v = 0; v < r.nv; ++v)
      if (std::abs(r.A.row(j).dot(r.V.col(v)) - r.b(j)) < 1e-12) vs.push_back(v);
    // order: first vertex, then its neighbours along the facet's edges (boxes), cyclic for 2D faces
    if (f.dim == 2 && !r.simplex) {  // a square face: cyclic order
      std::vector<int> cyc{vs[0]};
      std::vector<bool> used(vs.size(), false);
      used[0] = true;
      for (int s = 1; s < 4; ++s) {
        for (std::size_t k = 0; k < vs.size(); ++k)
          if (!used[k] && (r.V.col(vs[k]) - r.V.col(cyc.back())).norm() < 1.0 + 1e-12) {
            cyc.push_back(vs[k]);
            used[k] = true;
            break;
          }
      }
      vs = cyc;
    }
    f.vertices = vs;
    f.o = r.V.col(vs[0]);
    f.M = MatX::Zero(D, f.dim);
    if (r.simplex) {
      for (int k = 1; k <= f.dim; ++k) f.M.col(k - 1) = r.V.col(vs[static_cast<std::size_t>(k)]) - f.o;
    } else if (f.dim == 1) {
      f.M.col(0) = r.V.col(vs[1]) - f.o;
    } else if (f.dim == 2) {  // cyclic a b c d: s1 along a->b, s2 along a->d
      f.M.col(0) = r.V.col(vs[1]) - f.o;
      f.M.col(1) = r.V.col(vs[3]) - f.o;
    }
    r.facets.push_back(f);
  }
  for (int a = 0; a < r.nv; ++a)
    for (int c = a + 1; c < r.nv; ++c)
      if (r.simplex || (r.V.col(a) - r.V.col(c)).norm() < 1.0 + 1e-12) r.edges.push_back({a, c});
  return r;
}

std::vector<Symmetry> build_symmetries(const RefShape& r) {
  std::vector<Symmetry> out;
  const int D = r.D;
  if (D == 0) {
    Symmetry s;
    s.S = MatX::Zero(0, 0);
    s.t = VecX::Zero(0);
    s.perm = {0};
    out.push_back(s);
    return out;
  }
  if (r.simplex) {
    std::vector<int> p(static_cast<std::size_t>(D + 1));
    std::iota(p.begin(), p.end(), 0);
    do {
      Symmetry s;
      s.t = r.V.col(p[0]);
      s.S = MatX(D, D);
      for (int i = 1; i <= D; ++i) s.S.col(i - 1) = r.V.col(p[static_cast<std::size_t>(i)]) - s.t;
      s.perm = p;
      out.push_back(s);
    } while (std::next_permutation(p.begin(), p.end()));
  } else {
    std::vector<int> p(static_cast<std::size_t>(D));
    std::iota(p.begin(), p.end(), 0);
    do {
      for (int signs = 0; signs < (1 << D); ++signs) {
        Symmetry s;
        s.S = MatX::Zero(D, D);
        s.t = VecX::Zero(D);
        for (int i = 0; i < D; ++i) {  // sigma(u)_i = u_p(i) or 1 - u_p(i)
          if (signs & (1 << i)) {
            s.S(i, p[static_cast<std::size_t>(i)]) = -1.0;
            s.t(i) = 1.0;
          } else {
            s.S(i, p[static_cast<std::size_t>(i)]) = 1.0;
          }
        }
        s.perm.resize(static_cast<std::size_t>(r.nv));
        for (int v = 0; v < r.nv; ++v) {
          const VecX img = s.S * r.V.col(v) + s.t;
          for (int w = 0; w < r.nv; ++w)
            if ((img - r.V.col(w)).norm() < 1e-12) s.perm[static_cast<std::size_t>(v)] = w;
        }
        out.push_back(s);
      }
    } while (std::next_permutation(p.begin(), p.end()));
  }
  return out;
}

}  // namespace

const RefShape& ref_shape(int dim, bool simplex) {
  static const RefShape shapes[7] = {build(0, true), build(1, true), build(2, true), build(2, false),
                                     build(3, true), build(3, false), build(1, true)};
  switch (dim) {
    case 0: return shapes[0];
    case 1: return shapes[1];
    case 2: return simplex ? shapes[2] : shapes[3];
    case 3: return simplex ? shapes[4] : shapes[5];
    default: throw std::invalid_argument("fe: singular integration: reference elements have dimension 0 to 3");
  }
}

const std::vector<Symmetry>& symmetries(int dim, bool simplex) {
  static const std::vector<Symmetry> sym[6] = {
      build_symmetries(ref_shape(0, true)),  build_symmetries(ref_shape(1, true)),
      build_symmetries(ref_shape(2, true)),  build_symmetries(ref_shape(2, false)),
      build_symmetries(ref_shape(3, true)),  build_symmetries(ref_shape(3, false))};
  switch (dim) {
    case 0: return sym[0];
    case 1: return sym[1];
    case 2: return simplex ? sym[2] : sym[3];
    default: return simplex ? sym[4] : sym[5];
  }
}

int tight_count(const RefShape& rs, const VecX& u, double tol) {
  int c = 0;
  for (Index j = 0; j < rs.A.rows(); ++j)
    if (rs.A.row(j).dot(u) >= rs.b(j) - tol) ++c;
  return c;
}

VecX clamp_into(const RefShape& rs, const VecX& u) {
  VecX v = u;
  if (rs.D == 0) return v;
  if (rs.simplex) {
    for (Index i = 0; i < v.size(); ++i) v(i) = std::max(v(i), 0.0);
    const double s = v.sum();
    if (s > 1.0) v /= s;
  } else {
    for (Index i = 0; i < v.size(); ++i) v(i) = std::min(std::max(v(i), 0.0), 1.0);
  }
  return v;
}

double max_step(const RefShape& rs, const VecX& u, const VecX& du) {
  double t = 1.0;
  for (Index j = 0; j < rs.A.rows(); ++j) {
    const double a = rs.A.row(j).dot(du);
    if (a > 0) t = std::min(t, std::max(0.0, (rs.b(j) - rs.A.row(j).dot(u)) / a));
  }
  return t;
}

Location location_of(const RefShape& rs, const VecX& u, double tol) {
  const int c = tight_count(rs, u, tol);
  const int face_dim = rs.D - c;  // simplices and boxes are simple polytopes
  if (c == 0) return Location::interior;
  if (face_dim <= 0) return Location::vertex;
  if (face_dim == 1) return Location::edge;
  return Location::facet;
}

double measure_of(const MatX& J) {
  if (J.rows() == J.cols()) return std::abs(J.determinant());
  return std::sqrt(std::max(0.0, (J.transpose() * J).determinant()));
}

}  // namespace fe::detail::singular
