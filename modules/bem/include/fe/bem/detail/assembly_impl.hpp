#pragma once
/// \file
/// The assembly of a boundary operator, block by block (a test field, a trial field), into a dense storage of rows x
/// (a range of columns). It loops over the pairs of cells, not over the pairs of functions: each pair of cells gives
/// its local matrix, which is added at the functions of the two cells.
/// - Distant pairs: the rules of module 0 on each cell, whose values (points, normals, weights and operators) are
///   computed once per cell and reused for every pair; a test cell meets its distant trial cells in chunks, so that the
///   kernel is called on large batches and the local matrices come from matrix products.
/// - Near pairs (closer than `near` times the larger diameter, but more than half a diameter apart): the same with the
///   rules of degree `near_degree`.
/// - Very close pairs (closer than half a diameter, which do not touch): a tree of sub-pairs, in which the pairs of parts
///   of the two cells that are closer than half their size are split into the pairs of their children, down to
///   `subdivisions` levels; the leaves get the products of the rules of degree `near_degree` on their parts.
/// - Kernels that decay like exp(-decay r): the pairs and the sub-pairs where every kernel is below negligible_tolerance
///   are skipped, and when the decay length is below the size of the cells, the touching rules get radial pieces down
///   to it. The other pairs need nothing more: their rules err where the kernel varies across a part, but a part at
///   least half its size away is damped by exp(-decay size / 2) there (measured in the notes of phase 4). Only the
///   declared decay is used.
/// - Touching pairs: the rules of singular/rules.hpp, with the operators evaluated at their points. A rule is the same for
///   every pair of cells that touch in the same way, so the spaces tabulate their bases and geometry at its points
///   once (CellValues with kept points), and only x - y near the singular set is computed for each pair.
/// The test cells are coloured so that two cells of one colour share no test function; the cells of one colour run in
/// parallel, and every entry receives its contributions in the same order whatever the number of threads.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/cell_geometry.hpp"
#include "fe/linalg/detail/threads.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/space/cell_values.hpp"

namespace fe::detail {

/// The values of an operator on a cell: rows x (components n), point q in the columns c q to c q + c - 1 (the layout of
/// CellValues).
template <class T>
struct OperatorValues {
  int components = 1;
  Matrix<T> data;
  /// Component c at the n points: rows x n, without copy.
  Eigen::Map<const Matrix<T>, 0, Eigen::OuterStride<>> component(int c) const {
    const Index rows = data.rows(), n = components > 0 ? data.cols() / components : 0;
    return Eigen::Map<const Matrix<T>, 0, Eigen::OuterStride<>>(data.data() + c * rows, rows, n,
                                                                Eigen::OuterStride<>(components * rows));
  }
};

/// The operator `op` of the functions of a CellValues after a reinit: its values, curlS taken with the normal of the
/// cell.
template <class T, int Dim, int SpaceDim>
void operator_values(const CellValues<T, Dim, SpaceDim>& v, Operator op, OperatorValues<T>& out) {
  MatrixView<T> m = [&]() -> MatrixView<T> {
    switch (op) {
      case Operator::value:
        return v.bf().matrix();
      case Operator::grad:
        return v.grad_bf().matrix();
      case Operator::div:
        return v.div_bf().matrix();
      case Operator::curl:
        if constexpr (Dim == 2) return v.curl_bf().matrix();
        break;
      case Operator::curlS:
        return v.curlS_bf().matrix();
      default:
        break;
    }
    FE_ASSERT(false);
    return v.bf().matrix();
  }();
  out.data = m;
  out.components = v.num_points() > 0 ? static_cast<int>(m.cols() / v.num_points()) : 1;
}

/// One cell of a field at a rule: geometry, dofs and the values of the operators that the terms use.
template <class T, int SpaceDim>
struct CellData {
  PointMatrix<T, SpaceDim> points, normals;
  Vector<T> weights;
  std::vector<Index> dofs;
  std::vector<OperatorValues<T>> values;  ///< one per operator of the list of the block
};

/// The operators that the terms of a block use on one side, and the position of each term's operator in that list.
struct OperatorList {
  std::vector<Operator> ops;
  int position(Operator op) const {
    return static_cast<int>(std::find(ops.begin(), ops.end(), op) - ops.begin());
  }
  void add(Operator op) {
    if (std::find(ops.begin(), ops.end(), op) == ops.end()) ops.push_back(op);
  }
};

/// Fills a CellData from a CellValues after a reinit: dofs and operator values (the geometry is set by the caller).
template <class T, int Dim, int SpaceDim>
void fill_values(const CellValues<T, Dim, SpaceDim>& v, const OperatorList& list, CellData<T, SpaceDim>& data) {
  const Span<Index> dofs = v.dofs();
  data.dofs.assign(dofs.begin(), dofs.end());
  data.values.resize(list.ops.size());
  for (std::size_t k = 0; k < list.ops.size(); ++k) operator_values(v, list.ops[k], data.values[k]);
}

/// Work buffers of one task.
template <class Scalar, class T, int SpaceDim>
struct BemBuffers {
  PointMatrix<T, SpaceDim> x, y, d, nx, ny, nxs, nys;
  Matrix<Scalar> k;                 ///< kernel values
  Matrix<Scalar> w;                 ///< weights times the kernel
  Matrix<Scalar> left, right;       ///< products
};

/// Where an assembly goes: the columns [first, last) of a numbering, into `out`, and the first row and column of the
/// block in that numbering (the offsets of the fields in the operator, or 0 in the numbering of their spaces).
template <class Scalar>
struct ColumnTarget {
  Index first = 0, last = 0;
  MatrixOut<Scalar> out;  ///< rows x (last - first)
  Index row0 = 0, col0 = 0;
};

/// The assembly of one block (test field, trial field) of an operator.
template <class Scalar, class Model>
class BlockAssembler {
  using Op = BoundaryOperator<Scalar, Model>;
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  static constexpr int Dim = SpaceDim - 1;
  using Space = FunctionSpace<T, Dim, SpaceDim>;
  using Term = BemTerm<Scalar, T, SpaceDim>;
  using Data = CellData<T, SpaceDim>;

 public:
  BlockAssembler(const Op& op, int test, int trial, std::vector<const Term*> terms, int threads)
      : op_(op), test_(test), trial_(trial), terms_(std::move(terms)), threads_(threads),
        tf_(op.test(test)), sf_(op.trial(trial)), tmesh_(tf_.space->mesh()), smesh_(sf_.space->mesh()) {
    for (const Term* t : terms_) {
      tops_.add(t->test_op);
      sops_.add(t->trial_op);
    }
    same_mesh_ = &tmesh_ == &smesh_;
    for (const Term* t : terms_) decay_ = std::max(decay_, t->info.decay);
    const BemQuadrature& q = op.quadrature();
    singular::RuleParameters p;
    p.n_pair[0] = q.singular_order[0];
    p.n_pair[1] = q.singular_order[1];
    p.n_pair[2] = q.singular_order[2];
    p.n_s = p.n_u = p.n_g = std::max(q.near_degree, 2);
    p.n_far = q.near_degree / 2 + 1;
    p.n_far_min = std::min(p.n_far, q.degree / 2 + 1);
    settings_.p = p;
    settings_.tol = negligible_tolerance;
    settings_.single = std::is_same_v<T, float>;
    if constexpr (SpaceDim == 2) {
      settings_.log = true;
      settings_.alpha = 0.5;
    }
  }

  /// Adds the block into the columns [target.first, target.last) of `target.out`.
  void run(ColumnTarget<Scalar>& target);

  /// The kernel is below this fraction of its value at contact beyond the distance where it is skipped.
  static constexpr double negligible_tolerance = 1e-12;

 private:
  void prepare(const ColumnTarget<Scalar>& target);
  void test_cell(Index ct, ColumnTarget<Scalar>& target, CellValues<T, Dim, SpaceDim>& tv,
                 CellValues<T, Dim, SpaceDim>& sv, BemBuffers<Scalar, T, SpaceDim>& b) const;
  /// Adds to locals[k] the local matrix of the test cell of td and the trial cell of *trial[k], with the product of
  /// their rules: the kernel at every pair of points, in one batch.
  void far_chunk(const Data& td, const std::vector<const Data*>& trial, std::vector<Matrix<Scalar>>& locals,
                 BemBuffers<Scalar, T, SpaceDim>& b) const;
  /// A piece of a touching rule in the scalar of the mesh, its points as CellValues takes them, kept for the life of the
  /// assembler (singular::TouchingPiece).
  struct KeptPiece {
    PointMatrix<T, Dim> u, v, p1, p2, o1, o2;
    Vector<T> w, s;
  };
  const KeptPiece& kept_piece(const singular::TouchingPiece& piece) const;
  /// Adds the local matrix of a touching pair.
  void close_pair(Index ct, Index cs, const singular::Contact& contact, CellValues<T, Dim, SpaceDim>& tv,
                  CellValues<T, Dim, SpaceDim>& sv, Matrix<Scalar>& local, BemBuffers<Scalar, T, SpaceDim>& b) const;
  /// Adds the local matrix of a very close pair that does not touch, by a tree of sub-pairs.
  void subdivided_pair(Index ct, Index cs, CellValues<T, Dim, SpaceDim>& tv, CellValues<T, Dim, SpaceDim>& sv,
                       Matrix<Scalar>& local, BemBuffers<Scalar, T, SpaceDim>& b) const;
  /// The points and values of a cell at a rule of arbitrary points.
  void fill_at(CellValues<T, Dim, SpaceDim>& v, Index cell, const Matrix<T>& points, const Vector<T>& weights,
               const OperatorList& list, Data& data) const;
  /// Adds the contribution of a batch of paired points (x_k, y_k) with weights w (Scalar after the kernel).
  void paired_batch(const Data& td, const Data& sd, const Vector<T>& weights, Matrix<Scalar>& local,
                    BemBuffers<Scalar, T, SpaceDim>& b) const;
  void evaluate_kernel(const Term& t, Index n, BemBuffers<Scalar, T, SpaceDim>& b) const;
  /// The factor of a term: its coefficient, and the sign of the curlS of a normal turned over.
  Scalar factor(const Term& t) const {
    T s = 1;
    if (t.test_op == Operator::curlS) s *= t.test_normal;
    if (t.trial_op == Operator::curlS) s *= t.trial_normal;
    return t.coefficient * Scalar(s);
  }
  bool negligible(const Term& t, T distance) const {
    return t.info.decay > 0 && std::exp(-double(t.info.decay) * double(distance)) < negligible_tolerance;
  }
  bool all_negligible(T distance) const {
    for (const Term* t : terms_)
      if (!negligible(*t, distance)) return false;
    return true;
  }
  void scatter(const Data& td, const Data& sd, const Matrix<Scalar>& local, ColumnTarget<Scalar>& target) const;

  const Op& op_;
  int test_, trial_;
  std::vector<const Term*> terms_;
  int threads_;
  const BoundaryField<T, SpaceDim>& tf_;
  const BoundaryField<T, SpaceDim>& sf_;
  const Mesh<T, Dim, SpaceDim>& tmesh_;
  const Mesh<T, Dim, SpaceDim>& smesh_;
  bool same_mesh_ = true;
  T decay_ = 0;  ///< the largest decay of the terms
  OperatorList tops_, sops_;
  singular::Settings settings_;
  // prepared
  std::vector<Data> tdata_, sdata_;  ///< the cells at the rules of degree `degree`
  std::vector<Data> tnear_, snear_;  ///< the cells at the rules of degree `near_degree`
  CellBalls<T, SpaceDim> tballs_, sballs_;
  std::vector<Index> trial_cells_;   ///< the trial cells with columns in the range
  std::vector<std::vector<Index>> colours_;
  mutable std::shared_mutex kept_mutex_;
  mutable std::unordered_map<std::uint64_t, std::unique_ptr<const KeptPiece>> kept_;  ///< by the id of u
};

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::prepare(const ColumnTarget<Scalar>& target) {
  const auto fill = [&](const Space& space, const OperatorList& list, int degree, std::vector<Data>& data) {
    const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
    data.resize(static_cast<std::size_t>(mesh.num_cells()));
    parallel_for(mesh.num_cells(), threads_, [&](Index c) {
      CellValues<T, Dim, SpaceDim> v(space);
      const QuadratureRule<T, Dim>& rule = quadrature<T, Dim>(mesh.cell_shape(c), degree);
      v.reinit(c, rule);
      Data& d = data[static_cast<std::size_t>(c)];
      d.points = v.points();
      d.weights = v.weights();
      d.normals = v.normals();
      fill_values(v, list, d);
    });
  };
  const BemQuadrature& q = op_.quadrature();
  fill(*tf_.space, tops_, q.degree, tdata_);
  fill(*sf_.space, sops_, q.degree, sdata_);
  if (q.near > settings_.p.c_far && !q.degree_rule) {
    fill(*tf_.space, tops_, q.near_degree, tnear_);
    fill(*sf_.space, sops_, q.near_degree, snear_);
  }
  tballs_ = cell_balls(tmesh_);
  sballs_ = same_mesh_ ? tballs_ : cell_balls(smesh_);
  // The trial cells that reach the column range.
  const Index n_s = sf_.space->num_dofs(), offset = target.col0;
  trial_cells_.clear();
  for (Index c = 0; c < smesh_.num_cells(); ++c) {
    const std::vector<Index>& dofs = sdata_[static_cast<std::size_t>(c)].dofs;
    bool reaches = false;
    for (int copy = 0; copy < sf_.copies && !reaches; ++copy)
      for (const Index dof : dofs) {
        const Index col = offset + copy * n_s + dof;
        if (col >= target.first && col < target.last) {
          reaches = true;
          break;
        }
      }
    if (reaches) trial_cells_.push_back(c);
  }
  // Colours of the test cells: two cells of one colour share no test function (greedy, in the order of the cells).
  const Index n_t = tf_.space->num_dofs();
  std::vector<std::vector<Index>> cells_of_dof(static_cast<std::size_t>(n_t));
  for (Index c = 0; c < tmesh_.num_cells(); ++c)
    for (const Index dof : tdata_[static_cast<std::size_t>(c)].dofs) cells_of_dof[static_cast<std::size_t>(dof)].push_back(c);
  std::vector<int> colour(static_cast<std::size_t>(tmesh_.num_cells()), -1);
  colours_.clear();
  std::vector<char> used;
  for (Index c = 0; c < tmesh_.num_cells(); ++c) {
    used.assign(colours_.size() + 1, 0);
    for (const Index dof : tdata_[static_cast<std::size_t>(c)].dofs)
      for (const Index other : cells_of_dof[static_cast<std::size_t>(dof)])
        if (colour[static_cast<std::size_t>(other)] >= 0) used[static_cast<std::size_t>(colour[static_cast<std::size_t>(other)])] = 1;
    int k = 0;
    while (used[static_cast<std::size_t>(k)]) ++k;
    colour[static_cast<std::size_t>(c)] = k;
    if (k == static_cast<int>(colours_.size())) colours_.emplace_back();
    colours_[static_cast<std::size_t>(k)].push_back(c);
  }
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::run(ColumnTarget<Scalar>& target) {
  prepare(target);
  if (trial_cells_.empty()) return;
  // One task per test cell: a cell meets every trial cell, milliseconds of work, and a colour holds a fraction of
  // the cells only (about a tenth with P1 on triangles).
  for (const std::vector<Index>& cells : colours_) {
    parallel_for(static_cast<Index>(cells.size()), threads_, [&](Index i) {
      CellValues<T, Dim, SpaceDim> tv(*tf_.space), sv(*sf_.space);
      BemBuffers<Scalar, T, SpaceDim> b;
      test_cell(cells[static_cast<std::size_t>(i)], target, tv, sv, b);
    });
  }
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::test_cell(Index ct, ColumnTarget<Scalar>& target, CellValues<T, Dim, SpaceDim>& tv,
                                              CellValues<T, Dim, SpaceDim>& sv,
                                              BemBuffers<Scalar, T, SpaceDim>& b) const {
  const BemQuadrature& q = op_.quadrature();
  const Data& td = tdata_[static_cast<std::size_t>(ct)];
  const Index rows = Index(tf_.copies) * static_cast<Index>(td.dofs.size());
  std::vector<Index> far, near;
  Matrix<Scalar> local;
  for (const Index cs : trial_cells_) {
    const Data& sd = sdata_[static_cast<std::size_t>(cs)];
    const T distance = (tballs_.centre.col(ct) - sballs_.centre.col(cs)).norm() - tballs_.radius(ct) -
                       sballs_.radius(cs);
    const T h = std::max(tballs_.diameter(ct), sballs_.diameter(cs));
    if (all_negligible(distance)) continue;
    singular::Contact contact;
    if (same_mesh_) {
      contact = topological_contact(tmesh_, ct, cs);
    } else if (distance <= T(1e-6) * h) {
      contact = geometric_contact(tmesh_, ct, smesh_, cs, h);
    }
    const bool touching = contact.same_element || !contact.shared_vertices.empty();
    const bool close = touching || distance < T(settings_.p.c_far) * h;
    if (!close && !q.degree_rule) {
      (distance >= T(q.near) * h ? far : near).push_back(cs);
      continue;
    }
    local.setZero(rows, Index(sf_.copies) * static_cast<Index>(sd.dofs.size()));
    if (!close) {
      // A rule of the user: the product of the rules of module 0 of its degree.
      const int degree = q.degree_rule(double(distance), double(tballs_.diameter(ct)), double(sballs_.diameter(cs)));
      Data tdeg, sdeg;
      tv.reinit(ct, quadrature<T, Dim>(tmesh_.cell_shape(ct), degree));
      sv.reinit(cs, quadrature<T, Dim>(smesh_.cell_shape(cs), degree));
      tdeg.points = tv.points(), tdeg.weights = tv.weights(), tdeg.normals = tv.normals();
      sdeg.points = sv.points(), sdeg.weights = sv.weights(), sdeg.normals = sv.normals();
      fill_values(tv, tops_, tdeg);
      fill_values(sv, sops_, sdeg);
      std::vector<Matrix<Scalar>> one(1, local);
      far_chunk(tdeg, {&sdeg}, one, b);
      local = std::move(one[0]);
    } else if (touching) {
      close_pair(ct, cs, contact, tv, sv, local, b);
    } else {
      subdivided_pair(ct, cs, tv, sv, local, b);
    }
    scatter(td, sd, local, target);
  }
  // The near and the distant pairs, in chunks of trial cells.
  constexpr std::size_t chunk = 64;
  std::vector<Matrix<Scalar>> locals;
  std::vector<const Data*> trial;
  const auto chunks = [&](const std::vector<Index>& cells, const Data& test, const std::vector<Data>& data) {
    for (std::size_t first = 0; first < cells.size(); first += chunk) {
      const std::size_t last = std::min(cells.size(), first + chunk);
      trial.clear();
      for (std::size_t k = first; k < last; ++k) trial.push_back(&data[static_cast<std::size_t>(cells[k])]);
      locals.resize(trial.size());
      for (std::size_t k = 0; k < trial.size(); ++k)
        locals[k].setZero(rows, Index(sf_.copies) * static_cast<Index>(trial[k]->dofs.size()));
      far_chunk(test, trial, locals, b);
      for (std::size_t k = 0; k < trial.size(); ++k) scatter(test, *trial[k], locals[k], target);
    }
  };
  chunks(far, td, sdata_);
  if (!near.empty()) chunks(near, tnear_[static_cast<std::size_t>(ct)], snear_);
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::evaluate_kernel(const Term& t, Index n, BemBuffers<Scalar, T, SpaceDim>& b) const {
  // The normals of the term: those of the meshes, turned over where the term's medium is in front of them.
  const auto normals = [n](const PointMatrix<T, SpaceDim>& mesh, T sign, PointMatrix<T, SpaceDim>& out)
      -> const PointMatrix<T, SpaceDim>& {
    if (sign > 0) return mesh;
    out = -mesh.leftCols(n);
    return out;
  };
  const PointMatrix<T, SpaceDim>& nx = normals(b.nx, t.test_normal, b.nxs);
  const PointMatrix<T, SpaceDim>& ny = normals(b.ny, t.trial_normal, b.nys);
  const KernelPoints<T, SpaceDim> p{b.x.leftCols(n), b.y.leftCols(n), nx.leftCols(n), ny.leftCols(n),
                                    b.d.leftCols(n)};
  b.k.setZero(Index(t.kernel_rows) * t.kernel_cols, n);
  t.kernel->evaluate(p, b.k);
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::far_chunk(const Data& td, const std::vector<const Data*>& trial,
                                              std::vector<Matrix<Scalar>>& locals,
                                              BemBuffers<Scalar, T, SpaceDim>& b) const {
  const Index nt = td.points.cols();
  std::vector<Index> offset(trial.size() + 1, 0);
  for (std::size_t k = 0; k < trial.size(); ++k) offset[k + 1] = offset[k] + trial[k]->points.cols();
  const Index ns = offset.back(), n = nt * ns;
  // The pairs: point i of the test cell with point j of the chunk at column i + nt j.
  b.x.resize(SpaceDim, n), b.y.resize(SpaceDim, n), b.nx.resize(SpaceDim, n), b.ny.resize(SpaceDim, n);
  Vector<T> ws(ns);
  for (std::size_t k = 0; k < trial.size(); ++k) {
    const Data& sd = *trial[k];
    for (Index j = 0; j < sd.points.cols(); ++j) {
      const Index col = offset[k] + j;
      ws(col) = sd.weights(j);
      b.x.middleCols(nt * col, nt) = td.points;
      b.nx.middleCols(nt * col, nt) = td.normals;
      b.y.middleCols(nt * col, nt).colwise() = sd.points.col(j);
      b.ny.middleCols(nt * col, nt).colwise() = sd.normals.col(j);
    }
  }
  b.d = b.x - b.y;
  for (const Term* t : terms_) {
    evaluate_kernel(*t, n, b);
    const Scalar f = factor(*t);
    const OperatorValues<T>& tval = td.values[static_cast<std::size_t>(tops_.position(t->test_op))];
    const int ct = tval.components;
    const int pos = sops_.position(t->trial_op);
    for (const ProductEntry& e : t->entries) {
      const int test_copy = e.alpha / ct, test_comp = e.alpha % ct;
      // W(i, j) = w_i K_src(i, j) w_j, then left = Phi_test^c W: one product for the whole chunk.
      const Eigen::Map<const Matrix<Scalar>, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>> kernel(
          b.k.data() + e.source, nt, ns, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(b.k.rows() * nt, b.k.rows()));
      b.w = (td.weights.template cast<Scalar>().asDiagonal() * kernel) *
            (ws.template cast<Scalar>() * (Scalar(T(e.sign)) * f)).asDiagonal();
      b.left.noalias() = tval.component(test_comp).template cast<Scalar>() * b.w;
      for (std::size_t k = 0; k < trial.size(); ++k) {
        const OperatorValues<T>& sval = trial[k]->values[static_cast<std::size_t>(pos)];
        const int cs = sval.components;
        const int trial_copy = e.beta / cs, trial_comp = e.beta % cs;
        const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(trial[k]->dofs.size());
        locals[k].block(test_copy * rt, trial_copy * rs, rt, rs).noalias() +=
            b.left.middleCols(offset[k], trial[k]->points.cols()) *
            sval.component(trial_comp).template cast<Scalar>().transpose();
      }
    }
  }
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::paired_batch(const Data& td, const Data& sd, const Vector<T>& weights,
                                                 Matrix<Scalar>& local, BemBuffers<Scalar, T, SpaceDim>& b) const {
  const Index n = weights.size();
  for (const Term* t : terms_) {
    evaluate_kernel(*t, n, b);
    const Scalar f = factor(*t);
    const OperatorValues<T>& tval = td.values[static_cast<std::size_t>(tops_.position(t->test_op))];
    const OperatorValues<T>& sval = sd.values[static_cast<std::size_t>(sops_.position(t->trial_op))];
    const int ct = tval.components, cs = sval.components;
    const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
    for (const ProductEntry& e : t->entries) {
      const int test_copy = e.alpha / ct, test_comp = e.alpha % ct;
      const int trial_copy = e.beta / cs, trial_comp = e.beta % cs;
      // Phi_test diag(w K) Phi_trial^T
      const Eigen::Map<const Eigen::Matrix<Scalar, 1, Eigen::Dynamic>, 0, Eigen::InnerStride<>> kernel(
          b.k.data() + e.source, n, Eigen::InnerStride<>(b.k.rows()));
      b.right = sval.component(trial_comp).template cast<Scalar>() *
                (weights.template cast<Scalar>().transpose().cwiseProduct(kernel) * (Scalar(T(e.sign)) * f)).asDiagonal();
      local.block(test_copy * rt, trial_copy * rs, rt, rs).noalias() +=
          tval.component(test_comp).template cast<Scalar>() * b.right.transpose();
    }
  }
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::close_pair(Index ct, Index cs, const singular::Contact& contact,
                                               CellValues<T, Dim, SpaceDim>& tv, CellValues<T, Dim, SpaceDim>& sv,
                                               Matrix<Scalar>& local, BemBuffers<Scalar, T, SpaceDim>& b) const {
  const singular::GeoView g1 = cell_view(tmesh_, ct), g2 = cell_view(smesh_, cs);
  // The rule resolves the fastest decay among the terms: its radial pieces refine the rule of the others.
  singular::Settings s = settings_;
  if (decay_ > 0) s.ell = 1.0 / double(decay_);
  Data td, sd;
  Vector<T> weights;
  PointMatrix<T, SpaceDim> close;
  // The rule gives the reference points and weights, and the values of the spaces the geometry and the operators,
  // from their tables at the points of the rule.
  const std::shared_ptr<const singular::TouchingRule> rule = singular::touching_rule(g1, g2, contact, s);
  for (const singular::TouchingPiece& piece : rule->pieces) {
    const KeptPiece& kept = kept_piece(piece);
    // x - y near the singular set, without cancellation: the integrals of DF o along the segments from the shared face.
    const Index c = static_cast<Index>(piece.close.size()), m = kept.s.size();
    close.setZero(SpaceDim, c);
    if (c > 0) {
      tv.reinit(ct, KeptPoints<T, Dim>{piece.p1_id, &kept.p1});
      sv.reinit(cs, KeptPoints<T, Dim>{piece.p2_id, &kept.p2});
      const auto& J1 = tv.jacobians();
      const auto& J2 = sv.jacobians();
      for (Index r = 0; r < c; ++r)
        for (Index t = 0; t < m; ++t) {
          const auto j = static_cast<std::size_t>(m * r + t);
          close.col(r) += kept.s(t) * (J1[j] * kept.o1.col(r) - J2[j] * kept.o2.col(r));
        }
    }
    tv.reinit(ct, KeptPoints<T, Dim>{piece.u_id, &kept.u});
    sv.reinit(cs, KeptPoints<T, Dim>{piece.v_id, &kept.v});
    fill_values(tv, tops_, td);
    fill_values(sv, sops_, sd);
    b.x = tv.points();
    b.y = sv.points();
    b.d = b.x - b.y;
    for (Index r = 0; r < c; ++r) b.d.col(piece.close[static_cast<std::size_t>(r)]) = close.col(r);
    b.nx = tv.normals();
    b.ny = sv.normals();
    weights = kept.w.cwiseProduct(tv.weights()).cwiseProduct(sv.weights());
    paired_batch(td, sd, weights, local, b);
  }
}

template <class Scalar, class Model>
auto BlockAssembler<Scalar, Model>::kept_piece(const singular::TouchingPiece& piece) const -> const KeptPiece& {
  {
    std::shared_lock<std::shared_mutex> lock(kept_mutex_);
    const auto found = kept_.find(piece.u_id);
    if (found != kept_.end()) return *found->second;
  }
  auto kept = std::make_unique<KeptPiece>();
  kept->u = piece.u.transpose().template cast<T>();
  kept->v = piece.v.transpose().template cast<T>();
  kept->w = piece.w.template cast<T>();
  kept->p1 = piece.p1.transpose().template cast<T>();
  kept->p2 = piece.p2.transpose().template cast<T>();
  kept->o1 = piece.o1.transpose().template cast<T>();
  kept->o2 = piece.o2.transpose().template cast<T>();
  kept->s = piece.s.template cast<T>();
  std::unique_lock<std::shared_mutex> lock(kept_mutex_);
  return *kept_.emplace(piece.u_id, std::move(kept)).first->second;  // the first one if another thread was faster
}

/// A part of a reference cell: xi = o + M eta, eta in the reference cell.
template <class T, int Dim>
struct SubCell {
  Eigen::Matrix<T, Dim, 1> o;
  Eigen::Matrix<T, Dim, Dim> M;
};

/// The children of a part of a reference cell (red refinement: 4 triangles or quadrangles, 2 lines).
template <class T, int Dim>
std::vector<SubCell<T, Dim>> children(Shape shape, const SubCell<T, Dim>& c) {
  std::vector<SubCell<T, Dim>> out;
  const auto child = [&](const Eigen::Matrix<T, Dim, 1>& o, const Eigen::Matrix<T, Dim, Dim>& m) {
    out.push_back({c.o + c.M * o, c.M * m});
  };
  const Eigen::Matrix<T, Dim, Dim> half = T(0.5) * Eigen::Matrix<T, Dim, Dim>::Identity();
  if constexpr (Dim == 1) {
    child(Eigen::Matrix<T, 1, 1>(T(0)), half);
    child(Eigen::Matrix<T, 1, 1>(T(0.5)), half);
  } else if (shape == Shape::quadrangle) {
    for (int i = 0; i < 2; ++i)
      for (int j = 0; j < 2; ++j) child(Eigen::Matrix<T, Dim, 1>(T(0.5) * T(i), T(0.5) * T(j)), half);
  } else {  // a triangle: the three corners, and the middle one turned over
    child(Eigen::Matrix<T, Dim, 1>(T(0), T(0)), half);
    child(Eigen::Matrix<T, Dim, 1>(T(0.5), T(0)), half);
    child(Eigen::Matrix<T, Dim, 1>(T(0), T(0.5)), half);
    child(Eigen::Matrix<T, Dim, 1>(T(0.5), T(0.5)), -half);
  }
  return out;
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::fill_at(CellValues<T, Dim, SpaceDim>& v, Index cell, const Matrix<T>& points,
                                            const Vector<T>& weights, const OperatorList& list, Data& data) const {
  v.reinit(cell, points);
  data.points = v.points();
  data.normals = v.normals();
  data.weights = weights.cwiseProduct(Vector<T>(v.weights()));  // v.weights(): the measures at arbitrary points
  fill_values(v, list, data);
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::subdivided_pair(Index ct, Index cs, CellValues<T, Dim, SpaceDim>& tv,
                                                    CellValues<T, Dim, SpaceDim>& sv, Matrix<Scalar>& local,
                                                    BemBuffers<Scalar, T, SpaceDim>& b) const {
  using Part = SubCell<T, Dim>;
  const Shape st = tmesh_.cell_shape(ct), ss = smesh_.cell_shape(cs);
  // The images of the vertices, the midpoints of the edges and the centroid of a part: its size and the distance of
  // two parts are estimated from them.
  const Matrix<T> lattice_t = reference_lattice<T, Dim>(st, 2), lattice_s = reference_lattice<T, Dim>(ss, 2);
  const auto images = [](const Mesh<T, Dim, SpaceDim>& mesh, Index cell, const Part& part, const Matrix<T>& lattice) {
    return mesh.map(cell, Matrix<T>((part.M * lattice).colwise() + part.o));
  };
  const auto size = [](const Matrix<T>& x) {
    T d = 0;
    for (Index i = 0; i < x.cols(); ++i)
      for (Index j = i + 1; j < x.cols(); ++j) d = std::max(d, (x.col(i) - x.col(j)).norm());
    return d;
  };
  // The tree of sub-pairs: a pair of parts at least half their size apart is a leaf, integrated by the product of the
  // rules of degree near_degree on the two parts, as whole cells at half their diameter; a closer one is split into the
  // pairs of their children, down to `subdivisions` levels. The cost goes where the distance asks for it. A sub-pair
  // where every kernel is negligible (a decaying kernel) is dropped.
  std::vector<Part> tparts, sparts;
  std::vector<std::pair<int, int>> leaves;
  const int max_depth = op_.quadrature().subdivisions;
  struct Item {
    Part t, s;
    int depth;
  };
  std::vector<Item> todo{{Part{Eigen::Matrix<T, Dim, 1>::Zero(), Eigen::Matrix<T, Dim, Dim>::Identity()},
                          Part{Eigen::Matrix<T, Dim, 1>::Zero(), Eigen::Matrix<T, Dim, Dim>::Identity()}, 0}};
  while (!todo.empty()) {
    const Item item = todo.back();
    todo.pop_back();
    const Matrix<T> xt = images(tmesh_, ct, item.t, lattice_t), xs = images(smesh_, cs, item.s, lattice_s);
    T distance = std::numeric_limits<T>::max();
    for (Index i = 0; i < xt.cols(); ++i)
      for (Index j = 0; j < xs.cols(); ++j) distance = std::min(distance, (xt.col(i) - xs.col(j)).norm());
    const T st_size = size(xt), ss_size = size(xs), part_size = std::max(st_size, ss_size);
    // Every point of a part is within half its size of the sampled points: a lower bound of the distance.
    if (all_negligible(distance - (st_size + ss_size) / 2)) continue;
    if (distance >= T(settings_.p.c_far) * part_size || item.depth >= max_depth) {
      tparts.push_back(item.t);
      sparts.push_back(item.s);
      leaves.emplace_back(static_cast<int>(tparts.size()) - 1, static_cast<int>(sparts.size()) - 1);
      continue;
    }
    for (const Part& a : children<T, Dim>(st, item.t))
      for (const Part& c : children<T, Dim>(ss, item.s)) todo.push_back({a, c, item.depth + 1});
  }
  // Each leaf: the values of the two parts at their rules, and their product.
  const QuadratureRule<T, Dim>& rt = quadrature<T, Dim>(st, op_.quadrature().near_degree);
  const QuadratureRule<T, Dim>& rs = quadrature<T, Dim>(ss, op_.quadrature().near_degree);
  Data td, sd;
  std::vector<Matrix<Scalar>> one(1);
  one[0] = std::move(local);
  for (const auto& [i, j] : leaves) {
    const Part& a = tparts[static_cast<std::size_t>(i)];
    const Part& c = sparts[static_cast<std::size_t>(j)];
    fill_at(tv, ct, Matrix<T>((a.M * rt.points()).colwise() + a.o), Vector<T>(rt.weights() * std::abs(a.M.determinant())),
            tops_, td);
    fill_at(sv, cs, Matrix<T>((c.M * rs.points()).colwise() + c.o), Vector<T>(rs.weights() * std::abs(c.M.determinant())),
            sops_, sd);
    far_chunk(td, {&sd}, one, b);
  }
  local = std::move(one[0]);
}

template <class Scalar, class Model>
void BlockAssembler<Scalar, Model>::scatter(const Data& td, const Data& sd, const Matrix<Scalar>& local,
                                            ColumnTarget<Scalar>& target) const {
  const Index n_t = tf_.space->num_dofs(), n_s = sf_.space->num_dofs();
  const Index row0 = target.row0, col0 = target.col0;
  const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
  for (int cs = 0; cs < sf_.copies; ++cs)
    for (Index j = 0; j < rs; ++j) {
      const Index col = col0 + cs * n_s + sd.dofs[static_cast<std::size_t>(j)];
      if (col < target.first || col >= target.last) continue;
      for (int ct = 0; ct < tf_.copies; ++ct)
        for (Index i = 0; i < rt; ++i)
          target.out(row0 + ct * n_t + td.dofs[static_cast<std::size_t>(i)], col - target.first) +=
              local(ct * rt + i, cs * rs + j);
    }
}

}  // namespace fe::detail
