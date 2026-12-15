#pragma once
/// \file
/// The assembly of the blocks of a boundary operator between two spaces, into dense storages of rows x (a range of
/// columns). The blocks whose fields share their spaces (the currents J and M of an interface, the loops and the stars
/// of a space) form a group, which visits the pairs of cells once for all of them: the points, the normals, the values
/// of the operators and the kernels are shared, each distinct double integral is computed once, and each block is a
/// combination of these integrals. The loop is over the pairs of cells, not over the pairs of functions: each pair of
/// cells gives its local matrices, which are added at the functions of the two cells.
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

/// One cell of a space at a rule: geometry, dofs and the values of the operators that the terms use.
template <class T, int SpaceDim>
struct CellData {
  PointMatrix<T, SpaceDim> points, normals;
  std::vector<Index> dofs;
  std::vector<OperatorValues<T>> values;  ///< one per operator of the list of the group
  /// Multiplies the values at point q by w(q).
  void weigh(const Vector<T>& w) {
    for (OperatorValues<T>& v : values)
      for (Index q = 0; q < w.size(); ++q) v.data.middleCols(q * v.components, v.components) *= w(q);
  }
};

/// The operators that the terms of a group use on one side, and the position of each term's operator in that list.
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

/// The degree of the polynomials of a space: its order, and one more for the vector families (RT_0 has linear
/// functions).
template <class T, int Dim, int SpaceDim>
int polynomial_degree(const FunctionSpace<T, Dim, SpaceDim>& space) {
  int degree = 0;
  for (int a = 0; a < space.orders().size(); ++a) degree = std::max(degree, space.orders()[a]);
  return degree + (is_scalar(space.family()) ? 0 : 1);
}

/// The rules of an operator for functions of degrees p and q (BemQuadrature): those given up to degree 2, more points
/// beyond.
inline BemQuadrature raised(BemQuadrature rules, int p, int q) {
  const int extra = std::max(0, (p + q + 1) / 2 - 2);
  rules.degree += 2 * extra;
  rules.near_degree += 2 * extra;
  for (int& n : rules.singular_order) n += extra;
  return rules;
}

/// Work buffers of one task.
template <class Scalar, class T, int SpaceDim>
struct BemBuffers {
  PointMatrix<T, SpaceDim> x, y, d, nx, ny, nxs, nys;
  Matrix<Scalar> k;                    ///< kernel values
  Matrix<Scalar> w, left, right;       ///< an entry of the kernel at the pairs of points, and products
  std::vector<Matrix<Scalar>> locals;  ///< one per integral and trial cell of a batch: integral + integrals x cell
  Matrix<Scalar> sum;                  ///< a combination of integrals
};

/// A storage in RAM for a combination of a group: the columns of the trial functions [first, last) of each copy, column
/// (copy, j) being data + stride x (copy x copy_cols + j - first), and row (copy, i) at copy x (number of test
/// functions) + i.
template <class Scalar>
struct GroupTarget {
  int combination = 0;
  Scalar* data = nullptr;
  Index stride = 0, copy_cols = 0;
};

/// The assembly of a group of blocks of an operator: between some copies of one test space and of one trial space.
template <class Scalar, class Model>
class GroupAssembler {
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  static constexpr int Dim = SpaceDim - 1;
  using Space = FunctionSpace<T, Dim, SpaceDim>;
  using Field = BoundaryField<T, SpaceDim>;
  using Term = BemTerm<Scalar, T, SpaceDim>;
  using Data = CellData<T, SpaceDim>;
  using Values = CellValues<T, Dim, SpaceDim>;
  using Buffers = BemBuffers<Scalar, T, SpaceDim>;

 public:
  /// `test` and `trial`: fields with the spaces and the copies of the group (their bases are not read).
  GroupAssembler(const Field& test, const Field& trial, const BemQuadrature& quadrature, int threads);

  /// The combination of integrals that the terms of a block add up to: the number of an equal one if the group has it.
  int add_block(const std::vector<const Term*>& terms);

  /// Computes what every call of run() uses: the cells at their rules, their balls and the colours of the test cells.
  void prepare();
  /// Adds the trial functions [first, last) of the combination of each target into it.
  void run(Index first, Index last, const std::vector<GroupTarget<Scalar>>& targets);

  /// The kernel is below this fraction of its value at contact beyond the distance where it is skipped.
  static constexpr double negligible_tolerance = 1e-12;

 private:
  /// A distinct double integral: a kernel between two operators, with a product.
  struct Integral {
    int kernel, test_op, trial_op;  ///< positions in kernels_, tops_ and sops_
    const std::vector<ProductEntry>* entries;
  };
  /// The matrix of a block: the sum of factor x integral.
  using Combination = std::vector<std::pair<int, Scalar>>;
  struct Targets {
    Index first, last;
    const std::vector<GroupTarget<Scalar>>& at;
  };

  void fill_cells(const Space& space, const OperatorList& list, int degree, std::vector<Data>& data) const;
  /// A cell at a rule: geometry and weighted values.
  void fill_at_rule(Values& v, Index cell, const QuadratureRule<T, Dim>& rule, const OperatorList& list, Data& data) const;
  /// The same at arbitrary points, with the weights w on the reference cell.
  void fill_at_points(Values& v, Index cell, const Matrix<T>& points, const Vector<T>& w, const OperatorList& list,
                      Data& data) const;
  void test_cell(Index ct, const Targets& targets, Values& tv, Values& sv, Buffers& b) const;
  /// Zeroes the locals of a test cell of `rt` functions with `count` trial cells, the trial cell k having size(k).
  template <class Size>
  void clear_locals(Index rt, std::size_t count, Size&& size, Buffers& b) const;
  /// Adds to b.locals the integrals between the test cell of td and the trial cell of *trial[k], at least `distance`
  /// apart, with the product of their rules: the kernels at every pair of points, in one batch.
  void product_batch(const Data& td, const std::vector<const Data*>& trial, T distance, Buffers& b) const;
  /// Adds to b.locals the integrals of a batch of paired points (x_k, y_k); the weights are in the values of sd.
  void paired_batch(const Data& td, const Data& sd, Buffers& b) const;
  /// A piece of a touching rule in the scalar of the mesh, its points as CellValues takes them, kept for the life of the
  /// assembler (singular::TouchingPiece).
  struct KeptPiece {
    PointMatrix<T, Dim> u, v, p1, p2, o1, o2;
    Vector<T> w, s;
  };
  const KeptPiece& kept_piece(const singular::TouchingPiece& piece) const;
  /// A touching pair.
  void touching_pair(Index ct, Index cs, const singular::Contact& contact, Values& tv, Values& sv, Buffers& b) const;
  /// A very close pair that does not touch, by a tree of sub-pairs.
  void subdivided_pair(Index ct, Index cs, Values& tv, Values& sv, Buffers& b) const;
  /// The values b.k of the kernel of a term at the pairs of points of the buffers.
  void evaluate_kernel(const Term& t, Buffers& b) const;
  static bool negligible(const Term& t, T distance) {
    return t.info.decay > 0 && std::exp(-double(t.info.decay) * double(distance)) < negligible_tolerance;
  }
  bool all_negligible(T distance) const {
    return std::all_of(kernels_.begin(), kernels_.end(), [&](const Term* k) { return negligible(*k, distance); });
  }
  /// Adds the combinations of the integrals of a pair of cells, b.locals from `offset`, at the functions of the cells.
  void scatter(const Data& td, const Data& sd, std::size_t offset, const Targets& targets, Buffers& b) const;

  const Space& tspace_;
  const Space& sspace_;
  int tcopies_, scopies_;
  const BemQuadrature quadrature_;  ///< raised for the degrees of the spaces
  int threads_;
  const Mesh<T, Dim, SpaceDim>& tmesh_;
  const Mesh<T, Dim, SpaceDim>& smesh_;
  bool same_mesh_;
  std::vector<const Term*> kernels_;  ///< one term per distinct kernel and normals
  std::vector<Integral> integrals_;
  std::vector<Combination> combinations_;
  T decay_ = 0;  ///< the largest decay of the kernels
  OperatorList tops_, sops_;
  singular::Settings settings_;
  // prepared
  std::vector<Data> tdata_, sdata_;  ///< the cells at the rules of degree `degree`
  std::vector<Data> tnear_, snear_;  ///< the cells at the rules of degree `near_degree`
  CellBalls<T, SpaceDim> tballs_, sballs_;
  std::vector<std::vector<Index>> colours_;
  std::vector<Index> trial_cells_;  ///< the trial cells with functions in the range of run()
  mutable std::shared_mutex kept_mutex_;
  mutable std::unordered_map<std::uint64_t, std::unique_ptr<const KeptPiece>> kept_;  ///< by the id of u
};

template <class Scalar, class Model>
GroupAssembler<Scalar, Model>::GroupAssembler(const Field& test, const Field& trial, const BemQuadrature& quadrature,
                                              int threads)
    : tspace_(*test.space), sspace_(*trial.space), tcopies_(test.copies), scopies_(trial.copies),
      quadrature_(raised(quadrature, polynomial_degree(tspace_), polynomial_degree(sspace_))), threads_(threads), tmesh_(tspace_.mesh()), smesh_(sspace_.mesh()),
      same_mesh_(&tmesh_ == &smesh_) {
  singular::RuleParameters p;
  for (std::size_t k = 0; k < 3; ++k) p.n_pair[k] = quadrature_.singular_order[k];
  p.n_s = p.n_u = p.n_g = std::max(quadrature_.near_degree, 2);
  p.n_far = quadrature_.near_degree / 2 + 1;
  p.n_far_min = std::min(p.n_far, quadrature_.degree / 2 + 1);
  settings_.p = p;
  settings_.tol = negligible_tolerance;
  settings_.single = std::is_same_v<T, float>;
  // One rule for every kernel, weak or strong. In 3D, the strong ones (double layers, tractions, gradients) go like
  // 1 / r^2 between two cells that meet at an angle, and the rules of that exponent integrate 1 / r as well. In 2D, the
  // rules of the logarithm integrate 1 / r too, since the measure along the rays goes like r where two lines meet.
  settings_.alpha = 2;
  settings_.log = SpaceDim == 2;
}

template <class Scalar, class Model>
int GroupAssembler<Scalar, Model>::add_block(const std::vector<const Term*>& terms) {
  // The position of the first element that `same` accepts, after adding `value` if there is none.
  const auto position = [](auto& list, auto&& same, auto&& value) {
    const auto found = std::find_if(list.begin(), list.end(), same);
    if (found != list.end()) return static_cast<int>(found - list.begin());
    list.push_back(value);
    return static_cast<int>(list.size()) - 1;
  };
  Combination sum;
  for (const Term* t : terms) {
    tops_.add(t->test_op);
    sops_.add(t->trial_op);
    decay_ = std::max(decay_, t->info.decay);
    const int kernel = position(
        kernels_,
        [&](const Term* k) {
          return k->test_normal == t->test_normal && k->trial_normal == t->trial_normal && k->kernel->equals(*t->kernel);
        },
        t);
    const Integral wanted{kernel, tops_.position(t->test_op), sops_.position(t->trial_op), &t->entries};
    const int integral = position(
        integrals_,
        [&](const Integral& i) {
          // The sizes of the kernel and of the operators leave one product possible: the entries are the same.
          return i.kernel == wanted.kernel && i.test_op == wanted.test_op && i.trial_op == wanted.trial_op;
        },
        wanted);
    // The coefficient, and the sign of the curlS of a normal turned over.
    T sign = 1;
    if (t->test_op == Operator::curlS) sign *= t->test_normal;
    if (t->trial_op == Operator::curlS) sign *= t->trial_normal;
    const int part = position(
        sum, [&](const auto& p) { return p.first == integral; }, std::pair<int, Scalar>(integral, Scalar(0)));
    sum[static_cast<std::size_t>(part)].second += t->coefficient * Scalar(sign);
  }
  return position(
      combinations_, [&](const Combination& c) { return c == sum; }, sum);
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::fill_at_rule(Values& v, Index cell, const QuadratureRule<T, Dim>& rule,
                                                 const OperatorList& list, Data& data) const {
  v.reinit(cell, rule);
  data.points = v.points();
  data.normals = v.normals();
  fill_values(v, list, data);
  data.weigh(v.weights());
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::fill_at_points(Values& v, Index cell, const Matrix<T>& points, const Vector<T>& w,
                                                   const OperatorList& list, Data& data) const {
  v.reinit(cell, points);
  data.points = v.points();
  data.normals = v.normals();
  fill_values(v, list, data);
  data.weigh(w.cwiseProduct(v.weights()));  // v.weights(): the measures at arbitrary points
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::fill_cells(const Space& space, const OperatorList& list, int degree,
                                               std::vector<Data>& data) const {
  const Mesh<T, Dim, SpaceDim>& mesh = space.mesh();
  data.resize(static_cast<std::size_t>(mesh.num_cells()));
  parallel_for(mesh.num_cells(), threads_, [&](Index c) {
    Values v(space);
    fill_at_rule(v, c, quadrature<T, Dim>(mesh.cell_shape(c), degree), list, data[static_cast<std::size_t>(c)]);
  });
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::prepare() {
  const BemQuadrature& q = quadrature_;
  fill_cells(tspace_, tops_, q.degree, tdata_);
  fill_cells(sspace_, sops_, q.degree, sdata_);
  if (q.near > settings_.p.c_far && !q.degree_rule) {
    fill_cells(tspace_, tops_, q.near_degree, tnear_);
    fill_cells(sspace_, sops_, q.near_degree, snear_);
  }
  tballs_ = cell_balls(tmesh_);
  sballs_ = same_mesh_ ? tballs_ : cell_balls(smesh_);
  // Colours of the test cells: two cells of one colour share no test function (greedy, in the order of the cells).
  std::vector<std::vector<Index>> cells_of_dof(static_cast<std::size_t>(tspace_.num_dofs()));
  for (Index c = 0; c < tmesh_.num_cells(); ++c)
    for (const Index dof : tdata_[static_cast<std::size_t>(c)].dofs) cells_of_dof[static_cast<std::size_t>(dof)].push_back(c);
  std::vector<int> colour(static_cast<std::size_t>(tmesh_.num_cells()), -1);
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
void GroupAssembler<Scalar, Model>::run(Index first, Index last, const std::vector<GroupTarget<Scalar>>& targets) {
  trial_cells_.clear();
  for (Index c = 0; c < smesh_.num_cells(); ++c) {
    const std::vector<Index>& dofs = sdata_[static_cast<std::size_t>(c)].dofs;
    if (std::any_of(dofs.begin(), dofs.end(), [&](Index dof) { return dof >= first && dof < last; }))
      trial_cells_.push_back(c);
  }
  if (trial_cells_.empty()) return;
  const Targets to{first, last, targets};
  // One task per test cell: a cell meets every trial cell, milliseconds of work, and a colour holds a fraction of
  // the cells only (about a tenth with P1 on triangles).
  for (const std::vector<Index>& cells : colours_) {
    parallel_for(static_cast<Index>(cells.size()), threads_, [&](Index i) {
      Values tv(tspace_), sv(sspace_);
      Buffers b;
      test_cell(cells[static_cast<std::size_t>(i)], to, tv, sv, b);
    });
  }
}

template <class Scalar, class Model>
template <class Size>
void GroupAssembler<Scalar, Model>::clear_locals(Index rt, std::size_t count, Size&& size, Buffers& b) const {
  const std::size_t n = integrals_.size();
  if (b.locals.size() < n * count) b.locals.resize(n * count);
  for (std::size_t k = 0; k < count; ++k)
    for (std::size_t i = 0; i < n; ++i) b.locals[k * n + i].setZero(tcopies_ * rt, scopies_ * size(k));
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::test_cell(Index ct, const Targets& targets, Values& tv, Values& sv,
                                              Buffers& b) const {
  const BemQuadrature& q = quadrature_;
  const Data& td = tdata_[static_cast<std::size_t>(ct)];
  const Index functions = static_cast<Index>(td.dofs.size());
  struct Cell {
    Index cell;
    T distance;
  };
  std::vector<Cell> far, near;
  for (const Index cs : trial_cells_) {
    const Data& sd = sdata_[static_cast<std::size_t>(cs)];
    const T distance = (tballs_.centre.col(ct) - sballs_.centre.col(cs)).norm() - tballs_.radius(ct) -
                       sballs_.radius(cs);
    const T h = std::max(tballs_.diameter(ct), sballs_.diameter(cs));
    if (all_negligible(distance)) continue;
    singular::Contact contact;
    if (same_mesh_) {
      contact = topological_contact(tmesh_, ct, cs);
    } else if (distance <= contact_tolerance<T>() * h) {
      contact = geometric_contact(tmesh_, ct, smesh_, cs, h);
    }
    const bool touching = contact.same_element || !contact.shared_vertices.empty();
    const bool close = touching || distance < T(settings_.p.c_far) * h;
    if (!close && !q.degree_rule) {
      (distance >= T(q.near) * h ? far : near).push_back({cs, distance});
      continue;
    }
    clear_locals(functions, 1, [&](std::size_t) { return static_cast<Index>(sd.dofs.size()); }, b);
    if (touching) {
      touching_pair(ct, cs, contact, tv, sv, b);
    } else if (close) {
      subdivided_pair(ct, cs, tv, sv, b);
    } else {
      // A rule of the user: the product of the rules of module 0 of its degree.
      const int degree = q.degree_rule(double(distance), double(tballs_.diameter(ct)), double(sballs_.diameter(cs)));
      Data tdeg, sdeg;
      fill_at_rule(tv, ct, quadrature<T, Dim>(tmesh_.cell_shape(ct), degree), tops_, tdeg);
      fill_at_rule(sv, cs, quadrature<T, Dim>(smesh_.cell_shape(cs), degree), sops_, sdeg);
      product_batch(tdeg, {&sdeg}, distance, b);
    }
    scatter(td, sd, 0, targets, b);
  }
  // The near and the distant pairs, in batches of trial cells.
  constexpr std::size_t batch = 64;
  std::vector<const Data*> trial;
  const auto batches = [&](const std::vector<Cell>& cells, const Data& test, const std::vector<Data>& data) {
    for (std::size_t first = 0; first < cells.size(); first += batch) {
      const std::size_t last = std::min(cells.size(), first + batch);
      trial.clear();
      T distance = std::numeric_limits<T>::max();
      for (std::size_t k = first; k < last; ++k) {
        trial.push_back(&data[static_cast<std::size_t>(cells[k].cell)]);
        distance = std::min(distance, cells[k].distance);
      }
      clear_locals(functions, trial.size(), [&](std::size_t k) { return static_cast<Index>(trial[k]->dofs.size()); }, b);
      product_batch(test, trial, distance, b);
      for (std::size_t k = 0; k < trial.size(); ++k) scatter(test, *trial[k], k * integrals_.size(), targets, b);
    }
  };
  batches(far, td, sdata_);
  if (!near.empty()) batches(near, tnear_[static_cast<std::size_t>(ct)], snear_);
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::evaluate_kernel(const Term& t, Buffers& b) const {
  // The normals of the term: those of the meshes, turned over where the term's medium is in front of them.
  const auto normals = [](const PointMatrix<T, SpaceDim>& mesh, T sign, PointMatrix<T, SpaceDim>& out)
      -> const PointMatrix<T, SpaceDim>& {
    if (sign > 0) return mesh;
    out = -mesh;
    return out;
  };
  const KernelPoints<T, SpaceDim> p{b.x, b.y, normals(b.nx, t.test_normal, b.nxs), normals(b.ny, t.trial_normal, b.nys),
                                    b.d};
  b.k.setZero(Index(t.kernel_rows) * t.kernel_cols, b.x.cols());
  t.kernel->evaluate(p, b.k);
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::product_batch(const Data& td, const std::vector<const Data*>& trial, T distance,
                                                  Buffers& b) const {
  const Index nt = td.points.cols(), rt = static_cast<Index>(td.dofs.size());
  std::vector<Index> offset(trial.size() + 1, 0);
  for (std::size_t k = 0; k < trial.size(); ++k) offset[k + 1] = offset[k] + trial[k]->points.cols();
  const Index ns = offset.back(), n = nt * ns;
  // The pairs: point i of the test cell with point j of the batch at column i + nt j.
  b.x.resize(SpaceDim, n), b.y.resize(SpaceDim, n), b.nx.resize(SpaceDim, n), b.ny.resize(SpaceDim, n);
  for (std::size_t k = 0; k < trial.size(); ++k) {
    const Data& sd = *trial[k];
    for (Index j = 0; j < sd.points.cols(); ++j) {
      const Index col = offset[k] + j;
      b.x.middleCols(nt * col, nt) = td.points;
      b.nx.middleCols(nt * col, nt) = td.normals;
      b.y.middleCols(nt * col, nt).colwise() = sd.points.col(j);
      b.ny.middleCols(nt * col, nt).colwise() = sd.normals.col(j);
    }
  }
  b.d = b.x - b.y;
  using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
  for (std::size_t kernel = 0; kernel < kernels_.size(); ++kernel) {
    if (negligible(*kernels_[kernel], distance)) continue;
    evaluate_kernel(*kernels_[kernel], b);
    int source = -1;  // the entry of the kernel that b.w holds, at point i of the test cell and j of the batch
    for (std::size_t i = 0; i < integrals_.size(); ++i) {
      const Integral& integral = integrals_[i];
      if (integral.kernel != static_cast<int>(kernel)) continue;
      const OperatorValues<T>& tval = td.values[static_cast<std::size_t>(integral.test_op)];
      const int ct = tval.components;
      for (const ProductEntry& e : *integral.entries) {
        if (e.source != source) {
          b.w = Eigen::Map<const Matrix<Scalar>, 0, Stride>(b.k.data() + e.source, nt, ns,
                                                            Stride(b.k.rows() * nt, b.k.rows()));
          source = e.source;
        }
        // Phi_test K Phi_trial^T, the weights being in the values: one product on the left for the whole batch.
        b.left.noalias() = Scalar(T(e.sign)) * (tval.component(e.alpha % ct) * b.w);
        for (std::size_t k = 0; k < trial.size(); ++k) {
          const OperatorValues<T>& sval = trial[k]->values[static_cast<std::size_t>(integral.trial_op)];
          const int cs = sval.components;
          const Index rs = static_cast<Index>(trial[k]->dofs.size());
          b.locals[k * integrals_.size() + i].block((e.alpha / ct) * rt, (e.beta / cs) * rs, rt, rs).noalias() +=
              b.left.middleCols(offset[k], trial[k]->points.cols()) * sval.component(e.beta % cs).transpose();
        }
      }
    }
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::paired_batch(const Data& td, const Data& sd, Buffers& b) const {
  const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
  for (std::size_t kernel = 0; kernel < kernels_.size(); ++kernel) {
    evaluate_kernel(*kernels_[kernel], b);
    for (std::size_t i = 0; i < integrals_.size(); ++i) {
      const Integral& integral = integrals_[i];
      if (integral.kernel != static_cast<int>(kernel)) continue;
      const OperatorValues<T>& tval = td.values[static_cast<std::size_t>(integral.test_op)];
      const OperatorValues<T>& sval = sd.values[static_cast<std::size_t>(integral.trial_op)];
      const int ct = tval.components, cs = sval.components;
      for (const ProductEntry& e : *integral.entries) {
        // Phi_test diag(K) Phi_trial^T, the weights being in the values of the trial cell.
        b.right.noalias() =
            sval.component(e.beta % cs) * (Scalar(T(e.sign)) * b.k.row(e.source)).asDiagonal();
        b.locals[i].block((e.alpha / ct) * rt, (e.beta / cs) * rs, rt, rs).noalias() +=
            tval.component(e.alpha % ct) * b.right.transpose();
      }
    }
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::touching_pair(Index ct, Index cs, const singular::Contact& contact, Values& tv,
                                                  Values& sv, Buffers& b) const {
  const singular::GeoView g1 = cell_view(tmesh_, ct), g2 = cell_view(smesh_, cs);
  // The rule resolves the fastest decay among the kernels: its radial pieces refine the rule of the others.
  singular::Settings s = settings_;
  if (decay_ > 0) s.ell = 1.0 / double(decay_);
  Data td, sd;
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
    sd.weigh(kept.w.cwiseProduct(tv.weights()).cwiseProduct(sv.weights()));
    b.x = tv.points();
    b.y = sv.points();
    b.d = b.x - b.y;
    for (Index r = 0; r < c; ++r) b.d.col(piece.close[static_cast<std::size_t>(r)]) = close.col(r);
    b.nx = tv.normals();
    b.ny = sv.normals();
    paired_batch(td, sd, b);
  }
}

template <class Scalar, class Model>
auto GroupAssembler<Scalar, Model>::kept_piece(const singular::TouchingPiece& piece) const -> const KeptPiece& {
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
void GroupAssembler<Scalar, Model>::subdivided_pair(Index ct, Index cs, Values& tv, Values& sv, Buffers& b) const {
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
  struct Leaf {
    Part t, s;
    T distance;
  };
  std::vector<Leaf> leaves;
  const int max_depth = quadrature_.subdivisions;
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
    const T lower = distance - (st_size + ss_size) / 2;
    if (all_negligible(lower)) continue;
    if (distance >= T(settings_.p.c_far) * part_size || item.depth >= max_depth) {
      leaves.push_back({item.t, item.s, lower});
      continue;
    }
    for (const Part& a : children<T, Dim>(st, item.t))
      for (const Part& c : children<T, Dim>(ss, item.s)) todo.push_back({a, c, item.depth + 1});
  }
  // Each leaf: the values of the two parts at their rules, and their product.
  const QuadratureRule<T, Dim>& rt = quadrature<T, Dim>(st, quadrature_.near_degree);
  const QuadratureRule<T, Dim>& rs = quadrature<T, Dim>(ss, quadrature_.near_degree);
  const auto fill = [&](Values& v, Index cell, const Part& part, const QuadratureRule<T, Dim>& rule,
                        const OperatorList& list, Data& data) {
    fill_at_points(v, cell, Matrix<T>((part.M * rule.points()).colwise() + part.o),
                   Vector<T>(rule.weights() * std::abs(part.M.determinant())), list, data);
  };
  Data td, sd;
  for (const Leaf& leaf : leaves) {
    fill(tv, ct, leaf.t, rt, tops_, td);
    fill(sv, cs, leaf.s, rs, sops_, sd);
    product_batch(td, {&sd}, leaf.distance, b);
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::scatter(const Data& td, const Data& sd, std::size_t offset, const Targets& targets,
                                            Buffers& b) const {
  const Index n_t = tspace_.num_dofs();
  const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
  for (const GroupTarget<Scalar>& to : targets.at) {
    const Combination& sum = combinations_[static_cast<std::size_t>(to.combination)];
    if (sum.empty()) continue;  // a block with local terms only
    b.sum = sum[0].second * b.locals[offset + static_cast<std::size_t>(sum[0].first)];
    for (std::size_t i = 1; i < sum.size(); ++i)
      b.sum += sum[i].second * b.locals[offset + static_cast<std::size_t>(sum[i].first)];
    for (int cs = 0; cs < scopies_; ++cs)
      for (Index j = 0; j < rs; ++j) {
        const Index dof = sd.dofs[static_cast<std::size_t>(j)];
        if (dof < targets.first || dof >= targets.last) continue;
        Scalar* const column = to.data + to.stride * (cs * to.copy_cols + dof - targets.first);
        for (int ct = 0; ct < tcopies_; ++ct)
          for (Index i = 0; i < rt; ++i)
            column[ct * n_t + td.dofs[static_cast<std::size_t>(i)]] += b.sum(ct * rt + i, cs * rs + j);
      }
  }
}

}  // namespace fe::detail
