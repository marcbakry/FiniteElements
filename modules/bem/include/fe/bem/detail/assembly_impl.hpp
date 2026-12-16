#pragma once
/// \file
/// The assembly of the blocks of a boundary operator between two spaces, into dense storages of rows x (a range of
/// columns), or between a few functions only, for the blocks of the H-matrices (operator_generator.hpp). The blocks whose
/// fields share their spaces (the currents J and M of an interface, the loops and the stars of a space) form a group,
/// which visits the pairs of cells once for all of them: the points, the normals, the values of the operators and the
/// kernels are shared, each distinct double integral is computed once, and each block is a combination of these
/// integrals. The loop is over the pairs of cells, not over the pairs of functions: each pair of cells gives its local
/// matrices, which are added at the functions of the two cells.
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
#include <array>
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

/// The pairs of points that a kernel gets at once: its temporaries stay in the cache, and small enough for the part of the
/// allocator that the threads do not wait for (below 16 KB on Windows).
constexpr Index kernel_piece = 512;

/// Two cells, or a point and a cell, are close below this times the size of the larger cell.
constexpr double close_distance = 0.5;

/// Work buffers of one task. They are large: the tasks use them again (GroupAssembler::Workspace), since the threads would
/// wait for each other in the allocator.
template <class Scalar, class T, int SpaceDim>
struct BemBuffers {
  PointMatrix<T, SpaceDim> x, y, d, nx, ny, nxs, nys;
  Matrix<Scalar> k;                    ///< kernel values
  Matrix<Scalar> w, left, right;       ///< an entry of the kernel at the pairs of points, and products
  std::vector<Matrix<Scalar>> locals;  ///< one per integral and trial cell of a batch: integral + integrals x cell
  Matrix<Scalar> sum;                  ///< a combination of integrals
  std::vector<char> integrals, kernels;  ///< those that the targets use
  bool keep = false;                     ///< keep the integrals of the close pairs
  CellData<T, SpaceDim> td, sd;          ///< the two cells of a close pair, at the points of a rule
  PointMatrix<T, SpaceDim> close;        ///< x - y near the singular set
};

/// A cell, and where its functions go in a storage: the row, or the column, of each of them within a copy, and -1 for
/// the functions that are not wanted.
struct PlacedCell {
  Index cell = 0;
  std::vector<Index> at;
};

/// A storage in RAM for a combination of a group: the entry (copy, i; copy', j) is at data + copy x copy_rows + i +
/// stride x (copy' x copy_cols + j), i and j being the places of the functions.
template <class Scalar>
struct GroupTarget {
  int combination = 0;
  Scalar* data = nullptr;
  Index stride = 0, copy_rows = 0, copy_cols = 0;
};

/// The integrals of the pairs of close cells, which cost the most, kept between the blocks of an H-matrix that share
/// them. Thread-safe.
template <class Scalar>
class ClosePairs {
 public:
  using Locals = std::vector<Matrix<Scalar>>;  ///< one per integral of the group
  const Locals* find(Index ct, Index cs) const {
    const Shard& shard = of(ct, cs);
    std::lock_guard<std::mutex> lock(shard.mutex);
    const auto found = shard.pairs.find({ct, cs});
    return found == shard.pairs.end() ? nullptr : found->second.get();
  }
  /// Keeps the integrals of a pair, the first ones if another thread was faster.
  const Locals* keep(Index ct, Index cs, Locals&& locals) {
    Shard& shard = of(ct, cs);
    auto kept = std::make_unique<const Locals>(std::move(locals));
    std::lock_guard<std::mutex> lock(shard.mutex);
    return shard.pairs.emplace(std::make_pair(ct, cs), std::move(kept)).first->second.get();
  }

 private:
  struct Hash {
    std::size_t operator()(const std::pair<Index, Index>& p) const {
      return static_cast<std::size_t>(p.first) * 0x9E3779B97F4A7C15ULL ^ static_cast<std::size_t>(p.second);
    }
  };
  struct Shard {
    mutable std::mutex mutex;
    std::unordered_map<std::pair<Index, Index>, std::unique_ptr<const Locals>, Hash> pairs;
  };
  Shard& of(Index ct, Index cs) { return shards_[Hash()({ct, cs}) % shards_.size()]; }
  const Shard& of(Index ct, Index cs) const { return shards_[Hash()({ct, cs}) % shards_.size()]; }
  std::array<Shard, 61> shards_;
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

  /// Computes what every call of run() or add_entries() uses: the cells at their rules, their balls, and the colours of
  /// the test cells.
  void prepare();
  /// Adds the trial functions [first, last) of the combination of each target into it: function j at the place
  /// j - first, and every test function at its number.
  void run(Index first, Index last, const std::vector<GroupTarget<Scalar>>& targets);
  /// Adds the entries of a combination between the functions of some cells, on the calling thread; several threads may
  /// call it at once, after prepare(). The integrals of the close pairs of cells are kept for the next calls.
  void add_entries(const std::vector<PlacedCell>& tests, const std::vector<PlacedCell>& trials,
                   const GroupTarget<Scalar>& target) const;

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
  using Targets = std::vector<GroupTarget<Scalar>>;

  /// What a task works with: the functions of the two spaces, and the buffers of the batches and of the kept pairs.
  struct Workspace {
    Workspace(const Space& test, const Space& trial) : tv(test), sv(trial) {}
    Values tv, sv;
    Buffers b, kept;
  };
  /// A workspace of the pool for the life of a task; the pool grows to the number of tasks that run at once.
  class Lease {
   public:
    explicit Lease(const GroupAssembler& group) : group_(group) {
      {
        std::lock_guard<std::mutex> lock(group.pool_mutex_);
        if (!group.pool_.empty()) work_ = std::move(group.pool_.back()), group.pool_.pop_back();
      }
      if (!work_) work_ = std::make_unique<Workspace>(group.tspace_, group.sspace_);
    }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() {
      std::lock_guard<std::mutex> lock(group_.pool_mutex_);
      group_.pool_.push_back(std::move(work_));
    }
    Workspace& operator*() const { return *work_; }

   private:
    const GroupAssembler& group_;
    std::unique_ptr<Workspace> work_;
  };

  void fill_cells(const Space& space, const OperatorList& list, int degree, std::vector<Data>& data) const;
  /// A cell at a rule: geometry and weighted values.
  void fill_at_rule(Values& v, Index cell, const QuadratureRule<T, Dim>& rule, const OperatorList& list,
                    Data& data) const;
  /// The same at arbitrary points, with the weights w on the reference cell.
  void fill_at_points(Values& v, Index cell, const Matrix<T>& points, const Vector<T>& w, const OperatorList& list,
                      Data& data) const;
  /// Marks in the buffers the integrals and the kernels of the combinations of the targets.
  void select(const Targets& targets, Buffers& b) const;
  /// Adds the pairs of a cell with some cells of the other side: a test cell with trial cells, or a trial cell with test
  /// cells when `by_test` is false.
  void one_cell(bool by_test, const PlacedCell& one, const std::vector<PlacedCell>& others, const Targets& targets,
                Workspace& work) const;
  /// The integrals of a touching pair, or of a very close one, into b.locals.
  void close_pair(Index ct, Index cs, const singular::Contact& contact, bool touching, Values& tv, Values& sv,
                  Buffers& b) const;
  /// Zeroes the locals of `count` pairs of cells, the pair k having sizes(k) functions.
  template <class Sizes>
  void clear_locals(std::size_t count, Sizes&& sizes, Buffers& b) const;
  /// Adds to b.locals the integrals of the pairs of `one` with each of the others, which are trial cells if `by_test`,
  /// at least `distance` apart, with the product of their rules: the kernels at every pair of points, in one batch.
  void product_batch(bool by_test, const Data& one, const std::vector<const Data*>& others, T distance,
                     Buffers& b) const;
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
  /// Adds the combinations of the integrals of a pair of cells, locals[0], ..., at the places of their functions.
  void scatter(const PlacedCell& test, const PlacedCell& trial, const Matrix<Scalar>* locals, const Targets& targets,
               Buffers& b) const;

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
  mutable std::shared_mutex kept_mutex_;
  mutable std::unordered_map<std::uint64_t, std::unique_ptr<const KeptPiece>> kept_;  ///< by the id of u
  mutable ClosePairs<Scalar> close_pairs_;  ///< of add_entries
  mutable std::mutex pool_mutex_;
  mutable std::vector<std::unique_ptr<Workspace>> pool_;
};

template <class Scalar, class Model>
GroupAssembler<Scalar, Model>::GroupAssembler(const Field& test, const Field& trial, const BemQuadrature& quadrature,
                                              int threads)
    : tspace_(*test.space),
      sspace_(*trial.space),
      tcopies_(test.copies),
      scopies_(trial.copies),
      quadrature_(raised(quadrature, polynomial_degree(tspace_), polynomial_degree(sspace_))),
      threads_(threads),
      tmesh_(tspace_.mesh()),
      smesh_(sspace_.mesh()),
      same_mesh_(&tmesh_ == &smesh_) {
  for (std::size_t k = 0; k < 3; ++k) settings_.n_pair[k] = quadrature_.singular_order[k];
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
          return k->test_normal == t->test_normal && k->trial_normal == t->trial_normal &&
                 k->kernel->equals(*t->kernel);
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
  if (q.near > close_distance && !q.degree_rule) {
    fill_cells(tspace_, tops_, q.near_degree, tnear_);
    fill_cells(sspace_, sops_, q.near_degree, snear_);
  }
  tballs_ = cell_balls(tmesh_);
  sballs_ = same_mesh_ ? tballs_ : cell_balls(smesh_);
  // Colours of the test cells: two cells of one colour share no test function (greedy, in the order of the cells).
  std::vector<std::vector<Index>> cells_of_dof(static_cast<std::size_t>(tspace_.num_dofs()));
  for (Index c = 0; c < tmesh_.num_cells(); ++c)
    for (const Index dof : tdata_[static_cast<std::size_t>(c)].dofs)
      cells_of_dof[static_cast<std::size_t>(dof)].push_back(c);
  std::vector<int> colour(static_cast<std::size_t>(tmesh_.num_cells()), -1);
  std::vector<char> used;
  for (Index c = 0; c < tmesh_.num_cells(); ++c) {
    used.assign(colours_.size() + 1, 0);
    for (const Index dof : tdata_[static_cast<std::size_t>(c)].dofs)
      for (const Index other : cells_of_dof[static_cast<std::size_t>(dof)])
        if (colour[static_cast<std::size_t>(other)] >= 0)
          used[static_cast<std::size_t>(colour[static_cast<std::size_t>(other)])] = 1;
    int k = 0;
    while (used[static_cast<std::size_t>(k)]) ++k;
    colour[static_cast<std::size_t>(c)] = k;
    if (k == static_cast<int>(colours_.size())) colours_.emplace_back();
    colours_[static_cast<std::size_t>(k)].push_back(c);
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::run(Index first, Index last, const std::vector<GroupTarget<Scalar>>& targets) {
  std::vector<PlacedCell> trials;  // the trial cells with functions in the range
  for (Index c = 0; c < smesh_.num_cells(); ++c) {
    PlacedCell cell{c, sdata_[static_cast<std::size_t>(c)].dofs};
    bool any = false;
    for (Index& at : cell.at) {
      at = at >= first && at < last ? at - first : -1;
      any = any || at >= 0;
    }
    if (any) trials.push_back(std::move(cell));
  }
  if (trials.empty()) return;
  // One task per test cell: a cell meets every trial cell, milliseconds of work, and a colour holds a fraction of
  // the cells only (about a tenth with P1 on triangles).
  for (const std::vector<Index>& cells : colours_) {
    parallel_for(static_cast<Index>(cells.size()), threads_, [&](Index i) {
      const Lease lease(*this);
      Workspace& work = *lease;
      work.b.keep = false;
      select(targets, work.b);
      const Index ct = cells[static_cast<std::size_t>(i)];
      one_cell(true, {ct, tdata_[static_cast<std::size_t>(ct)].dofs}, trials, targets, work);
    });
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::add_entries(const std::vector<PlacedCell>& tests,
                                                const std::vector<PlacedCell>& trials,
                                                const GroupTarget<Scalar>& target) const {
  if (tests.empty() || trials.empty()) return;
  const Lease lease(*this);
  Workspace& work = *lease;
  work.b.keep = true;
  const Targets targets{target};
  select(targets, work.b);
  // The batches go along the longer side.
  const bool by_test = tests.size() <= trials.size();
  for (const PlacedCell& one : by_test ? tests : trials)
    one_cell(by_test, one, by_test ? trials : tests, targets, work);
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::select(const Targets& targets, Buffers& b) const {
  b.integrals.assign(integrals_.size(), 0);
  b.kernels.assign(kernels_.size(), 0);
  for (const GroupTarget<Scalar>& to : targets)
    for (const auto& part : combinations_[static_cast<std::size_t>(to.combination)]) {
      b.integrals[static_cast<std::size_t>(part.first)] = 1;
      b.kernels[static_cast<std::size_t>(integrals_[static_cast<std::size_t>(part.first)].kernel)] = 1;
    }
}

template <class Scalar, class Model>
template <class Sizes>
void GroupAssembler<Scalar, Model>::clear_locals(std::size_t count, Sizes&& sizes, Buffers& b) const {
  const std::size_t n = integrals_.size();
  if (b.locals.size() < n * count) b.locals.resize(n * count);
  for (std::size_t k = 0; k < count; ++k) {
    const auto [rt, rs] = sizes(k);
    for (std::size_t i = 0; i < n; ++i)
      if (b.integrals[i]) b.locals[k * n + i].setZero(tcopies_ * rt, scopies_ * rs);
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::close_pair(Index ct, Index cs, const singular::Contact& contact, bool touching,
                                               Values& tv, Values& sv, Buffers& b) const {
  const Index rt = static_cast<Index>(tdata_[static_cast<std::size_t>(ct)].dofs.size());
  const Index rs = static_cast<Index>(sdata_[static_cast<std::size_t>(cs)].dofs.size());
  clear_locals(1, [&](std::size_t) { return std::make_pair(rt, rs); }, b);
  if (touching)
    touching_pair(ct, cs, contact, tv, sv, b);
  else
    subdivided_pair(ct, cs, tv, sv, b);
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::one_cell(bool by_test, const PlacedCell& one, const std::vector<PlacedCell>& others,
                                             const Targets& targets, Workspace& work) const {
  const BemQuadrature& q = quadrature_;
  Values &tv = work.tv, &sv = work.sv;
  Buffers& b = work.b;
  struct Cell {
    const PlacedCell* placed;
    T distance;
  };
  std::vector<Cell> far, near;
  const auto functions = [&](const std::vector<Data>& data, Index cell) {
    return static_cast<Index>(data[static_cast<std::size_t>(cell)].dofs.size());
  };
  for (const PlacedCell& other : others) {
    const PlacedCell &test = by_test ? one : other, &trial = by_test ? other : one;
    const Index ct = test.cell, cs = trial.cell;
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
    if (touching || distance < T(close_distance) * h) {
      if (!b.keep) {
        close_pair(ct, cs, contact, touching, tv, sv, b);
        scatter(test, trial, b.locals.data(), targets, b);
        continue;
      }
      const typename ClosePairs<Scalar>::Locals* kept = close_pairs_.find(ct, cs);
      if (!kept) {  // every integral of the group, for the other blocks
        Buffers& all = work.kept;
        all.integrals.assign(integrals_.size(), 1);
        all.kernels.assign(kernels_.size(), 1);
        all.locals.resize(integrals_.size());
        close_pair(ct, cs, contact, touching, tv, sv, all);
        kept = close_pairs_.keep(ct, cs, std::move(all.locals));
      }
      scatter(test, trial, kept->data(), targets, b);
      continue;
    }
    if (!q.degree_rule) {
      (distance >= T(q.near) * h ? far : near).push_back({&other, distance});
      continue;
    }
    // A rule of the user: the product of the rules of module 0 of its degree.
    const int degree = q.degree_rule(double(distance), double(tballs_.diameter(ct)), double(sballs_.diameter(cs)));
    Data td, sd;
    fill_at_rule(tv, ct, quadrature<T, Dim>(tmesh_.cell_shape(ct), degree), tops_, td);
    fill_at_rule(sv, cs, quadrature<T, Dim>(smesh_.cell_shape(cs), degree), sops_, sd);
    clear_locals(1, [&](std::size_t) { return std::make_pair(functions(tdata_, ct), functions(sdata_, cs)); }, b);
    product_batch(true, td, {&sd}, distance, b);
    scatter(test, trial, b.locals.data(), targets, b);
  }
  // The near and the distant pairs, in batches of cells of about kernel_piece pairs of points.
  std::vector<const Data*> data;
  const auto batches = [&](const std::vector<Cell>& cells, const std::vector<Data>& ones,
                           const std::vector<Data>& at_rule) {
    const Data& of_one = ones[static_cast<std::size_t>(one.cell)];
    const Index size = static_cast<Index>(of_one.dofs.size());
    const Index of_pair =
        cells.empty() ? 1
                      : of_one.points.cols() * at_rule[static_cast<std::size_t>(cells[0].placed->cell)].points.cols();
    const std::size_t batch = static_cast<std::size_t>(std::max<Index>(1, kernel_piece / of_pair));
    for (std::size_t first = 0; first < cells.size(); first += batch) {
      const std::size_t last = std::min(cells.size(), first + batch);
      data.clear();
      T distance = std::numeric_limits<T>::max();
      for (std::size_t k = first; k < last; ++k) {
        data.push_back(&at_rule[static_cast<std::size_t>(cells[k].placed->cell)]);
        distance = std::min(distance, cells[k].distance);
      }
      clear_locals(
          data.size(),
          [&](std::size_t k) {
            const Index other = static_cast<Index>(data[k]->dofs.size());
            return by_test ? std::make_pair(size, other) : std::make_pair(other, size);
          },
          b);
      product_batch(by_test, of_one, data, distance, b);
      for (std::size_t k = 0; k < data.size(); ++k) {
        const PlacedCell& other = *cells[first + k].placed;
        scatter(by_test ? one : other, by_test ? other : one, b.locals.data() + k * integrals_.size(), targets, b);
      }
    }
  };
  batches(far, by_test ? tdata_ : sdata_, by_test ? sdata_ : tdata_);
  if (!near.empty()) batches(near, by_test ? tnear_ : snear_, by_test ? snear_ : tnear_);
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
  const PointMatrix<T, SpaceDim>& nx = normals(b.nx, t.test_normal, b.nxs);
  const PointMatrix<T, SpaceDim>& ny = normals(b.ny, t.trial_normal, b.nys);
  const Index n = b.x.cols();
  b.k.setZero(Index(t.kernel_rows) * t.kernel_cols, n);
  for (Index first = 0; first < n; first += kernel_piece) {
    const Index m = std::min(kernel_piece, n - first);
    t.kernel->evaluate({b.x.middleCols(first, m), b.y.middleCols(first, m), nx.middleCols(first, m),
                        ny.middleCols(first, m), b.d.middleCols(first, m)},
                       b.k.middleCols(first, m));
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::product_batch(bool by_test, const Data& one, const std::vector<const Data*>& others,
                                                  T distance, Buffers& b) const {
  std::vector<Index> offset(others.size() + 1, 0);
  for (std::size_t k = 0; k < others.size(); ++k) offset[k + 1] = offset[k] + others[k]->points.cols();
  const Index nt = by_test ? one.points.cols() : offset.back(), ns = by_test ? offset.back() : one.points.cols();
  const Index n = nt * ns;
  // The pairs: test point i with trial point j at column i + nt j.
  b.x.resize(SpaceDim, n), b.y.resize(SpaceDim, n), b.nx.resize(SpaceDim, n), b.ny.resize(SpaceDim, n);
  const auto pairs = [&](const Data& td, Index row, const Data& sd, Index col) {  // the pairs of a batch of two cells
    const Index m = td.points.cols();
    for (Index j = 0; j < sd.points.cols(); ++j) {
      const Index at = row + nt * (col + j);
      b.x.middleCols(at, m) = td.points;
      b.nx.middleCols(at, m) = td.normals;
      b.y.middleCols(at, m).colwise() = sd.points.col(j);
      b.ny.middleCols(at, m).colwise() = sd.normals.col(j);
    }
  };
  for (std::size_t k = 0; k < others.size(); ++k)
    by_test ? pairs(one, 0, *others[k], offset[k]) : pairs(*others[k], offset[k], one, 0);
  b.d = b.x - b.y;
  using Stride = Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>;
  for (std::size_t kernel = 0; kernel < kernels_.size(); ++kernel) {
    if (!b.kernels[kernel] || negligible(*kernels_[kernel], distance)) continue;
    evaluate_kernel(*kernels_[kernel], b);
    int source = -1;  // the entry of the kernel that b.w holds, at test point i and trial point j
    for (std::size_t i = 0; i < integrals_.size(); ++i) {
      const Integral& integral = integrals_[i];
      if (integral.kernel != static_cast<int>(kernel) || !b.integrals[i]) continue;
      const std::size_t test_op = static_cast<std::size_t>(integral.test_op);
      const std::size_t trial_op = static_cast<std::size_t>(integral.trial_op);
      const OperatorValues<T>& of_one = one.values[by_test ? test_op : trial_op];
      for (const ProductEntry& e : *integral.entries) {
        if (e.source != source) {
          b.w = Eigen::Map<const Matrix<Scalar>, 0, Stride>(b.k.data() + e.source, nt, ns,
                                                            Stride(b.k.rows() * nt, b.k.rows()));
          source = e.source;
        }
        // Phi_test K Phi_trial^T, the weights being in the values: one product on the side of `one` for the whole batch.
        const auto one_values = of_one.component((by_test ? e.alpha : e.beta) % of_one.components);
        if (by_test)
          b.left.noalias() = Scalar(T(e.sign)) * (one_values * b.w);
        else
          b.right.noalias() = Scalar(T(e.sign)) * (b.w * one_values.transpose());
        for (std::size_t k = 0; k < others.size(); ++k) {
          const Data& td = by_test ? one : *others[k];
          const Data& sd = by_test ? *others[k] : one;
          const OperatorValues<T>&tval = td.values[test_op], &sval = sd.values[trial_op];
          const int ct = tval.components, cs = sval.components;
          const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
          auto local = b.locals[k * integrals_.size() + i].block((e.alpha / ct) * rt, (e.beta / cs) * rs, rt, rs);
          if (by_test)
            local.noalias() += b.left.middleCols(offset[k], sd.points.cols()) * sval.component(e.beta % cs).transpose();
          else
            local.noalias() += tval.component(e.alpha % ct) * b.right.middleRows(offset[k], td.points.cols());
        }
      }
    }
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::paired_batch(const Data& td, const Data& sd, Buffers& b) const {
  const Index rt = static_cast<Index>(td.dofs.size()), rs = static_cast<Index>(sd.dofs.size());
  for (std::size_t kernel = 0; kernel < kernels_.size(); ++kernel) {
    if (!b.kernels[kernel]) continue;
    evaluate_kernel(*kernels_[kernel], b);
    for (std::size_t i = 0; i < integrals_.size(); ++i) {
      const Integral& integral = integrals_[i];
      if (integral.kernel != static_cast<int>(kernel) || !b.integrals[i]) continue;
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
  Data &td = b.td, &sd = b.sd;
  PointMatrix<T, SpaceDim>& close = b.close;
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
    if (distance >= T(close_distance) * part_size || item.depth >= max_depth) {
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
  Data &td = b.td, &sd = b.sd;
  for (const Leaf& leaf : leaves) {
    fill(tv, ct, leaf.t, rt, tops_, td);
    fill(sv, cs, leaf.s, rs, sops_, sd);
    product_batch(true, td, {&sd}, leaf.distance, b);
  }
}

template <class Scalar, class Model>
void GroupAssembler<Scalar, Model>::scatter(const PlacedCell& test, const PlacedCell& trial,
                                            const Matrix<Scalar>* locals, const Targets& targets, Buffers& b) const {
  const Index rt = static_cast<Index>(test.at.size()), rs = static_cast<Index>(trial.at.size());
  for (const GroupTarget<Scalar>& to : targets) {
    const Combination& sum = combinations_[static_cast<std::size_t>(to.combination)];
    if (sum.empty()) continue;  // a block with local terms only
    b.sum = sum[0].second * locals[sum[0].first];
    for (std::size_t i = 1; i < sum.size(); ++i)
      b.sum += sum[i].second * locals[sum[i].first];
    for (int cs = 0; cs < scopies_; ++cs)
      for (Index j = 0; j < rs; ++j) {
        const Index col = trial.at[static_cast<std::size_t>(j)];
        if (col < 0) continue;
        Scalar* const column = to.data + to.stride * (cs * to.copy_cols + col);
        for (int ct = 0; ct < tcopies_; ++ct)
          for (Index i = 0; i < rt; ++i) {
            const Index row = test.at[static_cast<std::size_t>(i)];
            if (row >= 0) column[ct * to.copy_rows + row] += b.sum(ct * rt + i, cs * rs + j);
          }
      }
  }
}

}  // namespace fe::detail
