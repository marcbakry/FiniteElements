#pragma once
/// \file
/// The entries of a boundary operator between any rows and columns, for the H-matrices of module linalg: the pairs of
/// cells of the supports of these functions, integrated as in the dense assembly. And the cluster trees of its fields.

#include <Eigen/SparseCore>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/detail/assembly_impl.hpp"
#include "fe/bem/detail/block_assembly.hpp"
#include "fe/linalg/cluster_tree.hpp"
#include "fe/linalg/generator.hpp"

namespace fe::detail {

/// One side of an operator, its test or its trial fields one after the other: which functions of the spaces a row (or a
/// column) combines, and the cells of each of them.
template <class T, int SpaceDim>
class FieldFunctions {
  using Field = BoundaryField<T, SpaceDim>;

 public:
  /// Adds a field: its functions follow those of the fields before.
  void add(const Field& field) {
    const auto& space = *field.space;
    Entry entry;
    entry.field = &field;
    entry.first = size_;
    entry.per_copy = field.basis ? field.basis->cols() : space.num_dofs();
    size_ += field.copies * entry.per_copy;
    const auto known =
        std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.field->space == field.space; });
    if (known != entries_.end()) {
      entry.cells = known->cells;
    } else {
      auto cells = std::make_shared<std::vector<std::vector<Index>>>(static_cast<std::size_t>(space.num_dofs()));
      for (Index c = 0; c < space.mesh().num_cells(); ++c)
        for (const Index dof : space.cell_dofs(c)) (*cells)[static_cast<std::size_t>(dof)].push_back(c);
      entry.cells = std::move(cells);
    }
    entries_.push_back(std::move(entry));
  }

  Index size() const noexcept { return size_; }
  int num_fields() const noexcept { return static_cast<int>(entries_.size()); }
  const Field& field(int f) const { return *entries_[static_cast<std::size_t>(f)].field; }

  /// The functions of a field among some rows of the operator.
  struct Selection {
    /// Row `row` of the block asked for has weight x (function dofs[place] of the space, copy `copy`).
    struct Part {
      Index row;
      int copy;
      Index place;
      T weight;
    };
    std::vector<Part> parts;
    std::vector<Index> dofs;        ///< of the space, sorted
    std::vector<PlacedCell> cells;  ///< those of their supports, the places being those in dofs
  };
  Selection select(int f, IndexList rows) const {
    const Entry& e = entries_[static_cast<std::size_t>(f)];
    Selection s;
    for (Index k = 0; k < rows.size(); ++k) {
      const Index local = rows[k] - e.first;
      if (local < 0 || local >= e.field->copies * e.per_copy) continue;
      const int copy = static_cast<int>(local / e.per_copy);
      const Index function = local % e.per_copy;
      if (!e.field->basis)
        s.parts.push_back({k, copy, function, T(1)});
      else
        for (typename Eigen::SparseMatrix<T>::InnerIterator it(*e.field->basis, static_cast<int>(function)); it; ++it)
          s.parts.push_back({k, copy, it.index(), it.value()});
    }
    for (const auto& part : s.parts) s.dofs.push_back(part.place);
    std::sort(s.dofs.begin(), s.dofs.end());
    s.dofs.erase(std::unique(s.dofs.begin(), s.dofs.end()), s.dofs.end());
    const auto place = [&](Index dof) {
      const auto at = std::lower_bound(s.dofs.begin(), s.dofs.end(), dof);
      return at != s.dofs.end() && *at == dof ? static_cast<Index>(at - s.dofs.begin()) : Index(-1);
    };
    for (auto& part : s.parts) part.place = place(part.place);
    std::vector<Index> cells;
    for (const Index dof : s.dofs) {
      const std::vector<Index>& around = (*e.cells)[static_cast<std::size_t>(dof)];
      cells.insert(cells.end(), around.begin(), around.end());
    }
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    for (const Index c : cells) {
      PlacedCell cell{c, {}};
      for (const Index dof : e.field->space->cell_dofs(c)) cell.at.push_back(place(dof));
      s.cells.push_back(std::move(cell));
    }
    return s;
  }

  /// The cluster tree of the functions: the centres of their supports, and their half-sizes as radii.
  std::shared_ptr<const ClusterTree<T>> tree(const ClusterOptions& options) const {
    Matrix<T> points(SpaceDim, size_);
    Vector<T> radii(size_);
    for (const Entry& e : entries_) {
      const CellBalls<T, SpaceDim> balls = cell_balls(e.field->space->mesh());
      for (Index i = 0; i < e.per_copy; ++i) {
        Eigen::Matrix<T, SpaceDim, 1> lower, upper;
        lower.setConstant(std::numeric_limits<T>::max()), upper.setConstant(std::numeric_limits<T>::lowest());
        const auto add_support = [&](Index dof) {
          for (const Index c : (*e.cells)[static_cast<std::size_t>(dof)]) {
            lower = lower.cwiseMin((balls.centre.col(c).array() - balls.radius(c)).matrix());
            upper = upper.cwiseMax((balls.centre.col(c).array() + balls.radius(c)).matrix());
          }
        };
        if (!e.field->basis)
          add_support(i);
        else
          for (typename Eigen::SparseMatrix<T>::InnerIterator it(*e.field->basis, static_cast<int>(i)); it; ++it)
            add_support(it.index());
        if (!(lower(0) <= upper(0))) lower.setZero(), upper.setZero();  // an empty column of a basis
        for (int copy = 0; copy < e.field->copies; ++copy) {
          points.col(e.first + copy * e.per_copy + i) = (lower + upper) / 2;
          radii(e.first + copy * e.per_copy + i) = (upper - lower).maxCoeff() / 2;
        }
      }
    }
    return std::make_shared<const ClusterTree<T>>(points, radii, options);
  }

 private:
  struct Entry {
    const Field* field = nullptr;
    Index first = 0, per_copy = 0;
    std::shared_ptr<const std::vector<std::vector<Index>>> cells;  ///< of each function of the space
  };
  std::vector<Entry> entries_;
  Index size_ = 0;
};

/// The test, or the trial, fields of an operator: field f, or all of them when f = -1.
template <class Scalar, class Model>
FieldFunctions<typename Model::Real, Model::space_dim> functions_of(const BoundaryOperator<Scalar, Model>& op,
                                                                    bool test, int f) {
  FieldFunctions<typename Model::Real, Model::space_dim> out;
  for (int k = 0; k < (test ? op.num_tests() : op.num_trials()); ++k)
    if (f < 0 || f == k) out.add(test ? op.test(k) : op.trial(k));
  return out;
}

/// The block (test, trial) of an operator, or the whole operator with -1 and -1. Keeps the address of the operator.
template <class Scalar, class Model>
class OperatorGenerator final : public MatrixGenerator<Scalar> {
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  using Functions = FieldFunctions<T, SpaceDim>;

 public:
  OperatorGenerator(const BoundaryOperator<Scalar, Model>& op, int test, int trial, int threads)
      : rows_(functions_of(op, true, test)), cols_(functions_of(op, false, trial)) {
    struct Group {
      const BoundaryField<T, SpaceDim>*test, *trial;
      std::shared_ptr<GroupAssembler<Scalar, Model>> assembler;
    };
    std::vector<Group> groups;  // the blocks between the same spaces share the values of their cells
    decay_ = std::numeric_limits<double>::infinity();
    for (int i = 0; i < rows_.num_fields(); ++i)
      for (int j = 0; j < cols_.num_fields(); ++j) {
        const int ti = test < 0 ? i : test, tj = trial < 0 ? j : trial;
        const auto &tf = rows_.field(i), &sf = cols_.field(j);
        Block block{i, j, 0, nullptr, {}};
        std::vector<const BemTerm<Scalar, T, SpaceDim>*> terms;
        for (const auto& t : op.terms())
          if (t.test == ti && t.trial == tj) terms.push_back(&t), decay_ = std::min(decay_, double(t.info.decay));
        if (!terms.empty()) {
          auto group = std::find_if(groups.begin(), groups.end(), [&](const Group& g) {
            return g.test->space == tf.space && g.test->copies == tf.copies && g.trial->space == sf.space &&
                   g.trial->copies == sf.copies;
          });
          if (group == groups.end())
            group = groups.insert(
                groups.end(),
                {&tf, &sf, std::make_shared<GroupAssembler<Scalar, Model>>(tf, sf, op.quadrature(), threads)});
          block.combination = group->assembler->add_block(terms);
          block.assembler = group->assembler;
        }
        std::vector<Eigen::Triplet<Scalar, Index>> local;
        for (const auto& t : op.local_terms())
          if (t.test == ti && t.trial == tj)
            for_each_local(tf, sf, t, [&](Index r, Index c, const Scalar& value) { local.emplace_back(r, c, value); });
        if (!local.empty()) {
          block.local.resize(tf.space->num_dofs(), sf.space->num_dofs());
          block.local.setFromTriplets(local.begin(), local.end());
        }
        if (block.assembler || block.local.nonZeros() > 0) blocks_.push_back(std::move(block));
      }
    for (const Group& g : groups) g.assembler->prepare();
  }

  Index rows() const override { return rows_.size(); }
  Index cols() const override { return cols_.size(); }
  const Functions& row_functions() const noexcept { return rows_; }
  const Functions& col_functions() const noexcept { return cols_; }

  void entries(IndexList rows, IndexList cols, MatrixOut<Scalar> out) const override {
    out.setZero();
    std::vector<typename Functions::Selection> tests, trials;
    for (int i = 0; i < rows_.num_fields(); ++i) tests.push_back(rows_.select(i, rows));
    for (int j = 0; j < cols_.num_fields(); ++j) trials.push_back(cols_.select(j, cols));
    Matrix<Scalar> values;  // between the functions of the spaces
    for (const Block& block : blocks_) {
      const auto& test = tests[static_cast<std::size_t>(block.test)];
      const auto& trial = trials[static_cast<std::size_t>(block.trial)];
      if (test.parts.empty() || trial.parts.empty()) continue;
      const Index m = static_cast<Index>(test.dofs.size()), n = static_cast<Index>(trial.dofs.size());
      const int copies_t = rows_.field(block.test).copies, copies_s = cols_.field(block.trial).copies;
      values.setZero(copies_t * m, copies_s * n);
      if (block.assembler)
        block.assembler->add_entries(test.cells, trial.cells, {block.combination, values.data(), copies_t * m, m, n});
      if (block.local.nonZeros() > 0)
        for (Index j = 0; j < n; ++j)
          for (typename Local::InnerIterator it(block.local, trial.dofs[static_cast<std::size_t>(j)]); it; ++it) {
            const auto at = std::lower_bound(test.dofs.begin(), test.dofs.end(), it.index());
            if (at == test.dofs.end() || *at != it.index()) continue;
            for (int copy = 0; copy < copies_t; ++copy)
              values(copy * m + (at - test.dofs.begin()), copy * n + j) += it.value();
          }
      for (const auto& c : trial.parts)
        for (const auto& r : test.parts)
          out(r.row, c.row) += Scalar(r.weight * c.weight) * values(r.copy * m + r.place, c.copy * n + c.place);
    }
  }

  /// When every kernel decays: the entries between two boxes are below exp(-decay x distance) times the largest ones.
  /// The local terms are between functions whose supports meet.
  bool negligible(const Box& row_box, const Box& col_box, double tolerance) const override {
    if (!(decay_ > 0)) return false;
    const double d = distance(row_box, col_box);
    return d > 0 && std::exp(-decay_ * d) < tolerance;
  }

 private:
  using Local = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, Index>;
  struct Block {
    int test, trial, combination;
    std::shared_ptr<const GroupAssembler<Scalar, Model>> assembler;  ///< null without double integral
    Local local;                                                     ///< the local terms of a copy
  };

  Functions rows_, cols_;
  std::vector<Block> blocks_;
  double decay_;  ///< the smallest one of the kernels; infinite without kernel
};

/// The cluster trees of the rows and of the columns of a generator: the same one when their fields are the same.
template <class Scalar, class Model>
auto trees_of(const OperatorGenerator<Scalar, Model>& g, const ClusterOptions& options) {
  const auto &rows = g.row_functions(), &cols = g.col_functions();
  bool same = rows.num_fields() == cols.num_fields();
  for (int f = 0; same && f < rows.num_fields(); ++f)
    same = rows.field(f).space == cols.field(f).space && rows.field(f).copies == cols.field(f).copies &&
           rows.field(f).basis == cols.field(f).basis;
  const auto tree = rows.tree(options);
  return std::make_pair(tree, same ? tree : cols.tree(options));
}

}  // namespace fe::detail
