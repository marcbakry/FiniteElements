#pragma once
/// \file
/// The loop of the assembly: the cells and facets that the terms of a bilinear form, of a linear form or of both reach,
/// their local matrices and right sides, and their addition through the sinks of storage.hpp, on one thread or several.
/// The operator terms integrate over the cells of the mesh of the spaces or of meshes derived from it; a space on the
/// source mesh of a derived mesh is evaluated in the source cell of each cell.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <vector>

#include "fe/mesh/operations.hpp"

#include "fe/assembly/detail/operators.hpp"
#include "fe/assembly/detail/storage.hpp"
#include "fe/assembly/forms.hpp"

namespace fe {
namespace detail {

/// A storage that receives nothing (a form that is not assembled).
struct NoSink {};

/// The number of threads of AssemblyOptions::threads: 0 for every hardware thread. Throws for a negative number.
inline int thread_count(int threads, const char* where) {
  if (threads < 0)
    invalid_argument(std::string(where) + ": the number of threads is negative (" + std::to_string(threads) + ")");
  if (threads == 0) return std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  return threads;
}

/// n followed by the singular or the plural, for the messages.
inline std::string counted(Index n, const char* one, const char* many) {
  return std::to_string(n) + " " + (n == 1 ? one : many);
}

/// Assembles a bilinear form, a linear form on the same test space, or both in one pass (a or l may be null). The terms
/// on the mesh of the spaces (operator terms and kernels) need both spaces on it, which the forms check; the operator
/// terms on derived meshes may have their spaces on different meshes.
template <class Scalar, class TestSpace, class TrialSpace>
class Assembler {
  using TestTraits = SpaceTraits<TestSpace>;
  using TrialTraits = SpaceTraits<TrialSpace>;
  using T = typename TestTraits::Real;
  static constexpr int Dim = TestTraits::dim;
  static constexpr int TrialDim = TrialTraits::dim;
  static constexpr int MaxDim = Dim > TrialDim ? Dim : TrialDim;
  static constexpr int SpaceDim = TestTraits::space_dim;
  using Bilinear = BilinearForm<Scalar, TestSpace, TrialSpace>;
  using Linear = LinearForm<Scalar, TestSpace>;
  using TestValues = typename TestTraits::Values;
  using TrialValues = typename TrialTraits::Values;
  using MeshType = Mesh<T, Dim, SpaceDim>;

 public:
  Assembler(const Bilinear* a, const Linear* l, int threads, const char* where)
      : a_(a), l_(l), threads_(thread_count(threads, where)), where_(where) {
    FE_ASSERT(a != nullptr || l != nullptr);
    test_ = a ? &a->test() : &l->test();
    if (a) trial_ = &a->trial();
    shared_ = same_trial();
    columns_ = l ? l->columns() : 0;
    degree_ = a ? a->degree() : l->degree();
    FE_ASSERT(!a || !l || a->degree() == l->degree());
    build_items();
  }

  Index rows() const noexcept { return TestTraits::num_dofs(*test_); }
  Index cols() const noexcept { return trial_ ? TrialTraits::num_dofs(*trial_) : 0; }
  int columns() const noexcept { return columns_; }
  std::vector<Index> row_starts() const { return starts(*test_); }
  std::vector<Index> col_starts() const { return starts(*trial_); }

  /// Calls f(rows, cols) with the DOFs of every local matrix of the bilinear form, as the assembly adds it.
  template <class F>
  void blocks(F&& f) const {
    std::vector<Index> rows, cols;
    for (const Item& item : items_) {
      if (!item.matrix) continue;
      rows.clear();
      cols.clear();
      const bool derived = item.region == Region::derived;
      TestTraits::cell_dofs(*test_, derived ? item.test_cell : item.cell, rows);
      TrialTraits::cell_dofs(*trial_, derived ? item.trial_cell : item.cell, cols);
      if (item.region == Region::interior) {
        TestTraits::cell_dofs(*test_, item.across, rows);
        TrialTraits::cell_dofs(*trial_, item.across, cols);
      }
      f(Span<Index>(rows.data(), static_cast<Index>(rows.size())),
        Span<Index>(cols.data(), static_cast<Index>(cols.size())));
    }
  }

  /// Computes every local matrix and right side and adds them through the sinks (NoSink for a form not assembled).
  /// With NoSink for the matrix, the local matrices are not computed, and the items without right sides are skipped.
  template <class MatrixSink, class RhsSink>
  void run(MatrixSink& A, RhsSink& B) const {
    constexpr bool matrices = !std::is_same_v<MatrixSink, NoSink>;
    const std::size_t n = items_.size();
    if (threads_ == 1 || n <= 1) {
      Workspace ws(*this);
      for (const Item& item : items_) {
        if (!matrices && !item.rhs) continue;
        compute(item, ws, matrices);
        emit(item, ws.rows_view, ws.cols_view, ws.local.data(), ws.rhs.data(), A, B);
      }
      return;
    }
    std::vector<Buffer> buffers(static_cast<std::size_t>(threads_));
    rounds(
        [&](const Item& item, Workspace& ws, int t) {
          if (!matrices && !item.rhs) return;
          compute(item, ws, matrices);
          buffers[static_cast<std::size_t>(t)].record(item, ws, columns_, matrices);
        },
        [&](int t) {
          Buffer& buffer = buffers[static_cast<std::size_t>(t)];
          buffer.replay(*this, A, B);
          buffer.clear();
        });
  }

  // --- The products of matrix_free.hpp ---

  /// Adds the product of the matrix of the bilinear form with `columns` columns, item after item, without the matrix:
  /// gather(cols, xlocal) puts the entries at the columns of an item into xlocal (cols.size() x columns), and
  /// scatter(rows, values) adds its local product, rows.size() x columns entries by columns. The local products are
  /// scattered in the order of the items for any number of threads.
  template <class Gather, class Scatter>
  void products(Index columns, Gather&& gather, Scatter&& scatter) const {
    FE_ASSERT(a_ != nullptr && l_ == nullptr);
    const std::size_t n = items_.size();
    if (threads_ == 1 || n <= 1) {
      Workspace ws(*this);
      for (const Item& item : items_) {
        product(item, gather, columns, ws);
        scatter(ws.rows_view, static_cast<const Scalar*>(ws.ylocal.data()));
      }
      return;
    }
    std::vector<ProductBuffer> buffers(static_cast<std::size_t>(threads_));
    rounds(
        [&](const Item& item, Workspace& ws, int t) {
          product(item, gather, columns, ws);
          buffers[static_cast<std::size_t>(t)].record(ws);
        },
        [&](int t) {
          ProductBuffer& buffer = buffers[static_cast<std::size_t>(t)];
          buffer.replay(scatter, columns);
          buffer.clear();
        });
  }

  // --- The error functions of errors.hpp ---

  /// Adds to l the term of an error function: the operator op on field `field`, on the cells of `domain` with the given
  /// colours, with the datum `exact`. The checks of LinearForm::add, the messages prefixed by `where`.
  template <class Domain, class F>
  static void add_error_term(Linear& l, int field, Operator op, const Domain& domain, F&& exact,
                             const std::vector<int>& colors, const char* where) {
    l.add_term(field, op, domain, std::forward<F>(exact), colors, 0, where, "");
  }

  /// For an engine of a linear form alone with one operator term (add_error_term): entry c of `out`, for each cell c of
  /// the integration mesh that the term reaches, becomes the rule applied to |B x - f|^2 on that cell, B the operator
  /// of the term on its field, f its datum and x the coefficients of the space. The other entries are left as they
  /// are. The threads share the cells, each writing the entries of its own cells, so the entries do not depend on
  /// them.
  void error_squares(const Eigen::Ref<const Vector<Scalar>>& x, Eigen::Ref<Vector<T>> out) const {
    FE_ASSERT(a_ == nullptr && l_ != nullptr && l_->operator_terms_.size() == 1 && l_->kernel_terms_.empty());
    FE_ASSERT(x.size() == rows());
    const std::size_t n = items_.size();
    const auto work = [&](Workspace& ws, std::size_t begin, std::size_t end) {
      for (std::size_t i = begin; i < end; ++i) out(items_[i].cell) = error_square(items_[i], x, ws);
    };
    const std::size_t p = std::min(n, static_cast<std::size_t>(threads_));
    if (p <= 1) {
      Workspace ws(*this);
      work(ws, 0, n);
      return;
    }
    // One contiguous range of cells per thread; the workspaces are made before any thread starts.
    std::vector<std::unique_ptr<Workspace>> spaces;
    for (std::size_t t = 0; t < p; ++t) spaces.push_back(std::make_unique<Workspace>(*this));
    std::vector<std::exception_ptr> errors(p);
    const auto task = [&](std::size_t t) {
      try {
        work(*spaces[t], n * t / p, n * (t + 1) / p);
      } catch (...) {
        errors[t] = std::current_exception();
      }
    };
    std::vector<std::thread> pool;
    try {
      for (std::size_t t = 1; t < p; ++t) pool.emplace_back(task, t);
    } catch (...) {
      for (std::thread& thread : pool) thread.join();
      throw;
    }
    task(0);
    for (std::thread& thread : pool) thread.join();
    for (const std::exception_ptr& error : errors)
      if (error) std::rethrow_exception(error);
  }

 private:
  struct Item {
    Region region;
    bool matrix;  ///< the bilinear form has terms here
    bool rhs;     ///< the linear form has terms here
    int facet;
    int color;
    int facet_across;
    Index cell;  ///< the cell of the mesh of the spaces, or of the derived mesh
    Index across;
    int domain = -1;  ///< derived: the index in domains_
    Index test_cell = -1, trial_cell = -1;  ///< derived: the cells of the spaces, on their own meshes
  };

  /// A derived mesh that operator terms integrate on.
  struct DomainInfo {
    const void* mesh;  ///< the DerivedMesh<T, dim, SpaceDim>
    int dim;
    bool test_on = false, trial_on = false;  ///< the space lives on the derived mesh itself (else on its source)
    bool normals = false;                    ///< a term needs the normals of its cells
    std::array<const void*, num_shapes> rules{};  ///< QuadratureRule<T, dim> per shape
  };

  /// The values and buffers of one thread.
  struct Workspace {
    explicit Workspace(const Assembler& e) {
      test.emplace(*e.test_);
      t = &*test;
      if (e.interior_) {
        test_across.emplace(*e.test_);
        ta = &*test_across;
      }
      if (e.trial_ != nullptr) {
        if constexpr (std::is_same_v<TestSpace, TrialSpace>) {
          if (e.shared_) {
            s = t;
            sa = ta;
            return;
          }
        }
        trial.emplace(*e.trial_);
        s = &*trial;
        if (e.interior_) {
          trial_across.emplace(*e.trial_);
          sa = &*trial_across;
        }
      }
    }
    Workspace(const Workspace&) = delete;

    std::optional<TestValues> test, test_across;
    std::optional<TrialValues> trial, trial_across;
    TestValues* t = nullptr;
    TestValues* ta = nullptr;
    TrialValues* s = nullptr;
    TrialValues* sa = nullptr;
    Matrix<Scalar> local, rhs, kernel_local, kernel_rhs;
    std::vector<Index> rows, cols;
    Span<Index> rows_view, cols_view;
    TermBuffers<Scalar, T> buffers;
    // The geometry of the cells of derived meshes, and the reference points of the spaces in their source cells.
    Matrix<T> x, normals;
    Vector<T> w, det;
    std::tuple<std::vector<Jacobian<T, SpaceDim, 1>>, std::vector<Jacobian<T, SpaceDim, 2>>,
               std::vector<Jacobian<T, SpaceDim, 3>>>
        jacobians;
    PointMatrix<T, Dim> xi_test;
    PointMatrix<T, TrialDim> xi_trial;
    Vector<Scalar> coefficients;  ///< the error functions: the coefficients of the field on a cell
    Matrix<Scalar> xlocal, ylocal;  ///< the products: the entries at the columns of an item, and its local product
  };

  /// Local matrices and right sides of one thread, kept until the round ends.
  struct Buffer {
    struct Record {
      std::size_t dofs;  ///< rows, then columns
      Index rows, cols;
      std::size_t values;  ///< matrix, then right sides
    };
    std::vector<Record> records;
    std::vector<const Item*> items;
    std::vector<Index> dofs;
    std::vector<Scalar> values;

    void record(const Item& item, const Workspace& ws, int columns, bool matrices) {
      const bool matrix = item.matrix && matrices;
      const Index m = ws.rows_view.size();
      const Index n = matrix ? ws.cols_view.size() : 0;
      records.push_back(Record{dofs.size(), m, n, values.size()});
      dofs.insert(dofs.end(), ws.rows_view.begin(), ws.rows_view.end());
      if (matrix) dofs.insert(dofs.end(), ws.cols_view.begin(), ws.cols_view.end());
      if (matrix) values.insert(values.end(), ws.local.data(), ws.local.data() + m * n);
      if (item.rhs) values.insert(values.end(), ws.rhs.data(), ws.rhs.data() + m * columns);
      items.push_back(&item);
    }
    template <class MatrixSink, class RhsSink>
    void replay(const Assembler& e, MatrixSink& A, RhsSink& B) const {
      for (std::size_t k = 0; k < records.size(); ++k) {
        const Record& r = records[k];
        const Item& item = *items[k];
        const Span<Index> rows(dofs.data() + r.dofs, r.rows);
        const Span<Index> cols(dofs.data() + r.dofs + static_cast<std::size_t>(r.rows), r.cols);
        const Scalar* matrix = values.data() + r.values;
        const Scalar* rhs = matrix + r.rows * r.cols;  // no columns when the matrix is not recorded
        e.emit(item, rows, cols, matrix, rhs, A, B);
      }
    }
    void clear() {
      records.clear();
      dofs.clear();
      values.clear();
      items.clear();
    }
  };

  /// Local products of one thread, kept until the round ends: the rows of each, and its values by columns.
  struct ProductBuffer {
    std::vector<Index> sizes;
    std::vector<Index> dofs;
    std::vector<Scalar> values;

    void record(const Workspace& ws) {
      sizes.push_back(ws.rows_view.size());
      dofs.insert(dofs.end(), ws.rows_view.begin(), ws.rows_view.end());
      values.insert(values.end(), ws.ylocal.data(), ws.ylocal.data() + ws.ylocal.size());
    }
    template <class Scatter>
    void replay(Scatter& scatter, Index columns) const {
      std::size_t dof = 0, value = 0;
      for (const Index m : sizes) {
        scatter(Span<Index>(dofs.data() + dof, m), values.data() + value);
        dof += static_cast<std::size_t>(m);
        value += static_cast<std::size_t>(m * columns);
      }
    }
    void clear() {
      sizes.clear();
      dofs.clear();
      values.clear();
    }
  };

  /// The items in rounds over the threads: each thread calls work(item, ws, t) on a contiguous chunk of items with its
  /// own workspace, then flush(t) is called for every thread in order once they have all finished, so that what the
  /// threads keep is added in the order of the items, whatever their timing.
  template <class Work, class Flush>
  void rounds(Work&& work, Flush&& flush) const {
    const std::size_t n = items_.size();
    const int p = threads_;
    std::vector<std::unique_ptr<Workspace>> spaces;
    for (int t = 0; t < p; ++t) spaces.push_back(std::make_unique<Workspace>(*this));
    const std::size_t chunk = 256;
    for (std::size_t start = 0; start < n; start += chunk * static_cast<std::size_t>(p)) {
      std::vector<std::exception_ptr> errors(static_cast<std::size_t>(p));
      const auto task = [&](int t) {
        try {
          const std::size_t begin = std::min(n, start + chunk * static_cast<std::size_t>(t));
          const std::size_t end = std::min(n, begin + chunk);
          Workspace& ws = *spaces[static_cast<std::size_t>(t)];
          for (std::size_t i = begin; i < end; ++i) work(items_[i], ws, t);
        } catch (...) {
          errors[static_cast<std::size_t>(t)] = std::current_exception();
        }
      };
      std::vector<std::thread> pool;
      try {
        for (int t = 1; t < p; ++t) pool.emplace_back(task, t);
      } catch (...) {
        for (std::thread& thread : pool) thread.join();
        throw;
      }
      task(0);
      for (std::thread& thread : pool) thread.join();
      for (const std::exception_ptr& error : errors)
        if (error) std::rethrow_exception(error);
      for (int t = 0; t < p; ++t) flush(t);
    }
  }

  template <class MatrixSink, class RhsSink>
  void emit(const Item& item, Span<Index> rows, Span<Index> cols, const Scalar* matrix, const Scalar* rhs,
            MatrixSink& A, RhsSink& B) const {
    if constexpr (!std::is_same_v<MatrixSink, NoSink>)
      if (item.matrix) add_local(A, rows, cols, matrix);
    if constexpr (!std::is_same_v<RhsSink, NoSink>)
      if (item.rhs) add_local_rhs(B, rows, rhs, columns_);
  }

  bool same_trial() const noexcept {
    if constexpr (std::is_same_v<TestSpace, TrialSpace>)
      return trial_ != nullptr && trial_ == test_;
    else
      return false;
  }

  template <class Space>
  static std::vector<Index> starts(const Space& space) {
    using Traits = SpaceTraits<Space>;
    std::vector<Index> result;
    for (int f = 0; f < Traits::num_fields(space); ++f) result.push_back(Traits::offset(space, f));
    result.push_back(Traits::num_dofs(space));
    return result;
  }

  static bool selects(const std::vector<int>& colors, int color) {
    return colors.empty() || std::find(colors.begin(), colors.end(), color) != colors.end();
  }

  /// True if a term of a form of the given region applies to an entity of the given colour (derived: of the derived
  /// mesh `mesh`).
  template <class Form>
  static bool reaches(const Form* form, Region region, int color, const void* mesh = nullptr) {
    if (form == nullptr) return false;
    if (region == Region::cells || region == Region::derived)
      for (const auto& term : form->operator_terms_)
        if (term.domain.derived == (region == Region::derived) && (mesh == nullptr || term.domain.mesh == mesh) &&
            selects(term.colors, color))
          return true;
    for (const auto& term : form->kernel_terms_)
      if (term.region == region && selects(term.colors, color)) return true;
    return false;
  }
  template <class Form>
  static bool has_region(const Form* form, Region region) {
    if (form == nullptr) return false;
    if (region == Region::cells)
      for (const auto& term : form->operator_terms_)
        if (!term.domain.derived) return true;
    for (const auto& term : form->kernel_terms_)
      if (term.region == region) return true;
    return false;
  }

  /// Calls f(std::integral_constant<int, E>()) for the dimension E of the cells of a derived mesh (0 to MaxDim).
  template <class F>
  static void dispatch(int dim, F&& f) {
    switch (dim) {
      case 0:
        f(std::integral_constant<int, 0>());
        break;
      case 1:
        if constexpr (MaxDim >= 1) f(std::integral_constant<int, 1>());
        break;
      case 2:
        if constexpr (MaxDim >= 2) f(std::integral_constant<int, 2>());
        break;
      case 3:
        if constexpr (MaxDim >= 3) f(std::integral_constant<int, 3>());
        break;
      default:
        FE_ASSERT(false);
    }
  }

  static bool needs_normal(Operator op) noexcept {
    return op == Operator::normal_derivative || op == Operator::normal_component ||
           op == Operator::tangential_component || op == Operator::curlS;
  }

  /// The derived meshes of the operator terms of both forms, in the order of the terms.
  void collect_domains() {
    const auto add = [this](const TermDomain& d, bool normal) {
      if (!d.derived) return;
      auto it = std::find_if(domains_.begin(), domains_.end(), [&d](const DomainInfo& x) { return x.mesh == d.mesh; });
      if (it == domains_.end()) {
        domains_.push_back(DomainInfo{d.mesh, d.dim});
        it = domains_.end() - 1;
        DomainInfo& info = *it;
        dispatch(d.dim, [&](auto e) {
          constexpr int E = decltype(e)::value;
          const auto& derived = *static_cast<const DerivedMesh<T, E, SpaceDim>*>(d.mesh);
          info.test_on = on_mesh(*test_, derived.mesh);
          info.trial_on = trial_ != nullptr && on_mesh(*trial_, derived.mesh);
        });
      }
      it->normals = it->normals || normal;
    };
    if (a_)
      for (const auto& term : a_->operator_terms_)
        add(term.domain, needs_normal(term.test_op) || needs_normal(term.trial_op));
    if (l_)
      for (const auto& term : l_->operator_terms_) add(term.domain, needs_normal(term.test_op));
  }

  void build_items() {
    const MeshType& mesh = TestTraits::mesh(*test_);
    const std::vector<int>& cell_colors = mesh.colors(Dim);
    if (has_region(a_, Region::cells) || has_region(l_, Region::cells))
      for (Index cell = 0; cell < mesh.num_cells(); ++cell) {
        const int color = cell_colors[static_cast<std::size_t>(cell)];
        const bool matrix = reaches(a_, Region::cells, color);
        const bool rhs = reaches(l_, Region::cells, color);
        if (matrix || rhs) items_.push_back(Item{Region::cells, matrix, rhs, -1, color, -1, cell, -1});
      }
    const bool boundary = has_region(a_, Region::boundary) || has_region(l_, Region::boundary);
    interior_ = has_region(a_, Region::interior) || has_region(l_, Region::interior);
    if (boundary || interior_) {
      const std::vector<int>& facet_colors = mesh.colors(Dim - 1);
      const Index facets = mesh.num_entities(Dim - 1);
      for (int pass = 0; pass < 2; ++pass) {  // boundary facets first, then interior facets
        const Region region = pass == 0 ? Region::boundary : Region::interior;
        if (pass == 0 ? !boundary : !interior_) continue;
        for (Index f = 0; f < facets; ++f) {
          // The colours of dimension 0 are those of the nodes.
          const Index slot = Dim == 1 ? mesh.vertex_node(f) : f;
          const int color = facet_colors[static_cast<std::size_t>(slot)];
          const bool matrix = reaches(a_, region, color);
          const bool rhs = reaches(l_, region, color);
          if (!matrix && !rhs) continue;
          const Span<CellEntity> cells = mesh.entity_cells(Dim - 1, f);
          if (cells.size() > 2) {
            if (region == Region::interior)
              invalid_argument(std::string(where_) + ": facet " + std::to_string(f) + " is a junction of " +
                               std::to_string(cells.size()) + " cells, which the interior terms do not handle");
            continue;
          }
          const Span<CellEntity> across =
              cells.size() == 1 ? mesh.neighbours(cells[0].cell, cells[0].entity) : Span<CellEntity>();
          if (region == Region::boundary) {
            if (cells.size() == 1 && across.size() == 0)
              items_.push_back(Item{region, matrix, rhs, cells[0].entity, color, -1, cells[0].cell, -1});
          } else if (cells.size() == 2) {
            items_.push_back(
                Item{region, matrix, rhs, cells[0].entity, color, cells[1].entity, cells[0].cell, cells[1].cell});
          } else if (across.size() == 1) {  // the fine side of a hanging facet; the coarse side has several cells
            items_.push_back(
                Item{region, matrix, rhs, cells[0].entity, color, across[0].entity, cells[0].cell, across[0].cell});
          }
        }
      }
    }
    // The rules of every shape that the items reach, taken before any thread starts.
    for (const Item& item : items_) {
      const Shape shape = mesh.cell_shape(item.cell);
      if (item.region == Region::cells) {
        auto& rule = cell_rules_[static_cast<std::size_t>(shape)];
        if (rule == nullptr) rule = &quadrature<T, Dim>(shape, degree_);
      } else {
        const Shape facet = reference_element<T, Dim>(shape).entity_shape(Dim - 1, item.facet);
        auto& rule = facet_rules_[static_cast<std::size_t>(facet)];
        if (rule == nullptr) rule = &quadrature<T, Dim - 1>(facet, degree_);
      }
    }
    // The cells of the derived meshes, mesh after mesh, with the cells of the spaces and the rules.
    collect_domains();
    for (std::size_t k = 0; k < domains_.size(); ++k) {
      DomainInfo& info = domains_[k];
      dispatch(info.dim, [&](auto e) {
        constexpr int E = decltype(e)::value;
        const auto& derived = *static_cast<const DerivedMesh<T, E, SpaceDim>*>(info.mesh);
        const std::vector<int>& colors = derived.mesh.colors(E);
        for (Index c = 0; c < derived.mesh.num_cells(); ++c) {
          const int color = colors[static_cast<std::size_t>(c)];
          const bool matrix = reaches(a_, Region::derived, color, info.mesh);
          const bool rhs = reaches(l_, Region::derived, color, info.mesh);
          if (!matrix && !rhs) continue;
          const Index source = info.test_on && (trial_ == nullptr || info.trial_on)
                                   ? -1
                                   : derived.link.cell[static_cast<std::size_t>(c)];
          Item item{Region::derived, matrix, rhs, -1, color, -1, c, -1};
          item.domain = static_cast<int>(k);
          item.test_cell = info.test_on ? c : source;
          item.trial_cell = trial_ == nullptr ? -1 : (info.trial_on ? c : source);
          items_.push_back(item);
          auto& rule = info.rules[static_cast<std::size_t>(derived.mesh.cell_shape(c))];
          if (rule == nullptr) rule = &quadrature<T, E>(derived.mesh.cell_shape(c), degree_);
        }
      });
    }
  }

  /// Places the values of a space on the points of `rule` in cell c of `derived`: on the cell itself when the space
  /// lives on derived.mesh, otherwise in its source cell, with the tabulated values of the facet when the facet has the
  /// parametrisation of the cell (the same points in the same order), and at the points mapped by source_points
  /// otherwise.
  template <int E, class Traits, class Values, class Space, int D>
  void place_space(Values& v, const Space& space, bool on, const DerivedMesh<T, E, SpaceDim>& derived, Index c,
                   Index source, const QuadratureRule<T, E>& rule, const Workspace& ws, PointMatrix<T, D>& xi) const {
    static_assert(D == Traits::dim);
    if constexpr (D == E) {
      FE_ASSERT(on);
      (void)space;
      (void)source;
      (void)xi;
      v.reinit(c, rule);
    } else if constexpr (D > E) {
      FE_ASSERT(!on);
      (void)on;
      if constexpr (E == D - 1) {
        v.reinit(source, derived.link.entity[static_cast<std::size_t>(c)], rule);
        if (E == 0 || same_points(Traits::field(v, 0).points(), ws.x, derived.mesh, c)) return;
      }
      xi.resize(D, rule.size());
      source_points(Traits::mesh(space), derived, c, PointsIn<T, E>(rule.points()), MatrixOut<T>(xi), source);
      v.reinit(source, PointsIn<T, D>(xi));
    } else {
      FE_ASSERT(false);
    }
  }

  /// True if the points of the values are those of the derived cell, in the same order, within sqrt(epsilon) times
  /// the extent of its nodes.
  template <int E>
  static bool same_points(const MatrixView<T>& a, const Matrix<T>& b, const Mesh<T, E, SpaceDim>& mesh, Index c) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    Eigen::Matrix<T, SpaceDim, 1> low = Eigen::Matrix<T, SpaceDim, 1>::Constant(std::numeric_limits<T>::max());
    Eigen::Matrix<T, SpaceDim, 1> high = -low;
    for (const Index node : mesh.cell_nodes(c)) {
      low = low.cwiseMin(mesh.nodes().col(node));
      high = high.cwiseMax(mesh.nodes().col(node));
    }
    const T tolerance = std::sqrt(std::numeric_limits<T>::epsilon()) * (high - low).maxCoeff();
    return (a - b).cwiseAbs().maxCoeff() <= tolerance;
  }

  /// The geometry of cell item.cell of a derived mesh (points, weights, normals when a term needs them) and the values
  /// of the spaces at its points.
  template <int E>
  void place_derived(const Item& item, const DomainInfo& d, Workspace& ws, TermGeometry<T, SpaceDim>& g) const {
    const auto& derived = *static_cast<const DerivedMesh<T, E, SpaceDim>*>(d.mesh);
    const Mesh<T, E, SpaceDim>& mesh = derived.mesh;
    const Index c = item.cell;
    const auto& rule =
        *static_cast<const QuadratureRule<T, E>*>(d.rules[static_cast<std::size_t>(mesh.cell_shape(c))]);
    const int n = rule.size();
    ws.x.resize(SpaceDim, n);
    g.normals = nullptr;
    if constexpr (E >= 1 && E == SpaceDim - 1) {
      if (d.normals) {
        ws.normals.resize(SpaceDim, n);
        mesh.normals(c, rule, MatrixOut<T>(ws.x), MatrixOut<T>(ws.normals));
        g.normals = ws.normals.data();
      } else {
        mesh.map(c, rule, MatrixOut<T>(ws.x));
      }
    } else {
      mesh.map(c, rule, MatrixOut<T>(ws.x));
    }
    ws.w = rule.weights();
    if constexpr (E >= 1) {
      auto& J = std::get<E - 1>(ws.jacobians);
      mesh.jacobians(c, rule, J);
      determinants(J, ws.det);
      ws.w.array() *= ws.det.array().abs();
    }
    g.cell = c;
    g.n = n;
    g.weights = ws.w.data();
    g.points = ws.x.data();
    place_space<E, TestTraits>(*ws.t, *test_, d.test_on, derived, c, item.test_cell, rule, ws, ws.xi_test);
    if (ws.s != nullptr && static_cast<const void*>(ws.s) != static_cast<const void*>(ws.t))
      place_space<E, TrialTraits>(*ws.s, *trial_, d.trial_on, derived, c, item.trial_cell, rule, ws, ws.xi_trial);
  }

  /// An item placed by place(): the geometry of its points, its derived mesh (null on the mesh of the spaces), the
  /// values across an interior facet, and whether the spaces live on the integration mesh (see copy_block).
  struct Placed {
    TermGeometry<T, SpaceDim> g;
    const DomainInfo* domain = nullptr;
    const TestValues* ta = nullptr;
    const TrialValues* sa = nullptr;
    bool on_t = true, on_s = true;
  };

  /// Places the values of the spaces on the points of an item, and its DOFs into ws.rows_view and ws.cols_view: the
  /// part of compute and product before the terms.
  Placed place(const Item& item, Workspace& ws) const {
    const bool distinct = ws.s != nullptr && static_cast<const void*>(ws.s) != static_cast<const void*>(ws.t);
    Placed p;
    TermGeometry<T, SpaceDim>& g = p.g;
    if (item.region == Region::derived) {
      p.domain = &domains_[static_cast<std::size_t>(item.domain)];
      dispatch(p.domain->dim, [&](auto e) { place_derived<decltype(e)::value>(item, *p.domain, ws, g); });
      p.on_t = p.domain->test_on;
      p.on_s = p.domain->trial_on;
    } else if constexpr (Dim == TrialDim) {
      // The terms on the mesh of the spaces: both spaces live on it.
      const MeshType& mesh = TestTraits::mesh(*test_);
      if (item.region == Region::cells) {
        const QuadratureRule<T, Dim>& rule = *cell_rules_[static_cast<std::size_t>(mesh.cell_shape(item.cell))];
        ws.t->reinit(item.cell, rule);
        if (distinct) ws.s->reinit(item.cell, rule);
      } else {
        const Shape facet = reference_element<T, Dim>(mesh.cell_shape(item.cell)).entity_shape(Dim - 1, item.facet);
        const QuadratureRule<T, Dim - 1>& rule = *facet_rules_[static_cast<std::size_t>(facet)];
        ws.t->reinit(item.cell, item.facet, rule);
        if (distinct) ws.s->reinit(item.cell, item.facet, rule);
        if (item.region == Region::interior) {
          ws.ta->reinit_across(item.cell, item.facet, rule);
          if (distinct) ws.sa->reinit_across(item.cell, item.facet, rule);
          p.ta = ws.ta;
          p.sa = ws.sa;
        }
      }
      const auto& first = TestTraits::field(*ws.t, 0);
      g.cell = item.cell;
      g.n = first.num_points();
      g.weights = first.weights().data();
    } else {
      FE_ASSERT(false);  // a form between spaces on different meshes has terms on derived meshes only
    }

    // The DOFs of the rows and the columns.
    if (item.region == Region::interior) {
      ws.rows.assign(ws.t->dofs().begin(), ws.t->dofs().end());
      ws.rows.insert(ws.rows.end(), p.ta->dofs().begin(), p.ta->dofs().end());
      ws.rows_view = Span<Index>(ws.rows.data(), static_cast<Index>(ws.rows.size()));
      if (ws.s != nullptr) {
        ws.cols.assign(ws.s->dofs().begin(), ws.s->dofs().end());
        ws.cols.insert(ws.cols.end(), p.sa->dofs().begin(), p.sa->dofs().end());
        ws.cols_view = Span<Index>(ws.cols.data(), static_cast<Index>(ws.cols.size()));
      }
    } else {
      ws.rows_view = ws.t->dofs();
      if (ws.s != nullptr) ws.cols_view = ws.s->dofs();
    }
    return p;
  }

  /// The points and the normals of the mesh of the spaces, set in p.g when a term needs them.
  void geometry(Placed& p, const Workspace& ws, bool points, bool normals) const {
    if (p.domain != nullptr) return;
    const auto& first = TestTraits::field(*ws.t, 0);
    if (points && p.g.points == nullptr) p.g.points = first.points().data();
    if (normals && p.g.normals == nullptr) p.g.normals = first.normals().data();
  }

  /// True if a term applies to a placed item: it is on the mesh of the item and selects its colour.
  static bool applies(const Item& item, const Placed& p, const TermDomain& d, const std::vector<int>& colors) {
    if (item.region == Region::derived ? !d.derived || d.mesh != p.domain->mesh : d.derived) return false;
    return selects(colors, item.color);
  }

  template <class M>
  static bool needs_points(const M& material) {
    return material.kind == M::Kind::function || material.kind == M::Kind::tensor;
  }

  /// The local matrix and right sides of an item, into ws.local, ws.rhs, ws.rows_view and ws.cols_view; the matrix
  /// only if `matrices`.
  void compute(const Item& item, Workspace& ws, bool matrices = true) const {
    Placed p = place(item, ws);
    const Index m = ws.rows_view.size();
    const Index n = ws.cols_view.size();

    if (item.matrix && matrices) {
      ws.local.setZero(m, n);
      if (item.region == Region::cells || item.region == Region::derived)
        for (const auto& term : a_->operator_terms_) {
          if (!applies(item, p, term.domain, term.colors)) continue;
          geometry(p, ws, needs_points(term.k), needs_normal(term.test_op) || needs_normal(term.trial_op));
          const auto& vt = TestTraits::field(*ws.t, term.test_field);
          const auto& vs = TrialTraits::field(*ws.s, term.trial_field);
          const int ct = TestTraits::copies(*test_, term.test_field);
          const int cs = TrialTraits::copies(*trial_, term.trial_field);
          add_bilinear_term(term.test_op, term.test_shape, vt, ct, term.trial_op, term.trial_shape, vs, cs, term.k,
                            p.g, p.on_t, p.on_s,
                            ws.local.block(TestTraits::row(*ws.t, term.test_field),
                                           TrialTraits::row(*ws.s, term.trial_field), ct * vt.size(), cs * vs.size()),
                            ws.buffers);
        }
      for (const auto& term : a_->kernel_terms_) {
        if (term.region != item.region || !selects(term.colors, item.color)) continue;
        ws.kernel_local.setZero(m, n);
        const typename Bilinear::Context c{*ws.t, *ws.s, item.cell, item.facet, item.color, p.ta, p.sa, item.across,
                                           item.facet_across};
        term.kernel(c, MatrixOut<Scalar>(ws.kernel_local));
        ws.local += ws.kernel_local;
      }
    }
    if (item.rhs) {
      ws.rhs.setZero(m, columns_);
      if (item.region == Region::cells || item.region == Region::derived)
        for (const auto& term : l_->operator_terms_) {
          if (!applies(item, p, term.domain, term.colors)) continue;
          geometry(p, ws, needs_points(term.f), needs_normal(term.test_op));
          const auto& vt = TestTraits::field(*ws.t, term.test_field);
          const int ct = TestTraits::copies(*test_, term.test_field);
          add_linear_term(term.test_op, term.test_shape, vt, ct, term.f, p.g, p.on_t,
                          ws.rhs.block(TestTraits::row(*ws.t, term.test_field), term.column, ct * vt.size(), 1),
                          ws.buffers);
        }
      for (const auto& term : l_->kernel_terms_) {
        if (term.region != item.region || !selects(term.colors, item.color)) continue;
        ws.kernel_rhs.setZero(m, columns_);
        const typename Linear::Context c{*ws.t, item.cell, item.facet, item.color, p.ta, item.across,
                                         item.facet_across};
        term.kernel(c, MatrixOut<Scalar>(ws.kernel_rhs));
        ws.rhs += ws.kernel_rhs;
      }
    }
  }

  /// The local product of an item of the bilinear form, into ws.ylocal (the rows of ws.rows_view, `columns` columns):
  /// the operator terms applied at the points to the entries that gather puts at its columns (ws.xlocal), and the
  /// local matrices of the kernels times those entries.
  template <class Gather>
  void product(const Item& item, Gather& gather, Index columns, Workspace& ws) const {
    FE_ASSERT(item.matrix);
    Placed p = place(item, ws);
    const Index m = ws.rows_view.size();
    const Index n = ws.cols_view.size();
    ws.xlocal.resize(n, columns);
    gather(ws.cols_view, ws.xlocal);
    ws.ylocal.setZero(m, columns);
    if (item.region == Region::cells || item.region == Region::derived)
      for (const auto& term : a_->operator_terms_) {
        if (!applies(item, p, term.domain, term.colors)) continue;
        geometry(p, ws, needs_points(term.k), needs_normal(term.test_op) || needs_normal(term.trial_op));
        const auto& vt = TestTraits::field(*ws.t, term.test_field);
        const auto& vs = TrialTraits::field(*ws.s, term.trial_field);
        const int ct = TestTraits::copies(*test_, term.test_field);
        const int cs = TrialTraits::copies(*trial_, term.trial_field);
        apply_bilinear_term(term.test_op, term.test_shape, vt, ct, term.trial_op, term.trial_shape, vs, cs, term.k,
                            p.g, p.on_t, p.on_s,
                            ws.xlocal.middleRows(TrialTraits::row(*ws.s, term.trial_field), cs * vs.size()),
                            ws.ylocal.middleRows(TestTraits::row(*ws.t, term.test_field), ct * vt.size()),
                            ws.buffers);
      }
    for (const auto& term : a_->kernel_terms_) {
      if (term.region != item.region || !selects(term.colors, item.color)) continue;
      ws.kernel_local.setZero(m, n);
      const typename Bilinear::Context c{*ws.t, *ws.s, item.cell, item.facet, item.color, p.ta, p.sa, item.across,
                                         item.facet_across};
      term.kernel(c, MatrixOut<Scalar>(ws.kernel_local));
      ws.ylocal.noalias() += ws.kernel_local * ws.xlocal;
    }
  }

  /// The square of the error of one item, for error_squares: the values placed as for compute, the operator of the term
  /// applied to the coefficients of the cell, and the sum over the points of the weight times |B x - f|^2.
  T error_square(const Item& item, const Eigen::Ref<const Vector<Scalar>>& x, Workspace& ws) const {
    using Kind = typename Material<Scalar, T, SpaceDim>::Kind;
    const auto& term = l_->operator_terms_.front();
    TermGeometry<T, SpaceDim> g;
    const DomainInfo* domain = nullptr;
    if (item.region == Region::derived) {
      domain = &domains_[static_cast<std::size_t>(item.domain)];
      dispatch(domain->dim, [&](auto e) { place_derived<decltype(e)::value>(item, *domain, ws, g); });
    } else {
      FE_ASSERT(item.region == Region::cells);
      const MeshType& mesh = TestTraits::mesh(*test_);
      ws.t->reinit(item.cell, *cell_rules_[static_cast<std::size_t>(mesh.cell_shape(item.cell))]);
      const auto& first = TestTraits::field(*ws.t, 0);
      g.cell = item.cell;
      g.n = first.num_points();
      g.weights = first.weights().data();
      if (term.f.kind == Kind::function) g.points = first.points().data();
      if (needs_normal(term.test_op)) g.normals = first.normals().data();
    }
    // A u_h at the points: the block of the operator (rows: the functions of the field, copy after copy; column
    // a q + k: component k at point q) transposed, times the coefficients of its functions.
    const auto& v = TestTraits::field(*ws.t, term.test_field);
    const int copies = TestTraits::copies(*test_, term.test_field);
    TermBuffers<Scalar, T>& b = ws.buffers;
    const MatrixView<T> block = field_block(v, term.test_op, term.test_shape, copies, b.copy_test, b.test, g,
                                            domain == nullptr || domain->test_on);
    const Span<Index> dofs = ws.t->dofs();
    const Index first_row = TestTraits::row(*ws.t, term.test_field);
    const Index size = block.rows();
    FE_ASSERT(size == copies * v.size());
    ws.coefficients.resize(size);
    for (Index i = 0; i < size; ++i) ws.coefficients(i) = x(dofs[first_row + i]);
    if constexpr (std::is_same_v<Scalar, T>) {
      b.real.noalias() = block.transpose() * ws.coefficients;
    } else {
      b.real.noalias() = block.transpose() * ws.coefficients.real();
      b.imag.noalias() = block.transpose() * ws.coefficients.imag();
    }
    // A u at the points, and the sum.
    const int a = term.test_shape.components;
    const int n = g.n;
    if (term.f.kind == Kind::function) evaluate(term.f, g, a, b.k);
    const VectorView<T> w = g.w();
    T sum(0);
    for (int q = 0; q < n; ++q) {
      T point(0);
      for (int k = 0; k < a; ++k) {
        const Index j = static_cast<Index>(a) * q + k;
        const Scalar exact = term.f.kind == Kind::constant ? term.f.value
                             : term.f.kind == Kind::matrix ? term.f.matrix(k, 0)
                                                           : b.k(k, q);
        if constexpr (std::is_same_v<Scalar, T>) {
          const T e = b.real(j, 0) - exact;
          point += e * e;
        } else {
          point += std::norm(Scalar(b.real(j, 0), b.imag(j, 0)) - exact);
        }
      }
      sum += w(q) * point;
    }
    return sum;
  }

  const Bilinear* a_;
  const Linear* l_;
  const TestSpace* test_ = nullptr;
  const TrialSpace* trial_ = nullptr;
  int threads_;
  const char* where_;
  bool shared_ = false;    ///< the trial values are the test values (same space object)
  bool interior_ = false;  ///< interior facets are visited: the workspaces hold the values across
  int columns_ = 0;
  int degree_ = 0;
  std::vector<Item> items_;
  std::vector<DomainInfo> domains_;
  std::array<const QuadratureRule<T, Dim>*, num_shapes> cell_rules_{};
  std::array<const QuadratureRule<T, Dim - 1>*, num_shapes> facet_rules_{};
};

}  // namespace detail
}  // namespace fe
