#pragma once
/// \file
/// Implementation of the products of matrix_free.hpp (included by it): the engine of the assembly computes the local
/// products, gathering the entries of X at the columns of each cell or facet and scattering its rows into Y, directly
/// or through the constraints.

#include <functional>
#include <string>
#include <utility>

namespace fe {
namespace detail {

/// True if the memory of two views overlaps.
template <class X, class Y>
bool overlap(const X& x, const Y& y) {
  if (x.size() == 0 || y.size() == 0) return false;
  const auto range = [](const auto& v) {
    const auto* begin = v.data();
    const auto* end = begin + (v.cols() - 1) * v.outerStride() + v.rows();
    return std::make_pair(static_cast<const void*>(begin), static_cast<const void*>(end));
  };
  const auto a = range(x);
  const auto b = range(y);
  const std::less<const void*> less;
  return less(a.first, b.second) && less(b.first, a.second);
}

/// The checks of apply on X and Y: x_rows and y_rows rows, `x_owner` and `y_owner` ending the messages ("the trial
/// space has 9 DOFs"), the same number of columns, and no overlap.
template <class Scalar>
void check_views(const Eigen::Ref<const Matrix<Scalar>>& X, const MatrixOut<Scalar>& Y, Index x_rows,
                 const std::string& x_owner, Index y_rows, const std::string& y_owner, const char* where) {
  if (X.rows() != x_rows)
    invalid_argument(std::string(where) + ": X has " + counted(X.rows(), "row", "rows") + ", and " + x_owner);
  if (Y.rows() != y_rows)
    invalid_argument(std::string(where) + ": Y has " + counted(Y.rows(), "row", "rows") + ", and " + y_owner);
  if (X.cols() != Y.cols())
    invalid_argument(std::string(where) + ": X has " + counted(X.cols(), "column", "columns") + ", and Y has " +
                     std::to_string(Y.cols()));
  if (overlap(X, Y)) invalid_argument(std::string(where) + ": X and Y overlap");
}

/// "the test space has 9 DOFs" ("the space" without a role, "product" for a product).
template <class Space>
std::string space_has(const Space& space, const char* role = nullptr) {
  using Traits = SpaceTraits<Space>;
  return std::string("the ") + (role != nullptr ? std::string(role) + " " : std::string()) +
         (Traits::is_product ? "product" : "space") + " has " + counted(Traits::num_dofs(space), "DOF", "DOFs");
}

/// "the constraints have 9 free unknowns".
template <class Scalar>
std::string constraints_have(const ConstraintMap<Scalar>& map) {
  return "the constraints have " + counted(map.size(), "free unknown", "free unknowns");
}

/// The checks of diagonal on the spaces and on the size of d (`owner` ending the message).
template <class Scalar, class Space>
void check_diagonal(const BilinearForm<Scalar, Space, Space>& a, const Eigen::Ref<Vector<Scalar>>& d, Index size,
                    const std::string& owner, const char* where) {
  if (&a.test() != &a.trial())
    invalid_argument(std::string(where) + ": the test and trial spaces are not the same object");
  if (d.size() != size)
    invalid_argument(std::string(where) + ": d has " + counted(d.size(), "entry", "entries") + ", and " + owner);
}

/// A storage that keeps the diagonal entries of the local matrices.
template <class Scalar>
struct DiagonalSink {
  Eigen::Ref<Vector<Scalar>>* d;
  void add_entry(Index i, Index j, const Scalar& value) {
    if (i == j) (*d)(i) += value;
  }
};

}  // namespace detail

template <class Scalar, class TestSpace, class TrialSpace>
void apply(const BilinearForm<Scalar, TestSpace, TrialSpace>& a,
           detail::NonDeduced<Eigen::Ref<const Matrix<Scalar>>> X, detail::NonDeduced<MatrixOut<Scalar>> Y,
           const AssemblyOptions& options) {
  const char* where = "apply";
  using TestTraits = detail::SpaceTraits<TestSpace>;
  using TrialTraits = detail::SpaceTraits<TrialSpace>;
  detail::check_views(X, Y, TrialTraits::num_dofs(a.trial()), detail::space_has(a.trial(), "trial"),
                      TestTraits::num_dofs(a.test()), detail::space_has(a.test(), "test"), where);
  const detail::Assembler<Scalar, TestSpace, TrialSpace> engine(&a, nullptr, options.threads, where);
  const Index columns = X.cols();
  if (columns == 0) return;
  engine.products(
      columns,
      [&X](Span<Index> cols, Matrix<Scalar>& local) {
        for (Index j = 0; j < cols.size(); ++j) local.row(j) = X.row(cols[j]);
      },
      [&Y, columns](Span<Index> rows, const Scalar* values) {
        const Index m = rows.size();
        for (Index c = 0; c < columns; ++c)
          for (Index i = 0; i < m; ++i) Y(rows[i], c) += values[i + m * c];
      });
}

template <class Scalar, class Space>
void diagonal(const BilinearForm<Scalar, Space, Space>& a, detail::NonDeduced<Eigen::Ref<Vector<Scalar>>> d,
              const AssemblyOptions& options) {
  const char* where = "diagonal";
  detail::check_diagonal(a, d, detail::SpaceTraits<Space>::num_dofs(a.test()), detail::space_has(a.test()), where);
  const detail::Assembler<Scalar, Space, Space> engine(&a, nullptr, options.threads, where);
  detail::DiagonalSink<Scalar> sink{&d};
  detail::NoSink none;
  engine.run(sink, none);
}

template <class Scalar, class Space>
void apply(const BilinearForm<Scalar, Space, Space>& a, const AffineConstraints<Scalar>& constraints,
           detail::NonDeduced<Eigen::Ref<const Matrix<Scalar>>> X, detail::NonDeduced<MatrixOut<Scalar>> Y,
           const AssemblyOptions& options) {
  const char* where = "apply";
  using Traits = detail::SpaceTraits<Space>;
  const detail::ConstraintMap<Scalar> map(constraints, true, false, where);
  detail::check_constrained_sizes(map.num_dofs(), Traits::num_dofs(a.test()), Traits::num_dofs(a.trial()), where);
  const std::string owner = detail::constraints_have(map);
  detail::check_views(X, Y, map.size(), owner, map.size(), owner, where);
  const detail::Assembler<Scalar, Space, Space> engine(&a, nullptr, options.threads, where);
  const Index columns = X.cols();
  if (columns == 0) return;
  engine.products(
      columns,
      // C x_r at the columns: a free DOF takes its row of X, a constrained one the combination of its masters.
      [&X, &map](Span<Index> cols, Matrix<Scalar>& local) {
        for (Index j = 0; j < cols.size(); ++j) {
          const Index t = map.target(cols[j]);
          if (t >= 0) {
            local.row(j) = X.row(t);
            continue;
          }
          local.row(j).setZero();
          map.expand(cols[j], false, [&](Index q, const Scalar& c) { local.row(j) += c * X.row(q); });
        }
      },
      // C^H y at the rows: a constrained row goes to its masters, times the conjugates of their coefficients.
      [&Y, &map, columns](Span<Index> rows, const Scalar* values) {
        const Index m = rows.size();
        for (Index i = 0; i < m; ++i)
          map.expand(rows[i], true, [&](Index p, const Scalar& c) {
            for (Index k = 0; k < columns; ++k) Y(p, k) += c * values[i + m * k];
          });
      });
}

template <class Scalar, class Space>
void diagonal(const BilinearForm<Scalar, Space, Space>& a, const AffineConstraints<Scalar>& constraints,
              detail::NonDeduced<Eigen::Ref<Vector<Scalar>>> d, const AssemblyOptions& options) {
  const char* where = "diagonal";
  using Traits = detail::SpaceTraits<Space>;
  const detail::ConstraintMap<Scalar> map(constraints, true, false, where);
  detail::check_constrained_sizes(map.num_dofs(), Traits::num_dofs(a.test()), Traits::num_dofs(a.trial()), where);
  detail::check_diagonal(a, d, map.size(), detail::constraints_have(map), where);
  const detail::Assembler<Scalar, Space, Space> engine(&a, nullptr, options.threads, where);
  // The entries of the local matrices condensed as the assembly with constraints condenses them, of which the
  // diagonal of the output is kept.
  detail::ConstrainedSink<Scalar, detail::DiagonalSink<Scalar>> sink(detail::DiagonalSink<Scalar>{&d}, map, nullptr);
  detail::NoSink none;
  engine.run(sink, none);
}

}  // namespace fe
