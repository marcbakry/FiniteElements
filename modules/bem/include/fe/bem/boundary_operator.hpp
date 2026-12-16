#pragma once
/// \file
/// Boundary integral operators: the hand-made operators and the formulations of the medium level are one class. An
/// operator has test fields (its row blocks) and trial fields (its column blocks), each a space on the mesh of an
/// interface of the model; each term adds the double integral of a kernel between a test and a trial field, in the
/// medium on one side of the interface of the test field, or the single integral of a local term.

#include <Eigen/SparseCore>

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/assembly/forms.hpp"
#include "fe/bem/detail/green_function.hpp"
#include "fe/bem/kernels.hpp"
#include "fe/bem/model.hpp"
#include "fe/space/function_space.hpp"

namespace fe {

/// A row or column block of an operator: a space on the mesh of an interface of the model, with a number of copies
/// (a vector field, numbered copy after copy), optionally a basis made of combinations of its functions (the columns of
/// `basis`, space->num_dofs() x m; the block then has m x copies rows), and whether it changes sign with the normal of
/// its mesh: a current n x H or E x n, or a normal derivative, is `oriented`.
template <class T, int SpaceDim>
struct BoundaryField {
  const FunctionSpace<T, SpaceDim - 1, SpaceDim>* space = nullptr;
  int copies = 1;
  const Eigen::SparseMatrix<T>* basis = nullptr;
  bool oriented = false;
};

/// The rules of the double integrals. Every value can be changed; these are the defaults. The degrees and the numbers of
/// points are those for functions of degree up to 2. Beyond, the assembly raises them for each pair of spaces: with e
/// the mean degree of the two spaces (rounded up) minus 2, it adds e to singular_order and 2 e to degree and
/// near_degree, which keeps about the same accuracy. Those of the far pairs and of the pairs with a common vertex
/// (singular_order[2]) are for functions of degree up to 1, and grow in the same way from there.
struct BemQuadrature {
  /// Exactness degree of the rules of module 0 on each cell, for the distant pairs of cells.
  int degree = 4;
  /// Exactness degree for the pairs closer than `near` times the larger diameter but more than half of it apart.
  int near_degree = 8;
  double near = 2;
  /// Exactness degree for the pairs of cells of a surface at least `far` times the larger diameter apart, on the cells
  /// where it integrates the functions as `degree` does, to 1e-4: flat ones, or curved ones that are small for their
  /// curvature. The other pairs keep `degree`, as they all do when far_degree is not below it. Not for lines, nor for
  /// potentials.
  int far_degree = 2;
  double far = 4;
  /// The pairs closer than half the larger diameter, which do not touch, are integrated by a tree of sub-pairs: the
  /// pairs of parts of the two cells closer than half their size are split into the pairs of their children (4
  /// triangles or quadrangles, 2 lines), at most `subdivisions` times, and the others get the rules of degree
  /// near_degree, as whole cells half their diameter apart.
  int subdivisions = 6;
  /// Points per direction of the rules of the touching pairs: identical cells, a common edge, a common vertex. Two lines
  /// with a common vertex are as close as two cells with a common edge, and take the second number.
  std::array<int, 3> singular_order{5, 5, 4};
  /// A rule of the user, replacing degree, near_degree, near and the rule of the far pairs for the pairs more than half
  /// a diameter apart: the degree of the rules of a pair from its distance and the diameters of its cells.
  std::function<int(double distance, double test_diameter, double trial_diameter)> degree_rule;
};

/// The product between the kernel and the trial operator, the result being dotted with the test operator.
enum class Product : std::uint8_t {
  dot,    ///< (A_test v) . (K (A_trial u)): K of size 1 x 1 (times the identity, a = b) or a x b
  cross,  ///< (A_test v) . (K x (A_trial u)): K of size SpaceDim x 1; a = b = 3 in 3D, a = 1 and b = 2 in 2D
};

namespace detail {

/// A kernel behind a virtual interface, called once per batch, so that the assembly is precompiled.
template <class Scalar, class T, int SpaceDim>
class KernelEval {
 public:
  virtual ~KernelEval() = default;
  virtual void evaluate(const KernelPoints<T, SpaceDim>& p, MatrixOut<Scalar> values) const = 0;
  /// True if `other` has the same values for sure: the same object, or a kernel of the same class that is equal by its
  /// operator==. The assembly evaluates equal kernels once.
  virtual bool equals(const KernelEval& other) const = 0;
  /// The part of the Green function of -lap - k^2 that the kernel is, if any.
  virtual std::optional<GreenFunction> green() const = 0;
  /// True if K(y, x) = -K(x, y).
  virtual bool odd() const = 0;
};

/// One entry of the matrix M of a term at a point: (A_test v)_alpha M_{alpha beta} (A_trial u)_beta, with
/// M_{alpha beta} = sign K_source (K_source: entry `source` of the kernel's values).
struct ProductEntry {
  int alpha = 0, beta = 0, source = 0;
  double sign = 1;
};

/// A term of a medium, resolved when it is added.
template <class Scalar, class T, int SpaceDim>
struct BemTerm {
  int test = 0, trial = 0;
  Operator test_op = Operator::value, trial_op = Operator::value;
  /// The coefficient, times the signs of the oriented fields.
  Scalar coefficient = Scalar(1);
  /// The normals of the term relative to those of the meshes: +1, or -1 for the opposite.
  T test_normal = 1, trial_normal = 1;
  int medium = 0;  ///< the id of the medium of the term
  int kernel_rows = 1, kernel_cols = 1;
  KernelInfo<T> info;
  std::unique_ptr<const KernelEval<Scalar, T, SpaceDim>> kernel;
  std::vector<ProductEntry> entries;
};

/// A local term: the single integral of c (A_test v) . (A_trial u) over the common mesh of the two fields.
template <class Scalar>
struct LocalTerm {
  int test = 0, trial = 0;
  Operator test_op = Operator::value, trial_op = Operator::value;
  Scalar coefficient = Scalar(1);
};

}  // namespace detail

/// Rows: the test fields one after the other; columns: the trial fields. Model is a BemModel. Keeps the addresses of
/// the model, the spaces and the bases, which must outlive it. Move-only; read-only during assembly.
template <class Scalar, class Model>
class BoundaryOperator {
 public:
  using T = typename Model::Real;
  static constexpr int SpaceDim = Model::space_dim;
  using Field = BoundaryField<T, SpaceDim>;
  using M = typename Model::MediumType;

  /// Throws std::invalid_argument for a field without space, a space whose mesh is not an interface of the model, a
  /// number of copies below 1, and a basis whose number of rows is not the number of functions of its space.
  BoundaryOperator(const Model& model, std::vector<Field> tests, std::vector<Field> trials,
                   const BemQuadrature& quadrature = {});
  /// Galerkin: the same fields for the rows and the columns.
  BoundaryOperator(const Model& model, std::vector<Field> fields, const BemQuadrature& quadrature = {});

  BoundaryOperator(BoundaryOperator&&) noexcept = default;
  BoundaryOperator& operator=(BoundaryOperator&&) noexcept = default;
  BoundaryOperator(const BoundaryOperator&) = delete;
  BoundaryOperator& operator=(const BoundaryOperator&) = delete;
  ~BoundaryOperator() = default;

  /// Block (test, trial) += c times the integral over the interface of the test field (x) and over that of the trial
  /// field (y) of (A_test v)(x) . (K(x, y) product (A_trial u)(y)), for the medium on side `side` of the interface of
  /// the test field, with the normals that point out of that medium. `kernel` is a kernel or a family; `coefficient`
  /// is a number or a callable that receives the medium and returns a number c; both are evaluated once per medium,
  /// when the term is added. A medium that is not on a side of the interface of the trial field adds nothing; with
  /// Side::both, a side whose medium has no field adds nothing. The operators are value, grad (tangential), div (surface
  /// divergence), curl and curlS. Throws std::invalid_argument for another operator or one that the space does not
  /// have, a field out of range, an explicit side whose medium has no field, and a kernel whose size does not fit the
  /// operators and the product. A complex kernel or coefficient in a real operator does not compile.
  template <class Kernel, class Coefficient = Scalar>
  BoundaryOperator& add(int test, Operator test_op, int trial, Operator trial_op, Side side, Kernel&& kernel,
                        Coefficient&& coefficient = Scalar(1), Product product = Product::dot);
  /// Block (test, trial) += c times the single integral over their common mesh of (A_test v) . (A_trial u): the
  /// identity terms of the jump relations. Throws std::invalid_argument for fields on different meshes, and operators
  /// that do not fit.
  BoundaryOperator& add_local(int test, Operator test_op, int trial, Operator trial_op, Scalar coefficient = Scalar(1));

  const Model& model() const noexcept { return *model_; }
  const BemQuadrature& quadrature() const noexcept { return quadrature_; }
  int num_tests() const noexcept { return static_cast<int>(tests_.size()); }
  int num_trials() const noexcept { return static_cast<int>(trials_.size()); }
  const Field& test(int i) const;
  const Field& trial(int j) const;
  Index rows() const noexcept { return row_offsets_.back(); }
  Index cols() const noexcept { return col_offsets_.back(); }
  /// The rows of test field i are row_offset(i) to row_offset(i) + row_size(i) - 1; the same for the columns.
  Index row_offset(int i) const;
  Index row_size(int i) const;
  Index col_offset(int j) const;
  Index col_size(int j) const;

  /// The terms, for the assembly.
  const std::vector<detail::BemTerm<Scalar, T, SpaceDim>>& terms() const noexcept { return terms_; }
  const std::vector<detail::LocalTerm<Scalar>>& local_terms() const noexcept { return local_; }

 private:
  void set_offsets();
  int interface_of(const Field& f) const { return model_->find(f.space->mesh()); }

  const Model* model_ = nullptr;
  BemQuadrature quadrature_;
  std::vector<Field> tests_, trials_;
  std::vector<Index> row_offsets_, col_offsets_;
  std::vector<detail::BemTerm<Scalar, T, SpaceDim>> terms_;
  std::vector<detail::LocalTerm<Scalar>> local_;
};

/// Deduces the model: auto V = fe::boundary_operator<std::complex<double>>(model, {{&p1}}).
template <class Scalar, class Model>
BoundaryOperator<Scalar, Model> boundary_operator(const Model& model,
                                                  std::vector<BoundaryField<typename Model::Real, Model::space_dim>> tests,
                                                  std::vector<BoundaryField<typename Model::Real, Model::space_dim>> trials,
                                                  const BemQuadrature& quadrature = {}) {
  return BoundaryOperator<Scalar, Model>(model, std::move(tests), std::move(trials), quadrature);
}
template <class Scalar, class Model>
BoundaryOperator<Scalar, Model> boundary_operator(const Model& model,
                                                  std::vector<BoundaryField<typename Model::Real, Model::space_dim>> fields,
                                                  const BemQuadrature& quadrature = {}) {
  return BoundaryOperator<Scalar, Model>(model, std::move(fields), quadrature);
}

}  // namespace fe

#include "fe/bem/detail/boundary_operator_impl.hpp"
