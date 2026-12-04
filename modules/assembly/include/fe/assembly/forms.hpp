#pragma once
/// \file
/// Bilinear and linear forms: sums of terms, each an integral written with the Operator enum and a material function,
/// or a kernel written by the user. The forms are assembled by the functions of assemble.hpp.

#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/product_space.hpp"

namespace fe {

/// The operator applied to the test or trial functions in a term of a form. Each operator gives a number of components
/// at each point.
///
/// On a plain space (one copy):
/// - value: 1 component for a scalar family, SpaceDim for H(div) and H(curl);
/// - grad: SpaceDim (scalar families without l2_piola; the tangential gradient on surfaces and wires);
/// - div: 1 (H(div); the surface divergence on surfaces);
/// - curl: 1 when Dim = 2 and 3 when Dim = 3 (H(curl));
/// - curlS: grad v x n, 3 on surfaces in space and 1 on lines in the plane (scalar families);
/// - hessian: SpaceDim x SpaceDim, d^2 v / dx_a dx_b in component SpaceDim a + b, and laplacian: 1 (scalar families
///   without l2_piola, Dim = SpaceDim);
/// - normal_derivative: grad v . n, 1 (scalar families); normal_component: v . n, 1, and tangential_component:
///   v - (v . n) n, SpaceDim (H(div) and H(curl)). These and curlS need the normal n of the integration cells: lines in
///   the plane and surfaces in space, the mesh of a space of dimension SpaceDim - 1 or a mesh derived from a volume
///   (its boundary, or its facets).
///
/// On a field with k copies, an operator is applied to each copy and the results follow one another, copy after copy:
/// value has k times the components of the space, and grad has k SpaceDim components, du_c / dx_a in component
/// SpaceDim c + a.
///
/// On a vector field, a scalar space with SpaceDim copies, five operators act on the field as a whole:
/// - div: 1 component, the divergence;
/// - curl: 1 component when SpaceDim = 2, 3 when SpaceDim = 3;
/// - symmetric_gradient: the strain in Voigt notation, xx, yy, xy in 2D and xx, yy, zz, yz, xz, xy in 3D (xx in 1D),
///   with engineering shear strains (2 eps_xy, ...), so that the energy density is eps^T C eps with C the stiffness in
///   Voigt notation;
/// - normal_component: u . n, 1 component, and tangential_component: u - (u . n) n, SpaceDim components, on lines in the
///   plane and surfaces in space.
enum class Operator {
  value,
  grad,
  div,
  curl,
  curlS,
  hessian,
  laplacian,
  symmetric_gradient,
  normal_derivative,
  normal_component,
  tangential_component,
};

/// Marks a material function as a full a x a matrix when the two operators of a term have the same number of
/// components a (otherwise such a function writes one row, a scalar times the identity).
template <class F>
struct Tensor {
  F function;
};
template <class F>
Tensor<std::decay_t<F>> tensor(F&& function) {
  return Tensor<std::decay_t<F>>{std::forward<F>(function)};
}

/// What a kernel of a bilinear form sees. TestValues and TrialValues are CellValues for a plain space and
/// ProductValues for a product, already placed on the points of the rule of the form (on the facet for facet terms).
/// When the test and trial spaces are the same object, test and trial are the same object too.
template <class TestValues, class TrialValues>
struct BilinearContext {
  const TestValues& test;
  const TrialValues& trial;
  Index cell;  ///< the cell, or the first side of an interior facet
  int facet;   ///< the local facet in that cell; -1 for a cell term
  int color;   ///< the colour of the cell (cell terms) or of the facet (facet terms)
  // Interior facets only (null and -1 otherwise): the side across, at the same points.
  const TestValues* test_across = nullptr;
  const TrialValues* trial_across = nullptr;
  Index cell_across = -1;
  int facet_across = -1;
};

/// What a kernel of a linear form sees: the same without the trial functions.
template <class TestValues>
struct LinearContext {
  const TestValues& test;
  Index cell;
  int facet;
  int color;
  const TestValues* test_across = nullptr;
  Index cell_across = -1;
  int facet_across = -1;
};

}  // namespace fe

#include "fe/assembly/detail/form_terms.hpp"

namespace fe {

/// A bilinear form between a test space (the rows) and a trial space (the columns): a sum of terms. Each space is a
/// FunctionSpace or a ProductSpace; a plain space counts as one field with one copy, field 0. Scalar is the type of the
/// matrices, T or std::complex<T> with T that of the spaces. A term is the integral of (A_test v)^T K (A_trial u): the
/// form is bilinear, nothing is conjugated.
///
/// The form refers to its spaces and copies nothing: they must outlive it. The callables given to it (material
/// functions, kernels) are stored by value, and may be called from several threads at once when the assembly uses
/// several threads, so they must not modify shared state. It can be moved, not copied.
template <class Scalar, class TestSpace, class TrialSpace>
class BilinearForm {
  using TestTraits = detail::SpaceTraits<TestSpace>;
  using TrialTraits = detail::SpaceTraits<TrialSpace>;
  using T = typename TestTraits::Real;
  static constexpr int SpaceDim = TestTraits::space_dim;
  static_assert(std::is_same_v<T, typename TrialTraits::Real> && SpaceDim == TrialTraits::space_dim,
                "BilinearForm: the test and trial spaces must have the same scalar type and space dimension");
  static_assert(detail::is_form_scalar<Scalar, T>, "BilinearForm: Scalar must be T or std::complex<T>");

 public:
  using TestValues = typename TestTraits::Values;
  using TrialValues = typename TrialTraits::Values;
  using Context = BilinearContext<TestValues, TrialValues>;

  /// degree: the degree of exactness of the quadrature rules of every term, on every shape (cells and facets). Throws
  /// std::invalid_argument for a negative degree.
  BilinearForm(const TestSpace& test, const TrialSpace& trial, int degree);
  /// A form keeps the addresses of its spaces: temporary spaces are refused.
  BilinearForm(const TestSpace&&, const TrialSpace&, int) = delete;
  BilinearForm(const TestSpace&, const TrialSpace&&, int) = delete;
  BilinearForm(const TestSpace&&, const TrialSpace&&, int) = delete;
  BilinearForm(BilinearForm&&) noexcept = default;
  BilinearForm(const BilinearForm&) = delete;

  // --- terms written with operators ---

  /// The integral over the cells of `domain` with the given colours (every cell when empty) of (A_test v)^T K (A_trial
  /// u). Plain spaces only (use the version with fields for products). domain is one of:
  /// - the mesh of the spaces (an fe::Mesh, the same object);
  /// - an fe::DerivedMesh made from it by boundary() or entities(), such as the boundary for boundary terms,
  ///   entities<Dim - 1>(mesh) for one-sided terms on every facet, or entities<1>(mesh) for wires in a volume. Each
  ///   space lives on the derived mesh itself (domain.mesh) or on the mesh it was made from, and the two spaces may
  ///   differ: a multiplier on the boundary against a volume space. A space on the source mesh is evaluated in the
  ///   source cell of each cell of domain (domain.link). The cells of domain keep the colours of their source entities.
  /// The domain must outlive the form: a temporary is refused. The normal operators use the unit normal of the cells of
  /// domain (Mesh::normals: outward on a boundary made by boundary()). K is one of:
  /// - a number (Scalar), the number times the identity, which needs the same number of components a = b;
  /// - a matrix (fe::Matrix<Scalar>, or any Eigen matrix converted to it), a x b;
  /// - a function K(x, values) or K(cell, x, values), x the points of the cell (PointsIn<T, SpaceDim>), cell the index
  ///   of the cell of domain and values a MatrixOut<Scalar> with one column per point, set to zero before the call. It
  ///   writes 1 row (a scalar times the identity) when a = b, and a * b rows otherwise, the a x b matrix of each point
  ///   in column-major order;
  /// - fe::tensor(K), the same function writing a full a x a matrix (a * a rows) when a = b.
  /// Throws std::invalid_argument if an operator does not apply to its space (see Operator), if a space is neither on
  /// domain nor on a mesh that domain derives from (the link of domain is checked for its ranges only), or if the shape
  /// of K does not fit (a number with a != b, a matrix of the wrong size).
  template <class Domain, class K = Scalar>
  BilinearForm& add(Operator test_op, Operator trial_op, const Domain& domain, K&& k = Scalar(1),
                    const std::vector<int>& colors = {});
  template <class Domain, class K = Scalar>
  BilinearForm& add(Operator, Operator, const Domain&&, K&& = Scalar(1), const std::vector<int>& = {}) = delete;
  /// The same between a field of the test space and a field of the trial space. Throws std::invalid_argument also if a
  /// field is out of range.
  template <class Domain, class K = Scalar>
  BilinearForm& add(int test_field, Operator test_op, int trial_field, Operator trial_op, const Domain& domain,
                    K&& k = Scalar(1), const std::vector<int>& colors = {});
  template <class Domain, class K = Scalar>
  BilinearForm& add(int, Operator, int, Operator, const Domain&&, K&& = Scalar(1),
                    const std::vector<int>& = {}) = delete;

  // --- terms written by the user (test and trial spaces on the same mesh) ---

  /// kernel(const Context& c, MatrixOut<Scalar> local), called on each cell of the given colours (every cell when
  /// empty) with c.test and c.trial placed on the points of the rule of the cell. local has test.size() rows and
  /// trial.size() columns, and is set to zero before each call; what the kernel writes is added to the matrix at the
  /// DOFs test.dofs() and trial.dofs(). Throws std::invalid_argument if the spaces are on different meshes.
  template <class Kernel>
  BilinearForm& add_cells(Kernel&& kernel, const std::vector<int>& colors = {});
  /// The same on each boundary facet of the given colours (every boundary facet when empty): the facets of one cell
  /// with nothing across, c.test and c.trial placed on the points of the rule of the facet, c.facet its local number.
  template <class Kernel>
  BilinearForm& add_boundary(Kernel&& kernel, const std::vector<int>& colors = {});
  /// The same on each interior facet of the given colours (every interior facet when empty), once per facet. The first
  /// side is the first cell of mesh.entity_cells(Dim - 1, f), or the fine cell of a hanging facet; c.test_across and
  /// c.trial_across are the side across at the same points. local has the rows of the test functions of the first side
  /// then those across, and the columns of the trial functions in the same way. The assembly throws if a selected
  /// facet is a junction of three cells or more.
  template <class Kernel>
  BilinearForm& add_interior(Kernel&& kernel, const std::vector<int>& colors = {});

  const TestSpace& test() const noexcept { return *test_; }
  const TrialSpace& trial() const noexcept { return *trial_; }
  int degree() const noexcept { return degree_; }

 private:
  template <class, class, class>
  friend class detail::Assembler;
  using Material = detail::Material<Scalar, T, SpaceDim>;
  using Kernel = std::function<void(const Context&, MatrixOut<Scalar>)>;
  struct OperatorTerm {
    int test_field;
    Operator test_op;
    detail::OperatorShape test_shape;
    int trial_field;
    Operator trial_op;
    detail::OperatorShape trial_shape;
    Material k;
    std::vector<int> colors;
    detail::TermDomain domain;
  };
  struct KernelTerm {
    detail::Region region;
    Kernel kernel;
    std::vector<int> colors;
  };
  template <class F>
  BilinearForm& add_kernel(detail::Region region, F&& kernel, const std::vector<int>& colors, const char* where);

  const TestSpace* test_;
  const TrialSpace* trial_;
  int degree_;
  std::vector<OperatorTerm> operator_terms_;
  std::vector<KernelTerm> kernel_terms_;
};

/// A linear form on a test space: a sum of terms, with `columns` right sides; each term goes to one column. A term is
/// the integral of (A_test v)^T f. The same rules as BilinearForm apply to the space, the callables and the copies.
template <class Scalar, class TestSpace>
class LinearForm {
  using TestTraits = detail::SpaceTraits<TestSpace>;
  using T = typename TestTraits::Real;
  static constexpr int SpaceDim = TestTraits::space_dim;
  static_assert(detail::is_form_scalar<Scalar, T>, "LinearForm: Scalar must be T or std::complex<T>");

 public:
  using TestValues = typename TestTraits::Values;
  using Context = LinearContext<TestValues>;

  /// Throws std::invalid_argument for a negative degree or fewer than one column.
  LinearForm(const TestSpace& test, int degree, int columns = 1);
  LinearForm(const TestSpace&&, int, int = 1) = delete;
  LinearForm(LinearForm&&) noexcept = default;
  LinearForm(const LinearForm&) = delete;

  /// The integral over the cells of `domain` with the given colours (every cell when empty) of (A_test v)^T f, into
  /// column `column`. domain: the mesh of the space or a mesh derived from it, as for BilinearForm::add. f is a number
  /// (a = 1), a matrix a x 1, or a function f(x, values) or f(cell, x, values) writing a rows. Plain spaces only.
  /// Throws std::invalid_argument if the operator does not apply, if the space is neither on domain nor on a mesh that
  /// domain derives from, if f does not fit, or if the column is out of range.
  template <class Domain, class F>
  LinearForm& add(Operator test_op, const Domain& domain, F&& f, const std::vector<int>& colors = {}, int column = 0);
  template <class Domain, class F>
  LinearForm& add(Operator, const Domain&&, F&&, const std::vector<int>& = {}, int = 0) = delete;
  /// The same on a field of the test space.
  template <class Domain, class F>
  LinearForm& add(int test_field, Operator test_op, const Domain& domain, F&& f, const std::vector<int>& colors = {},
                  int column = 0);
  template <class Domain, class F>
  LinearForm& add(int, Operator, const Domain&&, F&&, const std::vector<int>& = {}, int = 0) = delete;

  /// kernel(const Context& c, MatrixOut<Scalar> local): local has one row per local function (test.size(), or the
  /// rows of both sides on an interior facet) and one column per right side, set to zero before each call. The regions
  /// are those of BilinearForm.
  template <class Kernel>
  LinearForm& add_cells(Kernel&& kernel, const std::vector<int>& colors = {});
  template <class Kernel>
  LinearForm& add_boundary(Kernel&& kernel, const std::vector<int>& colors = {});
  template <class Kernel>
  LinearForm& add_interior(Kernel&& kernel, const std::vector<int>& colors = {});

  const TestSpace& test() const noexcept { return *test_; }
  int degree() const noexcept { return degree_; }
  int columns() const noexcept { return columns_; }

 private:
  template <class, class, class>
  friend class detail::Assembler;
  using Material = detail::Material<Scalar, T, SpaceDim>;
  using Kernel = std::function<void(const Context&, MatrixOut<Scalar>)>;
  struct OperatorTerm {
    int test_field;
    Operator test_op;
    detail::OperatorShape test_shape;
    Material f;
    std::vector<int> colors;
    int column;
    detail::TermDomain domain;
  };
  struct KernelTerm {
    detail::Region region;
    Kernel kernel;
    std::vector<int> colors;
  };
  template <class F>
  LinearForm& add_kernel(detail::Region region, F&& kernel, const std::vector<int>& colors, const char* where);
  /// add(test_field, ...), the messages prefixed by `where` and naming the space and the field by `role` ("test", or
  /// nothing for the error functions of errors.hpp).
  template <class Domain, class F>
  LinearForm& add_term(int test_field, Operator test_op, const Domain& domain, F&& f, const std::vector<int>& colors,
                       int column, const char* where, const char* role);

  const TestSpace* test_;
  int degree_;
  int columns_;
  std::vector<OperatorTerm> operator_terms_;
  std::vector<KernelTerm> kernel_terms_;
};

/// Deduces the spaces: auto a = fe::bilinear_form<std::complex<double>>(V, V, 4).
template <class Scalar, class TestSpace, class TrialSpace>
BilinearForm<Scalar, TestSpace, TrialSpace> bilinear_form(const TestSpace& test, const TrialSpace& trial, int degree) {
  return BilinearForm<Scalar, TestSpace, TrialSpace>(test, trial, degree);
}
template <class Scalar, class TestSpace, class TrialSpace>
void bilinear_form(const TestSpace&&, const TrialSpace&, int) = delete;
template <class Scalar, class TestSpace, class TrialSpace>
void bilinear_form(const TestSpace&, const TrialSpace&&, int) = delete;
template <class Scalar, class TestSpace, class TrialSpace>
void bilinear_form(const TestSpace&&, const TrialSpace&&, int) = delete;

/// Deduces the space: auto l = fe::linear_form<double>(V, 4).
template <class Scalar, class TestSpace>
LinearForm<Scalar, TestSpace> linear_form(const TestSpace& test, int degree, int columns = 1) {
  return LinearForm<Scalar, TestSpace>(test, degree, columns);
}
template <class Scalar, class TestSpace>
void linear_form(const TestSpace&&, int, int = 1) = delete;

}  // namespace fe

#include "fe/assembly/detail/forms_impl.hpp"
