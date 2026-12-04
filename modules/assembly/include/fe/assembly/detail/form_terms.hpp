#pragma once
/// \file
/// Internal pieces of the forms (included by forms.hpp): what the assembly needs to know of a space, the shape of an
/// operator on a field, and the material functions and data in one stored form.

#include <complex>
#include <cstdint>
#include <functional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/space/product_space.hpp"

namespace fe {
namespace detail {

template <class Scalar, class TestSpace, class TrialSpace>
class Assembler;

/// True for the scalar types of the matrices: T or std::complex<T>.
template <class Scalar, class T>
constexpr bool is_form_scalar = std::is_same_v<Scalar, T> || std::is_same_v<Scalar, std::complex<T>>;

template <class X>
struct IsComplex : std::false_type {};
template <class X>
struct IsComplex<std::complex<X>> : std::true_type {};

template <class X>
constexpr bool always_false = false;

/// Where the terms are integrated: the cells, boundary facets and interior facets of the mesh of the spaces (operator
/// terms on that mesh, and kernels), or the cells of a derived mesh (operator terms).
enum class Region : std::uint8_t { cells, boundary, interior, derived };

/// The integration mesh of an operator term: the mesh of the spaces, or a DerivedMesh whose cells have dimension dim.
struct TermDomain {
  const void* mesh = nullptr;  ///< the Mesh of the spaces, or the DerivedMesh
  int dim = 0;
  bool derived = false;
};

/// What a domain of an operator term is: a Mesh or a DerivedMesh.
template <class Domain>
struct DomainTraits {
  static constexpr bool valid = false;
};
template <class T, int Dim, int SpaceDim>
struct DomainTraits<Mesh<T, Dim, SpaceDim>> {
  static constexpr bool valid = true;
  static constexpr bool derived = false;
  static constexpr int dim = Dim;
  static constexpr int space_dim = SpaceDim;
  using Real = T;
};
template <class T, int Dim, int SpaceDim>
struct DomainTraits<DerivedMesh<T, Dim, SpaceDim>> {
  static constexpr bool valid = true;
  static constexpr bool derived = true;
  static constexpr int dim = Dim;
  static constexpr int space_dim = SpaceDim;
  using Real = T;
};

/// What the assembly needs of a space: a FunctionSpace is one field with one copy, a ProductSpace its fields.
template <class Space>
struct SpaceTraits {
  static_assert(always_false<Space>, "forms: a space must be an fe::FunctionSpace or an fe::ProductSpace");
};

template <class T, int Dim, int SpaceDim>
struct SpaceTraits<FunctionSpace<T, Dim, SpaceDim>> {
  using Real = T;
  static constexpr int dim = Dim;
  static constexpr int space_dim = SpaceDim;
  static constexpr bool is_product = false;
  using Space = FunctionSpace<T, Dim, SpaceDim>;
  using Values = CellValues<T, Dim, SpaceDim>;

  static const Mesh<T, Dim, SpaceDim>& mesh(const Space& s) noexcept { return s.mesh(); }
  static int num_fields(const Space&) noexcept { return 1; }
  static const Space& space(const Space& s, int) noexcept { return s; }
  static int copies(const Space&, int) noexcept { return 1; }
  static Index num_dofs(const Space& s) noexcept { return s.num_dofs(); }
  static Index offset(const Space&, int) noexcept { return 0; }
  static Index size(const Space& s, int) noexcept { return s.num_dofs(); }
  static const Values& field(const Values& v, int) noexcept { return v; }
  /// First local row of copy 0 of a field.
  static int row(const Values&, int) noexcept { return 0; }
  /// Appends the global DOFs of the local rows of a cell, in the order of Values::dofs().
  static void cell_dofs(const Space& s, Index cell, std::vector<Index>& out) {
    const Span<Index> dofs = s.cell_dofs(cell);
    out.insert(out.end(), dofs.begin(), dofs.end());
  }
};

template <class T, int Dim, int SpaceDim>
struct SpaceTraits<ProductSpace<T, Dim, SpaceDim>> {
  using Real = T;
  static constexpr int dim = Dim;
  static constexpr int space_dim = SpaceDim;
  static constexpr bool is_product = true;
  using Space = ProductSpace<T, Dim, SpaceDim>;
  using Values = ProductValues<T, Dim, SpaceDim>;

  static const Mesh<T, Dim, SpaceDim>& mesh(const Space& s) noexcept { return s.mesh(); }
  static int num_fields(const Space& s) noexcept { return s.num_fields(); }
  static const FunctionSpace<T, Dim, SpaceDim>& space(const Space& s, int f) { return s.space(f); }
  static int copies(const Space& s, int f) { return s.copies(f); }
  static Index num_dofs(const Space& s) noexcept { return s.num_dofs(); }
  static Index offset(const Space& s, int f) { return s.offset(f); }
  static Index size(const Space& s, int f) { return s.size(f); }
  static const CellValues<T, Dim, SpaceDim>& field(const Values& v, int f) { return v.field(f); }
  static int row(const Values& v, int f) { return v.row(f, 0); }
  static void cell_dofs(const Space& s, Index cell, std::vector<Index>& out) {
    for (int f = 0; f < s.num_fields(); ++f) {
      const Span<Index> dofs = s.space(f).cell_dofs(cell);
      for (int c = 0; c < s.copies(f); ++c)
        for (const Index j : dofs) out.push_back(s.dof(f, c, j));
    }
  }
};

// --- operators ---

/// The components of an operator on a field.
struct OperatorShape {
  int components = 0;       ///< a: on the whole field, every copy
  int copy_components = 0;  ///< per copy, when per_copy
  bool per_copy = true;     ///< applied to each copy (block diagonal), or to a vector field as a whole
};

inline const char* name(Operator op) noexcept {
  switch (op) {
    case Operator::value:
      return "value";
    case Operator::grad:
      return "grad";
    case Operator::div:
      return "div";
    case Operator::curl:
      return "curl";
    case Operator::curlS:
      return "curlS";
    case Operator::hessian:
      return "hessian";
    case Operator::laplacian:
      return "laplacian";
    case Operator::symmetric_gradient:
      return "symmetric_gradient";
    case Operator::normal_derivative:
      return "normal_derivative";
    case Operator::normal_component:
      return "normal_component";
    case Operator::tangential_component:
      return "tangential_component";
  }
  return "unknown";
}

/// The shape of an operator on a field of `copies` copies of `space`, integrated on cells of dimension `domain_dim`
/// (Dim on the mesh of the space, less on a mesh derived from it). Throws std::invalid_argument, prefixed by `where`,
/// if the operator does not apply.
template <class T, int Dim, int SpaceDim>
OperatorShape operator_shape(const FunctionSpace<T, Dim, SpaceDim>& space, int copies, Operator op, int field,
                             int domain_dim, const char* where) {
  const MapType map = space.map_type();
  const bool derivatives = map == MapType::identity;  // scalar families without l2_piola
  const bool piola = map == MapType::contravariant_piola || map == MapType::covariant_piola;
  const bool vector_field = space.value_size() == 1 && copies == SpaceDim;
  // The normal operators need the normal of the integration cells: lines in the plane and surfaces in space.
  const bool facet = domain_dim >= 1 && domain_dim == SpaceDim - 1;
  const auto per_copy = [copies](int c1) { return OperatorShape{copies * c1, c1, true}; };
  const auto whole = [](int a) { return OperatorShape{a, 0, false}; };
  std::string reason;
  switch (op) {
    case Operator::value:
      return per_copy(space.value_size());
    case Operator::grad:
      if (derivatives) return per_copy(SpaceDim);
      reason = "it needs a scalar family without l2_piola";
      break;
    case Operator::div:
      if (map == MapType::contravariant_piola) return per_copy(1);
      if (vector_field && derivatives) return whole(1);
      reason = "it needs an H(div) space or a vector field (a scalar space without l2_piola, with SpaceDim copies)";
      break;
    case Operator::curl:
      if (map == MapType::covariant_piola && Dim >= 2) return per_copy(Dim == 2 ? 1 : 3);
      if (vector_field && derivatives && SpaceDim >= 2) return whole(SpaceDim == 2 ? 1 : 3);
      reason = "it needs an H(curl) space on cells of dimension 2 or 3, or a vector field in the plane or in space";
      break;
    case Operator::curlS:
      if (derivatives && facet) return per_copy(SpaceDim == 3 ? 3 : 1);
      reason = "it needs a scalar family without l2_piola, integrated on lines in the plane or surfaces in space";
      break;
    case Operator::hessian:
    case Operator::laplacian:
      if (derivatives && Dim == SpaceDim) return per_copy(op == Operator::hessian ? SpaceDim * SpaceDim : 1);
      reason = "it needs a scalar family without l2_piola on cells of the dimension of the space (Dim = SpaceDim)";
      break;
    case Operator::symmetric_gradient:
      if (vector_field && derivatives) return whole(SpaceDim * (SpaceDim + 1) / 2);
      reason = "it needs a vector field (a scalar space without l2_piola, with SpaceDim copies)";
      break;
    case Operator::normal_derivative:
      if (derivatives && facet) return per_copy(1);
      reason = "it needs a scalar family without l2_piola, integrated on lines in the plane or surfaces in space";
      break;
    case Operator::normal_component:
    case Operator::tangential_component:
      if (facet && piola) return per_copy(op == Operator::normal_component ? 1 : SpaceDim);
      if (facet && vector_field) return whole(op == Operator::normal_component ? 1 : SpaceDim);
      reason = "it needs an H(div) or H(curl) space, or a vector field, integrated on lines in the plane or "
               "surfaces in space";
      break;
  }
  detail::invalid_argument(std::string(where) + ": the operator " + name(op) + " does not apply to field " +
                           std::to_string(field) + " (" + std::to_string(copies) + " cop" +
                           (copies == 1 ? "y" : "ies") + " of a space of dimension " + std::to_string(Dim) +
                           " in dimension " + std::to_string(SpaceDim) +
                           (domain_dim == Dim ? std::string()
                                              : ", integrated on cells of dimension " + std::to_string(domain_dim)) +
                           "): " + reason);
}

// --- material functions and data ---

/// A material function or a datum in one stored form.
template <class Scalar, class T, int SpaceDim>
struct Material {
  enum class Kind : std::uint8_t {
    constant,  ///< a number: the number times the identity (bilinear), or a single component (linear)
    matrix,    ///< a constant matrix
    function,  ///< a function writing 1 row (a = b) or a * b rows (bilinear), a rows (linear)
    tensor,    ///< a function writing a full a x a matrix (bilinear, a = b)
  };
  using Function = std::function<void(Index, PointsIn<T, SpaceDim>, MatrixOut<Scalar>)>;

  Kind kind = Kind::constant;
  Scalar value = Scalar(1);
  Matrix<Scalar> matrix;
  Function function;

  /// Rows that the function writes, for operators of a and b components (b = 0 for a linear datum).
  int rows(int a, int b) const noexcept {
    if (b == 0) return a;
    if (kind == Kind::tensor) return a * b;
    return a == b ? 1 : a * b;
  }
};

template <class X>
struct IsTensor : std::false_type {};
template <class F>
struct IsTensor<Tensor<F>> : std::true_type {};

/// The callable as a function of (cell, x, values), from either signature.
template <class Scalar, class T, int SpaceDim, class F>
typename Material<Scalar, T, SpaceDim>::Function material_function(F&& f) {
  using D = std::decay_t<F>;
  if constexpr (std::is_invocable_v<const D&, Index, PointsIn<T, SpaceDim>, MatrixOut<Scalar>>) {
    return [g = D(std::forward<F>(f))](Index cell, PointsIn<T, SpaceDim> x, MatrixOut<Scalar> values) {
      g(cell, x, values);
    };
  } else if constexpr (std::is_invocable_v<const D&, PointsIn<T, SpaceDim>, MatrixOut<Scalar>>) {
    return [g = D(std::forward<F>(f))](Index, PointsIn<T, SpaceDim> x, MatrixOut<Scalar> values) { g(x, values); };
  } else {
    static_assert(always_false<D>,
                  "forms: a material function or a datum must be callable as f(x, values) or f(cell, x, values), "
                  "with x a PointsIn<T, SpaceDim>, cell an Index and values a MatrixOut<Scalar> (or be a number, a "
                  "matrix or fe::tensor(f))");
    return {};
  }
}

/// A material K or a datum f in stored form: a number, an Eigen matrix, fe::tensor(function) or a function.
template <class Scalar, class T, int SpaceDim, class K>
Material<Scalar, T, SpaceDim> make_material(K&& k) {
  using D = std::decay_t<K>;
  Material<Scalar, T, SpaceDim> m;
  if constexpr (std::is_arithmetic_v<D> || IsComplex<D>::value) {
    static_assert(IsComplex<Scalar>::value || !IsComplex<D>::value,
                  "forms: a complex number in a form whose Scalar is real");
    m.kind = Material<Scalar, T, SpaceDim>::Kind::constant;
    m.value = Scalar(k);
  } else if constexpr (std::is_base_of_v<Eigen::EigenBase<D>, D>) {
    m.kind = Material<Scalar, T, SpaceDim>::Kind::matrix;
    m.matrix = k.template cast<Scalar>();
  } else if constexpr (IsTensor<D>::value) {
    m.kind = Material<Scalar, T, SpaceDim>::Kind::tensor;
    m.function = material_function<Scalar, T, SpaceDim>(std::forward<K>(k).function);
  } else {
    m.kind = Material<Scalar, T, SpaceDim>::Kind::function;
    m.function = material_function<Scalar, T, SpaceDim>(std::forward<K>(k));
  }
  return m;
}

/// Checks that a material K fits operators of a and b components (b = 0: a datum of a linear term). Throws
/// std::invalid_argument, prefixed by `where`.
template <class Scalar, class T, int SpaceDim>
void check_material(const Material<Scalar, T, SpaceDim>& m, int a, int b, const char* where) {
  using Kind = typename Material<Scalar, T, SpaceDim>::Kind;
  const std::string sizes = b == 0 ? std::to_string(a) + " component" + (a == 1 ? "" : "s")
                                   : std::to_string(a) + " and " + std::to_string(b) + " components";
  switch (m.kind) {
    case Kind::constant:
      if (b == 0 ? a != 1 : a != b)
        detail::invalid_argument(std::string(where) + ": a number needs " +
                                 (b == 0 ? "an operator of 1 component" : "two operators of the same components") +
                                 ", and the operators have " + sizes + "; give a matrix or a function");
      break;
    case Kind::matrix:
      if (m.matrix.rows() != a || m.matrix.cols() != (b == 0 ? 1 : b))
        detail::invalid_argument(std::string(where) + ": the matrix is " + std::to_string(m.matrix.rows()) + " x " +
                                 std::to_string(m.matrix.cols()) + ", and the operators need " + std::to_string(a) +
                                 " x " + std::to_string(b == 0 ? 1 : b));
      break;
    case Kind::tensor:
      if (b == 0) detail::invalid_argument(std::string(where) + ": fe::tensor marks a material of a bilinear term");
      if (a != b)
        detail::invalid_argument(std::string(where) + ": fe::tensor needs two operators of the same components, and "
                                 "they have " + sizes);
      break;
    case Kind::function:
      break;
  }
}

/// Checks a kernel: callable with (const Context&, MatrixOut<Scalar>).
template <class Context, class Scalar, class F>
constexpr void check_kernel() {
  static_assert(std::is_invocable_v<const std::decay_t<F>&, const Context&, MatrixOut<Scalar>>,
                "forms: a kernel must be callable as kernel(const Context& c, MatrixOut<Scalar> local), without "
                "modifying itself (a const call operator)");
}

}  // namespace detail
}  // namespace fe
