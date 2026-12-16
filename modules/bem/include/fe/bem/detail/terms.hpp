#pragma once
/// \file
/// What the terms of the operators and of the potentials share: the checks and the sizes of their fields, the
/// components of an operator on a field, the entries of a product, and the kernel and the coefficient of a term in a
/// medium.

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/bem/boundary_operator.hpp"

namespace fe::detail {

template <class...>
using void_t = void;

/// A kernel: rows(), cols(), info() and a Scalar.
template <class K, class = void>
struct IsKernel : std::false_type {};
template <class K>
struct IsKernel<
    K, void_t<typename K::Scalar, decltype(std::declval<const K&>().rows()), decltype(std::declval<const K&>().info())>>
    : std::true_type {};

/// A built-in family: a member template kernel<T, SpaceDim>(medium).
template <class F, class T, int SpaceDim, class M, class = void>
struct IsBuiltinFamily : std::false_type {};
template <class F, class T, int SpaceDim, class M>
struct IsBuiltinFamily<
    F, T, SpaceDim, M,
    void_t<decltype(std::declval<const F&>().template kernel<T, SpaceDim>(std::declval<const M&>()))>>
    : std::true_type {};

/// The kernel of a term in medium m: the kernel itself, or the one a family builds for m.
template <class T, int SpaceDim, class M, class K>
auto kernel_for(const K& k, const M& m) {
  if constexpr (IsKernel<K>::value) {
    (void)m;
    return k;
  } else if constexpr (IsBuiltinFamily<K, T, SpaceDim, M>::value) {
    return k.template kernel<T, SpaceDim>(m);
  } else {
    static_assert(std::is_invocable_v<const K&, const M&>,
                  "a term: the kernel is neither a kernel nor a family (a callable of the medium)");
    return k(m);
  }
}

/// The coefficient of a term in medium m: the number itself, or what the callable returns for m.
template <class M, class C>
auto coefficient_for(const C& c, const M& m) {
  if constexpr (std::is_invocable_v<const C&, const M&>)
    return c(m);
  else
    return c;
}

/// A value of type From that converts to Scalar without loss: no complex value into a real operator.
template <class Scalar, class From>
constexpr bool converts_without_loss =
    !(std::is_same_v<Scalar, typename Eigen::NumTraits<Scalar>::Real> &&
      !std::is_same_v<std::decay_t<From>, typename Eigen::NumTraits<std::decay_t<From>>::Real>);

/// A type with an operator==.
template <class K, class = void>
struct IsComparable : std::false_type {};
template <class K>
struct IsComparable<K, void_t<decltype(static_cast<bool>(std::declval<const K&>() == std::declval<const K&>()))>>
    : std::true_type {};

/// A kernel K behind the virtual interface of the assembly; its values are converted to Scalar when K is real and the
/// operator complex.
template <class Scalar, class T, int SpaceDim, class K>
class KernelHolder final : public KernelEval<Scalar, T, SpaceDim> {
 public:
  explicit KernelHolder(K kernel) : kernel_(std::move(kernel)) {}
  void evaluate(const KernelPoints<T, SpaceDim>& p, MatrixOut<Scalar> values) const override {
    using KS = typename K::Scalar;
    if constexpr (std::is_same_v<KS, Scalar>) {
      kernel_(p, values);
    } else {
      Matrix<KS> own(values.rows(), values.cols());
      own.setZero();
      kernel_(p, own);
      values = own.template cast<Scalar>();
    }
  }
  bool equals(const KernelEval<Scalar, T, SpaceDim>& other) const override {
    if (&other == this) return true;
    if constexpr (IsComparable<K>::value) {
      const auto* same = dynamic_cast<const KernelHolder*>(&other);
      return same && static_cast<bool>(kernel_ == same->kernel_);
    } else {
      return false;
    }
  }

  std::optional<GreenFunction> green() const override { return green_function(kernel_); }
  bool odd() const override { return is_odd(kernel_); }

 private:
  K kernel_;
};

/// The number of rows or columns of a field: those of its basis, or the functions of its space, times its copies.
template <class T, int SpaceDim>
Index field_size(const BoundaryField<T, SpaceDim>& f) {
  return Index(f.copies) * (f.basis ? Index(f.basis->cols()) : f.space->num_dofs());
}

/// Throws std::invalid_argument for a field without space, on a mesh that is not an interface of the model, with a
/// number of copies below 1, or with a basis of another size. `role` names the fields: "BoundaryOperator: test field".
template <class Model>
void check_fields(const Model& model, const std::vector<BoundaryField<typename Model::Real, Model::space_dim>>& fields,
                  const std::string& role) {
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const auto& f = fields[i];
    const std::string which = role + " " + std::to_string(i);
    if (!f.space) invalid_argument(which + " has no space");
    if (model.find(f.space->mesh()) < 0) invalid_argument(which + " is not on the mesh of an interface");
    if (f.copies < 1) invalid_argument(which + " has " + std::to_string(f.copies) + " copies");
    if (f.basis && f.basis->rows() != f.space->num_dofs())
      invalid_argument(which + ": its basis has " + std::to_string(f.basis->rows()) + " rows for " +
                       std::to_string(f.space->num_dofs()) + " functions");
  }
}

/// The number of components of an operator on one copy of a field. Throws std::invalid_argument for an operator that
/// the space lacks, naming `where`.
template <class T, int SpaceDim>
int field_components(const BoundaryField<T, SpaceDim>& f, Operator op, const std::string& where) {
  const MapType map = f.space->map_type();
  const bool scalar = map == MapType::identity;
  switch (op) {
    case Operator::value:
      return f.space->value_size();
    case Operator::grad:
      if (scalar) return SpaceDim;
      break;
    case Operator::div:
      if (map == MapType::contravariant_piola) return 1;
      break;
    case Operator::curl:
      if (map == MapType::covariant_piola && SpaceDim == 3) return 1;  // the scalar curl on a surface
      break;
    case Operator::curlS:
      if (scalar) return SpaceDim == 3 ? 3 : 1;
      break;
    default:
      invalid_argument(where + ": the operator " + name(op) + " does not apply to functions on lines and surfaces");
  }
  invalid_argument(where + ": the space of the field has no operator " + name(op));
}

/// The entries of the matrix M of a term (ProductEntry), for a kernel of kr x kc and operators of a and b components.
/// Throws std::invalid_argument when the sizes do not fit, naming `where`.
template <int SpaceDim>
std::vector<ProductEntry> product_entries(Product product, int kr, int kc, int a, int b, const std::string& where) {
  std::vector<ProductEntry> entries;
  const auto fail = [&]() {
    invalid_argument(where + ": a " + std::to_string(kr) + " x " + std::to_string(kc) + " kernel with operators of " +
                     std::to_string(a) + " and " + std::to_string(b) + " components and the " +
                     (product == Product::dot ? "dot" : "cross") + " product");
  };
  if (product == Product::dot) {
    if (kr == 1 && kc == 1) {
      if (a != b) fail();
      for (int alpha = 0; alpha < a; ++alpha) entries.push_back({alpha, alpha, 0, 1.0});
    } else {
      if (kr != a || kc != b) fail();
      for (int beta = 0; beta < b; ++beta)
        for (int alpha = 0; alpha < a; ++alpha) entries.push_back({alpha, beta, alpha + a * beta, 1.0});
    }
  } else if (SpaceDim == 3) {  // v . (K x u) = sum eps_ijk v_i K_j u_k
    if (kr != 3 || kc != 1 || a != 3 || b != 3) fail();
    for (int i = 0; i < 3; ++i)
      for (int k = 0; k < 3; ++k)
        if (i != k) {
          const int j = 3 - i - k;
          const double sign = (j == (i + 1) % 3) ? 1.0 : -1.0;  // eps_ijk
          entries.push_back({i, k, j, sign});
        }
  } else {  // v (K_x u_y - K_y u_x)
    if (kr != 2 || kc != 1 || a != 1 || b != 2) fail();
    entries.push_back({0, 1, 0, 1.0});
    entries.push_back({0, 0, 1, -1.0});
  }
  return entries;
}

/// The part of a term that its medium gives: the kernel, its size and its properties, and the coefficient.
template <class Scalar, class T, int SpaceDim, class M, class Kernel, class Coefficient>
BemTerm<Scalar, T, SpaceDim> resolve_term(const M& m, const Kernel& kernel, const Coefficient& coefficient) {
  auto k = kernel_for<T, SpaceDim>(kernel, m);
  using K = decltype(k);
  static_assert(IsKernel<K>::value, "a term: a family must return a kernel");
  static_assert(std::is_same_v<typename K::Scalar, T> || std::is_same_v<typename K::Scalar, std::complex<T>>,
                "a term: the kernel's Scalar must be T or std::complex<T>");
  static_assert(converts_without_loss<Scalar, typename K::Scalar>, "a term: a complex kernel with a real Scalar");
  const auto c = coefficient_for(coefficient, m);
  static_assert(converts_without_loss<Scalar, decltype(c)>, "a term: a complex coefficient with a real Scalar");
  BemTerm<Scalar, T, SpaceDim> term;
  term.medium = m.id();
  term.coefficient = Scalar(c);
  term.kernel_rows = k.rows();
  term.kernel_cols = k.cols();
  term.info = k.info();
  term.kernel = std::make_unique<KernelHolder<Scalar, T, SpaceDim, K>>(std::move(k));
  return term;
}

}  // namespace fe::detail
