#pragma once
/// \file
/// Implementation of BoundaryOperator: the fields, and the resolution of a term into one term per medium.

#include <string>
#include <type_traits>
#include <utility>

namespace fe {
namespace detail {

template <class...>
using void_t = void;

/// A kernel: rows(), cols(), info() and a Scalar.
template <class K, class = void>
struct IsKernel : std::false_type {};
template <class K>
struct IsKernel<K, void_t<typename K::Scalar, decltype(std::declval<const K&>().rows()),
                          decltype(std::declval<const K&>().info())>> : std::true_type {};

/// A built-in family: a member template kernel<T, SpaceDim>(medium).
template <class F, class T, int SpaceDim, class M, class = void>
struct IsBuiltinFamily : std::false_type {};
template <class F, class T, int SpaceDim, class M>
struct IsBuiltinFamily<F, T, SpaceDim, M,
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
                  "BoundaryOperator::add: the kernel is neither a kernel nor a family (a callable of the medium)");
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

 private:
  K kernel_;
};

}  // namespace detail

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>::BoundaryOperator(const Model& model, std::vector<Field> tests,
                                                  std::vector<Field> trials, const BemQuadrature& quadrature)
    : model_(&model), quadrature_(quadrature), tests_(std::move(tests)), trials_(std::move(trials)) {
  check_fields(tests_, "test");
  check_fields(trials_, "trial");
  if (quadrature_.degree < 0 || quadrature_.near_degree < 0 || !(quadrature_.near >= 0) ||
      quadrature_.subdivisions < 0 || quadrature_.singular_order[0] < 1 || quadrature_.singular_order[1] < 1 ||
      quadrature_.singular_order[2] < 1)
    detail::invalid_argument("BoundaryOperator: invalid BemQuadrature");
  set_offsets();
}

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>::BoundaryOperator(const Model& model, std::vector<Field> fields,
                                                  const BemQuadrature& quadrature)
    : BoundaryOperator(model, fields, fields, quadrature) {}

template <class Scalar, class Model>
void BoundaryOperator<Scalar, Model>::check_fields(const std::vector<Field>& fields, const char* role) const {
  for (std::size_t i = 0; i < fields.size(); ++i) {
    const Field& f = fields[i];
    const std::string which = std::string("BoundaryOperator: ") + role + " field " + std::to_string(i);
    if (!f.space) detail::invalid_argument(which + " has no space");
    if (model_->find(f.space->mesh()) < 0) detail::invalid_argument(which + " is not on the mesh of an interface");
    if (f.copies < 1) detail::invalid_argument(which + " has " + std::to_string(f.copies) + " copies");
    if (f.basis && f.basis->rows() != f.space->num_dofs())
      detail::invalid_argument(which + ": its basis has " + std::to_string(f.basis->rows()) + " rows for " +
                               std::to_string(f.space->num_dofs()) + " functions");
  }
}

template <class Scalar, class Model>
void BoundaryOperator<Scalar, Model>::set_offsets() {
  const auto size = [](const Field& f) {
    return Index(f.copies) * (f.basis ? Index(f.basis->cols()) : f.space->num_dofs());
  };
  row_offsets_.assign(1, 0);
  for (const Field& f : tests_) row_offsets_.push_back(row_offsets_.back() + size(f));
  col_offsets_.assign(1, 0);
  for (const Field& f : trials_) col_offsets_.push_back(col_offsets_.back() + size(f));
}

template <class Scalar, class Model>
const typename BoundaryOperator<Scalar, Model>::Field& BoundaryOperator<Scalar, Model>::test(int i) const {
  if (i < 0 || i >= num_tests()) detail::invalid_argument("BoundaryOperator::test: no test field " + std::to_string(i));
  return tests_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
const typename BoundaryOperator<Scalar, Model>::Field& BoundaryOperator<Scalar, Model>::trial(int j) const {
  if (j < 0 || j >= num_trials())
    detail::invalid_argument("BoundaryOperator::trial: no trial field " + std::to_string(j));
  return trials_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::row_offset(int i) const {
  test(i);
  return row_offsets_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::row_size(int i) const {
  test(i);
  return row_offsets_[static_cast<std::size_t>(i) + 1] - row_offsets_[static_cast<std::size_t>(i)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::col_offset(int j) const {
  trial(j);
  return col_offsets_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
Index BoundaryOperator<Scalar, Model>::col_size(int j) const {
  trial(j);
  return col_offsets_[static_cast<std::size_t>(j) + 1] - col_offsets_[static_cast<std::size_t>(j)];
}

template <class Scalar, class Model>
int BoundaryOperator<Scalar, Model>::components(const Field& f, Operator op, const char* where) const {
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
      detail::invalid_argument(std::string(where) + ": the operator " + detail::name(op) +
                               " does not apply to functions on lines and surfaces");
  }
  detail::invalid_argument(std::string(where) + ": the space of the field has no operator " + detail::name(op));
}

template <class Scalar, class Model>
std::vector<detail::ProductEntry> BoundaryOperator<Scalar, Model>::product_entries(Product product, int kr, int kc,
                                                                                   int a, int b, const char* where) {
  std::vector<detail::ProductEntry> entries;
  const auto fail = [&]() {
    detail::invalid_argument(std::string(where) + ": a " + std::to_string(kr) + " x " + std::to_string(kc) +
                             " kernel with operators of " + std::to_string(a) + " and " + std::to_string(b) +
                             " components and the " + (product == Product::dot ? "dot" : "cross") + " product");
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

template <class Scalar, class Model>
template <class Kernel, class Coefficient>
BoundaryOperator<Scalar, Model>& BoundaryOperator<Scalar, Model>::add(int test_field, Operator test_op,
                                                                      int trial_field, Operator trial_op, Side side,
                                                                      Kernel&& kernel, Coefficient&& coefficient,
                                                                      Product product) {
  const char* where = "BoundaryOperator::add";
  const Field& tf = test(test_field);
  const Field& sf = trial(trial_field);
  const int a = tf.copies * components(tf, test_op, where);
  const int b = sf.copies * components(sf, trial_op, where);
  const int ti = interface_of(tf), si = interface_of(sf);
  const Interface<T, SpaceDim>& test_interface = model_->interface(ti);
  const Interface<T, SpaceDim>& trial_interface = model_->interface(si);

  // The media of the term: one per side, with the normal of the term on the test interface.
  std::vector<std::pair<int, T>> media;
  if (side == Side::inside || side == Side::both) media.emplace_back(test_interface.inside, T(1));
  if (side == Side::outside || side == Side::both) media.emplace_back(test_interface.outside, T(-1));
  std::vector<detail::BemTerm<Scalar, T, SpaceDim>> added;
  for (const auto& [id, test_normal] : media) {
    const M& m = model_->medium(id);
    if (!m.has_field()) {
      if (side == Side::both) continue;
      detail::invalid_argument(std::string(where) + ": the medium " + std::to_string(id) + " on the " +
                               (side == Side::inside ? "inside" : "outside") + " of the test interface has no field");
    }
    // The normal of the term on the trial interface points out of the medium, as on the test interface.
    T trial_normal;
    if (si == ti)
      trial_normal = test_normal;
    else if (id == trial_interface.inside)
      trial_normal = T(1);
    else if (id == trial_interface.outside)
      trial_normal = T(-1);
    else
      continue;  // the medium does not touch the trial interface
    auto k = detail::kernel_for<T, SpaceDim>(kernel, m);
    using K = decltype(k);
    static_assert(detail::IsKernel<K>::value, "BoundaryOperator::add: a family must return a kernel");
    static_assert(std::is_same_v<typename K::Scalar, T> || std::is_same_v<typename K::Scalar, std::complex<T>>,
                  "BoundaryOperator::add: the kernel's Scalar must be T or std::complex<T>");
    static_assert(detail::converts_without_loss<Scalar, typename K::Scalar>,
                  "BoundaryOperator::add: a complex kernel in a real operator");
    const auto c = detail::coefficient_for(coefficient, m);
    static_assert(detail::converts_without_loss<Scalar, decltype(c)>,
                  "BoundaryOperator::add: a complex coefficient in a real operator");

    detail::BemTerm<Scalar, T, SpaceDim> term;
    term.test = test_field;
    term.trial = trial_field;
    term.test_op = test_op;
    term.trial_op = trial_op;
    term.test_normal = test_normal;
    term.trial_normal = trial_normal;
    term.medium = id;
    const T signs = (tf.oriented ? test_normal : T(1)) * (sf.oriented ? trial_normal : T(1));
    term.coefficient = Scalar(c) * Scalar(signs);
    term.kernel_rows = k.rows();
    term.kernel_cols = k.cols();
    term.info = k.info();
    if (term.info.singularity == Singularity::hyper)
      detail::invalid_argument(std::string(where) +
                               ": a hypersingular kernel has no Galerkin integral on the interfaces (the dyadic function "
                               "of Maxwell serves the potentials; the operators use the scalar kernel with surface "
                               "divergences or curls)");
    term.entries = product_entries(product, term.kernel_rows, term.kernel_cols, a, b, where);
    term.kernel = std::make_unique<detail::KernelHolder<Scalar, T, SpaceDim, K>>(std::move(k));
    added.push_back(std::move(term));
  }
  for (auto& term : added) terms_.push_back(std::move(term));
  return *this;
}

template <class Scalar, class Model>
BoundaryOperator<Scalar, Model>& BoundaryOperator<Scalar, Model>::add_local(int test_field, Operator test_op,
                                                                            int trial_field, Operator trial_op,
                                                                            Scalar coefficient) {
  const char* where = "BoundaryOperator::add_local";
  const Field& tf = test(test_field);
  const Field& sf = trial(trial_field);
  if (&tf.space->mesh() != &sf.space->mesh())
    detail::invalid_argument(std::string(where) + ": the two fields are on different meshes");
  const int a = components(tf, test_op, where), b = components(sf, trial_op, where);
  if (a != b || tf.copies != sf.copies)
    detail::invalid_argument(std::string(where) + ": operators of " + std::to_string(tf.copies * a) + " and " +
                             std::to_string(sf.copies * b) + " components");
  local_.push_back(detail::LocalTerm<Scalar>{test_field, trial_field, test_op, trial_op, coefficient});
  return *this;
}

}  // namespace fe
