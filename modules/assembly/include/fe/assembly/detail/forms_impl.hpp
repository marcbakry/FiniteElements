#pragma once
/// \file
/// Implementation of the forms of forms.hpp (included by it).

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace fe {
namespace detail {

/// "the test space" for the role "test" and the noun "space", or "the space" for an empty role.
inline std::string role_noun(const char* role, const char* noun) {
  return std::string("the ") + (*role == '\0' ? std::string() : std::string(role) + " ") + noun;
}

/// Throws std::invalid_argument, prefixed by `where`, if a field is out of range.
template <class Space>
void check_form_field(const Space& space, int field, const char* role, const char* where) {
  const int fields = SpaceTraits<Space>::num_fields(space);
  if (field < 0 || field >= fields)
    invalid_argument(std::string(where) + ": " + role_noun(role, "field") + " " + std::to_string(field) +
                     " is out of range (" + std::to_string(fields) + " field" + (fields == 1 ? ")" : "s)"));
}

/// True if the space lives on the mesh object m.
template <class Space, class M>
bool on_mesh(const Space& space, const M& m) noexcept {
  return static_cast<const void*>(&SpaceTraits<Space>::mesh(space)) == static_cast<const void*>(&m);
}

/// Throws std::invalid_argument, prefixed by `where`, unless the space can be integrated on the cells of `domain`: the
/// mesh of the space, or a DerivedMesh that is either the mesh of the space or made from it by boundary() or
/// entities(), as far as the ranges of its link tell.
template <class Domain, class Space>
void check_domain(const Domain& domain, const Space& space, const char* role, const char* where) {
  using Traits = SpaceTraits<Space>;
  using D = DomainTraits<Domain>;
  static_assert(D::valid, "forms: the integration mesh of an operator term must be the mesh of its spaces (an "
                          "fe::Mesh) or a mesh derived from it (an fe::DerivedMesh, from boundary() or entities())");
  if constexpr (D::valid) {
    static_assert(std::is_same_v<typename D::Real, typename Traits::Real> && D::space_dim == Traits::space_dim,
                  "forms: the integration mesh must have the scalar type and the space dimension of the spaces");
    if constexpr (!D::derived) {
      static_assert(D::dim == Traits::dim,
                    "forms: an integration mesh given as an fe::Mesh must be the mesh of the spaces; give the "
                    "fe::DerivedMesh of boundary() or entities() to integrate on a mesh derived from it");
      if (!on_mesh(space, domain))
        invalid_argument(std::string(where) + ": the integration mesh is not the mesh of " + role_noun(role, "space"));
    } else {
      if (on_mesh(space, domain.mesh)) return;
      const auto& mesh = Traits::mesh(space);
      const Index cells = domain.mesh.num_cells();
      const std::string start =
          std::string(where) + ": " + role_noun(role, "space") + " is not on the integration mesh, ";
      if (Traits::dim <= D::dim)
        invalid_argument(start + "which has cells of dimension " + std::to_string(D::dim) +
                         ", and cannot be on a mesh it derives from (the space has dimension " +
                         std::to_string(Traits::dim) + ")");
      if (static_cast<Index>(domain.link.cell.size()) != cells ||
          static_cast<Index>(domain.link.entity.size()) != cells)
        invalid_argument(start + "and the integration mesh was not made by boundary() or entities() (its link has no "
                         "local entity per cell)");
      for (Index c = 0; c < cells; ++c) {
        const Index source = domain.link.cell[static_cast<std::size_t>(c)];
        if (source < 0 || source >= mesh.num_cells())
          invalid_argument(start + "and cell " + std::to_string(c) + " of the integration mesh comes from cell " +
                           std::to_string(source) + ", which the mesh of the space does not have (" +
                           std::to_string(mesh.num_cells()) + " cells)");
      }
    }
  }
}

/// The domain of a term, as the forms store it.
template <class Domain>
TermDomain term_domain(const Domain& domain) noexcept {
  return TermDomain{&domain, DomainTraits<Domain>::dim, DomainTraits<Domain>::derived};
}

/// True if the two spaces live on the same mesh object.
template <class A, class B>
bool same_mesh(const A& a, const B& b) noexcept {
  return static_cast<const void*>(&SpaceTraits<A>::mesh(a)) == static_cast<const void*>(&SpaceTraits<B>::mesh(b));
}

inline void check_degree(int degree, const char* where) {
  if (degree < 0) invalid_argument(std::string(where) + ": the degree is negative (" + std::to_string(degree) + ")");
}

}  // namespace detail

// --- BilinearForm ---

template <class Scalar, class TestSpace, class TrialSpace>
BilinearForm<Scalar, TestSpace, TrialSpace>::BilinearForm(const TestSpace& test, const TrialSpace& trial, int degree)
    : test_(&test), trial_(&trial), degree_(degree) {
  detail::check_degree(degree, "BilinearForm");
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class Domain, class K>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add(
    Operator test_op, Operator trial_op, const Domain& domain, K&& k, const std::vector<int>& colors) {
  static_assert(!TestTraits::is_product && !TrialTraits::is_product,
                "BilinearForm::add: on a product, give the fields: add(test_field, test_op, trial_field, trial_op, ...)");
  return add(0, test_op, 0, trial_op, domain, std::forward<K>(k), colors);
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class Domain, class K>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add(
    int test_field, Operator test_op, int trial_field, Operator trial_op, const Domain& domain, K&& k,
    const std::vector<int>& colors) {
  const char* where = "BilinearForm::add";
  detail::check_form_field(*test_, test_field, "test", where);
  detail::check_form_field(*trial_, trial_field, "trial", where);
  detail::check_domain(domain, *test_, "test", where);
  detail::check_domain(domain, *trial_, "trial", where);
  const detail::TermDomain on = detail::term_domain(domain);
  const detail::OperatorShape test_shape =
      detail::operator_shape(TestTraits::space(*test_, test_field), TestTraits::copies(*test_, test_field), test_op,
                             test_field, on.dim, where);
  const detail::OperatorShape trial_shape =
      detail::operator_shape(TrialTraits::space(*trial_, trial_field), TrialTraits::copies(*trial_, trial_field),
                             trial_op, trial_field, on.dim, where);
  Material material = detail::make_material<Scalar, T, SpaceDim>(std::forward<K>(k));
  detail::check_material(material, test_shape.components, trial_shape.components, where);
  operator_terms_.push_back(OperatorTerm{test_field, test_op, test_shape, trial_field, trial_op, trial_shape,
                                         std::move(material), colors, on});
  return *this;
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class F>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add_kernel(
    detail::Region region, F&& kernel, const std::vector<int>& colors, const char* where) {
  detail::check_kernel<Context, Scalar, F>();
  if (!detail::same_mesh(*test_, *trial_))
    detail::invalid_argument(std::string(where) + ": the test and trial spaces of a kernel must be on the same mesh");
  kernel_terms_.push_back(KernelTerm{region, Kernel(std::forward<F>(kernel)), colors});
  return *this;
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class F>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add_cells(
    F&& kernel, const std::vector<int>& colors) {
  return add_kernel(detail::Region::cells, std::forward<F>(kernel), colors, "BilinearForm::add_cells");
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class F>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add_boundary(
    F&& kernel, const std::vector<int>& colors) {
  return add_kernel(detail::Region::boundary, std::forward<F>(kernel), colors, "BilinearForm::add_boundary");
}

template <class Scalar, class TestSpace, class TrialSpace>
template <class F>
BilinearForm<Scalar, TestSpace, TrialSpace>& BilinearForm<Scalar, TestSpace, TrialSpace>::add_interior(
    F&& kernel, const std::vector<int>& colors) {
  return add_kernel(detail::Region::interior, std::forward<F>(kernel), colors, "BilinearForm::add_interior");
}

// --- LinearForm ---

template <class Scalar, class TestSpace>
LinearForm<Scalar, TestSpace>::LinearForm(const TestSpace& test, int degree, int columns)
    : test_(&test), degree_(degree), columns_(columns) {
  detail::check_degree(degree, "LinearForm");
  if (columns < 1)
    detail::invalid_argument("LinearForm: a linear form has at least one column (" + std::to_string(columns) + ")");
}

template <class Scalar, class TestSpace>
template <class Domain, class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add(Operator test_op, const Domain& domain, F&& f,
                                                                  const std::vector<int>& colors, int column) {
  static_assert(!TestTraits::is_product,
                "LinearForm::add: on a product, give the field: add(test_field, test_op, domain, f, ...)");
  return add(0, test_op, domain, std::forward<F>(f), colors, column);
}

template <class Scalar, class TestSpace>
template <class Domain, class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add(int test_field, Operator test_op,
                                                                  const Domain& domain, F&& f,
                                                                  const std::vector<int>& colors, int column) {
  return add_term(test_field, test_op, domain, std::forward<F>(f), colors, column, "LinearForm::add", "test");
}

template <class Scalar, class TestSpace>
template <class Domain, class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add_term(int test_field, Operator test_op,
                                                                       const Domain& domain, F&& f,
                                                                       const std::vector<int>& colors, int column,
                                                                       const char* where, const char* role) {
  detail::check_form_field(*test_, test_field, role, where);
  detail::check_domain(domain, *test_, role, where);
  const detail::TermDomain on = detail::term_domain(domain);
  if (column < 0 || column >= columns_)
    detail::invalid_argument(std::string(where) + ": the column " + std::to_string(column) + " is out of range (" +
                             std::to_string(columns_) + " column" + (columns_ == 1 ? ")" : "s)"));
  const detail::OperatorShape shape = detail::operator_shape(
      TestTraits::space(*test_, test_field), TestTraits::copies(*test_, test_field), test_op, test_field, on.dim,
      where);
  Material datum = detail::make_material<Scalar, T, SpaceDim>(std::forward<F>(f));
  detail::check_material(datum, shape.components, 0, where);
  operator_terms_.push_back(OperatorTerm{test_field, test_op, shape, std::move(datum), colors, column, on});
  return *this;
}

template <class Scalar, class TestSpace>
template <class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add_kernel(detail::Region region, F&& kernel,
                                                                         const std::vector<int>& colors,
                                                                         const char*) {
  detail::check_kernel<Context, Scalar, F>();
  kernel_terms_.push_back(KernelTerm{region, Kernel(std::forward<F>(kernel)), colors});
  return *this;
}

template <class Scalar, class TestSpace>
template <class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add_cells(F&& kernel, const std::vector<int>& colors) {
  return add_kernel(detail::Region::cells, std::forward<F>(kernel), colors, "LinearForm::add_cells");
}

template <class Scalar, class TestSpace>
template <class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add_boundary(F&& kernel,
                                                                           const std::vector<int>& colors) {
  return add_kernel(detail::Region::boundary, std::forward<F>(kernel), colors, "LinearForm::add_boundary");
}

template <class Scalar, class TestSpace>
template <class F>
LinearForm<Scalar, TestSpace>& LinearForm<Scalar, TestSpace>::add_interior(F&& kernel,
                                                                           const std::vector<int>& colors) {
  return add_kernel(detail::Region::interior, std::forward<F>(kernel), colors, "LinearForm::add_interior");
}

}  // namespace fe
