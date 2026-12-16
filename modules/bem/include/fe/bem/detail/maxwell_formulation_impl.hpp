#pragma once
/// \file
/// Implementation of MaxwellFormulation: the currents and their bases, the blocks of PMCHWT and the right sides.

#include <array>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>

#include "fe/bem/detail/formulation.hpp"
#include "fe/bem/loop_star.hpp"
#include "fe/bem/maxwell_formulation.hpp"

namespace fe {
namespace detail {

/// grad_x (G - G_0), G the Helmholtz kernel and G_0 that of k = 0, where k h < 1 for the size h of the cells, and
/// grad_x G elsewhere. The static field of a loop has no circulation along another loop: the part of G_0 in the
/// operator K between loops is exactly zero, while the true values are of the order of k^2. This kernel leaves it out,
/// since its integration error would dominate the block at low frequency.
template <class T>
class DynamicGradient {
 public:
  using Scalar = std::complex<T>;
  DynamicGradient(Scalar wavenumber, T cell_size)
      : gradient_(wavenumber, KernelPart::gradient_x), dynamic_(std::abs(wavenumber) * cell_size < 1) {}
  int rows() const noexcept { return 3; }
  int cols() const noexcept { return 1; }
  KernelInfo<T> info() const noexcept {
    KernelInfo<T> info = gradient_.info();
    if (dynamic_) info.singularity = Singularity::weak, info.decay = 0;  // G_0 does not decay
    return info;
  }
  void operator()(const KernelPoints<T, 3>& p, MatrixOut<Scalar> values) const {
    if (!dynamic_) return gradient_(p, values);
    const Scalar ik = Scalar(0, 1) * gradient_.wavenumber();
    for (Index j = 0; j < p.d.cols(); ++j) {
      // (e^z (z - 1) + 1) / (4 pi r^2) in the direction d / r, z = i k r: the series z^2 / 2 + z^3 / 3 + ... +
      // (n - 1) z^n / n! where the difference would lose digits.
      const T r = p.d.col(j).norm();
      const Scalar z = ik * r;
      Scalar f = std::exp(z) * (z - T(1)) + T(1);
      if (std::abs(z) < T(0.5)) {
        Scalar power = z;  // z^n / n!
        f = 0;
        for (int n = 2; n <= 14; ++n) {
          power *= z / T(n);
          f += T(n - 1) * power;
        }
      }
      values.col(j) = (f / (T(4 * constants::pi) * r * r * r)) * p.d.col(j).template cast<Scalar>();
    }
  }
  friend bool operator==(const DynamicGradient& a, const DynamicGradient& b) noexcept {
    return a.gradient_ == b.gradient_ && a.dynamic_ == b.dynamic_;
  }

 private:
  Helmholtz<T, 3> gradient_;
  bool dynamic_;
};

template <class T>
bool is_odd(const DynamicGradient<T>&) {
  return true;
}

/// The far fields of a current of density u in a medium of wavenumber k, for a unit vector e in the place of x, with
/// g = exp(-i k e . y) / (4 pi): the part of G u across e, (I - e e^T) g u, and that of grad G x u, i k g e x u.
template <class T>
class FarCurrent {
 public:
  using Scalar = std::complex<T>;
  FarCurrent(Scalar wavenumber, bool curl) : k_(wavenumber), curl_(curl) {}
  int rows() const noexcept { return 3; }
  int cols() const noexcept { return 3; }
  KernelInfo<T> info() const noexcept { return {Singularity::none, 0, false}; }
  void operator()(const KernelPoints<T, 3>& p, MatrixOut<Scalar> values) const {
    Matrix<Scalar> g = Matrix<Scalar>::Zero(1, p.x.cols());
    FarHelmholtz<T, 3>(k_, KernelPart::value)(p, g);
    if (curl_) g *= Scalar(0, 1) * k_;
    for (Index j = 0; j < p.x.cols(); ++j) {
      const Eigen::Matrix<T, 3, 1> e = p.x.col(j);
      Eigen::Matrix<T, 3, 3> m;
      if (curl_)
        m << 0, -e(2), e(1), e(2), 0, -e(0), -e(1), e(0), 0;
      else
        m = Eigen::Matrix<T, 3, 3>::Identity() - e * e.transpose();
      values.col(j) = g(0, j) * Eigen::Map<const Eigen::Matrix<T, 9, 1>>(m.data()).template cast<Scalar>();
    }
  }
  friend bool operator==(const FarCurrent& a, const FarCurrent& b) noexcept {
    return a.k_ == b.k_ && a.curl_ == b.curl_;
  }

 private:
  Scalar k_;
  bool curl_;
};

/// The size of the cells of a surface: the side of the square that has their mean area.
template <class T>
T mean_cell_size(const Mesh<T, 2, 3>& mesh) {
  T area = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) area += mesh.measure(c);
  return std::sqrt(area / T(std::max<Index>(mesh.num_cells(), 1)));
}

/// The hat function of each loop of an RT_0 space, as a sum of functions of `corners`, the P1 space without continuity
/// on the same mesh. A loop crosses the two edges of a cell that end at its vertex: it belongs to the corner between
/// them.
template <class T>
Eigen::SparseMatrix<T> loop_hats(const FunctionSpace<T, 2, 3>& rt, const FunctionSpace<T, 2, 3>& corners,
                                 const Eigen::SparseMatrix<T>& loops) {
  std::vector<std::array<Index, 2>> around(static_cast<std::size_t>(rt.num_dofs()),
                                           {-1, -1});  // the loops of each edge
  for (int loop = 0; loop < loops.outerSize(); ++loop)
    for (typename Eigen::SparseMatrix<T>::InnerIterator it(loops, loop); it; ++it) {
      auto& two = around[static_cast<std::size_t>(it.row())];
      two[two[0] < 0 ? 0 : 1] = loop;
    }
  std::vector<Eigen::Triplet<T>> entries;
  for (Index c = 0; c < rt.mesh().num_cells(); ++c) {
    const ReferenceElement<T, 2>& reference = reference_element<T, 2>(rt.mesh().cell_shape(c));
    const int n = reference.num_entities(0);
    for (int v = 0; v < n; ++v) {
      std::array<std::array<Index, 2>, 2> at{};  // the loops of the two edges that end at vertex v
      int found = 0;
      for (int e = 0; e < reference.num_entities(1); ++e)
        if (reference.entity_vertices(1, e)[0] == v || reference.entity_vertices(1, e)[1] == v)
          at[static_cast<std::size_t>(found++)] = around[static_cast<std::size_t>(rt.cell_dofs(c)[e])];
      for (const Index loop : at[0])
        if (loop >= 0 && (loop == at[1][0] || loop == at[1][1]))
          entries.emplace_back(static_cast<int>(corners.cell_dofs(c)[corners.element(c).entity_dofs(0, v)[0]]),
                               static_cast<int>(loop), T(1));
    }
  }
  Eigen::SparseMatrix<T> hats(corners.num_dofs(), loops.cols());
  hats.setFromTriplets(entries.begin(), entries.end());
  return hats;
}

/// The cells that the functions of a matrix of RT functions meet.
template <class T>
std::vector<Index> cells_of(const FunctionSpace<T, 2, 3>& rt, const Eigen::SparseMatrix<T>& functions) {
  std::vector<char> used(static_cast<std::size_t>(rt.num_dofs()), 0);
  for (int f = 0; f < functions.outerSize(); ++f)
    for (typename Eigen::SparseMatrix<T>::InnerIterator it(functions, f); it; ++it)
      used[static_cast<std::size_t>(it.row())] = 1;
  std::vector<Index> cells;
  for (Index c = 0; c < rt.mesh().num_cells(); ++c)
    for (const Index dof : rt.cell_dofs(c))
      if (used[static_cast<std::size_t>(dof)]) {
        cells.push_back(c);
        break;
      }
  return cells;
}

}  // namespace detail

template <class Model>
MaxwellFormulation<Model>::MaxwellFormulation(const Model& model,
                                              std::vector<const ElectromagneticSource<typename Model::Real>*> sources,
                                              const MaxwellOptions& options)
    : model_(&model), sources_(std::move(sources)), op_(model, make_fields(options), options.quadrature) {
  for (int test = 0; test < op_.num_tests(); ++test)
    for (int trial = 0; trial < op_.num_trials(); ++trial) add_terms(test, trial);
}

template <class Model>
std::vector<typename MaxwellFormulation<Model>::Field> MaxwellFormulation<Model>::make_fields(
    const MaxwellOptions& options) {
  const std::string where = "MaxwellFormulation";
  if (options.order < 0) detail::invalid_argument(where + ": the order is " + std::to_string(options.order));
  if (options.loop_star && options.order != 0)
    detail::invalid_argument(where + ": loop_star needs currents of order 0, and not " + std::to_string(options.order));
  if constexpr (detail::IsBuiltinMedium<typename Model::MediumType>::value) {
    for (int i = 0; i < model_->num_interfaces(); ++i)
      for (const Side side : {Side::inside, Side::outside}) {
        const int id = detail::medium_on(model_->interface(i), side);
        const MediumKind kind = model_->medium(id).kind();
        if (kind != MediumKind::electromagnetic && kind != MediumKind::perfect_conductor)
          detail::invalid_argument(where + ": the medium " + std::to_string(id) + " of interface " + std::to_string(i) +
                                   " is " + name(kind) + ", and not electromagnetic or a perfect conductor");
      }
  }
  detail::check_interfaces(*model_, where);
  detail::check_sources(*model_, sources_, where);

  std::vector<Field> fields;
  for (int i = 0; i < model_->num_interfaces(); ++i) {
    const Interface<T, 3>& f = model_->interface(i);
    const auto &inside = model_->medium(f.inside), &outside = model_->medium(f.outside);
    const bool conductor = !inside.has_field() || !outside.has_field();
    spaces_.push_back(std::make_unique<Space>(*f.mesh, Family::RT, options.order));
    const Space& rt = *spaces_.back();
    cell_size_.push_back(detail::mean_cell_size(*f.mesh));
    const auto add = [&](Current current, Part part, std::unique_ptr<Eigen::SparseMatrix<T>> basis, T scale = T(1)) {
      fields.push_back({&rt, 1, basis.get(), true});
      unknowns_.push_back({i, current, part, scale});
      bases_.push_back(std::move(basis));
    };
    if (!options.loop_star) {
      add(Current::J, Part::all, detail::interior_basis(rt));
      if (!conductor) add(Current::M, Part::all, detail::interior_basis(rt));
      continue;
    }
    // The scales: E and H get the same size by the impedance, and the parts of the currents theirs by a = k h, k and
    // eta the geometric means of the two media. The blocks of T are of the order of a between loops and 1 / a between
    // stars: the loops are divided by sqrt(a), the stars multiplied by it. The global loops follow the loops on a
    // conductor. Elsewhere, their blocks of K have a limit, the numbers of turns of the loops around each other, which
    // dominates: they keep the scale 1.
    T a = cell_size_.back(), eta = 1;
    for (const auto* m : {&inside, &outside})
      if (m->has_field()) {
        const T power = conductor ? T(1) : T(0.5);
        a *= std::pow(std::abs(Complex(m->wavenumber())), power);
        eta *= std::pow(std::abs(Complex(m->impedance())), power);
      }
    const LoopStar<T> ls = loop_star(rt);
    SpaceOptions broken;
    broken.broken = true;
    auto corners = std::make_unique<Space>(*f.mesh, Family::Lagrange, 1, broken);
    Eigen::SparseMatrix<T> hats = detail::loop_hats(rt, *corners, ls.loops);
    loops_.push_back({std::move(corners), std::move(hats), detail::cells_of(rt, ls.globals)});
    const auto add_part = [&](Current current, Part part, const Eigen::SparseMatrix<T>& functions, T scale) {
      if (functions.cols() == 0) return;
      scale *= current == Current::J ? 1 / std::sqrt(eta) : std::sqrt(eta);
      add(current, part, std::make_unique<Eigen::SparseMatrix<T>>(functions * scale), scale);
    };
    for (const Current current : {Current::J, Current::M}) {
      if (current == Current::M && conductor) continue;
      add_part(current, Part::loops, ls.loops, 1 / std::sqrt(a));
      add_part(current, Part::stars, ls.stars, std::sqrt(a));
      add_part(current, Part::globals, ls.globals, conductor ? 1 / std::sqrt(a) : T(1));
    }
  }
  return fields;
}

template <class Model>
void MaxwellFormulation<Model>::add_terms(int test, int trial) {
  // In a medium m, with the signs s of its normals: E = E_inc - eta T (sum of s J) + K (sum of s M) and
  // H = H_inc - T (sum of s M) / eta - K (sum of s J), where <T u, v> = i k <G u, v> + <G div u, div v> / (i k) and
  // <K u, v> = <grad_x G x u, v>. Times s and summed over the two media, the traces of E and H cancel.
  using M = typename Model::MediumType;
  constexpr Operator value = Operator::value, div = Operator::div;
  const Unknown &t = unknowns_[static_cast<std::size_t>(test)], &u = unknowns_[static_cast<std::size_t>(trial)];
  if (t.current == u.current) {
    const bool electric = t.current == Current::J;
    const auto ik = [](const M& m) { return Complex(0, 1) * Complex(m.wavenumber()); };
    const auto eta = [electric](const M& m) {
      return electric ? Complex(m.impedance()) : Complex(1) / Complex(m.impedance());
    };
    op_.add(test, value, trial, value, Side::both, helmholtz(), [=](const M& m) { return eta(m) * ik(m); });
    if (t.has_divergence() && u.has_divergence())
      op_.add(test, div, trial, div, Side::both, helmholtz(), [=](const M& m) { return eta(m) / ik(m); });
    return;
  }
  const Complex sign(t.current == Current::J ? T(-1) : T(1));
  if (!t.has_divergence() && !u.has_divergence() && (t.part == Part::loops || u.part == Part::loops)) {
    const T h = cell_size_[static_cast<std::size_t>(t.interface)];
    op_.add(
        test, value, trial, value, Side::both,
        [h](const M& m) { return detail::DynamicGradient<T>(Complex(m.wavenumber()), h); }, sign, Product::cross);
  } else {
    op_.add(test, value, trial, value, Side::both, helmholtz(KernelPart::gradient_x), sign, Product::cross);
  }
}

template <class Model>
Vector<typename MaxwellFormulation<Model>::Complex> MaxwellFormulation<Model>::load(
    int f, Side side, const ElectromagneticSource<T>& source, Vector<Complex>& shared) const {
  const Unknown& u = unknowns_[static_cast<std::size_t>(f)];
  const auto i = static_cast<std::size_t>(u.interface);
  const Space& rt = *spaces_[i];
  const auto& medium = model_->medium(detail::medium_on(model_->interface(u.interface), side));
  const Complex k(medium.wavenumber()), eta(medium.impedance());
  const int degree = detail::load_degree(op_.quadrature(), rt);
  const bool electric = u.current == Current::J;
  Matrix<Complex> incident;
  const auto fields = [&](PointsIn<T, 3> x) {  // E and H at the points
    incident.setZero(6, x.cols());
    source.incident(k, eta, x, incident);
  };
  const auto tangential = [&](PointsIn<T, 3> x, PointsIn<T, 3>, Matrix<Complex>& values) {
    fields(x);
    values = incident.middleRows(electric ? 0 : 3, 3);
  };
  if (u.part == Part::loops) {
    // A loop is curlS of a hat function h, so by the theorem of Stokes, <E, curlS h> is the integral of h n . curl E =
    // i k eta h n . H, and <H, curlS h> that of -(i k / eta) h n . E. At low frequency, the static part of E, which
    // has no circulation, can be 1 / k^2 times larger than what it hides: its integration error would dominate.
    const Loops& loops = loops_[i];
    const Vector<Complex> flux = detail::integrate_against<Complex>(
        *loops.corners, detail::all_cells(rt.mesh()), degree,
        [&](PointsIn<T, 3> x, PointsIn<T, 3> n, Matrix<Complex>& values) {
          fields(x);
          values = incident.middleRows(electric ? 3 : 0, 3).cwiseProduct(n.template cast<Complex>()).colwise().sum();
        });
    const Complex ik = Complex(0, 1) * k;
    return (u.scale * (electric ? ik * eta : -ik / eta)) * (loops.hats.transpose() * flux);
  }
  if (u.part == Part::globals)  // the same static part, without a hat function: rules close to the rounding errors
    return op_.test(f).basis->transpose() *
           detail::integrate_against<Complex>(rt, loops_[i].chain, degree + 30, tangential);
  if (shared.size() == 0)
    shared = detail::integrate_against<Complex>(rt, detail::all_cells(rt.mesh()), degree, tangential);
  if (op_.test(f).basis) return op_.test(f).basis->transpose() * shared;
  return shared;
}

template <class Model>
void MaxwellFormulation<Model>::right_sides(Matrix<Complex>& B) const {
  detail::prepare_right_sides(B, op_.rows(), sources_.size(), "MaxwellFormulation::right_sides");
  for (std::size_t c = 0; c < sources_.size(); ++c)
    for (const Side side : {Side::inside, Side::outside}) {
      const T sign = side == Side::inside ? T(1) : T(-1);  // of the oriented test fields
      Vector<Complex> shared;
      for (int f = 0; f < op_.num_tests(); ++f) {
        const Unknown& u = unknowns_[static_cast<std::size_t>(f)];
        if (f > 0) {  // the parts of a current follow each other
          const Unknown& before = unknowns_[static_cast<std::size_t>(f) - 1];
          if (before.interface != u.interface || before.current != u.current) shared.resize(0);
        }
        if (detail::medium_on(model_->interface(u.interface), side) != sources_[c]->medium()) continue;
        B.col(static_cast<Index>(c)).segment(op_.row_offset(f), op_.row_size(f)) +=
            sign * load(f, side, *sources_[c], shared);
      }
    }
}

template <class Model>
template <class F>
Potential<typename MaxwellFormulation<Model>::Complex, Model> MaxwellFormulation<Model>::radiated(int medium,
                                                                                                  int components,
                                                                                                  F&& add) const {
  std::vector<Field> fields;
  for (int j = 0; j < op_.num_trials(); ++j) fields.push_back(op_.trial(j));
  Potential<Complex, Model> p(*model_, std::move(fields), components, op_.quadrature());
  for (int j = 0; j < op_.num_trials(); ++j) {
    const Interface<T, 3>& f = model_->interface(unknowns_[static_cast<std::size_t>(j)].interface);
    if (f.inside == medium || f.outside == medium) add(p, j, f.inside == medium ? Side::inside : Side::outside);
  }
  return p;
}

template <class Model>
void MaxwellFormulation<Model>::fields(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                                       PointsIn<typename Model::Real, 3> points,
                                       MatrixOut<std::complex<typename Model::Real>> E,
                                       MatrixOut<std::complex<typename Model::Real>> H,
                                       const EvaluationOptions& options) const {
  const std::string where = "MaxwellFormulation::fields";
  detail::check_fields_arguments(X, op_.cols(), sources_.size(), E, 3 * points.cols(), where);
  detail::check_fields_arguments(X, op_.cols(), sources_.size(), H, 3 * points.cols(), where);
  detail::check_options(options, where);
  E.setZero();
  H.setZero();
  const auto add_fields = [&](int medium, const std::vector<Index>& positions, const PointMatrix<T, 3>& x) {
    const Complex ik = Complex(0, 1) * Complex(model_->medium(medium).wavenumber());
    const Complex eta(model_->medium(medium).impedance());
    // With the signs s of the currents (the oriented fields): E = E_inc - eta T (s J) + K (s M) and
    // H = H_inc - T (s M) / eta - K (s J), where T u = i k integral of G u - grad (integral of G div u) / (i k) and
    // K u = integral of grad_x G x u. E is in the components 0 to 2, H in 3 to 5.
    const auto p = radiated(medium, 6, [&](Potential<Complex, Model>& sum, int j, Side side) {
      const Unknown& u = unknowns_[static_cast<std::size_t>(j)];
      const bool electric = u.current == Current::J;
      const Complex z = electric ? eta : Complex(1) / eta;
      const auto gradient = helmholtz(KernelPart::gradient_x);
      sum.add(j, Operator::value, side, helmholtz(), -ik * z, Product::dot, electric ? 0 : 3);
      if (u.has_divergence()) sum.add(j, Operator::div, side, gradient, z / ik, Product::dot, electric ? 0 : 3);
      sum.add(j, Operator::value, side, gradient, Complex(electric ? T(-1) : T(1)), Product::cross, electric ? 3 : 0);
    });
    Matrix<Complex> both = Matrix<Complex>::Zero(6 * x.cols(), X.cols()), incident(6, x.cols());
    evaluate(p, x, X, both, options);
    for (std::size_t c = 0; c < sources_.size(); ++c) {
      if (sources_[c]->medium() != medium) continue;
      incident.setZero();
      sources_[c]->incident(ik / Complex(0, 1), eta, x, incident);
      both.col(static_cast<Index>(c)) += incident.reshaped();
    }
    for (std::size_t k = 0; k < positions.size(); ++k) {
      E.middleRows(3 * positions[k], 3) = both.middleRows(6 * static_cast<Index>(k), 3);
      H.middleRows(3 * positions[k], 3) = both.middleRows(6 * static_cast<Index>(k) + 3, 3);
    }
  };
  detail::for_each_medium(*model_, points, options, add_fields);
}

template <class Model>
void MaxwellFormulation<Model>::far_field(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                                          PointsIn<typename Model::Real, 3> directions,
                                          MatrixOut<std::complex<typename Model::Real>> values,
                                          const EvaluationOptions& options) const {
  const std::string where = "MaxwellFormulation::far_field";
  detail::check_fields_arguments(X, op_.cols(), sources_.size(), values, 3 * directions.cols(), where);
  const int medium = detail::MediaLocator<Model>(*model_, {}).unbounded();
  if (!model_->medium(medium).has_field())
    detail::invalid_argument(where + ": the medium " + std::to_string(medium) + " around the interfaces has no field");
  const Complex k(model_->medium(medium).wavenumber()), eta(model_->medium(medium).impedance());
  // E = -eta T (s J) + K (s M): far away, the gradient of T only removes the component along the direction.
  const auto p = radiated(medium, 3, [&](Potential<Complex, Model>& sum, int j, Side side) {
    const bool electric = unknowns_[static_cast<std::size_t>(j)].current == Current::J;
    sum.add(j, Operator::value, side, detail::FarCurrent<T>(k, !electric),
            electric ? Complex(0, -1) * k * eta : Complex(1));
  });
  const PointMatrix<T, 3> e = directions.colwise().normalized();
  values.setZero();
  evaluate(p, e, X, values, options);
}

template <class Model>
int MaxwellFormulation<Model>::column(int source_id) const {
  return detail::source_column(sources_, source_id, "MaxwellFormulation::column");
}

}  // namespace fe
