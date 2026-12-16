#pragma once
/// \file
/// Implementation of AcousticFormulation: the choice of the equations of each interface, their terms and right sides.

#include <cmath>
#include <string>
#include <utility>

#include "fe/bem/acoustic_formulation.hpp"
#include "fe/bem/detail/formulation.hpp"
#include "fe/reference/warning.hpp"

namespace fe {
namespace detail {

/// The vector grad_x G x n_x as a row (in 2D, its component out of the plane), G the Helmholtz kernel. The normal
/// derivative of the double layer of u, integrated by parts on the side of u alone, is
///   d/dn_x (integral of dG/dn_y u) = integral of (grad_x G x n_x) . curlS u + k^2 integral of (n_x . n_y) G u.
/// So this kernel tests the hypersingular operator with discontinuous functions, which have no surface curl. The
/// formulation needs it between two different interfaces only, where nothing is singular.
template <class T, int SpaceDim>
class HypersingularByParts {
 public:
  using Scalar = std::complex<T>;
  explicit HypersingularByParts(Scalar wavenumber) : gradient_(wavenumber, KernelPart::gradient_x) {}
  int rows() const noexcept { return 1; }
  int cols() const noexcept { return SpaceDim == 3 ? 3 : 1; }
  KernelInfo<T> info() const noexcept {
    KernelInfo<T> info = gradient_.info();
    info.difference_only = false;  // it reads n_x
    return info;
  }
  void operator()(const KernelPoints<T, SpaceDim>& p, MatrixOut<Scalar> values) const {
    Matrix<Scalar> g = Matrix<Scalar>::Zero(SpaceDim, p.d.cols());
    gradient_(p, g);
    const auto cross = [&](int a, int b) {
      return g.row(a).cwiseProduct(p.nx.row(b).template cast<Scalar>()) -
             g.row(b).cwiseProduct(p.nx.row(a).template cast<Scalar>());
    };
    if constexpr (SpaceDim == 3) {
      values.row(0) = cross(1, 2);
      values.row(1) = cross(2, 0);
      values.row(2) = cross(0, 1);
    } else {
      values.row(0) = cross(0, 1);
    }
  }
  friend bool operator==(const HypersingularByParts& a, const HypersingularByParts& b) noexcept {
    return a.gradient_ == b.gradient_;
  }

 private:
  Helmholtz<T, SpaceDim> gradient_;
};

/// Half the diagonal of the box around a mesh.
template <class T, int Dim, int SpaceDim>
T half_extent(const Mesh<T, Dim, SpaceDim>& mesh) {
  return (mesh.nodes().rowwise().maxCoeff() - mesh.nodes().rowwise().minCoeff()).norm() / 2;
}

}  // namespace detail

template <class Model>
AcousticFormulation<Model>::AcousticFormulation(const Model& model,
                                                std::vector<const AcousticSource<T, Model::space_dim>*> sources,
                                                const AcousticOptions& options)
    : model_(&model), sources_(std::move(sources)), op_(model, make_fields(options), options.quadrature) {
  make_equations(options);
  for (const Equation& equation : equations_) add_terms(equation);
}

template <class Model>
std::vector<typename AcousticFormulation<Model>::Field> AcousticFormulation<Model>::make_fields(
    const AcousticOptions& options) {
  const std::string where = "AcousticFormulation";
  if (options.order < 1) detail::invalid_argument(where + ": the order is " + std::to_string(options.order));
  for (int i = 0; i < model_->num_interfaces(); ++i)
    for (const Side side : {Side::inside, Side::outside}) {
      const int id = detail::medium_on(model_->interface(i), side);
      const MediumKind kind = model_->medium(id).kind();
      if (kind != MediumKind::acoustic && kind != MediumKind::rigid && kind != MediumKind::soft)
        detail::invalid_argument(where + ": the medium " + std::to_string(id) + " of interface " + std::to_string(i) +
                                 " is " + name(kind) + ", and not acoustic, rigid or soft");
    }
  detail::check_interfaces(*model_, where);
  detail::check_sources(*model_, sources_, where);

  std::vector<Field> fields;
  for (int i = 0; i < model_->num_interfaces(); ++i) {
    const Interface<T, SpaceDim>& f = model_->interface(i);
    const auto &inside = model_->medium(f.inside), &outside = model_->medium(f.outside);
    Unknowns u;
    if (inside.kind() != MediumKind::soft && outside.kind() != MediumKind::soft) {
      spaces_.push_back(std::make_unique<Space>(*f.mesh, Family::Lagrange, options.order));
      bases_.push_back(detail::interior_basis(*spaces_.back()));
      u.pressure = static_cast<int>(fields.size());
      fields.push_back({spaces_.back().get(), 1, bases_.back().get(), false});
    }
    if (inside.kind() != MediumKind::rigid && outside.kind() != MediumKind::rigid) {
      spaces_.push_back(std::make_unique<Space>(*f.mesh, Family::DG, options.order - 1));
      u.derivative = static_cast<int>(fields.size());
      u.density = Complex((outside.has_field() ? outside : inside).density());
      fields.push_back({spaces_.back().get(), 1, nullptr, true});
    }
    unknowns_.push_back(u);
  }
  return fields;
}

template <class Model>
void AcousticFormulation<Model>::make_equations(const AcousticOptions& options) {
  for (int i = 0; i < model_->num_interfaces(); ++i) {
    const Interface<T, SpaceDim>& f = model_->interface(i);
    const Unknowns& u = unknowns_[static_cast<std::size_t>(i)];
    for (const Side side : {Side::inside, Side::outside}) {
      const auto& m = model_->medium(detail::medium_on(f, side));
      if (!m.has_field()) continue;
      const bool transmission = u.pressure >= 0 && u.derivative >= 0;
      if (transmission) {
        if (side == Side::inside && detail::is_open(*f.mesh))
          warn("fe: AcousticFormulation: interface " + std::to_string(i) +
               ", between two fluids, is open: p is taken as 0 on its edge");
        // With q = (rho_m / rho) s dp/dn, s the sign of the normal, the halves cancel in these sums over the two media.
        equations_.push_back({u.pressure, i, side, 0, -u.density / Complex(m.density())});
        equations_.push_back({u.derivative, i, side, 1, 0});
        continue;
      }
      const bool rigid = u.pressure >= 0;
      const bool closed = !detail::is_open(*f.mesh);
      if (closed && options.burton_miller) {
        // (value equation) - (i / k) (derivative equation), or (derivative) + i k (value): for the plane waves that
        // meet a plane at a right angle, the operator is 1. The size of the body bounds 1 / k at low frequency.
        const Complex ik(0, std::max(std::abs(Complex(m.wavenumber())), 1 / detail::half_extent(*f.mesh)));
        if (rigid)
          equations_.push_back({u.pressure, i, side, 1, Complex(1) / ik});
        else
          equations_.push_back({u.derivative, i, side, ik, 1});
      } else if (rigid) {
        equations_.push_back(closed ? Equation{u.pressure, i, side, 1, 0} : Equation{u.pressure, i, side, 0, -1});
      } else {
        equations_.push_back({u.derivative, i, side, -1, 0});
      }
      // The halves: p / 2 on a rigid body, q / 2 on a soft one. They cancel on the two sides of a screen.
      const Equation& e = equations_.back();
      const Complex half = (rigid ? e.value : e.derivative) / T(2);
      if (closed && half != Complex(0)) op_.add_local(e.test, Operator::value, e.test, Operator::value, half);
    }
  }
}

template <class Model>
void AcousticFormulation<Model>::add_terms(const Equation& e) {
  constexpr Operator value = Operator::value, curl = Operator::curlS;
  const auto& m = model_->medium(detail::medium_on(model_->interface(e.interface), e.side));
  const Complex k2 = Complex(m.wavenumber()) * Complex(m.wavenumber());
  const bool continuous = op_.test(e.test).space->family() == Family::Lagrange;
  for (const Unknowns& u : unknowns_) {  // the operator leaves out the interfaces that the medium does not touch
    if (u.pressure >= 0) {
      const int p = u.pressure;
      if (e.value != Complex(0)) op_.add(e.test, value, p, value, e.side, helmholtz(KernelPart::normal_y), e.value);
      if (e.derivative != Complex(0)) {  // -W p
        if (continuous)
          op_.add(e.test, curl, p, curl, e.side, helmholtz(), -e.derivative);
        else
          op_.add(
              e.test, value, p, curl, e.side,
              [](const typename Model::MediumType& medium) {
                return detail::HypersingularByParts<T, SpaceDim>(Complex(medium.wavenumber()));
              },
              e.derivative);
        op_.add(e.test, value, p, value, e.side, helmholtz(KernelPart::normals), e.derivative * k2);
      }
    }
    if (u.derivative >= 0) {
      const int q = u.derivative;
      const Complex ratio = Complex(m.density()) / u.density;
      if (e.value != Complex(0)) op_.add(e.test, value, q, value, e.side, helmholtz(), -e.value * ratio);
      if (e.derivative != Complex(0))
        op_.add(e.test, value, q, value, e.side, helmholtz(KernelPart::normal_x), -e.derivative * ratio);
    }
  }
}

template <class Model>
void AcousticFormulation<Model>::right_sides(Matrix<Complex>& B) const {
  detail::prepare_right_sides(B, op_.rows(), sources_.size(), "AcousticFormulation::right_sides");
  for (const Equation& e : equations_) {
    const int id = detail::medium_on(model_->interface(e.interface), e.side);
    const Field& test = op_.test(e.test);
    const T normal = e.side == Side::inside ? T(1) : T(-1);  // of the medium, relative to that of the mesh
    const T sign = test.oriented ? normal : T(1);
    for (std::size_t c = 0; c < sources_.size(); ++c) {
      if (sources_[c]->medium() != id) continue;
      const Complex k(model_->medium(id).wavenumber());
      Matrix<Complex> incident;
      const Vector<Complex> load = detail::integrate_against<Complex>(
          *test.space, detail::all_cells(test.space->mesh()), detail::load_degree(op_.quadrature(), *test.space),
          [&](PointsIn<T, SpaceDim> x, PointsIn<T, SpaceDim> n, Matrix<Complex>& values) {
            incident.setZero(1 + SpaceDim, x.cols());
            sources_[c]->incident(k, x, incident);
            values = sign * e.value * incident.row(0) +
                     sign * normal * e.derivative *
                         incident.bottomRows(SpaceDim).cwiseProduct(n.template cast<Complex>()).colwise().sum();
          });
      detail::add_load<Complex>(test, load,
                                B.col(static_cast<Index>(c)).segment(op_.row_offset(e.test), op_.row_size(e.test)));
    }
  }
}

template <class Model>
template <class Single, class Double>
Potential<typename AcousticFormulation<Model>::Complex, Model> AcousticFormulation<Model>::radiated(
    int medium, Single&& single, Double&& normal_derivative) const {
  std::vector<Field> fields;
  for (int j = 0; j < op_.num_trials(); ++j) fields.push_back(op_.trial(j));
  Potential<Complex, Model> p(*model_, std::move(fields), 1, op_.quadrature());
  for (int i = 0; i < model_->num_interfaces(); ++i) {
    const Interface<T, SpaceDim>& f = model_->interface(i);
    if (f.inside != medium && f.outside != medium) continue;
    const Side side = f.inside == medium ? Side::inside : Side::outside;
    const Unknowns& u = unknowns_[static_cast<std::size_t>(i)];
    if (u.pressure >= 0) p.add(u.pressure, Operator::value, side, normal_derivative, Complex(-1));
    if (u.derivative >= 0)
      p.add(u.derivative, Operator::value, side, single, Complex(model_->medium(medium).density()) / u.density);
  }
  return p;
}

template <class Model>
void AcousticFormulation<Model>::pressure(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                                          PointsIn<typename Model::Real, Model::space_dim> points,
                                          MatrixOut<std::complex<typename Model::Real>> values,
                                          const EvaluationOptions& options) const {
  const std::string where = "AcousticFormulation::pressure";
  detail::check_fields_arguments(X, op_.cols(), sources_.size(), values, points.cols(), where);
  detail::check_options(options, where);
  values.setZero();
  detail::for_each_medium(*model_, points, options,
                          [&](int medium, const std::vector<Index>& positions, const PointMatrix<T, SpaceDim>& x) {
                            Matrix<Complex> p = Matrix<Complex>::Zero(x.cols(), X.cols()),
                                            incident(1 + SpaceDim, x.cols());
                            evaluate(radiated(medium, helmholtz(), helmholtz(KernelPart::normal_y)), x, X, p, options);
                            for (std::size_t c = 0; c < sources_.size(); ++c) {
                              if (sources_[c]->medium() != medium) continue;
                              incident.setZero();
                              sources_[c]->incident(Complex(model_->medium(medium).wavenumber()), x, incident);
                              p.col(static_cast<Index>(c)) += incident.row(0).transpose();
                            }
                            values(positions, Eigen::placeholders::all) = p;
                          });
}

template <class Model>
void AcousticFormulation<Model>::far_field(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                                           PointsIn<typename Model::Real, Model::space_dim> directions,
                                           MatrixOut<std::complex<typename Model::Real>> values,
                                           const EvaluationOptions& options) const {
  const std::string where = "AcousticFormulation::far_field";
  detail::check_fields_arguments(X, op_.cols(), sources_.size(), values, directions.cols(), where);
  const int medium = detail::MediaLocator<Model>(*model_, {}).unbounded();
  if (!model_->medium(medium).has_field())
    detail::invalid_argument(where + ": the medium " + std::to_string(medium) + " around the interfaces has no field");
  using M = typename Model::MediumType;
  const auto far = [](KernelPart part) {
    return [part](const M& m) { return detail::FarHelmholtz<T, SpaceDim>(Complex(m.wavenumber()), part); };
  };
  const PointMatrix<T, SpaceDim> e = directions.colwise().normalized();
  values.setZero();
  evaluate(radiated(medium, far(KernelPart::value), far(KernelPart::normal_y)), e, X, values, options);
}

template <class Model>
int AcousticFormulation<Model>::column(int source_id) const {
  return detail::source_column(sources_, source_id, "AcousticFormulation::column");
}

}  // namespace fe
