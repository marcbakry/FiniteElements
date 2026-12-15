#pragma once
/// \file
/// Acoustics in 2D and 3D, ready-made: the operator and the right sides of a model of fluids, rigid and soft bodies.

#include <complex>
#include <memory>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/potential.hpp"
#include "fe/bem/sources.hpp"

namespace fe {

struct AcousticOptions {
  int order = 1;              ///< Lagrange order of the pressure traces (the normal derivatives: DG of order - 1)
  bool burton_miller = true;  ///< combined equation on closed rigid and soft interfaces (no spurious resonance)
  BemQuadrature quadrature;
};

/// The pressure p in a model whose media are fluids (acoustic), rigid or soft: -lap p = k^2 p in each fluid, with the
/// incident pressure of the sources in their medium, p and (1 / rho) dp/dn continuous between two fluids, dp/dn = 0 on
/// a rigid medium and p = 0 on a soft one, and outgoing waves at infinity. The unknowns of each interface, in the order
/// of the model:
/// - between two fluids: p, then dp/dn seen from the outside medium, n the normal of the mesh. The sums of the
///   equations of the two media, a first-kind system of PMCHWT type;
/// - a fluid and a rigid medium: p, by Burton-Miller (or the direct second-kind equation);
/// - a fluid and a soft medium: dp/dn, by Burton-Miller (or the single layer);
/// - an open interface with a rigid or a soft side is a screen in the fluid: the jump of p, by the hypersingular
///   operator, or that of dp/dn, by the single layer. The jump is the value on the side of the fluid that the model
///   gives minus the value on the other side.
/// p is in the Lagrange space of order `order` (on an open interface, without the functions of its edge), dp/dn in the
/// DG space one order below: op().trial(j) has the space and the basis of unknown j.
///
/// Built on the medium level: the user assembles op() into any format, builds the right sides and solves. Keeps the
/// addresses of the model and of the sources, which must outlive it. Move-only. A medium type of the user must have
/// kind(), wavenumber() and density().
template <class Model>
class AcousticFormulation {
 public:
  using T = typename Model::Real;
  using Complex = std::complex<T>;
  static constexpr int SpaceDim = Model::space_dim;

  /// Throws std::invalid_argument for a medium of another kind on an interface, an interface with the same medium on
  /// both sides, two interfaces that meet along an edge (a vertex in 2D), an order below 1, two sources with the same
  /// id, and a source that is null or in a medium without field.
  AcousticFormulation(const Model& model, std::vector<const AcousticSource<T, Model::space_dim>*> sources,
                      const AcousticOptions& options = {});

  /// The operator, ready for fe::assemble; op().trial(j) describes unknown j.
  const BoundaryOperator<Complex, Model>& op() const noexcept { return op_; }
  /// The right sides: one column per source, in the order of the list. An empty B is sized and filled; a filled one is
  /// added into, and must have op().rows() rows.
  void right_sides(Matrix<Complex>& B) const;
  /// The column of a source, by its id. Throws std::invalid_argument for an unknown id.
  int column(int source_id) const;

  /// The total pressure at points, from the solutions X (one column per source): the incident waves of the source in
  /// its medium, plus what the interfaces radiate, in the medium of each point (locate_media). Writes one row per point
  /// and one column per source; 0 in the media without field. At a point on an interface, the limit from its outside
  /// medium, or from the inside one if the outside one has no field.
  void pressure(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                PointsIn<typename Model::Real, Model::space_dim> points,
                MatrixOut<std::complex<typename Model::Real>> values, const EvaluationOptions& options = {}) const;
  /// The far field p_far of the radiated pressure in the given directions e, in the medium that extends to infinity:
  /// p(r e) = p_incident + exp(i k r) / r p_far(e) in 3D, exp(i k r) / sqrt(r) p_far(e) in 2D, as r tends to infinity.
  /// Writes one row per direction and one column per source. Throws std::invalid_argument when this medium has no
  /// field.
  void far_field(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                 PointsIn<typename Model::Real, Model::space_dim> directions,
                 MatrixOut<std::complex<typename Model::Real>> values, const EvaluationOptions& options = {}) const;

 private:
  using Space = FunctionSpace<T, SpaceDim - 1, SpaceDim>;
  using Field = BoundaryField<T, SpaceDim>;

  /// The unknowns of an interface: their positions in op(), -1 for none.
  struct Unknowns {
    int pressure = -1, derivative = -1;
    Complex density = 1;  ///< of the medium that dp/dn is seen from
  };
  /// A combination of the two equations of a medium on one of its interfaces, tested with a field. With p and q the
  /// traces of the field of the medium, q = dp/dn for its normal n (out of it), and the sums over its interfaces:
  ///   value (p / 2 + K p - V q) + derivative (q / 2 - K' q - W p) = value p_inc + derivative dp_inc/dn.
  struct Equation {
    int test = 0, interface = 0;
    Side side = Side::outside;
    Complex value = 0, derivative = 0;
  };

  /// Makes the spaces and the bases, and returns the fields of the operator.
  std::vector<Field> make_fields(const AcousticOptions& options);
  void make_equations(const AcousticOptions& options);
  void add_terms(const Equation& equation);
  /// What the interfaces of a medium radiate into it, V q - K p, for the kernels G and dG/dn_y of two families.
  template <class Single, class Double>
  Potential<Complex, Model> radiated(int medium, Single&& single, Double&& normal_derivative) const;

  const Model* model_;
  std::vector<const AcousticSource<T, Model::space_dim>*> sources_;
  std::vector<std::unique_ptr<Space>> spaces_;
  std::vector<std::unique_ptr<Eigen::SparseMatrix<T>>> bases_;
  std::vector<Unknowns> unknowns_;
  std::vector<Equation> equations_;
  BoundaryOperator<Complex, Model> op_;
};

}  // namespace fe

#include "fe/bem/detail/acoustic_formulation_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_ACOUSTICS(T, M)                              \
  extern template class AcousticFormulation<BemModel<T, 2, M>>; \
  extern template class AcousticFormulation<BemModel<T, 3, M>>;
FE_FOR_EACH_WAVE_MEDIUM(FE_DECLARE_ACOUSTICS)
#undef FE_DECLARE_ACOUSTICS
}  // namespace fe
#endif
