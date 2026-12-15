#pragma once
/// \file
/// Time-harmonic Maxwell equations in 3D, ready-made: the PMCHWT operator and its right sides for a model of
/// dielectric, lossy, magnetic and perfectly conducting media.

#include <complex>
#include <cstdint>
#include <memory>
#include <vector>

#include "fe/bem/boundary_operator.hpp"
#include "fe/bem/potential.hpp"
#include "fe/bem/sources.hpp"

namespace fe {

struct MaxwellOptions {
  int order = 0;           ///< order of the RT spaces of the currents
  bool loop_star = false;  ///< RT_0 currents split into loops, stars and global loops, for low frequencies
  BemQuadrature quadrature;
};

/// Time-harmonic Maxwell equations in 3D by PMCHWT on every interface, whatever its media, as long as they provide
/// wavenumber() and impedance(): dielectrics, lossy and magnetic media, and media of the user. The unknowns of each
/// interface, in the order of the model, are its currents J = n x H, then M = E x n, n the normal of the mesh (oriented
/// fields). By default they are the classical ones, in the RT space of order `order`; on an open interface, without
/// flux through its edge. Each block is the sum of the operators of the inside and of the outside media, and the
/// equations are the continuity of the tangential E (rows of J) and H (rows of M). On an interface with a medium
/// without field on one side (a perfect conductor), M vanishes and the equations reduce to that of E on the other side:
/// the limit of PMCHWT, which is the EFIE there.
///
/// With the option loop_star, each current is split into its loops, its stars and its global loops (loop_star.hpp), one
/// unknown each in this order, the empty ones left out: the first half of the unknowns of an interface are the parts of
/// J, the second half those of M. Their functions are scaled so that the condition number stays bounded when the
/// frequency tends to zero. The solution is the same current, up to the integration rules.
///
/// In every case, the part of a current that unknown j stands for is, in the RT functions, op().trial(j).basis times
/// the rows col_offset(j), ..., of a solution (these rows themselves without a basis), and the parts of a current add
/// up.
///
/// Built on the medium level: the user assembles op() into any format, builds the right sides and solves. Keeps the
/// addresses of the model and of the sources, which must outlive it. Move-only.
template <class Model>
class MaxwellFormulation {
  static_assert(Model::space_dim == 3, "MaxwellFormulation: the model is in 3D");

 public:
  using T = typename Model::Real;
  using Complex = std::complex<T>;

  /// Throws std::invalid_argument for a built-in medium that is neither electromagnetic nor a perfect conductor on an
  /// interface, an interface with the same medium on both sides, two interfaces that meet along an edge, a negative
  /// order, an order other than 0 with loop_star, two sources with the same id, and a source that is null or in a
  /// medium without field.
  MaxwellFormulation(const Model& model, std::vector<const ElectromagneticSource<typename Model::Real>*> sources,
                     const MaxwellOptions& options = {});

  /// The operator, ready for fe::assemble; op().trial(j) describes unknown j.
  const BoundaryOperator<Complex, Model>& op() const noexcept { return op_; }
  /// The right sides: one column per source, in the order of the list. An empty B is sized and filled; a filled one is
  /// added into, and must have op().rows() rows.
  void right_sides(Matrix<Complex>& B) const;
  /// The column of a source, by its id. Throws std::invalid_argument for an unknown id.
  int column(int source_id) const;

  /// The total fields at points, from the solutions X (one column per source): the incident fields of the source in its
  /// medium, plus what the currents radiate, in the medium of each point (locate_media). Writes 3 rows per point (the
  /// components of point j at 3 j, 3 j + 1 and 3 j + 2) and one column per source; 0 in the media without field. At a
  /// point on an interface, the limit from its outside medium, or from the inside one if the outside one has no field.
  void fields(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X, PointsIn<typename Model::Real, 3> points,
              MatrixOut<std::complex<typename Model::Real>> E, MatrixOut<std::complex<typename Model::Real>> H,
              const EvaluationOptions& options = {}) const;
  /// The far field E_far of the radiated electric field in the given directions e, in the medium that extends to
  /// infinity: E(r e) = E_incident + exp(i k r) / r E_far(e) as r tends to infinity; H_far = e ^ E_far / eta. Writes 3
  /// rows per direction and one column per source. Throws std::invalid_argument when this medium has no field.
  void far_field(Eigen::Ref<const Matrix<std::complex<typename Model::Real>>> X,
                 PointsIn<typename Model::Real, 3> directions, MatrixOut<std::complex<typename Model::Real>> values,
                 const EvaluationOptions& options = {}) const;

 private:
  using Space = FunctionSpace<T, 2, 3>;
  using Field = BoundaryField<T, 3>;

  enum class Current : std::uint8_t { J, M };
  enum class Part : std::uint8_t { all, loops, stars, globals };
  /// What a field of the operator is.
  struct Unknown {
    int interface = 0;
    Current current = Current::J;
    Part part = Part::all;
    T scale = 1;  ///< of the functions of the part
    bool has_divergence() const noexcept { return part == Part::all || part == Part::stars; }
  };

  /// For the right sides of the loops and the global loops of an interface.
  struct Loops {
    std::unique_ptr<Space> corners;  ///< the hat functions, cell by cell (P1 without continuity)
    Eigen::SparseMatrix<T> hats;     ///< each loop is the surface curl of the sum of these (corners x loops)
    std::vector<Index> chain;        ///< the cells of the global loops
  };

  /// Makes the spaces and the bases, and returns the fields of the operator.
  std::vector<Field> make_fields(const MaxwellOptions& options);
  void add_terms(int test, int trial);
  /// A potential of the currents, and f(field, side) called for each field on an interface of the medium.
  template <class F>
  Potential<Complex, Model> radiated(int medium, int components, F&& add) const;
  /// The integrals of E (for the parts of J) or H (M) of a source against the functions of unknown f, seen from a side
  /// of its interface; `shared` keeps those of the RT functions from one part of a current to the next.
  Vector<Complex> load(int f, Side side, const ElectromagneticSource<T>& source, Vector<Complex>& shared) const;

  const Model* model_;
  std::vector<const ElectromagneticSource<T>*> sources_;
  std::vector<std::unique_ptr<Space>> spaces_;  ///< one per interface
  std::vector<T> cell_size_;                    ///< of each interface
  std::vector<std::unique_ptr<Eigen::SparseMatrix<T>>> bases_;
  std::vector<Loops> loops_;  ///< one per interface, with loop_star
  std::vector<Unknown> unknowns_;
  BoundaryOperator<Complex, Model> op_;
};

}  // namespace fe

#include "fe/bem/detail/maxwell_formulation_impl.hpp"

#if FE_EXTERN_TEMPLATES
namespace fe {
#define FE_DECLARE_MAXWELL(T, M) extern template class MaxwellFormulation<BemModel<T, 3, M>>;
FE_FOR_EACH_WAVE_MEDIUM(FE_DECLARE_MAXWELL)
#undef FE_DECLARE_MAXWELL
}  // namespace fe
#endif
