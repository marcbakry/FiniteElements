#pragma once
/// \file
/// The model of a boundary element problem: its media and its interfaces, each a mesh between an inside and an outside
/// medium.

#include <complex>
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/bem/medium.hpp"
#include "fe/mesh/mesh.hpp"

namespace fe {

/// An interface: a mesh of dimension SpaceDim - 1 (lines in 2D, surfaces in 3D), closed or open, between two media.
/// Its normals (Mesh::normals) point into the outside medium.
template <class T, int SpaceDim>
struct Interface {
  const Mesh<T, SpaceDim - 1, SpaceDim>* mesh = nullptr;
  int inside = 0;   ///< id of the medium behind the normals
  int outside = 0;  ///< id of the medium that the normals point into
};

/// The side of an interface that a term is evaluated in: its medium gives the kernel and the constants of the term.
enum class Side : std::uint8_t {
  inside,   ///< the medium behind the normals
  outside,  ///< the medium in front of them
  both,     ///< one term in each of the two media: the sums of PMCHWT and of the multi-trace formulations
};

/// The media and the interfaces of a problem. M is the type of the media: the built-in fe::Medium of real or complex
/// coefficients, or any type of the user with `int id() const` and `bool has_field() const`. Keeps the media by value
/// and the addresses of the meshes, which must outlive it. Immutable and move-only.
template <class T, int SpaceDim, class M = Medium<std::complex<T>>>
class BemModel {
  static_assert(SpaceDim == 2 || SpaceDim == 3, "BemModel: SpaceDim is 2 (lines) or 3 (surfaces)");

 public:
  using Real = T;
  using MediumType = M;
  static constexpr int space_dim = SpaceDim;

  /// Throws std::invalid_argument for two media with the same id, built-in media with a field at different frequencies,
  /// an interface with a null mesh or an unknown medium id, a mesh given twice, and an interface between two media
  /// without field. An open mesh is valid: a screen, a plate or a crack.
  BemModel(std::vector<M> media, std::vector<Interface<T, SpaceDim>> interfaces);

  BemModel(BemModel&&) noexcept = default;
  BemModel& operator=(BemModel&&) noexcept = default;
  BemModel(const BemModel&) = delete;
  BemModel& operator=(const BemModel&) = delete;
  ~BemModel() = default;

  const std::vector<M>& media() const noexcept { return media_; }
  /// The medium of an id; throws std::invalid_argument for an unknown id.
  const M& medium(int id) const;
  int num_interfaces() const noexcept { return static_cast<int>(interfaces_.size()); }
  /// Interface i; throws std::invalid_argument for an index out of range.
  const Interface<T, SpaceDim>& interface(int i) const;
  /// The interface whose mesh is `mesh` (by address), or -1.
  int find(const Mesh<T, SpaceDim - 1, SpaceDim>& mesh) const noexcept;

 private:
  std::vector<M> media_;
  std::vector<Interface<T, SpaceDim>> interfaces_;
  std::map<int, std::size_t> index_;  ///< medium id -> position in media_
};

namespace detail {

template <class M>
struct IsBuiltinMedium : std::false_type {};
template <class S>
struct IsBuiltinMedium<Medium<S>> : std::true_type {};

}  // namespace detail

template <class T, int SpaceDim, class M>
BemModel<T, SpaceDim, M>::BemModel(std::vector<M> media, std::vector<Interface<T, SpaceDim>> interfaces)
    : media_(std::move(media)), interfaces_(std::move(interfaces)) {
  const char* where = "BemModel";
  for (std::size_t k = 0; k < media_.size(); ++k)
    if (!index_.emplace(media_[k].id(), k).second)
      detail::invalid_argument(std::string(where) + ": two media have the id " + std::to_string(media_[k].id()));
  if constexpr (detail::IsBuiltinMedium<M>::value) {
    // The frequency of a time-harmonic problem is that of every medium that has one.
    const M* first = nullptr;
    for (const M& m : media_) {
      const bool has_frequency = m.kind() == MediumKind::acoustic || m.kind() == MediumKind::electromagnetic ||
                                 m.kind() == MediumKind::elastic;
      if (!has_frequency) continue;
      if (!first) {
        first = &m;
      } else if (m.frequency() != first->frequency()) {
        detail::invalid_argument(std::string(where) + ": the media " + std::to_string(first->id()) + " and " +
                                 std::to_string(m.id()) + " have different frequencies");
      }
    }
  }
  for (std::size_t i = 0; i < interfaces_.size(); ++i) {
    const Interface<T, SpaceDim>& f = interfaces_[i];
    const std::string which = std::string(where) + ": interface " + std::to_string(i);
    if (!f.mesh) detail::invalid_argument(which + " has no mesh");
    if (!index_.count(f.inside) || !index_.count(f.outside))
      detail::invalid_argument(which + " refers to an unknown medium id (" + std::to_string(f.inside) + ", " +
                               std::to_string(f.outside) + ")");
    if (!medium(f.inside).has_field() && !medium(f.outside).has_field())
      detail::invalid_argument(which + " lies between two media without field");
    for (std::size_t j = 0; j < i; ++j)
      if (interfaces_[j].mesh == f.mesh)
        detail::invalid_argument(which + " has the mesh of interface " + std::to_string(j));
  }
}

template <class T, int SpaceDim, class M>
const M& BemModel<T, SpaceDim, M>::medium(int id) const {
  const auto it = index_.find(id);
  if (it == index_.end()) detail::invalid_argument("BemModel::medium: no medium has the id " + std::to_string(id));
  return media_[it->second];
}

template <class T, int SpaceDim, class M>
const Interface<T, SpaceDim>& BemModel<T, SpaceDim, M>::interface(int i) const {
  if (i < 0 || i >= num_interfaces())
    detail::invalid_argument("BemModel::interface: no interface " + std::to_string(i) + " among " +
                             std::to_string(num_interfaces()));
  return interfaces_[static_cast<std::size_t>(i)];
}

template <class T, int SpaceDim, class M>
int BemModel<T, SpaceDim, M>::find(const Mesh<T, SpaceDim - 1, SpaceDim>& mesh) const noexcept {
  for (std::size_t i = 0; i < interfaces_.size(); ++i)
    if (interfaces_[i].mesh == &mesh) return static_cast<int>(i);
  return -1;
}

}  // namespace fe
