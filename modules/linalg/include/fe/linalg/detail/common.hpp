#pragma once
/// \file
/// Small helpers shared by the formats of module linalg.

#include <Eigen/Core>

#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "fe/reference/types.hpp"

namespace fe::detail {

/// A parameter that does not take part in the deduction of a template argument: fe::add(2.0, B, A) with complex
/// matrices takes the scalar from the matrices.
template <class T>
struct Undeduced {
  using type = T;
};
template <class T>
using undeduced_t = typename Undeduced<T>::type;

/// The real type of a scalar.
template <class S>
using RealOf = typename Eigen::NumTraits<S>::Real;

/// |re| + |im|: the magnitude of the pivots, as LAPACK takes it.
template <class S>
RealOf<S> pivot_magnitude(const S& value) {
  if constexpr (std::is_same_v<S, RealOf<S>>) {
    return value < 0 ? -value : value;
  } else {
    const RealOf<S> re = value.real(), im = value.imag();
    return (re < 0 ? -re : re) + (im < 0 ? -im : im);
  }
}

/// True if the memory of two dense views overlaps (inner stride 1, column-major). Two blocks of rows of the same
/// matrix, which interleave in memory without sharing an entry, do not overlap.
template <class A, class B>
bool views_overlap(const A& a, const B& b) {
  if (a.size() == 0 || b.size() == 0) return false;
  const auto* a0 = reinterpret_cast<const char*>(a.data());
  const auto* a1 = reinterpret_cast<const char*>(a.data() + a.outerStride() * (a.cols() - 1) + a.rows());
  const auto* b0 = reinterpret_cast<const char*>(b.data());
  const auto* b1 = reinterpret_cast<const char*>(b.data() + b.outerStride() * (b.cols() - 1) + b.rows());
  if (!(a0 < b1 && b0 < a1)) return false;
  // The same outer stride ld: b's first row is row r0 of a column of a. Without wrapping into the next column, the
  // views share entries only if their rows meet.
  if constexpr (std::is_same_v<typename A::Scalar, typename B::Scalar>) {
    const std::ptrdiff_t ld = a.outerStride();
    if (ld > 0 && ld == b.outerStride() && a.rows() <= ld) {
      const std::ptrdiff_t d = b.data() - a.data();
      const std::ptrdiff_t r0 = ((d % ld) + ld) % ld;
      if (r0 + b.rows() <= ld) return r0 < a.rows() && 0 < r0 + b.rows();
    }
  }
  return true;
}

/// "m x n", for the messages.
inline std::string size_text(Index rows, Index cols) { return std::to_string(rows) + " x " + std::to_string(cols); }

/// True if a rows x cols matrix has no entry.
constexpr bool no_entries(Index rows, Index cols) { return rows == 0 || cols == 0; }

/// Throws std::invalid_argument, naming `where`, for negative sizes or more entries than an Index counts.
inline void check_sizes(Index rows, Index cols, const char* where) {
  if (rows < 0 || cols < 0 || (rows > 0 && cols > std::numeric_limits<Index>::max() / rows))
    invalid_argument(std::string(where) + ": invalid sizes " + size_text(rows, cols));
}

}  // namespace fe::detail
