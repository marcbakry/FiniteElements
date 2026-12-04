#pragma once
/// \file
/// Build configuration shared by all the modules.

#include <complex>
#include <stdexcept>
#include <string>

#ifndef FE_PRECOMPILED
/// 1 when the module libraries contain the float and double instantiations (CMake option FE_PRECOMPILED).
#define FE_PRECOMPILED 0
#endif

/// 1 when the headers must declare the precompiled instantiations as `extern template`.
#if FE_PRECOMPILED && !defined(FE_INSTANTIATION_UNIT)
#define FE_EXTERN_TEMPLATES 1
#else
#define FE_EXTERN_TEMPLATES 0
#endif

/// Calls MACRO(T) for each precompiled floating-point type.
#define FE_FOR_EACH_SCALAR(MACRO) MACRO(float) MACRO(double)

/// Calls MACRO(Scalar) for each precompiled complex type. Modules 0 to 3 (geometry, bases, CellValues) stay real; the
/// matrices, the right sides and the constraints of modules 4 and 5 may also be complex, with the scalar
/// std::complex<T> of a real T.
#define FE_FOR_EACH_COMPLEX(MACRO) MACRO(std::complex<float>) MACRO(std::complex<double>)

/// Calls MACRO(T, Dim) for each precompiled floating-point type and each dimension from 0 to 3.
#define FE_FOR_EACH_SCALAR_AND_DIM(MACRO)                           \
  MACRO(float, 0) MACRO(float, 1) MACRO(float, 2) MACRO(float, 3) \
  MACRO(double, 0) MACRO(double, 1) MACRO(double, 2) MACRO(double, 3)

#ifdef NDEBUG
/// Internal consistency check, active in debug builds only (like assert).
#define FE_ASSERT(condition) ((void)0)
#else
#include <cassert>
#define FE_ASSERT(condition) assert(condition)
#endif

namespace fe::detail {

/// Throws std::invalid_argument for invalid user input.
[[noreturn]] inline void invalid_argument(const std::string& message) {
  throw std::invalid_argument("fe: " + message);
}

}  // namespace fe::detail
