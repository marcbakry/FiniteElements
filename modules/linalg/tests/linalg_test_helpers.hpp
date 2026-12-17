#pragma once
/// \file
/// Helpers of the tests of module linalg: the four scalars, random matrices of known structure, tolerances, and a
/// scratch folder whose files the tests check.

#include <gtest/gtest.h>

#include <Eigen/Core>

#include <algorithm>
#include <cctype>
#include <complex>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <type_traits>

#include "fe/linalg/linalg.hpp"
#include "fe_test_helpers.hpp"

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace fe::test {

#ifdef EIGEN_USE_MKL_ALL
/// The tests compare bits, and MKL gives the same ones in its reproducible mode only.
inline const int mkl_mode = mkl_cbwr_set(MKL_CBWR_COMPATIBLE);
#endif

/// Every typed test of the module runs for these scalars.
using AllScalars = ::testing::Types<float, double, std::complex<float>, std::complex<double>>;

template <class S>
using RealOf = typename Eigen::NumTraits<S>::Real;

template <class S>
constexpr bool is_complex = !std::is_same_v<S, RealOf<S>>;

/// Tolerance of `factor` machine epsilons of the real type of S.
template <class S>
RealOf<S> eps(double factor) {
  return static_cast<RealOf<S>>(factor) * std::numeric_limits<RealOf<S>>::epsilon();
}

/// A random scalar in [-1, 1] (and an imaginary part in [-1, 1] for complex scalars).
template <class S>
S random_scalar(std::mt19937& random) {
  std::uniform_real_distribution<double> distribution(-1.0, 1.0);
  if constexpr (is_complex<S>) {
    const double re = distribution(random), im = distribution(random);
    return S(static_cast<RealOf<S>>(re), static_cast<RealOf<S>>(im));
  } else {
    return static_cast<S>(distribution(random));
  }
}

template <class S>
Matrix<S> random_matrix(Index rows, Index cols, unsigned seed) {
  std::mt19937 random(seed);
  Matrix<S> m(rows, cols);
  for (Index j = 0; j < cols; ++j)
    for (Index i = 0; i < rows; ++i) m(i, j) = random_scalar<S>(random);
  return m;
}

/// A non-symmetric matrix that is well conditioned: random entries plus n on the diagonal.
template <class S>
Matrix<S> general_matrix(Index n, unsigned seed) {
  Matrix<S> a = random_matrix<S>(n, n, seed);
  a.diagonal().array() += S(static_cast<RealOf<S>>(n));
  return a;
}

/// A Hermitian positive definite matrix: R R^H + n I.
template <class S>
Matrix<S> hermitian_matrix(Index n, unsigned seed) {
  const Matrix<S> r = random_matrix<S>(n, n, seed);
  Matrix<S> a = r * r.adjoint();
  a.diagonal().array() += S(static_cast<RealOf<S>>(n));
  return a;
}

/// A complex symmetric (A^T = A) matrix, not Hermitian when S is complex, well conditioned: R + R^T + n I.
template <class S>
Matrix<S> symmetric_matrix(Index n, unsigned seed) {
  const Matrix<S> r = random_matrix<S>(n, n, seed);
  Matrix<S> a = r + r.transpose();
  a.diagonal().array() += S(static_cast<RealOf<S>>(n));
  return a;
}

/// max |a - b| / max(1, max |b|).
template <class S>
RealOf<S> relative_error(const Matrix<S>& a, const Matrix<S>& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return std::numeric_limits<RealOf<S>>::infinity();
  if (a.size() == 0) return RealOf<S>(0);
  return (a - b).cwiseAbs().maxCoeff() / std::max(RealOf<S>(1), b.cwiseAbs().maxCoeff());
}

/// True if two matrices have the same entries, bit for bit (NaN included).
template <class S>
bool same_bits(const Matrix<S>& a, const Matrix<S>& b) {
  if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
  return a.size() == 0 ||
         std::memcmp(a.data(), b.data(), static_cast<std::size_t>(a.size()) * sizeof(S)) == 0;
}

/// True when Eigen runs its products on Eigen's own kernels. With FE_USE_LAPACK, a BLAS library runs them, and it may
/// change its path with the number of threads that call it, so the results of different numbers of threads agree only
/// within rounding.
#if defined(EIGEN_USE_BLAS) || defined(EIGEN_USE_MKL_ALL)
constexpr bool eigen_kernels = false;
#else
constexpr bool eigen_kernels = true;
#endif

/// The same bits with Eigen's own kernels, and within `tolerance` (relative) with a BLAS library.
template <class S>
bool same_results(const Matrix<S>& a, const Matrix<S>& b, RealOf<S> tolerance) {
  if (eigen_kernels) return same_bits(a, b);
  return relative_error(a, b) <= tolerance;
}

/// The name of the running test, its type included (such as "LinalgFiles_2_Errors"), for the names of its folders.
inline std::string test_name() {
  const ::testing::TestInfo* info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string name = info ? std::string(info->test_suite_name()) + "_" + info->name() : "outside_a_test";
  for (char& c : name)
    if (!std::isalnum(static_cast<unsigned char>(c))) c = '_';
  return name;
}

/// A folder of its own for the files of a test, emptied at the start and removed at the end. Its name holds the test,
/// its type and the process, since ctest runs the tests of the scalars, and other runs, at the same time.
class ScratchFolder {
 public:
  explicit ScratchFolder(const std::string& name)
      : path_(std::filesystem::temp_directory_path() /
              ("fe_linalg_tests_" + name + "_" + test_name() + "_" + std::to_string(process_id()))) {
    std::filesystem::remove_all(path_);
    std::filesystem::create_directories(path_);
  }
  ScratchFolder(const ScratchFolder&) = delete;
  ScratchFolder& operator=(const ScratchFolder&) = delete;
  ~ScratchFolder() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  const std::filesystem::path& path() const { return path_; }
  /// The number of files in the folder.
  int files() const {
    int count = 0;
    for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(path_)) ++count;
    return count;
  }

 private:
  static long long process_id() {
#if defined(_WIN32)
    return _getpid();
#else
    return getpid();
#endif
  }

  std::filesystem::path path_;
};

/// Memory options that put every build on disk in `folder`.
inline MemoryOptions on_disk(const std::filesystem::path& folder) {
  MemoryOptions memory;
  memory.residence = Residence::out_of_core;
  memory.folder = folder;
  return memory;
}

/// The matrix of a DenseMatrix, whatever its residence.
template <class S>
Matrix<S> entries(const DenseMatrix<S>& a) {
  Matrix<S> m(a.rows(), a.cols());
  a.read(0, 0, m);
  return m;
}

}  // namespace fe::test
