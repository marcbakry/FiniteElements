#pragma once
/// \file
/// The files of the matrix formats. Every save() writes one self-contained file: a header (format version, kind,
/// scalar, sizes, factorization), the structure, and the data, out-of-core data included, in little-endian order. A
/// program that does not know what a file holds reads its header with file_info, then calls the load() of that kind and
/// scalar, which rebuilds the object in core or out of core as the budget of the reading program decides.

#include <cstdint>
#include <filesystem>

#include "fe/reference/types.hpp"

namespace fe {

/// The factorizations of Decomposition (decomposition.hpp).
enum class Factorization : std::uint8_t {
  lu,        ///< A = L U, any square matrix
  cholesky,  ///< A = L L^H, Hermitian positive definite (real symmetric positive definite)
  ldlt,      ///< A = L D L^T, complex symmetric (A^T = A, not Hermitian), and real symmetric, without pivoting
};

/// What a file written by save() holds.
enum class StoredKind : std::uint8_t {
  dense,          ///< a DenseMatrix
  hierarchical,   ///< an H-matrix (phase 10)
  block,          ///< a block matrix (phase 2)
  decomposition,  ///< a Decomposition
};

/// The scalar of a file.
enum class ScalarKind : std::uint8_t {
  float32,     ///< float
  float64,     ///< double
  complex64,   ///< std::complex<float>
  complex128,  ///< std::complex<double>
};

/// The header of a file written by save().
struct FileInfo {
  StoredKind kind = StoredKind::dense;
  ScalarKind scalar = ScalarKind::float64;
  Index rows = 0;
  Index cols = 0;
  /// The factorization of a decomposition (lu for the other kinds).
  Factorization factorization = Factorization::lu;
  int version = 0;
};

/// Reads the header of a file written by save(). Throws std::invalid_argument for a file that save() did not write or
/// of a later version, and std::runtime_error for a file that cannot be read.
FileInfo file_info(const std::filesystem::path& file);

}  // namespace fe
