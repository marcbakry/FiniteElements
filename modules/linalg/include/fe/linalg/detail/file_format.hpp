#pragma once
/// \file
/// The binary layout of the files of module linalg (files.hpp). A file starts with a header of 32 bytes:
/// - the magic "FELINALG" (8 bytes) and the version (uint32);
/// - the kind, the scalar and the factorization (one byte each) and a zero byte;
/// - the rows and the columns (int64).
/// Then comes the payload of the kind. Integers are little-endian, and the scalars are written as they are in memory,
/// which is little-endian on the three platforms (checked at run time).

#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include "fe/linalg/files.hpp"

namespace fe::detail {

/// The version that save() writes; load() reads it and the earlier ones. Version 2 added the clusters and the sparse
/// blocks of the block matrices.
constexpr std::uint32_t file_version = 2;

/// The scalar kind of a type.
template <class S>
constexpr ScalarKind scalar_kind() {
  if constexpr (std::is_same_v<S, float>) {
    return ScalarKind::float32;
  } else if constexpr (std::is_same_v<S, double>) {
    return ScalarKind::float64;
  } else if constexpr (std::is_same_v<S, std::complex<float>>) {
    return ScalarKind::complex64;
  } else {
    static_assert(std::is_same_v<S, std::complex<double>>, "fe: the matrix formats store float, double and complex");
    return ScalarKind::complex128;
  }
}

/// "float", "double", "complex<float>" or "complex<double>", for the messages.
const char* scalar_name(ScalarKind scalar);
/// "a dense matrix", "a decomposition", ... for the messages.
const char* kind_name(StoredKind kind);

/// Opens a file for writing or reading; throws std::runtime_error, naming `where`, if it cannot.
std::ofstream open_output(const std::filesystem::path& file, const char* where);
std::ifstream open_input(const std::filesystem::path& file, const char* where);

/// Writes the header of a file.
void write_header(std::ostream& out, const FileInfo& info);
/// Reads the header of a file; throws std::invalid_argument for a file of another program or of a later version.
FileInfo read_header(std::istream& in, const std::filesystem::path& file);
/// Reads the header and checks its kind and scalar; throws std::invalid_argument, naming `where`, if they differ.
FileInfo read_header(std::istream& in, const std::filesystem::path& file, StoredKind kind, ScalarKind scalar,
                     const char* where);

/// Little-endian integers.
void write_integer(std::ostream& out, std::int64_t value);
std::int64_t read_integer(std::istream& in);

/// Raw arrays: n values of `bytes` bytes each.
void write_raw(std::ostream& out, const void* data, std::uint64_t bytes);
void read_raw(std::istream& in, void* data, std::uint64_t bytes);

/// Checks that a stream is still good after writing; throws std::runtime_error, naming `where` and the file.
void check_written(const std::ostream& out, const std::filesystem::path& file, const char* where);

}  // namespace fe::detail
