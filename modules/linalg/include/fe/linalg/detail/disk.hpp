#pragma once
/// \file
/// The out-of-core storage of module linalg: a matrix stored column-major in a scratch file, which is removed with it.
/// The pieces of the builds (panels of full columns, blocks) are read and written at their positions; the file is the
/// matrix in column-major order, so a range of full columns is one contiguous read.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iosfwd>
#include <mutex>

#include "fe/reference/types.hpp"

namespace fe::detail {

/// A rows x cols matrix of entries of `entry` bytes in a scratch file. Thread-safe: reads and writes from several
/// threads are serialized. Neither copied nor moved (held by unique_ptr).
class DiskMatrix {
 public:
  /// A matrix of zeros in a new file of `folder` (the user's temporary folder when empty). Throws std::runtime_error if
  /// the disk cannot hold it or the file cannot be created.
  DiskMatrix(Index rows, Index cols, std::size_t entry, const std::filesystem::path& folder);
  DiskMatrix(const DiskMatrix&) = delete;
  DiskMatrix& operator=(const DiskMatrix&) = delete;
  /// Removes the file.
  ~DiskMatrix();

  Index rows() const noexcept { return rows_; }
  Index cols() const noexcept { return cols_; }
  std::size_t entry() const noexcept { return entry_; }
  const std::filesystem::path& path() const noexcept { return path_; }

  /// The h x w block at (row, col) into or from `data`, column-major with leading dimension ld (entries). Full columns
  /// (row = 0, h = rows) are one contiguous transfer.
  void read(Index row, Index col, Index h, Index w, void* data, Index ld) const;
  void write(Index row, Index col, Index h, Index w, const void* data, Index ld);

  /// Copies the whole matrix to a stream, or fills it from one, column-major, in pieces of about `chunk` bytes.
  void save(std::ostream& out, std::size_t chunk) const;
  void load(std::istream& in, std::size_t chunk);

 private:
  void transfer(Index row, Index col, Index h, Index w, char* data, Index ld, bool reading) const;

  Index rows_, cols_;
  std::size_t entry_;
  std::filesystem::path path_;
  mutable std::fstream file_;
  mutable std::mutex mutex_;
};

}  // namespace fe::detail
