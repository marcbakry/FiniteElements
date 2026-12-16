#pragma once
/// \file
/// The out-of-core storage of module linalg: scratch files, which are removed with the object that uses them.
/// - DiskMatrix: a dense matrix in column-major order. The pieces of the builds (panels of full columns, blocks) are
/// read
///   and written at their positions, and a range of full columns is one contiguous read.
/// - The H-matrices keep the factors of their blocks in a ScratchFile, one range of bytes per block.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iosfwd>
#include <mutex>

#include "fe/reference/types.hpp"

namespace fe::detail {

/// A scratch file: ranges of bytes, read and written at their positions. Thread-safe: the transfers of several threads
/// are serialized. Neither copied nor moved (held by unique_ptr).
class ScratchFile {
 public:
  /// A new file of `bytes` zeros in `folder` (the user's temporary folder when empty). Throws std::runtime_error if the
  /// disk cannot hold it or the file cannot be created.
  ScratchFile(std::uint64_t bytes, const std::filesystem::path& folder);
  ScratchFile(const ScratchFile&) = delete;
  ScratchFile& operator=(const ScratchFile&) = delete;
  /// Removes the file.
  ~ScratchFile();

  const std::filesystem::path& path() const noexcept { return path_; }
  /// The position of a new range of `bytes` at the end of the file, which grows when it is written.
  std::uint64_t allocate(std::uint64_t bytes);
  void read(std::uint64_t position, void* data, std::uint64_t bytes) const;
  void write(std::uint64_t position, const void* data, std::uint64_t bytes);
  /// `count` ranges of `bytes` each, `stride` bytes apart in the file and `data_stride` in the memory.
  void read(std::uint64_t position, std::uint64_t stride, void* data, std::uint64_t data_stride, std::uint64_t bytes,
            std::uint64_t count) const;
  void write(std::uint64_t position, std::uint64_t stride, const void* data, std::uint64_t data_stride,
             std::uint64_t bytes, std::uint64_t count);

 private:
  void transfer(std::uint64_t position, std::uint64_t stride, char* data, std::uint64_t data_stride,
                std::uint64_t bytes, std::uint64_t count, bool reading) const;

  std::filesystem::path path_;
  std::uint64_t end_ = 0;
  mutable std::fstream file_;
  mutable std::mutex mutex_;
};

/// A rows x cols matrix of entries of `entry` bytes in a scratch file. Thread-safe: reads and writes from several
/// threads are serialized. Neither copied nor moved (held by unique_ptr).
class DiskMatrix {
 public:
  /// A matrix of zeros in a new file of `folder` (the user's temporary folder when empty). Throws std::runtime_error if
  /// the disk cannot hold it or the file cannot be created.
  DiskMatrix(Index rows, Index cols, std::size_t entry, const std::filesystem::path& folder);

  Index rows() const noexcept { return rows_; }
  Index cols() const noexcept { return cols_; }
  std::size_t entry() const noexcept { return entry_; }
  const std::filesystem::path& path() const noexcept { return file_.path(); }

  /// The h x w block at (row, col) into or from `data`, column-major with leading dimension ld (entries). Full columns
  /// (row = 0, h = rows) are one contiguous transfer.
  void read(Index row, Index col, Index h, Index w, void* data, Index ld) const;
  void write(Index row, Index col, Index h, Index w, const void* data, Index ld);

  /// Copies the whole matrix to a stream, or fills it from one, column-major, in pieces of about `chunk` bytes.
  void save(std::ostream& out, std::size_t chunk) const;
  void load(std::istream& in, std::size_t chunk);

 private:
  std::uint64_t bytes(Index entries) const { return static_cast<std::uint64_t>(entries) * entry_; }

  Index rows_, cols_;
  std::size_t entry_;
  ScratchFile file_;
};

}  // namespace fe::detail
