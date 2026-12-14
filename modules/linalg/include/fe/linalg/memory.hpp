#pragma once
/// \file
/// The memory that the matrix formats may use: where the storage of a build lives, the budget of a build, and the RAM
/// of the machine.
///
/// A build is one call that creates storage or works on it: the construction of a matrix, a copy, a load, a
/// decomposition, a product or a sum. At its start, it reads the budget once, the available RAM minus keep_free times
/// the physical RAM (or MemoryOptions::budget), and estimates the largest storage that it will hold. With automatic
/// residence, if the estimate exceeds the budget, everything that the build creates goes out of core: the matrix is
/// stored on disk and built piece by piece in RAM. The budget is not read again during the build.

#include <cstdint>
#include <filesystem>

#include "fe/reference/types.hpp"

namespace fe {

/// Where the storage of a build lives.
enum class Residence : std::uint8_t {
  automatic,    ///< in RAM when the estimate of the build fits in the budget, on disk otherwise
  in_core,      ///< in RAM; throws std::runtime_error when the estimate does not fit in the budget
  out_of_core,  ///< on disk, built piece by piece in RAM
};

/// The memory that a build may use. The spec asks that dense matrices leave at least 30 % of the RAM available.
struct MemoryOptions {
  /// Fraction of the physical RAM that must stay available, in [0, 1).
  double keep_free = 0.3;
  Residence residence = Residence::automatic;
  /// Folder of the out-of-core files; empty: the user's temporary folder (std::filesystem::temp_directory_path()).
  /// The files are named fe-scratch-*.bin and removed with their matrix; a killed program leaves them there.
  std::filesystem::path folder;
  /// Bytes that a build may use. 0: the available RAM minus keep_free times the physical RAM, read once at the start
  /// of the build. A positive value replaces it, to give a program a share of the machine or to test the out-of-core
  /// paths with small matrices.
  std::uint64_t budget = 0;
};

/// Physical and available RAM of the machine, in bytes.
struct MemoryStatus {
  std::uint64_t total = 0;
  std::uint64_t available = 0;
};

/// Reads the physical and the available RAM (Windows, Linux and macOS). Throws std::runtime_error if the system does
/// not tell them.
MemoryStatus memory_status();

}  // namespace fe
