#pragma once
/// \file
/// The budget of a build (memory.hpp): read once at its start, and the residence of the storage it creates.

#include <cstdint>
#include <string>

#include "fe/linalg/memory.hpp"

namespace fe::detail {

/// The bytes that a build may use: MemoryOptions::budget when it is positive, otherwise the available RAM minus
/// keep_free times the physical RAM (0 when that is negative). Throws std::invalid_argument, naming `where`, for a
/// keep_free outside [0, 1).
std::uint64_t read_budget(const MemoryOptions& memory, const char* where);

/// True if the storage of `bytes` that a build creates goes out of core: always for Residence::out_of_core, never for
/// in_core (which throws std::runtime_error, naming `where`, when the bytes exceed the budget), and when the bytes
/// exceed the budget for automatic.
bool goes_out_of_core(const MemoryOptions& memory, std::uint64_t bytes, std::uint64_t budget, const char* where);

/// The bytes of rows x cols entries of `entry` bytes, saturated instead of overflowing.
std::uint64_t storage_bytes(Index rows, Index cols, std::size_t entry);

/// A number of bytes for the messages, such as "1.5 GB".
std::string bytes_text(std::uint64_t bytes);

}  // namespace fe::detail
