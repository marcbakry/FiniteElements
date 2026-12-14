// The out-of-core storage of module linalg: a column-major matrix in a scratch file.

#include "fe/linalg/detail/disk.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include "fe/linalg/detail/budget.hpp"

#if defined(_WIN32)
#include <process.h>
#define FE_PROCESS_ID _getpid()
#else
#include <unistd.h>
#define FE_PROCESS_ID getpid()
#endif

namespace fe::detail {
namespace {

/// A new name, fe-scratch-<process>-<counter>-<random>.bin, so that two matrices, two programs or two runs never share
/// a file, and that the files of a killed run are recognized.
std::filesystem::path scratch_name(const std::filesystem::path& folder) {
  static std::atomic<unsigned long long> counter{0};
  static thread_local std::mt19937_64 random(
      static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()) ^
      std::hash<std::thread::id>()(std::this_thread::get_id()));
  const std::string name = "fe-scratch-" + std::to_string(FE_PROCESS_ID) + "-" + std::to_string(counter++) + "-" +
                           std::to_string(random() % 1000000000ULL) + ".bin";
  return folder / name;
}

}  // namespace

DiskMatrix::DiskMatrix(Index rows, Index cols, std::size_t entry, const std::filesystem::path& folder)
    : rows_(rows), cols_(cols), entry_(entry) {
  std::error_code error;
  const std::filesystem::path directory = folder.empty() ? std::filesystem::temp_directory_path(error) : folder;
  if (error) throw std::runtime_error("fe: out-of-core storage: no temporary folder (" + error.message() + ")");
  if (!std::filesystem::is_directory(directory, error))
    throw std::runtime_error("fe: out-of-core storage: the folder " + directory.string() + " does not exist");
  const std::uint64_t bytes = storage_bytes(rows, cols, entry);
  const std::filesystem::space_info space = std::filesystem::space(directory, error);
  if (!error && space.available < bytes)
    throw std::runtime_error("fe: out-of-core storage: " + bytes_text(bytes) + " do not fit on the disk of " +
                             directory.string() + " (" + bytes_text(space.available) + " available)");
  path_ = scratch_name(directory);
  {
    std::ofstream create(path_, std::ios::binary | std::ios::trunc);
    if (!create) throw std::runtime_error("fe: out-of-core storage: cannot create " + path_.string());
  }
  std::filesystem::resize_file(path_, bytes, error);  // the new bytes read as zeros
  if (error) {
    std::filesystem::remove(path_, error);
    throw std::runtime_error("fe: out-of-core storage: cannot size " + path_.string() + " to " + bytes_text(bytes));
  }
  file_.rdbuf()->pubsetbuf(nullptr, 0);  // the transfers are large, or many small ones at scattered positions
  file_.open(path_, std::ios::binary | std::ios::in | std::ios::out);
  if (!file_) throw std::runtime_error("fe: out-of-core storage: cannot open " + path_.string());
}

DiskMatrix::~DiskMatrix() {
  file_.close();
  std::error_code error;
  std::filesystem::remove(path_, error);
}

void DiskMatrix::transfer(Index row, Index col, Index h, Index w, char* data, Index ld, bool reading) const {
  FE_ASSERT(row >= 0 && col >= 0 && row + h <= rows_ && col + w <= cols_ && ld >= h);
  if (h <= 0 || w <= 0) return;
  const auto bytes = [this](Index entries) {
    return static_cast<std::streamoff>(entries) * static_cast<std::streamoff>(entry_);
  };
  std::lock_guard<std::mutex> lock(mutex_);
  if (h == rows_ && ld == rows_) {  // full columns: one contiguous transfer
    file_.seekg(bytes(col * rows_));
    if (reading)
      file_.read(data, bytes(h * w));
    else
      file_.write(data, bytes(h * w));
  } else {
    for (Index j = 0; j < w; ++j) {
      file_.seekg(bytes((col + j) * rows_ + row));
      if (reading)
        file_.read(data + bytes(j * ld), bytes(h));
      else
        file_.write(data + bytes(j * ld), bytes(h));
    }
  }
  if (!file_) {
    file_.clear();
    throw std::runtime_error(std::string("fe: out-of-core storage: cannot ") + (reading ? "read " : "write ") +
                             path_.string());
  }
}

void DiskMatrix::read(Index row, Index col, Index h, Index w, void* data, Index ld) const {
  transfer(row, col, h, w, static_cast<char*>(data), ld, true);
}

void DiskMatrix::write(Index row, Index col, Index h, Index w, const void* data, Index ld) {
  transfer(row, col, h, w, const_cast<char*>(static_cast<const char*>(data)), ld, false);
}

void DiskMatrix::save(std::ostream& out, std::size_t chunk) const {
  const std::size_t column_bytes = static_cast<std::size_t>(rows_) * entry_;
  const Index columns = std::max<Index>(1, static_cast<Index>(chunk / std::max<std::size_t>(1, column_bytes)));
  std::vector<char> buffer(static_cast<std::size_t>(std::min(columns, cols_)) * column_bytes);
  for (Index j = 0; j < cols_; j += columns) {
    const Index w = std::min(columns, cols_ - j);
    read(0, j, rows_, w, buffer.data(), rows_);
    out.write(buffer.data(), static_cast<std::streamsize>(static_cast<std::size_t>(w) * column_bytes));
  }
}

void DiskMatrix::load(std::istream& in, std::size_t chunk) {
  const std::size_t column_bytes = static_cast<std::size_t>(rows_) * entry_;
  const Index columns = std::max<Index>(1, static_cast<Index>(chunk / std::max<std::size_t>(1, column_bytes)));
  std::vector<char> buffer(static_cast<std::size_t>(std::min(columns, cols_)) * column_bytes);
  for (Index j = 0; j < cols_; j += columns) {
    const Index w = std::min(columns, cols_ - j);
    in.read(buffer.data(), static_cast<std::streamsize>(static_cast<std::size_t>(w) * column_bytes));
    if (!in) throw std::runtime_error("fe: out-of-core storage: the file ends before the matrix");
    write(0, j, rows_, w, buffer.data(), rows_);
  }
}

}  // namespace fe::detail
