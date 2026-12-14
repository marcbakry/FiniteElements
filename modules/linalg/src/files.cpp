// The files of module linalg: the header and the helpers of save() and load().

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

#include "fe/linalg/detail/file_format.hpp"

namespace fe {
namespace detail {
namespace {

constexpr std::array<char, 8> magic = {'F', 'E', 'L', 'I', 'N', 'A', 'L', 'G'};

/// The scalars are written as they are in memory; the format is little-endian.
void check_little_endian() {
  const std::uint32_t one = 1;
  unsigned char first = 0;
  std::memcpy(&first, &one, 1);
  if (first != 1) throw std::runtime_error("fe: the files of the matrix formats need a little-endian machine");
}

}  // namespace

const char* scalar_name(ScalarKind scalar) {
  switch (scalar) {
    case ScalarKind::float32:
      return "float";
    case ScalarKind::float64:
      return "double";
    case ScalarKind::complex64:
      return "complex<float>";
    case ScalarKind::complex128:
      return "complex<double>";
  }
  return "an unknown scalar";
}

const char* kind_name(StoredKind kind) {
  switch (kind) {
    case StoredKind::dense:
      return "a dense matrix";
    case StoredKind::hierarchical:
      return "an H-matrix";
    case StoredKind::block:
      return "a block matrix";
    case StoredKind::decomposition:
      return "a decomposition";
  }
  return "an unknown object";
}

std::ofstream open_output(const std::filesystem::path& file, const char* where) {
  check_little_endian();
  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error(std::string("fe: ") + where + ": cannot write " + file.string());
  return out;
}

std::ifstream open_input(const std::filesystem::path& file, const char* where) {
  check_little_endian();
  std::ifstream in(file, std::ios::binary);
  if (!in) throw std::runtime_error(std::string("fe: ") + where + ": cannot read " + file.string());
  return in;
}

void write_integer(std::ostream& out, std::int64_t value) {
  std::array<unsigned char, 8> bytes{};
  auto u = static_cast<std::uint64_t>(value);
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(u & 0xFFu);
    u >>= 8;
  }
  out.write(reinterpret_cast<const char*>(bytes.data()), 8);
}

std::int64_t read_integer(std::istream& in) {
  std::array<unsigned char, 8> bytes{};
  in.read(reinterpret_cast<char*>(bytes.data()), 8);
  if (!in) throw std::runtime_error("fe: the file ends too early");
  std::uint64_t u = 0;
  for (int k = 7; k >= 0; --k) u = (u << 8) | bytes[static_cast<std::size_t>(k)];
  return static_cast<std::int64_t>(u);
}

void write_raw(std::ostream& out, const void* data, std::uint64_t bytes) {
  out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

void read_raw(std::istream& in, void* data, std::uint64_t bytes) {
  in.read(static_cast<char*>(data), static_cast<std::streamsize>(bytes));
  if (!in) throw std::runtime_error("fe: the file ends too early");
}

void check_written(const std::ostream& out, const std::filesystem::path& file, const char* where) {
  if (!out) throw std::runtime_error(std::string("fe: ") + where + ": cannot write " + file.string());
}

void write_header(std::ostream& out, const FileInfo& info) {
  out.write(magic.data(), static_cast<std::streamsize>(magic.size()));
  const std::uint32_t version = file_version;
  const std::array<unsigned char, 8> small = {
      static_cast<unsigned char>(version & 0xFFu),         static_cast<unsigned char>((version >> 8) & 0xFFu),
      static_cast<unsigned char>((version >> 16) & 0xFFu), static_cast<unsigned char>((version >> 24) & 0xFFu),
      static_cast<unsigned char>(info.kind),               static_cast<unsigned char>(info.scalar),
      static_cast<unsigned char>(info.factorization),      0};
  out.write(reinterpret_cast<const char*>(small.data()), static_cast<std::streamsize>(small.size()));
  write_integer(out, info.rows);
  write_integer(out, info.cols);
}

FileInfo read_header(std::istream& in, const std::filesystem::path& file) {
  std::array<char, 8> start{};
  std::array<unsigned char, 8> small{};
  in.read(start.data(), static_cast<std::streamsize>(start.size()));
  in.read(reinterpret_cast<char*>(small.data()), static_cast<std::streamsize>(small.size()));
  if (!in || start != magic) invalid_argument(file.string() + " was not written by the save() of the matrix formats");
  FileInfo info;
  const std::uint32_t version = static_cast<std::uint32_t>(small[0]) | (static_cast<std::uint32_t>(small[1]) << 8) |
                                (static_cast<std::uint32_t>(small[2]) << 16) |
                                (static_cast<std::uint32_t>(small[3]) << 24);
  if (version == 0 || version > file_version)
    invalid_argument(file.string() + " has the format version " + std::to_string(version) +
                     ", and this program reads versions 1 to " + std::to_string(file_version));
  if (small[4] > static_cast<unsigned char>(StoredKind::decomposition) ||
      small[5] > static_cast<unsigned char>(ScalarKind::complex128) ||
      small[6] > static_cast<unsigned char>(Factorization::ldlt))
    invalid_argument(file.string() + " has an invalid header");
  info.version = static_cast<int>(version);
  info.kind = static_cast<StoredKind>(small[4]);
  info.scalar = static_cast<ScalarKind>(small[5]);
  info.factorization = static_cast<Factorization>(small[6]);
  info.rows = read_integer(in);
  info.cols = read_integer(in);
  if (info.rows < 0 || info.cols < 0) invalid_argument(file.string() + " has an invalid header");
  return info;
}

FileInfo read_header(std::istream& in, const std::filesystem::path& file, StoredKind kind, ScalarKind scalar,
                     const char* where) {
  const FileInfo info = read_header(in, file);
  if (info.kind != kind || info.scalar != scalar)
    invalid_argument(std::string(where) + ": " + file.string() + " holds " + kind_name(info.kind) + " of " +
                     scalar_name(info.scalar) + ", not " + kind_name(kind) + " of " + scalar_name(scalar) +
                     " (file_info tells what a file holds)");
  return info;
}

}  // namespace detail

FileInfo file_info(const std::filesystem::path& file) {
  std::ifstream in = detail::open_input(file, "file_info");
  return detail::read_header(in, file);
}

}  // namespace fe
