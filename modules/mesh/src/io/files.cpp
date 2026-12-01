// Reading and writing files: dispatch on the extension, and the helpers the formats share.

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>

#include "formats.hpp"

namespace fe::detail {

// --- dispatch ---

MeshFormat format_of(const std::string& path) {
  const std::size_t dot = path.find_last_of('.');
  const std::size_t slash = path.find_last_of("/\\");
  std::string extension;
  if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) extension = path.substr(dot + 1);
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (extension == "msh") return MeshFormat::gmsh;
  if (extension == "mesh") return MeshFormat::medit;
  if (extension == "vtk") return MeshFormat::vtk;
  if (extension == "vtu") return MeshFormat::vtu;
  invalid_argument("mesh files: " + path + ": unknown extension (known: .msh, .mesh, .vtk, .vtu)");
}

MeshData read_file(const std::string& path, const ReadOptions& options) {
  switch (format_of(path)) {
    case MeshFormat::gmsh:
      return GmshFormat::read(path, options);
    case MeshFormat::medit:
      return MeditFormat::read(path, options);
    case MeshFormat::vtk:
      return VtkFormat::read(path, options);
    default:
      return VtuFormat::read(path, options);
  }
}

void write_file(const MeshData& data, const std::string& path, const WriteOptions& options) {
  switch (format_of(path)) {
    case MeshFormat::gmsh:
      GmshFormat::write(data, path, options);
      break;
    case MeshFormat::medit:
      MeditFormat::write(data, path, options);
      break;
    case MeshFormat::vtk:
      VtkFormat::write(data, path, options);
      break;
    default:
      VtuFormat::write(data, path, options);
      break;
  }
}

// --- errors ---

void file_error(const char* what, const std::string& path, const std::string& message) {
  invalid_argument(std::string(what) + ": " + path + ": " + message);
}

// --- reading ---

Cursor::Cursor(const std::string& path, const char* what) : path_(path), what_(what) {
  std::ifstream file(path, std::ios::binary);
  if (!file) file_error(what, path, "cannot open the file");
  buffer_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

void Cursor::skip_space() noexcept {
  while (position_ < buffer_.size() && std::isspace(static_cast<unsigned char>(buffer_[position_]))) ++position_;
}

bool Cursor::at_end() noexcept {
  skip_space();
  return position_ >= buffer_.size();
}

std::string_view Cursor::word() {
  skip_space();
  const std::size_t start = position_;
  while (position_ < buffer_.size() && !std::isspace(static_cast<unsigned char>(buffer_[position_]))) ++position_;
  return std::string_view(buffer_.data() + start, position_ - start);
}

void Cursor::expect(std::string_view expected) {
  const std::string_view found = word();
  if (found != expected) fail("expected \"" + std::string(expected) + "\", found \"" + std::string(found) + "\"");
}

std::string_view Cursor::line() {
  const std::size_t start = position_;
  while (position_ < buffer_.size() && buffer_[position_] != '\n') ++position_;
  std::size_t end = position_;
  if (position_ < buffer_.size()) ++position_;
  if (end > start && buffer_[end - 1] == '\r') --end;
  return std::string_view(buffer_.data() + start, end - start);
}

void Cursor::skip_line() {
  while (position_ < buffer_.size() && buffer_[position_] != '\n' &&
         std::isspace(static_cast<unsigned char>(buffer_[position_])))
    ++position_;
  if (position_ < buffer_.size() && buffer_[position_] == '\n') ++position_;
}

double Cursor::real() {
  skip_space();
  if (position_ >= buffer_.size()) fail("unexpected end of file");
  double value = 0;
  const char* start = buffer_.data() + position_;
  const char* end = parse_number(start, value);
  if (end == nullptr || (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end))))
    fail("\"" + std::string(word()) + "\" is not a number");
  position_ += static_cast<std::size_t>(end - start);
  return value;
}

long long Cursor::integer() {
  skip_space();
  if (position_ >= buffer_.size()) fail("unexpected end of file");
  long long value = 0;
  const char* start = buffer_.data() + position_;
  const char* end = parse_number(start, value);
  if (end == nullptr || (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end))))
    fail("\"" + std::string(word()) + "\" is not an integer");
  position_ += static_cast<std::size_t>(end - start);
  return value;
}

void Cursor::skip_bytes(std::size_t n) {
  if (position_ + n > buffer_.size()) fail("unexpected end of file");
  position_ += n;
}

void Cursor::fail(const std::string& message) const {
  const std::size_t end = std::min(position_, buffer_.size());
  const auto line = 1 + std::count(buffer_.begin(), buffer_.begin() + static_cast<std::ptrdiff_t>(end), '\n');
  file_error(what_.c_str(), path_, "line " + std::to_string(line) + ": " + message);
}

void Cursor::fail_file(const std::string& message) const { file_error(what_.c_str(), path_, message); }

const char* parse_number(const char* text, double& value) noexcept {
  char* end = nullptr;
  value = std::strtod(text, &end);
  return end == text ? nullptr : end;
}

const char* parse_number(const char* text, long long& value) noexcept {
  char* end = nullptr;
  errno = 0;
  value = std::strtoll(text, &end, 10);
  if (end == text || errno != 0) return nullptr;
  // "1.0" or "1e3" is not an integer
  if (*end == '.' || *end == 'e' || *end == 'E') return nullptr;
  return end;
}

bool parse_version(const std::string& text, int& major, int& minor) noexcept {
  char* end = nullptr;
  const long a = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str()) return false;
  major = static_cast<int>(a);
  minor = 0;
  if (*end == '.') {
    const char* start = end + 1;
    const long b = std::strtol(start, &end, 10);
    if (end != start) minor = static_cast<int>(b);
  }
  return true;
}

bool TagIndex::build() {
  dense_.clear();
  sorted_.clear();
  if (tags_.empty()) return true;
  const auto [low, high] = std::minmax_element(tags_.begin(), tags_.end());
  first_ = *low;
  const auto range = static_cast<unsigned long long>(*high - *low) + 1;
  if (range <= 2 * tags_.size() + 16) {
    dense_.assign(static_cast<std::size_t>(range), -1);
    for (std::size_t i = 0; i < tags_.size(); ++i) {
      Index& slot = dense_[static_cast<std::size_t>(tags_[i] - first_)];
      if (slot >= 0) return false;
      slot = static_cast<Index>(i);
    }
  } else {
    sorted_.reserve(tags_.size());
    for (std::size_t i = 0; i < tags_.size(); ++i) sorted_.emplace_back(tags_[i], static_cast<Index>(i));
    std::sort(sorted_.begin(), sorted_.end());
    for (std::size_t i = 1; i < sorted_.size(); ++i)
      if (sorted_[i].first == sorted_[i - 1].first) return false;
  }
  return true;
}

Index TagIndex::find(long long tag) const noexcept {
  if (!dense_.empty()) {
    if (tag < first_ || tag - first_ >= static_cast<long long>(dense_.size())) return -1;
    return dense_[static_cast<std::size_t>(tag - first_)];
  }
  const auto found = std::lower_bound(sorted_.begin(), sorted_.end(), std::make_pair(tag, Index(-1)));
  return found != sorted_.end() && found->first == tag ? found->second : -1;
}

// --- writing ---

namespace {
constexpr std::size_t flush_size = std::size_t(1) << 20;
}

OutputFile::OutputFile(const std::string& path, const char* what) : path_(path), what_(what) {
  file_.open(path, std::ios::binary | std::ios::trunc);
  if (!file_) file_error(what, path, "cannot create the file");
  buffer_.reserve(flush_size + 4096);
}

OutputFile::~OutputFile() {
  if (!closed_) {
    try {
      close();
    } catch (...) {
      // A destructor does not throw; close() reports the errors.
    }
  }
}

void OutputFile::flush() {
  file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
  buffer_.clear();
  if (!file_) file_error(what_.c_str(), path_, "cannot write the file");
}

OutputFile& OutputFile::operator<<(std::string_view text) {
  buffer_.append(text.data(), text.size());
  if (buffer_.size() >= flush_size) flush();
  return *this;
}

OutputFile& OutputFile::operator<<(char c) {
  buffer_ += c;
  if (buffer_.size() >= flush_size) flush();
  return *this;
}

OutputFile& OutputFile::operator<<(long long value) {
  char text[24];
  const int n = std::snprintf(text, sizeof(text), "%lld", value);
  return *this << std::string_view(text, static_cast<std::size_t>(n));
}

OutputFile& OutputFile::operator<<(double value) {
  char text[32];
  const int n = std::snprintf(text, sizeof(text), "%.17g", value);
  return *this << std::string_view(text, static_cast<std::size_t>(n));
}

void OutputFile::write(const char* bytes, std::size_t n) {
  buffer_.append(bytes, n);
  if (buffer_.size() >= flush_size) flush();
}

void OutputFile::close() {
  if (closed_) return;
  closed_ = true;
  flush();
  file_.close();
  if (!file_) file_error(what_.c_str(), path_, "cannot write the file");
}

bool little_endian() noexcept {
  const std::uint16_t one = 1;
  unsigned char first;
  std::memcpy(&first, &one, 1);
  return first == 1;
}

// --- base64 ---

namespace {
constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
}

void Base64Writer::write(const char* bytes, std::size_t n) {
  for (std::size_t i = 0; i < n; ++i) {
    pending_[count_++] = static_cast<unsigned char>(bytes[i]);
    if (count_ == 3) {
      const unsigned triple = (unsigned(pending_[0]) << 16) | (unsigned(pending_[1]) << 8) | pending_[2];
      const char text[4] = {alphabet[(triple >> 18) & 63], alphabet[(triple >> 12) & 63], alphabet[(triple >> 6) & 63],
                            alphabet[triple & 63]};
      out_.write(text, 4);
      count_ = 0;
    }
  }
}

void Base64Writer::finish() {
  if (count_ == 0) return;
  const unsigned triple = (unsigned(pending_[0]) << 16) | (count_ > 1 ? unsigned(pending_[1]) << 8 : 0u);
  const char text[4] = {alphabet[(triple >> 18) & 63], alphabet[(triple >> 12) & 63],
                        count_ > 1 ? alphabet[(triple >> 6) & 63] : '=', '='};
  out_.write(text, 4);
  count_ = 0;
}

std::string base64_decode(std::string_view text) {
  std::array<int, 256> value;
  value.fill(-1);
  for (int k = 0; k < 64; ++k) value[static_cast<unsigned char>(alphabet[k])] = k;
  std::string bytes;
  bytes.reserve(text.size() / 4 * 3);
  unsigned accumulator = 0;
  int bits = 0;
  for (char c : text) {
    if (c == '=') {  // end of a group: drop the bits left
      accumulator = 0;
      bits = 0;
      continue;
    }
    const int v = value[static_cast<unsigned char>(c)];
    if (v < 0) continue;  // white space
    accumulator = ((accumulator << 6) | static_cast<unsigned>(v)) & 0xFFFFFFu;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      bytes += static_cast<char>((accumulator >> bits) & 0xFF);
    }
  }
  return bytes;
}

}  // namespace fe::detail
