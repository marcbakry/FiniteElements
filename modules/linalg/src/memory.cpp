// The RAM of the machine and the budget of a build.

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

#include "fe/linalg/detail/budget.hpp"
#include "fe/linalg/memory.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <unistd.h>
#else
#include <fstream>
#include <sstream>
#include <unistd.h>
#endif

namespace fe {

MemoryStatus memory_status() {
  MemoryStatus status;
#if defined(_WIN32)
  MEMORYSTATUSEX info{};
  info.dwLength = sizeof(info);
  if (!GlobalMemoryStatusEx(&info)) throw std::runtime_error("fe: memory_status: GlobalMemoryStatusEx failed");
  status.total = info.ullTotalPhys;
  status.available = info.ullAvailPhys;
#elif defined(__APPLE__)
  std::uint64_t total = 0;
  std::size_t size = sizeof(total);
  if (sysctlbyname("hw.memsize", &total, &size, nullptr, 0) != 0)
    throw std::runtime_error("fe: memory_status: sysctl hw.memsize failed");
  vm_statistics64_data_t vm{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) !=
      KERN_SUCCESS)
    throw std::runtime_error("fe: memory_status: host_statistics64 failed");
  const std::uint64_t page = static_cast<std::uint64_t>(sysconf(_SC_PAGESIZE));
  status.total = total;
  // Free, inactive and purgeable pages can be given to a program without swapping.
  status.available = (static_cast<std::uint64_t>(vm.free_count) + vm.inactive_count + vm.purgeable_count) * page;
#else
  // MemAvailable (Linux 3.14 and later) estimates the memory available without swapping.
  std::ifstream meminfo("/proc/meminfo");
  std::string line;
  std::uint64_t total_kb = 0, available_kb = 0;
  while (std::getline(meminfo, line)) {
    std::istringstream words(line);
    std::string key;
    std::uint64_t value = 0;
    words >> key >> value;
    if (key == "MemTotal:") total_kb = value;
    if (key == "MemAvailable:") available_kb = value;
  }
  if (total_kb == 0) throw std::runtime_error("fe: memory_status: /proc/meminfo gives no MemTotal");
  status.total = total_kb * 1024;
  status.available = available_kb * 1024;
#endif
  return status;
}

namespace detail {

std::uint64_t read_budget(const MemoryOptions& memory, const char* where) {
  if (!(memory.keep_free >= 0 && memory.keep_free < 1))
    invalid_argument(std::string(where) + ": MemoryOptions::keep_free must be in [0, 1), not " +
                     std::to_string(memory.keep_free));
  if (memory.budget > 0) return memory.budget;
  const MemoryStatus status = memory_status();
  const double reserved = memory.keep_free * static_cast<double>(status.total);
  const double budget = static_cast<double>(status.available) - reserved;
  return budget > 0 ? static_cast<std::uint64_t>(budget) : 0;
}

bool goes_out_of_core(const MemoryOptions& memory, std::uint64_t bytes, std::uint64_t budget, const char* where) {
  switch (memory.residence) {
    case Residence::out_of_core:
      return true;
    case Residence::in_core:
      if (bytes > budget)
        throw std::runtime_error("fe: " + std::string(where) + ": " + bytes_text(bytes) +
                                 " do not fit in the memory budget of " + bytes_text(budget) +
                                 " (Residence::in_core); use Residence::automatic or out_of_core");
      return false;
    case Residence::automatic:
      return bytes > budget;
  }
  return false;
}

std::uint64_t storage_bytes(Index rows, Index cols, std::size_t entry) {
  const double bytes = static_cast<double>(rows) * static_cast<double>(cols) * static_cast<double>(entry);
  if (bytes >= static_cast<double>(std::numeric_limits<std::uint64_t>::max()))
    return std::numeric_limits<std::uint64_t>::max();
  return static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols) * entry;
}

std::string bytes_text(std::uint64_t bytes) {
  const char* units[] = {"B", "kB", "MB", "GB", "TB", "PB"};
  double value = static_cast<double>(bytes);
  int unit = 0;
  while (value >= 1000 && unit < 5) {
    value /= 1000;
    ++unit;
  }
  char text[32];
  std::snprintf(text, sizeof(text), unit == 0 ? "%.0f %s" : "%.3g %s", value, units[unit]);
  return text;
}

}  // namespace detail
}  // namespace fe
