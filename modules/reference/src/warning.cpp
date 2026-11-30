#include "fe/reference/warning.hpp"

#include <iostream>
#include <mutex>
#include <string>
#include <utility>

namespace fe {
namespace {

void print_to_cerr(std::string_view message) {
  std::cerr << (std::string("fe warning: ") + std::string(message) + '\n') << std::flush;
}

struct Handler {
  std::mutex mutex;
  std::function<void(std::string_view)> function = print_to_cerr;
};

Handler& handler() {
  static Handler instance;
  return instance;
}

}  // namespace

void warn(std::string_view message) noexcept {
  try {
    std::function<void(std::string_view)> function;
    {
      Handler& h = handler();
      std::lock_guard<std::mutex> lock(h.mutex);
      function = h.function;
    }
    // Called outside the lock, so that a handler may itself call warn().
    if (function) function(message);
  } catch (...) {
    // A warning never stops the program.
  }
}

void set_warning_handler(std::function<void(std::string_view)> function) {
  Handler& h = handler();
  std::lock_guard<std::mutex> lock(h.mutex);
  h.function = std::move(function);
}

}  // namespace fe
