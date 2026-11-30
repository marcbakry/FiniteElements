#pragma once
/// \file
/// Warnings shared by all the modules: printed to the console by default, they can be redirected or silenced.

#include <functional>
#include <string_view>

namespace fe {

/// Reports a warning through the current handler. Thread-safe; never throws and never stops the program.
void warn(std::string_view message) noexcept;

/// Replaces the warning handler. The default one prints to std::cerr; an empty function silences warnings.
void set_warning_handler(std::function<void(std::string_view)> handler);

}  // namespace fe
