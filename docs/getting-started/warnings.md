# 13. Warnings

Some diagnostics are warnings, not errors: by default they are printed to `std::cerr`.

```cpp
fe::set_warning_handler([](std::string_view message) { my_log(message); });  // redirect
fe::set_warning_handler({});                                                  // silence
fe::warn("message");   // reports through the current handler; thread-safe, never throws
```
