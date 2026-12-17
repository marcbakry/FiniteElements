# 1. Getting started

```cpp
#include <fe/fe.hpp>  // every header of modules 0 to 5 and of the modules linalg and bem
```

```cmake
find_package(FE 0.1 REQUIRED)                    # or: find_package(FE REQUIRED COMPONENTS reference elements mesh space constraints assembly linalg bem)
target_link_libraries(my_target PRIVATE fe::fe)  # fe::reference, fe::elements, fe::mesh, fe::space, fe::constraints, fe::assembly, fe::linalg and fe::bem also exist separately
```

Everything is in the namespace `fe`. Names in `fe::detail` are internal and may change.

With MSVC, `fe::assembly`, and therefore `fe::fe`, adds `/bigobj` to the options of the programs that link it, since a program that assembles several forms can put more sections in one object file than MSVC allows by default (error C1128).
