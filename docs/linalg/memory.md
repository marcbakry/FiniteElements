# Memory and out-of-core storage

A dense matrix lives in RAM or on disk, and the program that uses it does not change: the functions of the [dense matrices](dense-matrices.md) work in both cases. Where a matrix lives is decided once, when it is built, by the rule of the builds.

A build is one call that creates storage: the construction of a matrix, a copy, a load, or a decomposition. At its start, it reads its budget, which is the available RAM minus 30 % of the physical RAM by default, and estimates the largest storage that it will hold. If the estimate exceeds the budget, everything that the build creates goes to disk, and the matrix is built piece by piece in RAM before each piece is written. The budget is not read again during the build.

```cpp
const fe::MemoryStatus status = fe::memory_status();  // the RAM of the machine, in bytes

fe::MemoryOptions memory;
memory.budget = 1000000;  // a build may use 1 MB here, instead of 70 % of the available RAM
memory.folder = folder;   // where the out-of-core files go (the user's temporary folder by default)
const fe::DenseMatrix<double> small(300, 300, memory);  // 720 kB: in RAM
const fe::DenseMatrix<double> large(500, 500, memory);  // 2 MB: on disk, in a file of the folder
// small in core: true, large in core: false, files in the folder: 1

memory.residence = fe::Residence::in_core;  // refuse rather than go to disk
const fe::DenseMatrix<double> refused(500, 500, memory);
// throws std::runtime_error: "fe: DenseMatrix: 2 MB do not fit in the memory budget of 1 MB (Residence::in_core);
// use Residence::automatic or out_of_core"
```

`fe::MemoryOptions` has four members:

- `keep_free` is the fraction of the physical RAM that must stay available, 0.3 by default, in $[0, 1)$;
- `residence` is `fe::Residence::automatic` by default, which decides from the budget. `in_core` keeps the storage in RAM and throws `std::runtime_error` when it does not fit, and `out_of_core` puts it on disk whatever the budget;
- `folder` is the folder of the out-of-core files, the user's temporary folder (`std::filesystem::temp_directory_path()`) when it is empty;
- `budget`, when it is positive, replaces the budget read from the RAM, to give a program a share of the machine or to try the out-of-core paths with small matrices.

`fe::memory_status()` returns the physical and the available RAM in bytes, on Windows, Linux and macOS.

An out-of-core matrix is one file, named `fe-scratch-<process>-<number>-<random>.bin`, which holds the matrix in column-major order. The file is removed with its matrix. A program that is killed leaves its files in the folder, and their names say which they are.

The builds and the products work on panels of full columns, which are one contiguous read each. Before it creates a file, a build checks that the disk can hold it, and throws `std::runtime_error` otherwise.
