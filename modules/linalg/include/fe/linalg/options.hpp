#pragma once
/// \file
/// Options of the builds of the matrix formats.

#include "fe/linalg/memory.hpp"

namespace fe {

/// Options of a build (memory.hpp).
struct MatrixOptions {
  /// Threads that share the work: 1 by default, 0 for every hardware thread.
  int threads = 1;
  /// Rows and columns of the pieces of a build: the width of the panels of the decompositions and of the out-of-core
  /// products, and the size of the blocks built at once out of core. A panel of a dense matrix of n rows, n x tile
  /// entries, must fit in the budget twice for an out-of-core decomposition.
  Index tile = 2048;
  MemoryOptions memory;
};

}  // namespace fe
