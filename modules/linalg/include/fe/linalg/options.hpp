#pragma once
/// \file
/// Options of the builds of the matrix formats: the threads, the pieces, the memory, and every criterion of the
/// H-matrices (clustering, admissibility, low-rank blocks).

#include <cstdint>
#include <functional>

#include "fe/linalg/generator.hpp"
#include "fe/linalg/memory.hpp"

namespace fe {

/// How a cluster of indices is split in two.
enum class Splitting : std::uint8_t {
  box,        ///< across the longest side of the bounding box of its points, at the middle
  principal,  ///< across the principal axis of its points, at their mean
  median,     ///< across the principal axis, in two halves of the same size
};

struct ClusterOptions {
  int leaf_size = 64;  ///< clusters of at most leaf_size indices are not split
  Splitting splitting = Splitting::box;
  /// A rule of the user, replacing `splitting`: it reorders the indices of a cluster (their positions in the points
  /// given to the tree) so that those of the first son come first, and returns their number, or 0 to keep the cluster
  /// as a leaf.
  std::function<Index(Eigen::Ref<IndexVector> indices)> split;
};

/// How the low-rank blocks are built.
enum class LowRank : std::uint8_t {
  aca,       ///< adaptive cross approximation with partial pivoting: the next row is where the last column is largest
  aca_plus,  ///< ACA+: the pivots come from a reference row and a reference column too, for blocks with zero rows
  svd,  ///< the dense block and a truncated SVD: exact to the tolerance, at a quadratic cost (checks, small blocks)
};

/// The criteria of the hierarchical format.
struct HOptions {
  /// Relative accuracy of each block in the Frobenius norm, in [0, 1): the stopping criterion of ACA, and the
  /// truncation of the recompression and of the H-arithmetic.
  double tolerance = 1e-4;
  LowRank method = LowRank::aca_plus;
  int max_rank = 0;        ///< largest rank of the blocks; 0: no limit. A block that reaches it gives a warning
  bool recompress = true;  ///< QR and SVD after ACA, to the tolerance
  /// Standard admissibility: the block of two clusters is low rank when min(diam I, diam J) <= eta dist(I, J), with the
  /// diameters and the distance of their boxes. A larger eta makes fewer, larger blocks of a higher rank.
  double eta = 2;
  /// A criterion of the user, replacing eta: true when the block between clusters with these boxes is low rank.
  std::function<bool(const Box& rows, const Box& cols)> admissible;
  /// Tolerance given to MatrixGenerator::negligible; 0: `tolerance`.
  double negligible = 0;
  /// The matrix of the generator is symmetric, A = A^T without conjugation: the build asks for the blocks on one side of
  /// the diagonal only, and stores their transposes on the other side. The rows and the columns must have the same
  /// clusters. The caller is trusted: nothing checks the entries. The sums and the products do not read this option.
  bool symmetric = false;
};

/// Options of a build (memory.hpp).
struct MatrixOptions {
  /// Threads that share the work: 1 by default, 0 for every hardware thread.
  int threads = 1;
  /// Rows and columns of the pieces of a dense build: the width of the panels of the decompositions and of the
  /// out-of-core products, and the size of the blocks built at once out of core. A panel of a dense matrix of n rows, n
  /// x tile entries, must fit in the budget twice for an out-of-core decomposition.
  Index tile = 2048;
  MemoryOptions memory;
  HOptions hierarchical;    ///< for the H-matrices
  ClusterOptions clusters;  ///< for the cluster trees that module bem builds
};

}  // namespace fe
