// Every snippet of the pages docs/linalg/ on module linalg, compiled and run; the printed values
// are those quoted in the guide, and each result is also checked, so that the ctest run fails if one changes. Built as
// the target fe_user_guide_linalg_examples (options FE_BUILD_EXAMPLES and FE_ENABLE_LINALG) and run by ctest as
// UserGuideLinalgExamples. The program includes module linalg alone, as a program that uses it without the rest of the
// framework would. When a snippet of the guide changes, change it here too.
#include <fe/linalg/linalg.hpp>

#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using std::cout;

namespace {

/// Throws if a result quoted in the guide is wrong, so that the ctest run fails.
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("user guide example failed: " + what);
}

/// A value printed with 6 significant digits.
std::string text(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof buffer, "%.6g", value);
  return buffer;
}

/// A folder of the examples for the out-of-core files, emptied at the start.
std::filesystem::path scratch_folder() {
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / "fe_user_guide_linalg";
  std::filesystem::remove_all(folder);
  std::filesystem::create_directories(folder);
  return folder;
}

/// The number of files in a folder.
int files_in(const std::filesystem::path& folder) {
  int count = 0;
  for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(folder)) ++count;
  return count;
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/linalg/memory.md: memory and out-of-core storage
// ---------------------------------------------------------------------------------------------------------------------

void memory(const std::filesystem::path& folder) {
  cout << "--- 39.2 memory and out-of-core storage\n";
  const fe::MemoryStatus status = fe::memory_status();  // the RAM of the machine, in bytes
  check(status.total > 0 && status.available <= status.total, "memory_status");

  fe::MemoryOptions memory;
  memory.budget = 1000000;  // a build may use 1 MB here, instead of 70 % of the available RAM
  memory.folder = folder;   // where the out-of-core files go (the user's temporary folder by default)
  const fe::DenseMatrix<double> small(300, 300, memory);  // 720 kB: in RAM
  const fe::DenseMatrix<double> large(500, 500, memory);  // 2 MB: on disk, in a file of the folder
  cout << "small in core: " << small.in_core() << ", large in core: " << large.in_core()
       << ", files in the folder: " << files_in(folder) << "\n";
  check(small.in_core() && !large.in_core() && files_in(folder) == 1, "residence");

  memory.residence = fe::Residence::in_core;  // refuse rather than go to disk
  try {
    const fe::DenseMatrix<double> refused(500, 500, memory);
  } catch (const std::runtime_error& e) {
    cout << e.what() << "\n";
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/linalg/dense-matrices.md: dense matrices and matrices defined by their entries
// ---------------------------------------------------------------------------------------------------------------------

void dense(const std::filesystem::path& folder) {
  cout << "--- 39.3 dense matrices and matrices defined by their entries\n";
  // The matrix A_ij = exp(-|i - j| / 100) of size 1000, defined by its entries: the builds ask for blocks of them.
  const auto A = fe::generator<double>(1000, 1000, [](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<double> out) {
    for (Eigen::Index j = 0; j < cols.size(); ++j)
      for (Eigen::Index i = 0; i < rows.size(); ++i)
        out(i, j) = std::exp(-std::abs(static_cast<double>(rows[i] - cols[j])) / 100);
  });

  fe::MatrixOptions options;
  options.threads = 0;  // every hardware thread
  const fe::DenseMatrix<double> in_ram(A, options);
  options.memory.residence = fe::Residence::out_of_core;  // on disk, whatever the budget
  options.memory.folder = folder;
  options.tile = 256;  // built by blocks of 256 x 256, each computed in RAM and then written
  const fe::DenseMatrix<double> on_disk(A, options);

  // The same functions work in both cases: blocks, products, copies and sums.
  fe::Matrix<double> block(2, 3);
  on_disk.read(10, 20, block);  // rows 10 and 11, columns 20 to 22
  const fe::Vector<double> ones = fe::Vector<double>::Ones(1000);
  fe::Vector<double> y(1000), z(1000);
  in_ram.multiply(1.0, ones, 0.0, y, 0);  // y = A 1, on every hardware thread
  on_disk.multiply(1.0, ones, 0.0, z, 0);
  cout << "A(10, 20) = " << text(block(0, 0)) << ", (A 1)_0 = " << text(y(0)) << ", (A 1)_500 = " << text(y(500))
       << ", the products agree within " << text((y - z).cwiseAbs().maxCoeff()) << "\n";
  check(std::abs(block(0, 0) - std::exp(-0.1)) < 1e-15 && std::abs(y(0) - (1 - std::exp(-10.0)) / (1 - std::exp(-0.01))) < 1e-10 &&
            (y - z).cwiseAbs().maxCoeff() < 1e-12,
        "blocks and products");

  fe::DenseMatrix<double> twice = on_disk.copy();  // an explicit copy, in RAM here (the default budget)
  fe::add(1.0, in_ram, twice);                     // twice += 1.0 in_ram
  fe::Matrix<double> corner(1, 1);
  twice.read(0, 0, corner);
  cout << "the copy is in core: " << twice.in_core() << ", 2 A(0, 0) = " << text(corner(0, 0)) << "\n";
  check(twice.in_core() && corner(0, 0) == 2, "copies and sums");

  // An Eigen matrix becomes a DenseMatrix without copy, and matrix() gives it back while it is in RAM.
  fe::Matrix<double> m = fe::Matrix<double>::Identity(3, 3);
  const double* data = m.data();
  const fe::DenseMatrix<double> adopted(std::move(m));
  check(adopted.matrix().data() == data, "adoption");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/linalg/decompositions.md: decompositions, files and GMRES
// ---------------------------------------------------------------------------------------------------------------------

/// The matrix A_ij = exp(-|i - j| / 100) of docs/linalg/dense-matrices.md, symmetric positive definite.
fe::Matrix<double> exponential(fe::Index n) {
  fe::Matrix<double> a(n, n);
  for (fe::Index j = 0; j < n; ++j)
    for (fe::Index i = 0; i < n; ++i) a(i, j) = std::exp(-std::abs(static_cast<double>(i - j)) / 100);
  return a;
}

void decompositions(const std::filesystem::path& folder) {
  cout << "--- 39.4 decompositions\n";
  using C = std::complex<double>;
  const fe::Index n = 1000;
  const fe::Matrix<double> a = exponential(n);
  // Two right sides, whose solutions are known: x = 1 and x = (0, 1, 2, ...).
  fe::Matrix<double> x_exact(n, 2);
  x_exact.col(0).setOnes();
  x_exact.col(1) = fe::Vector<double>::LinSpaced(n, 0, static_cast<double>(n - 1));
  const fe::Matrix<double> b = a * x_exact;

  fe::MatrixOptions options;
  options.threads = 0;
  options.tile = 256;  // panels of 256 columns
  fe::Decomposition<double> cholesky(fe::DenseMatrix<double>(fe::Matrix<double>(a)), fe::Factorization::cholesky,
                                     options);  // the matrix is moved in, and becomes the factors
  fe::Matrix<double> x = b;
  cholesky.solve(x, 0);  // both columns at once
  const double error = (x - x_exact).cwiseAbs().maxCoeff() / x_exact.cwiseAbs().maxCoeff();
  cout << "Cholesky: relative error " << (error < 1e-10 ? "below 1e-10" : text(error)) << "\n";
  check(error < 1e-10, "Cholesky");

  // LU and LDL^T: a non-symmetric matrix and a complex symmetric one (C^T = C, not Hermitian).
  fe::Matrix<double> general = a;
  general.triangularView<Eigen::StrictlyUpper>() *= 0.5;
  fe::Matrix<C> symmetric(n, n);
  for (fe::Index j = 0; j < n; ++j)
    for (fe::Index i = 0; i < n; ++i)
      symmetric(i, j) = a(i, j) * std::polar(1.0, 0.1 * std::abs(static_cast<double>(i - j))) + (i == j ? 2.0 : 0.0);
  const fe::Decomposition<double> lu(fe::DenseMatrix<double>(fe::Matrix<double>(general)), fe::Factorization::lu,
                                     options);
  const fe::Decomposition<C> ldlt(fe::DenseMatrix<C>(fe::Matrix<C>(symmetric)), fe::Factorization::ldlt, options);
  fe::Matrix<double> y = general * x_exact;
  lu.solve(y);
  fe::Matrix<C> z = symmetric * x_exact.cast<C>();
  ldlt.solve(z);
  const double error_lu = (y - x_exact).cwiseAbs().maxCoeff() / x_exact.cwiseAbs().maxCoeff();
  const double error_ldlt = (z - x_exact.cast<C>()).cwiseAbs().maxCoeff() / x_exact.cwiseAbs().maxCoeff();
  cout << "LU and LDL^T: relative errors below 1e-10: " << (error_lu < 1e-10 && error_ldlt < 1e-10) << "\n";
  check(error_lu < 1e-10 && error_ldlt < 1e-10, "LU and LDL^T");

  // On disk: the same algorithm on panels read from the file and written back, with the same bits.
  fe::MemoryOptions disk;
  disk.residence = fe::Residence::out_of_core;
  disk.folder = folder;
  fe::DenseMatrix<double> on_disk(n, n, disk);  // disk: MemoryOptions with Residence::out_of_core
  on_disk.add(0, 0, a);
  options.memory.budget = 4 * n * 256 * sizeof(double);  // two working panels and two in RAM out of four
  const fe::Decomposition<double> from_disk(std::move(on_disk), fe::Factorization::cholesky, options);
  fe::Matrix<double> w = b;
  from_disk.solve(w, 0);
  cout << "on disk, the same bits as in RAM: " << (w == x) << "\n";
  check(w == x, "out of core");

  // Files: everything that rebuilds the decomposition, read back by a program that does not know what it holds.
  const std::filesystem::path file = folder / "cholesky.fe";
  from_disk.save(file);
  const fe::FileInfo info = fe::file_info(file);
  cout << "the file holds a decomposition: " << (info.kind == fe::StoredKind::decomposition)
       << ", of doubles: " << (info.scalar == fe::ScalarKind::float64) << ", " << info.rows << " x " << info.cols
       << ", Cholesky: " << (info.factorization == fe::Factorization::cholesky) << "\n";
  const fe::Decomposition<double> loaded = fe::Decomposition<double>::load(file);
  fe::Matrix<double> v = b;
  loaded.solve(v);
  check(info.kind == fe::StoredKind::decomposition && info.rows == n && v == x, "files");
}

void iterative(const std::filesystem::path&) {
  cout << "--- 39.4 GMRES\n";
  using C = std::complex<double>;
  // A Helmholtz matrix between 800 points of a circle of radius 1: A_ij = exp(i k r) / (4 pi r), A_ii = 1, k = 10.
  const fe::Index n = 800;
  const double k = 10, pi = 3.14159265358979323846;
  const auto entry = [&](fe::Index i, fe::Index j) -> C {
    if (i == j) return 1.0;
    const double r = 2 * std::sin(pi * std::abs(static_cast<double>(i - j)) / static_cast<double>(n));
    return std::exp(C(0, k * r)) / (4 * pi * r);
  };
  const auto A = fe::generator<C>(n, n, [&](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<C> out) {
    for (Eigen::Index j = 0; j < cols.size(); ++j)
      for (Eigen::Index i = 0; i < rows.size(); ++i) out(i, j) = entry(rows[i], cols[j]);
  });
  const fe::DenseMatrix<C> matrix(A);
  fe::Matrix<C> b(n, 3);  // three right sides: plane waves exp(i k x . d) from three directions d
  for (fe::Index c = 0; c < 3; ++c)
    for (fe::Index i = 0; i < n; ++i)
      b(i, c) = std::exp(C(0, k * std::cos(2 * pi * static_cast<double>(i) / static_cast<double>(n) - c * pi / 3)));

  fe::GmresOptions gmres_options;
  gmres_options.tolerance = 1e-10;
  fe::Matrix<C> x = fe::Matrix<C>::Zero(n, 3);
  const std::vector<fe::GmresResult> plain = fe::gmres(matrix, b, x, nullptr, gmres_options);

  // Preconditioned by the decomposition of an approximation: the matrix with every entry perturbed by about 0.1 %, as
  // a decomposition at a coarse tolerance would be (an H-LU at 1e-3, docs/linalg/h-matrix-decompositions.md).
  fe::Matrix<C> approximation(n, n);
  for (fe::Index j = 0; j < n; ++j)
    for (fe::Index i = 0; i < n; ++i)
      approximation(i, j) = entry(i, j) * (1.0 + 1e-3 * std::sin(static_cast<double>(7 * (i + j) + 3 * i * j)));
  const fe::Decomposition<C> M(fe::DenseMatrix<C>(std::move(approximation)), fe::Factorization::ldlt);
  fe::Matrix<C> y = fe::Matrix<C>::Zero(n, 3);
  const std::vector<fe::GmresResult> preconditioned = fe::gmres(matrix, b, y, &M, gmres_options);
  cout << "iterations without preconditioner: " << plain[0].iterations << ", with it: " << preconditioned[0].iterations
       << ", converged: " << (plain[0].converged && preconditioned[2].converged) << ", residual "
       << (preconditioned[0].residual <= 1e-10 ? "below 1e-10" : text(preconditioned[0].residual)) << "\n";
  check(plain[0].converged && preconditioned[0].converged && preconditioned[0].iterations < plain[0].iterations &&
            preconditioned[0].residual <= 1e-10,
        "GMRES");
}

// ---------------------------------------------------------------------------------------------------------------------
// docs/linalg/block-matrices.md: block matrices
// ---------------------------------------------------------------------------------------------------------------------

/// The coupling block of docs/linalg/block-matrices.md, defined by the user: 0.01 cos(i + j).
class Coupling final : public fe::MatrixGenerator<double> {
 public:
  fe::Index rows() const override { return 600; }
  fe::Index cols() const override { return 200; }
  void entries(fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<double> out) const override {
    for (Eigen::Index j = 0; j < cols.size(); ++j)
      for (Eigen::Index i = 0; i < rows.size(); ++i) out(i, j) = 0.01 * std::cos(static_cast<double>(rows[i] + cols[j]));
  }
};

void blocks(const std::filesystem::path& folder) {
  cout << "--- 39.5 block matrices\n";
  // Two unknowns, u (600 rows) and p (200 rows): [A_uu A_up; 0 A_pp], each block in its own format.
  const auto kernel = [](fe::Index n, double length) {
    fe::Matrix<double> m(n, n);
    for (fe::Index j = 0; j < n; ++j)
      for (fe::Index i = 0; i < n; ++i) m(i, j) = std::exp(-std::abs(static_cast<double>(i - j)) / length);
    return m;
  };
  fe::BlockMatrix<double> K({600, 200}, {600, 200});            // row blocks and column blocks
  K.put(0, 0, fe::DenseMatrix<double>(kernel(600, 50)));          // dense, in RAM
  K.put(0, 1, std::make_shared<Coupling>());                      // defined by the user, kept as it is
  fe::MemoryOptions disk;
  disk.residence = fe::Residence::out_of_core;
  disk.folder = folder;
  fe::DenseMatrix<double> pp(200, 200, disk);                     // dense, on disk
  pp.add(0, 0, kernel(200, 10));
  K.put(1, 1, std::move(pp));                                     // block (1, 0) stays zero
  cout << "formats: " << (K.format(0, 1) == fe::Format::user) << " " << (K.format(1, 0) == fe::Format::zero)
       << ", block (1, 1) in core: " << K.dense(1, 1).in_core() << "\n";

  const fe::Vector<double> ones = fe::Vector<double>::Ones(800);
  fe::Vector<double> b(800);
  K.multiply(1.0, ones, 0.0, b);  // b = K 1: the solution of K x = b is x = 1
  fe::MatrixOptions options;
  options.threads = 0;
  const fe::Decomposition<double> lu(std::move(K), fe::Factorization::lu, options);  // the blocks become the factors
  fe::Vector<double> x = b;
  lu.solve(x);
  const double error = (x - ones).cwiseAbs().maxCoeff();
  cout << "block LU: error below 1e-10: " << (error < 1e-10) << "\n";
  check(error < 1e-10, "block LU");
}

void hierarchical(const std::filesystem::path& folder) {
  cout << "--- 39.6 H-matrices\n";
  using C = std::complex<double>;
  // The matrix A_ij = exp(i k r_ij) / r_ij between n points of the unit sphere, with A_ii = n / 2.
  const fe::Index n = 4000;
  const double k = 5;
  Eigen::Matrix3Xd x(3, n);
  for (fe::Index i = 0; i < n; ++i) {
    const double z = 1 - (2.0 * double(i) + 1) / double(n), r = std::sqrt(1 - z * z), angle = 2.4 * double(i);
    x.col(i) << r * std::cos(angle), r * std::sin(angle), z;
  }
  const auto A = fe::generator<C>(n, n, [&](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<C> out) {
    for (Eigen::Index j = 0; j < cols.size(); ++j)
      for (Eigen::Index i = 0; i < rows.size(); ++i) {
        const double r = (x.col(rows[i]) - x.col(cols[j])).norm();
        out(i, j) = r == 0 ? C(0.5 * double(n)) : std::polar(1 / r, k * r);
      }
  });
  fe::MatrixOptions options;
  options.threads = 0;
  options.hierarchical.tolerance = 1e-5;  // relative accuracy of each block
  options.clusters.leaf_size = 32;
  const auto tree = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
  fe::HMatrix<C> H(tree, tree, A, options);
  cout << "the H-matrix takes " << std::lround(100 * H.compression()) << " % of the dense matrix\n";
  check(H.compression() < 0.35, "compression");

  // A product, against the entries themselves.
  const fe::Matrix<C> X = fe::Matrix<C>::Ones(n, 1);
  fe::Matrix<C> Y(n, 1), exact = fe::Matrix<C>::Zero(n, 1);
  H.multiply(1, X, 0, Y, options.threads);
  A.apply(1, X, exact);
  const double product = (Y - exact).norm() / exact.norm();
  cout << "product: error below 1e-5: " << (product < 1e-5) << "\n";
  check(product < 1e-5, "product of an H-matrix");

  // H-arithmetic: S = H - H H / n.
  fe::HMatrix<C> HH;  // empty: it gets the trees of the factors
  fe::multiply(1.0 / double(n), H, H, 0.0, HH, options);
  fe::HMatrix<C> S = H.copy();
  fe::add(-1.0, HH, S, options);
  fe::Matrix<C> SX(n, 1), HY(n, 1);
  S.multiply(1, X, 0, SX, options.threads);
  H.multiply(1, Y, 0, HY, options.threads);
  const double arithmetic = (SX - (Y - HY / double(n))).norm() / SX.norm();
  cout << "H - H H / n: error below 1e-4: " << (arithmetic < 1e-4) << "\n";
  check(arithmetic < 1e-4, "H-arithmetic");

  // GMRES on the H-matrix: the solution of A x = A 1 is 1.
  fe::Matrix<C> solution = fe::Matrix<C>::Zero(n, 1);
  fe::GmresOptions iterations;
  iterations.tolerance = 1e-8;
  iterations.threads = 0;
  const auto result = fe::gmres(H, exact, solution, nullptr, iterations);
  const double error = (solution - X).norm() / X.norm();
  cout << "GMRES converged: " << result[0].converged << ", error below 1e-4: " << (error < 1e-4) << "\n";
  check(result[0].converged && error < 1e-4, "GMRES on an H-matrix");

  // A file holds the trees and the blocks. On disk, the same matrix works in the same way.
  H.save(folder / "sphere.fe");
  fe::MemoryOptions disk;
  disk.residence = fe::Residence::out_of_core;
  disk.folder = folder;
  const fe::HMatrix<C> again = fe::HMatrix<C>::load(folder / "sphere.fe", disk);
  fe::Matrix<C> Z(n, 1);
  again.multiply(1, X, 0, Z, options.threads);
  cout << "read back on disk: in core " << again.in_core() << ", the same product: " << ((Z - Y).norm() < 1e-12 * Y.norm())
       << "\n";
  check(!again.in_core() && (Z - Y).norm() < 1e-12 * Y.norm(), "H-matrix on disk");

  // The dense blocks of H, those between close clusters, as a sparse matrix.
  const Eigen::SparseMatrix<C> close = fe::dense_leaves(H, options.threads);
  cout << "dense leaves: " << std::lround(100.0 * double(close.nonZeros()) / double(n * n)) << " % of the entries\n";
  check(close.coeff(0, 0) == C(0.5 * double(n)) && close.nonZeros() < n * n / 4, "dense leaves");

  cout << "--- 39.7 decompositions of H-matrices\n";
  // The H-LU of a copy of H, at the tolerance of H itself, 1e-5: a direct solver.
  const fe::Decomposition<C> lu(H.copy(), fe::Factorization::lu, options);
  solution = exact;  // A 1, whose solution is 1
  lu.solve(solution, options.threads);
  const double direct = (solution - X).norm() / X.norm();
  cout << "H-LU at 1e-5: error below 1e-5: " << (direct < 1e-5) << "\n";
  check(direct < 1e-5, "H-LU");

  // This matrix is complex symmetric: the H-LDL^T is faster than the H-LU. At a coarse tolerance, it preconditions
  // GMRES.
  fe::MatrixOptions coarse = options;
  coarse.hierarchical.tolerance = 1e-2;
  const fe::Decomposition<C> M(H.copy(), fe::Factorization::ldlt, coarse);
  solution.setZero();
  const auto preconditioned = fe::gmres(H, exact, solution, &M, iterations);
  cout << "GMRES to 1e-8: " << result[0].iterations << " iterations alone, " << preconditioned[0].iterations
       << " with the H-LDL^T at 1e-2\n";
  check(preconditioned[0].converged && 2 * preconditioned[0].iterations <= result[0].iterations, "preconditioner");

  // 20 more unknowns coupled to those of the surface: [H B^T; B D], with dense blocks beside the H-matrix.
  fe::Matrix<C> B = fe::Matrix<C>::Random(20, n), D = double(n) * fe::Matrix<C>::Identity(20, 20);
  fe::BlockMatrix<C> K({n, 20}, {n, 20});
  K.put(0, 0, std::move(H));
  K.put(0, 1, fe::DenseMatrix<C>(B.transpose()));
  K.put(1, 0, fe::DenseMatrix<C>(std::move(B)));
  K.put(1, 1, fe::DenseMatrix<C>(std::move(D)));
  const fe::Matrix<C> ones = fe::Matrix<C>::Ones(n + 20, 1);
  fe::Matrix<C> b(n + 20, 1);
  K.multiply(1, ones, 0, b, options.threads);
  const fe::Decomposition<C> blocks(std::move(K), fe::Factorization::ldlt, options);  // one H-matrix for all the blocks
  blocks.solve(b, options.threads);
  const double coupled = (b - ones).norm() / ones.norm();
  cout << "block matrix: error below 1e-5: " << (coupled < 1e-5) << "\n";
  check(coupled < 1e-5, "decomposition of a block matrix with an H-matrix");
}

void sparse_blocks() {
  cout << "--- 39.7 sparse blocks\n";
  // The Laplacian on a grid of 20 x 20 x 20 points of step 1, by differences, and a dense kernel between the points of
  // its side z = 0, coupled to the grid.
  const int n = 20, points = n * n * n, side = n * n;
  Eigen::Matrix3Xd x(3, points);
  for (int i = 0; i < points; ++i) x.col(i) << i % n, (i / n) % n, i / (n * n);
  std::vector<Eigen::Triplet<double>> neighbours, coupling;
  for (int i = 0; i < points; ++i) {
    neighbours.emplace_back(i, i, 6.0);
    int step = 1;
    for (int axis = 0; axis < 3; ++axis, step *= n)
      if (x(axis, i) > 0) neighbours.emplace_back(i, i - step, -1.0), neighbours.emplace_back(i - step, i, -1.0);
  }
  for (int i = 0; i < side; ++i) coupling.emplace_back(i, i, 1.0);
  Eigen::SparseMatrix<double> L(points, points), B(side, points);
  L.setFromTriplets(neighbours.begin(), neighbours.end());
  B.setFromTriplets(coupling.begin(), coupling.end());
  const auto kernel = fe::generator<double>(side, side, [&](fe::IndexList rows, fe::IndexList cols, fe::MatrixOut<double> out) {
    for (Eigen::Index j = 0; j < cols.size(); ++j)
      for (Eigen::Index i = 0; i < rows.size(); ++i)
        out(i, j) = -1 / (0.1 + (x.col(rows[i]) - x.col(cols[j])).norm());
  });
  fe::MatrixOptions options;
  options.threads = 0;
  const auto grid = std::make_shared<const fe::ClusterTree<double>>(x, options.clusters);
  const auto square = std::make_shared<const fe::ClusterTree<double>>(x.leftCols(side), options.clusters);

  fe::BlockMatrix<double> K({points, side}, {points, side});
  K.put(0, 0, std::move(L));                                            // sparse, by move
  K.put(0, 1, Eigen::SparseMatrix<double>(B.transpose()));
  K.put(1, 0, std::move(B));
  K.put(1, 1, fe::HMatrix<double>(square, square, kernel, options));  // brings the clusters of the second unknowns
  K.set_clusters(0, grid);                                              // those of the first ones, for the decomposition
  const fe::Matrix<double> ones = fe::Matrix<double>::Ones(points + side, 1);
  fe::Matrix<double> b(points + side, 1), y = fe::Matrix<double>::Zero(points + side, 1);
  K.multiply(1, ones, 0, b, options.threads);  // the sparse blocks as they are
  fe::MatrixOptions coarse = options;
  coarse.hierarchical.tolerance = 1e-2;
  const fe::Decomposition<double> M(K.copy(), fe::Factorization::ldlt, coarse);
  fe::GmresOptions iterations;
  iterations.threads = 0;
  const auto alone = fe::gmres(K, b, y, nullptr, iterations);
  y.setZero();
  const auto result = fe::gmres(K, b, y, &M, iterations);
  const double error = (y - ones).norm() / ones.norm();
  cout << "GMRES to 1e-8: " << alone[0].iterations << " iterations alone, " << result[0].iterations
       << " with the H-LDL^T at 1e-2; error below 1e-6: " << (error < 1e-6) << "\n";
  check(result[0].converged && error < 1e-6 && 4 * result[0].iterations <= alone[0].iterations, "sparse blocks");
}

}  // namespace

int main() {
  cout << std::boolalpha;
  try {
    const std::filesystem::path folder = scratch_folder();
    memory(folder);
    dense(folder);
    decompositions(folder);
    iterative(folder);
    blocks(folder);
    hierarchical(folder);
    sparse_blocks();
    std::filesystem::remove_all(folder);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  return 0;
}
