// Tests of the files of module linalg for the four scalars: dense matrices and decompositions saved and read back in
// RAM and on disk, file_info telling what a file holds, and the errors for a file of another kind, of another scalar,
// of another program, and for a missing file.

#include <gtest/gtest.h>

#include <fstream>
#include <stdexcept>

#include "linalg_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgFiles : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgFiles, test::AllScalars);

/// Another scalar of the same family, to read a file with the wrong type.
template <class S>
using OtherScalar = std::conditional_t<std::is_same_v<S, double>, float, double>;

TYPED_TEST(LinalgFiles, DenseMatrices) {
  using S = TypeParam;
  test::ScratchFolder folder("files_dense");
  const std::filesystem::path file = folder.path() / "a.fe";
  const Matrix<S> m = test::random_matrix<S>(37, 23, 1);
  for (const bool disk : {false, true}) {
    DenseMatrix<S> a(37, 23, disk ? test::on_disk(folder.path()) : MemoryOptions{});
    a.add(0, 0, m);
    a.save(file);
    const FileInfo info = file_info(file);
    EXPECT_EQ(info.kind, StoredKind::dense);
    EXPECT_EQ(info.scalar, detail::scalar_kind<S>());
    EXPECT_EQ(info.rows, 37);
    EXPECT_EQ(info.cols, 23);
    EXPECT_EQ(info.version, 1);
    for (const bool to_disk : {false, true}) {
      const DenseMatrix<S> b = DenseMatrix<S>::load(file, to_disk ? test::on_disk(folder.path()) : MemoryOptions{});
      EXPECT_EQ(b.in_core(), !to_disk);
      EXPECT_TRUE(test::same_bits<S>(test::entries(b), m));
    }
  }
}

TYPED_TEST(LinalgFiles, Decompositions) {
  using S = TypeParam;
  test::ScratchFolder folder("files_decomposition");
  const std::filesystem::path file = folder.path() / "d.fe";
  const Index n = 45;
  const Matrix<S> b = test::random_matrix<S>(n, 2, 2);
  for (const Factorization kind : {Factorization::lu, Factorization::cholesky, Factorization::ldlt}) {
    const Matrix<S> a = kind == Factorization::lu         ? test::general_matrix<S>(n, 3)
                        : kind == Factorization::cholesky ? test::hermitian_matrix<S>(n, 3)
                                                          : test::symmetric_matrix<S>(n, 3);
    MatrixOptions options;
    options.tile = 10;
    for (const bool disk : {false, true}) {
      DenseMatrix<S> A(n, n, disk ? test::on_disk(folder.path()) : MemoryOptions{});
      A.add(0, 0, a);
      const Decomposition<S> d(std::move(A), kind, options);
      Matrix<S> expected = b;
      d.solve(expected);
      d.save(file);
      const FileInfo info = file_info(file);
      EXPECT_EQ(info.kind, StoredKind::decomposition);
      EXPECT_EQ(info.factorization, kind);
      EXPECT_EQ(info.rows, n);
      // Read back in RAM, on disk with every panel resident, and on disk with none: the same solutions.
      MemoryOptions none = test::on_disk(folder.path());
      none.budget = 2 * detail::storage_bytes(n, 10, sizeof(S));
      for (const MemoryOptions& memory : {MemoryOptions{}, test::on_disk(folder.path()), none}) {
        const Decomposition<S> e = Decomposition<S>::load(file, memory);
        EXPECT_EQ(e.kind(), kind);
        EXPECT_EQ(e.size(), n);
        Matrix<S> x = b;
        e.solve(x);
        EXPECT_TRUE(test::same_bits<S>(x, expected));
      }
    }
  }
  std::filesystem::remove(file);
  EXPECT_EQ(folder.files(), 0);
}

TYPED_TEST(LinalgFiles, Errors) {
  using S = TypeParam;
  test::ScratchFolder folder("files_errors");
  const std::filesystem::path file = folder.path() / "a.fe";
  DenseMatrix<S>(test::random_matrix<S>(4, 4, 4)).save(file);
  EXPECT_THROW(Decomposition<S>::load(file), std::invalid_argument);           // another kind
  EXPECT_THROW(DenseMatrix<OtherScalar<S>>::load(file), std::invalid_argument);  // another scalar
  const std::filesystem::path other = folder.path() / "other.txt";
  std::ofstream(other) << "not a file of the matrix formats";
  EXPECT_THROW(file_info(other), std::invalid_argument);
  EXPECT_THROW(DenseMatrix<S>::load(other), std::invalid_argument);
  EXPECT_THROW(file_info(folder.path() / "missing.fe"), std::runtime_error);
  // A file cut short.
  const std::filesystem::path cut = folder.path() / "cut.fe";
  std::filesystem::copy_file(file, cut);
  std::filesystem::resize_file(cut, std::filesystem::file_size(cut) - 8);
  EXPECT_THROW(DenseMatrix<S>::load(cut), std::runtime_error);
}

}  // namespace
}  // namespace fe
