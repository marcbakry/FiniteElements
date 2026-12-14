// Tests of BlockMatrix for the four scalars: the structure, the blocks of each format (zero, dense in RAM and on disk,
// user), the products against one dense matrix, the copies, the sums, the files, and the errors.

#include <gtest/gtest.h>

#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "block_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgBlock : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgBlock, test::AllScalars);

using test::Kind;

TYPED_TEST(LinalgBlock, Structure) {
  using S = TypeParam;
  BlockMatrix<S> a({3, 0, 5}, {2, 4});
  EXPECT_EQ(a.block_rows(), 3);
  EXPECT_EQ(a.block_cols(), 2);
  EXPECT_EQ(a.rows(), 8);
  EXPECT_EQ(a.cols(), 6);
  EXPECT_EQ(a.row_offset(2), 3);
  EXPECT_EQ(a.row_size(1), 0);
  EXPECT_EQ(a.col_offset(1), 2);
  EXPECT_EQ(a.col_size(1), 4);
  EXPECT_EQ(a.format(2, 1), Format::zero);
  a.put(2, 1, DenseMatrix<S>(test::random_matrix<S>(5, 4, 1)));
  EXPECT_EQ(a.format(2, 1), Format::dense);
  EXPECT_EQ(a.dense(2, 1).rows(), 5);
  const auto g = std::make_shared<test::MatrixOf<S>>(test::random_matrix<S>(3, 2, 2));
  a.put(0, 0, g);
  EXPECT_EQ(a.format(0, 0), Format::user);
  a.put(2, 1, std::shared_ptr<const MatrixGenerator<S>>());  // a null pointer makes the block zero
  EXPECT_EQ(a.format(2, 1), Format::zero);
  // Errors.
  EXPECT_THROW(a.put(0, 1, DenseMatrix<S>(3, 3)), std::invalid_argument);
  EXPECT_THROW(a.put(3, 0, DenseMatrix<S>(1, 1)), std::invalid_argument);
  EXPECT_THROW(a.put(1, 1, std::make_shared<test::MatrixOf<S>>(Matrix<S>(1, 4))), std::invalid_argument);
  EXPECT_THROW(a.dense(0, 0), std::invalid_argument);
  EXPECT_THROW(a.row_offset(3), std::invalid_argument);
  EXPECT_THROW(a.col_size(-1), std::invalid_argument);
  EXPECT_THROW(BlockMatrix<S>({2, -1}, {1}), std::invalid_argument);
  const BlockMatrix<S> empty;
  EXPECT_EQ(empty.rows(), 0);
}

TYPED_TEST(LinalgBlock, Products) {
  using S = TypeParam;
  test::ScratchFolder folder("block_products");
  const std::vector<Index> rows = {40, 25, 60}, cols = {30, 50};
  const std::vector<Kind> kinds = {Kind::ram, Kind::disk, Kind::zero, Kind::user, Kind::disk, Kind::ram};
  Matrix<S> a = test::random_matrix<S>(125, 80, 3);
  const BlockMatrix<S> A = test::block_matrix<S>(a, rows, cols, kinds, folder.path());  // a gets its zero blocks
  const Matrix<S> X = test::random_matrix<S>(80, 4, 4), Y0 = test::random_matrix<S>(125, 4, 5);
  const S alpha(3), beta(-2);
  for (const int threads : {1, 0}) {
    Matrix<S> y = Y0;
    A.multiply(alpha, X, beta, y, threads);
    EXPECT_LE(test::relative_error<S>(y, Matrix<S>(alpha * a * X + beta * Y0)), test::eps<S>(1000));
  }
  Matrix<S> nan = Matrix<S>::Constant(125, 4, S(std::numeric_limits<test::RealOf<S>>::quiet_NaN()));
  A.multiply(S(1), X, S(0), nan);  // beta = 0: Y is not read
  EXPECT_LE(test::relative_error<S>(nan, Matrix<S>(a * X)), test::eps<S>(1000));
  Matrix<S> wrong(124, 4);
  EXPECT_THROW(A.multiply(S(1), X, S(0), wrong), std::invalid_argument);
}

TYPED_TEST(LinalgBlock, Copies) {
  using S = TypeParam;
  test::ScratchFolder folder("block_copies");
  const std::vector<Index> sizes = {20, 30};
  const std::vector<Kind> kinds = {Kind::ram, Kind::user, Kind::zero, Kind::disk};
  Matrix<S> a = test::random_matrix<S>(50, 50, 6);
  const BlockMatrix<S> A = test::block_matrix<S>(a, sizes, sizes, kinds, folder.path());
  MemoryOptions small;
  small.budget = 1000;  // the two dense blocks do not fit together: all the copies go on disk
  small.folder = folder.path();
  for (const MemoryOptions& memory : {MemoryOptions{}, small}) {
    const BlockMatrix<S> copy = A.copy(memory);
    EXPECT_EQ(copy.format(0, 1), Format::user);
    EXPECT_EQ(copy.format(1, 0), Format::zero);
    EXPECT_EQ(copy.dense(0, 0).in_core(), memory.budget == 0);
    EXPECT_EQ(copy.dense(1, 1).in_core(), memory.budget == 0);
    EXPECT_TRUE(test::same_bits<S>(test::entries(copy), a));
  }
}

TYPED_TEST(LinalgBlock, Sums) {
  using S = TypeParam;
  test::ScratchFolder folder("block_sums");
  const std::vector<Index> sizes = {15, 25};
  Matrix<S> a = test::random_matrix<S>(40, 40, 7), b = test::random_matrix<S>(40, 40, 8);
  BlockMatrix<S> A = test::block_matrix<S>(a, sizes, sizes, {Kind::ram, Kind::zero, Kind::disk, Kind::zero},
                                           folder.path());
  const BlockMatrix<S> B = test::block_matrix<S>(b, sizes, sizes, {Kind::disk, Kind::ram, Kind::zero, Kind::zero},
                                                 folder.path());
  add(-2, B, A);
  EXPECT_EQ(A.format(0, 1), Format::dense);  // a zero block of A that receives a dense block of B
  EXPECT_EQ(A.format(1, 1), Format::zero);
  EXPECT_LE(test::relative_error<S>(test::entries(A), Matrix<S>(a - S(2) * b)), test::eps<S>(100));
  // Errors: other blocks, and blocks of the user.
  const BlockMatrix<S> other({40}, {40});
  EXPECT_THROW(add(1, other, A), std::invalid_argument);
  BlockMatrix<S> user = test::block_matrix<S>(b, sizes, sizes, {Kind::user, Kind::zero, Kind::zero, Kind::zero},
                                              folder.path());
  EXPECT_THROW(add(1, user, A), std::invalid_argument);
  EXPECT_THROW(add(1, B, user), std::invalid_argument);
}

TYPED_TEST(LinalgBlock, Files) {
  using S = TypeParam;
  test::ScratchFolder folder("block_files");
  const std::filesystem::path file = folder.path() / "blocks.fe";
  const std::vector<Index> rows = {10, 0, 15}, cols = {12, 8};
  Matrix<S> a = test::random_matrix<S>(25, 20, 9);
  const BlockMatrix<S> A =
      test::block_matrix<S>(a, rows, cols, {Kind::ram, Kind::disk, Kind::zero, Kind::zero, Kind::zero, Kind::ram},
                            folder.path());
  A.save(file);
  const FileInfo info = file_info(file);
  EXPECT_EQ(info.kind, StoredKind::block);
  EXPECT_EQ(info.rows, 25);
  EXPECT_EQ(info.cols, 20);
  for (const bool disk : {false, true}) {
    const BlockMatrix<S> B = BlockMatrix<S>::load(file, disk ? test::on_disk(folder.path()) : MemoryOptions{});
    EXPECT_EQ(B.block_rows(), 3);
    EXPECT_EQ(B.row_size(1), 0);
    EXPECT_EQ(B.format(1, 0), Format::zero);
    EXPECT_EQ(B.dense(0, 0).in_core(), !disk);
    EXPECT_TRUE(test::same_bits<S>(test::entries(B), a));
  }
  const BlockMatrix<S> user =
      test::block_matrix<S>(a, rows, cols, {Kind::user, Kind::zero, Kind::zero, Kind::zero, Kind::zero, Kind::zero},
                            folder.path());
  EXPECT_THROW(user.save(folder.path() / "user.fe"), std::invalid_argument);
  EXPECT_FALSE(std::filesystem::exists(folder.path() / "user.fe"));  // nothing written
  EXPECT_THROW(DenseMatrix<S>::load(file), std::invalid_argument);    // another kind
}

}  // namespace
}  // namespace fe
