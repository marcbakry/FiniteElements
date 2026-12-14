// Tests of DenseMatrix for the four scalars, in RAM and on disk: the constructors, the generators and their default
// product, the blocks, the products, the copies and the sums, the independence of the number of threads, and the
// errors.

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "linalg_test_helpers.hpp"

namespace fe {
namespace {

template <class S>
class LinalgDense : public ::testing::Test {};
TYPED_TEST_SUITE(LinalgDense, test::AllScalars);

/// The generator of a known matrix: A(i, j) = sin(i + 2 j) (+ i cos(i - j) when complex), counting its calls.
template <class S>
class KnownMatrix final : public MatrixGenerator<S> {
 public:
  KnownMatrix(Index rows, Index cols) : rows_(rows), cols_(cols) {}
  Index rows() const override { return rows_; }
  Index cols() const override { return cols_; }
  void entries(IndexList rows, IndexList cols, MatrixOut<S> out) const override {
    ++calls;
    for (Index j = 0; j < cols.size(); ++j)
      for (Index i = 0; i < rows.size(); ++i) out(i, j) = value(rows[i], cols[j]);
  }
  static S value(Index i, Index j) {
    using R = test::RealOf<S>;
    const R re = static_cast<R>(std::sin(static_cast<double>(i + 2 * j)));
    if constexpr (test::is_complex<S>)
      return S(re, static_cast<R>(std::cos(static_cast<double>(i - j))));
    else
      return re;
  }
  Matrix<S> matrix() const {
    Matrix<S> m(rows_, cols_);
    for (Index j = 0; j < cols_; ++j)
      for (Index i = 0; i < rows_; ++i) m(i, j) = value(i, j);
    return m;
  }
  mutable std::atomic<int> calls{0};

 private:
  Index rows_, cols_;
};

TYPED_TEST(LinalgDense, Constructors) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_constructors");
  const DenseMatrix<S> empty;
  EXPECT_EQ(empty.rows(), 0);
  EXPECT_EQ(empty.cols(), 0);
  EXPECT_TRUE(empty.in_core());
  for (const bool disk : {false, true}) {
    const MemoryOptions memory = disk ? test::on_disk(folder.path()) : MemoryOptions{};
    const DenseMatrix<S> zeros(7, 5, memory);
    EXPECT_EQ(zeros.in_core(), !disk);
    EXPECT_TRUE(test::entries(zeros).isZero(0));
  }
  Matrix<S> m = test::random_matrix<S>(4, 6, 1);
  const Matrix<S> expected = m;
  const S* data = m.data();
  const DenseMatrix<S> adopted(std::move(m));
  EXPECT_EQ(adopted.matrix().data(), data);  // no copy
  EXPECT_TRUE(test::same_bits<S>(adopted.matrix(), expected));
}

TYPED_TEST(LinalgDense, FromGenerator) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_generator");
  const KnownMatrix<S> known(600, 530);  // several blocks of 256 in both directions
  const Matrix<S> reference = known.matrix();
  MatrixOptions options;
  options.threads = 4;
  const DenseMatrix<S> in_ram(known, options);
  EXPECT_TRUE(in_ram.in_core());
  EXPECT_TRUE(test::same_bits<S>(in_ram.matrix(), reference));
  EXPECT_EQ(known.calls.load(), 9);  // blocks of 256 x 256: 3 x 3 calls
  options.memory = test::on_disk(folder.path());
  options.tile = 100;  // built by blocks of 100 x 100 on disk
  const DenseMatrix<S> on_disk(known, options);
  EXPECT_FALSE(on_disk.in_core());
  EXPECT_TRUE(test::same_bits<S>(test::entries(on_disk), reference));
  // A generator from a callable.
  const auto g = generator<S>(3, 2, [](IndexList rows, IndexList cols, MatrixOut<S> out) {
    for (Index j = 0; j < cols.size(); ++j)
      for (Index i = 0; i < rows.size(); ++i) out(i, j) = S(static_cast<test::RealOf<S>>(10 * rows[i] + cols[j]));
  });
  Matrix<S> expected(3, 2);
  expected << S(0), S(1), S(10), S(11), S(20), S(21);
  EXPECT_TRUE(test::same_bits<S>(DenseMatrix<S>(g).matrix(), expected));
  EXPECT_THROW(generator<S>(-1, 2, [](IndexList, IndexList, MatrixOut<S>) {}), std::invalid_argument);
}

TYPED_TEST(LinalgDense, DefaultProductOfAGenerator) {
  using S = TypeParam;
  const KnownMatrix<S> known(300, 270);
  const Matrix<S> X = test::random_matrix<S>(270, 3, 2);
  Matrix<S> Y = test::random_matrix<S>(300, 3, 3);
  const Matrix<S> expected = Y + S(2) * known.matrix() * X;
  known.apply(S(2), X, Y);
  EXPECT_LE(test::relative_error<S>(Y, expected), test::eps<S>(1000));
  Matrix<S> wrong(299, 3);
  EXPECT_THROW(known.apply(S(1), X, wrong), std::invalid_argument);
}

TYPED_TEST(LinalgDense, Blocks) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_blocks");
  const Matrix<S> m = test::random_matrix<S>(9, 8, 4);
  const Matrix<S> block = test::random_matrix<S>(3, 4, 5);
  for (const bool disk : {false, true}) {
    const MemoryOptions memory = disk ? test::on_disk(folder.path()) : MemoryOptions{};
    DenseMatrix<S> a(9, 8, memory);
    a.add(0, 0, m);
    a.add(2, 3, block);
    Matrix<S> expected = m;
    expected.block(2, 3, 3, 4) += block;
    EXPECT_TRUE(test::same_bits<S>(test::entries(a), expected));
    Matrix<S> part(4, 2);
    a.read(5, 6, part);
    EXPECT_TRUE(test::same_bits<S>(part, Matrix<S>(expected.block(5, 6, 4, 2))));
    // A block of a larger matrix, which has an outer stride.
    Matrix<S> larger = Matrix<S>::Zero(10, 10);
    a.read(1, 1, larger.block(2, 3, 5, 4));
    EXPECT_TRUE(test::same_bits<S>(Matrix<S>(larger.block(2, 3, 5, 4)), Matrix<S>(expected.block(1, 1, 5, 4))));
    EXPECT_THROW(a.read(7, 0, part), std::invalid_argument);
    EXPECT_THROW(a.add(0, 7, block), std::invalid_argument);
    EXPECT_THROW(a.add(-1, 0, block), std::invalid_argument);
    if (disk) EXPECT_THROW(a.matrix(), std::invalid_argument);
  }
}

TYPED_TEST(LinalgDense, Products) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_products");
  const Matrix<S> m = test::random_matrix<S>(600, 300, 6);
  const Matrix<S> X = test::random_matrix<S>(300, 5, 7);
  const Matrix<S> Y0 = test::random_matrix<S>(600, 5, 8);
  const S alpha(2), beta(-0.5f);
  const Matrix<S> expected = alpha * m * X + beta * Y0;
  DenseMatrix<S> in_ram{Matrix<S>(m)};
  DenseMatrix<S> on_disk(600, 300, test::on_disk(folder.path()));
  on_disk.add(0, 0, m);
  for (const int threads : {1, 3, 0}) {
    Matrix<S> y = Y0;
    in_ram.multiply(alpha, X, beta, y, threads);
    EXPECT_LE(test::relative_error<S>(y, expected), test::eps<S>(1000));
    Matrix<S> z = Y0;
    on_disk.multiply(alpha, X, beta, z, threads);
    EXPECT_LE(test::relative_error<S>(z, expected), test::eps<S>(1000));
    // The pieces have a fixed size: the same bits for any number of threads (within rounding with a BLAS library).
    Matrix<S> y1 = Y0, z1 = Y0;
    in_ram.multiply(alpha, X, beta, y1, 1);
    on_disk.multiply(alpha, X, beta, z1, 1);
    EXPECT_TRUE(test::same_results<S>(y, y1, test::eps<S>(100)));
    EXPECT_TRUE(test::same_results<S>(z, z1, test::eps<S>(100)));
  }
  // beta = 0: Y is not read, NaN included.
  Matrix<S> nan = Matrix<S>::Constant(600, 5, S(std::numeric_limits<test::RealOf<S>>::quiet_NaN()));
  in_ram.multiply(S(1), X, S(0), nan);
  EXPECT_LE(test::relative_error<S>(nan, Matrix<S>(m * X)), test::eps<S>(1000));
  nan.setConstant(S(std::numeric_limits<test::RealOf<S>>::quiet_NaN()));
  on_disk.multiply(S(1), X, S(0), nan);
  EXPECT_LE(test::relative_error<S>(nan, Matrix<S>(m * X)), test::eps<S>(1000));
  // A vector and a column of a matrix.
  Vector<S> v = Vector<S>::Zero(600);
  in_ram.multiply(S(1), X.col(2), S(0), v);
  EXPECT_LE(test::relative_error<S>(v, Matrix<S>(m * X.col(2))), test::eps<S>(1000));
  // Errors.
  Matrix<S> wrong(599, 5);
  EXPECT_THROW(in_ram.multiply(S(1), X, S(0), wrong), std::invalid_argument);
  Matrix<S> square = test::random_matrix<S>(300, 300, 9);
  DenseMatrix<S> sq{Matrix<S>(square)};
  EXPECT_THROW(sq.multiply(S(1), square, S(0), square), std::invalid_argument);  // X and Y overlap
  Matrix<S> y5(600, 5);
  EXPECT_THROW(in_ram.multiply(S(1), X, S(0), y5, -1), std::invalid_argument);
}

TYPED_TEST(LinalgDense, Copies) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_copies");
  const Matrix<S> m = test::random_matrix<S>(70, 40, 10);
  const MemoryOptions disk = test::on_disk(folder.path());
  DenseMatrix<S> in_ram{Matrix<S>(m)};
  DenseMatrix<S> on_disk(70, 40, disk);
  on_disk.add(0, 0, m);
  for (const DenseMatrix<S>* source : {&in_ram, &on_disk})
    for (const bool to_disk : {false, true}) {
      const DenseMatrix<S> copy = source->copy(to_disk ? disk : MemoryOptions{});
      EXPECT_EQ(copy.in_core(), !to_disk);
      EXPECT_TRUE(test::same_bits<S>(test::entries(copy), m));
    }
  // The copy is a copy: changing it leaves the source unchanged.
  DenseMatrix<S> copy = in_ram.copy();
  copy.add(0, 0, Matrix<S>::Ones(1, 1));
  EXPECT_TRUE(test::same_bits<S>(in_ram.matrix(), m));
}

TYPED_TEST(LinalgDense, Sums) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_sums");
  const Matrix<S> a = test::random_matrix<S>(50, 30, 11), b = test::random_matrix<S>(50, 30, 12);
  const MemoryOptions disk = test::on_disk(folder.path());
  const Matrix<S> expected = a + S(3) * b;
  for (const bool a_disk : {false, true})
    for (const bool b_disk : {false, true}) {
      DenseMatrix<S> A(50, 30, a_disk ? disk : MemoryOptions{});
      DenseMatrix<S> B(50, 30, b_disk ? disk : MemoryOptions{});
      A.add(0, 0, a);
      B.add(0, 0, b);
      MatrixOptions options;
      options.threads = 2;
      add(3, B, A, options);  // the scalar comes from the matrices
      EXPECT_LE(test::relative_error<S>(test::entries(A), expected), test::eps<S>(100));
      EXPECT_TRUE(test::same_bits<S>(test::entries(B), b));
    }
  DenseMatrix<S> A{Matrix<S>(a)};
  const DenseMatrix<S> wrong(50, 29);
  EXPECT_THROW(add(1, wrong, A), std::invalid_argument);
  // Subtraction is the sum with -1.
  const DenseMatrix<S> same{Matrix<S>(a)};
  add(-1, same, A);
  EXPECT_TRUE(A.matrix().isZero(0));
}

TYPED_TEST(LinalgDense, Moves) {
  using S = TypeParam;
  test::ScratchFolder folder("dense_moves");
  DenseMatrix<S> a(5, 4, test::on_disk(folder.path()));
  DenseMatrix<S> b = std::move(a);
  EXPECT_FALSE(b.in_core());
  EXPECT_EQ(b.rows(), 5);
  EXPECT_EQ(folder.files(), 1);
  b = DenseMatrix<S>();
  EXPECT_EQ(folder.files(), 0);  // the file of the matrix that b held is removed
}

}  // namespace
}  // namespace fe
