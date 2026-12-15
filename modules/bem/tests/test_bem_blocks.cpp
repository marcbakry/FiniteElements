// Tests of the assembly of operators with several fields: the blocks of an Eigen matrix, a DenseMatrix and a BlockMatrix,
// in RAM and on disk by panels, against each block assembled alone, with bases, copies and local terms; the integrals
// that the blocks share; the sum into filled storages; and the errors of the block matrices.

#include <gtest/gtest.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <vector>

#include "bem_test_helpers.hpp"

namespace fe {
namespace {

template <class T>
class BemBlocks : public ::testing::Test {};
TYPED_TEST_SUITE(BemBlocks, test::Scalars);

/// Two spheres in a medium, and seven fields: P1 on the first one as it is, and through two bases (0 to 2), P0 with 2
/// copies on the second one (3), P0 on the first one (4), P0 with one copy on the second one (5), and with 2 copies
/// through a basis (6).
template <class T>
struct Fields {
  Mesh<T, 2, 3> a = test::sphere<T>(1, 2), b = test::sphere<T>(0, 2, 0.5);
  BemModel<T, 3, Medium<T>> model{{Medium<T>::other(0), Medium<T>::other(1), Medium<T>::other(2)},
                                  {{&a, 1, 0}, {&b, 2, 1}}};
  FunctionSpace<T, 2, 3> p1{a, Family::Lagrange, 1}, p0a{a, Family::DG, 0}, p0b{b, Family::DG, 0};
  static constexpr int n = 7;
  Eigen::SparseMatrix<T> first, second, third;
  std::vector<BoundaryField<T, 3>> fields;
  Fields() : first(basis(p1, 5, 0)), second(basis(p1, 3, 1)), third(basis(p0b, 3, 1)) {
    fields = {{&p1}, {&p1, 1, &first}, {&p1, 1, &second}, {&p0b, 2}, {&p0a}, {&p0b}, {&p0b, 2, &third}};
  }
  /// `columns` combinations of functions spread over the whole space, with a hole in one of them.
  static Eigen::SparseMatrix<T> basis(const FunctionSpace<T, 2, 3>& space, int columns, int shift) {
    const int rows = static_cast<int>(space.num_dofs());
    std::vector<Eigen::Triplet<T>> entries;
    for (int c = 0; c < columns; ++c)
      for (int k = c + shift; k < rows; k += columns) entries.emplace_back(k, c, T(1) + T(k % 4));
    Eigen::SparseMatrix<T> B(rows, columns);
    B.setFromTriplets(entries.begin(), entries.end());
    return B;
  }
  /// A term of every kind: single and double layers, an identity, between the spheres and on each of them. The block
  /// (3, 0) and others have none.
  template <class Op>
  static void add_terms(Op& op, int i, int j, int test, int trial) {
    constexpr auto val = Operator::value;
    if (i <= 2 && j <= 2) op.add(test, val, trial, val, Side::inside, laplace());
    if (i == 0 && j == 0) op.add_local(test, val, trial, val, T(0.5)).add(test, val, trial, val, Side::outside, laplace(KernelPart::normal_y), T(2));
    if (i == 1 && j == 2) op.add_local(test, val, trial, val, T(0.25));
    if (i == 2 && j == 1) op.add(test, val, trial, val, Side::inside, laplace(), T(3));  // other terms, the same spaces
    if ((i == 3 || i == 6) && (j == 3 || j == 6)) op.add(test, val, trial, val, Side::outside, laplace());
    if (i == 5 && j == 5) op.add(test, val, trial, val, Side::outside, laplace(), T(2));
    if (i == 4 && j == 4) op.add_local(test, val, trial, val);
    if (i == 0 && j == 4) op.add(test, val, trial, val, Side::inside, laplace(KernelPart::normal_x), T(-1));
    if (i == 4 && j <= 1) op.add(test, val, trial, val, Side::both, laplace());
  }
  static bool has_terms(int i, int j) {
    return (i <= 2 && j <= 2) || ((i == 3 || i == 6) && (j == 3 || j == 6)) || (i == 5 && j == 5) || (i == 4 && j == 4) || (i == 0 && j == 4) || (i == 4 && j <= 1);
  }
  BoundaryOperator<T, BemModel<T, 3, Medium<T>>> all() const {
    auto op = boundary_operator<T>(model, fields);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) add_terms(op, i, j, i, j);
    return op;
  }
  /// The block (i, j) assembled alone, without the bases, which are applied here.
  Matrix<T> alone(int i, int j) const {
    BoundaryField<T, 3> test = fields[std::size_t(i)], trial = fields[std::size_t(j)];
    const auto Bt = test.basis, Bs = trial.basis;
    test.basis = trial.basis = nullptr;
    auto op = boundary_operator<T>(model, {test}, {trial});
    add_terms(op, i, j, 0, 0);
    Matrix<T> block;
    assemble(op, block);
    if (Bt) block = Matrix<T>(Bt->transpose() * block);
    if (Bs) block = Matrix<T>(block * *Bs);
    return block;
  }
};

TYPED_TEST(BemBlocks, EveryStorage) {
  using T = TypeParam;
  constexpr int n = Fields<T>::n;
  const Fields<T> f;
  const auto op = f.all();
  const T tolerance = std::is_same_v<T, float> ? T(2e-6) : T(5e-15);
  Matrix<T> whole;
  assemble(op, whole);
  const T scale = whole.cwiseAbs().maxCoeff();
  const auto block_of = [&](int i, int j) {
    return whole.block(op.row_offset(i), op.col_offset(j), op.row_size(i), op.col_size(j));
  };
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      EXPECT_LE((block_of(i, j) - f.alone(i, j)).cwiseAbs().maxCoeff(), tolerance * scale) << i << " " << j;

  // A block matrix in RAM: the same bits, and no storage for the blocks without term.
  MatrixOptions options;
  options.threads = 0;
  BlockMatrix<T> blocks;
  assemble(op, blocks, {Format::dense}, options);
  ASSERT_EQ(blocks.block_rows(), n);
  ASSERT_EQ(blocks.block_cols(), n);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) {
      ASSERT_EQ(blocks.format(i, j), (Fields<T>::has_terms(i, j) ? Format::dense : Format::zero)) << i << " " << j;
      if (blocks.format(i, j) == Format::zero) continue;
      EXPECT_TRUE(blocks.dense(i, j).in_core());
      EXPECT_TRUE(Matrix<T>(blocks.dense(i, j).matrix()) == Matrix<T>(block_of(i, j))) << i << " " << j;
    }

  // Into a filled matrix with a small budget: the blocks with bases go by panels, the others are assembled in place.
  {
    MatrixOptions tight = options;
    tight.memory.budget = std::uint64_t(op.rows()) * 12 * sizeof(T);
    Matrix<T> twice = whole;
    assemble(op, twice, tight);
    EXPECT_LE((twice - T(2) * whole).cwiseAbs().maxCoeff(), tolerance * scale);
  }

  // On disk, by panels of one or two trial functions: a dense matrix, and a block matrix whose blocks go together.
  const std::filesystem::path folder = std::filesystem::temp_directory_path() / "fe_bem_tests_blocks";
  std::filesystem::create_directories(folder);
  options.memory.folder = folder;
  options.memory.budget = std::uint64_t(op.rows()) * 12 * sizeof(T);
  {
    DenseMatrix<T> disk;
    assemble(op, disk, options);
    EXPECT_FALSE(disk.in_core());
    Matrix<T> back(op.rows(), op.cols());
    disk.read(0, 0, back);
    EXPECT_LE((back - whole).cwiseAbs().maxCoeff(), tolerance * scale);
    BlockMatrix<T> on_disk;
    assemble(op, on_disk, {Format::dense}, options);
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        if (on_disk.format(i, j) == Format::zero) continue;
        EXPECT_FALSE(on_disk.dense(i, j).in_core()) << i << " " << j;
        Matrix<T> b(op.row_size(i), op.col_size(j));
        on_disk.dense(i, j).read(0, 0, b);
        EXPECT_LE((b - block_of(i, j)).cwiseAbs().maxCoeff(), tolerance * scale) << i << " " << j;
      }
  }
  std::filesystem::remove_all(folder);

  // Added into a filled one: its dense blocks are added into, and a zero block with terms is created.
  auto more = boundary_operator<T>(f.model, f.fields);
  more.add(0, Operator::value, 0, Operator::value, Side::inside, laplace())
      .add(4, Operator::value, 2, Operator::value, Side::inside, laplace());
  Matrix<T> added;
  assemble(more, added);
  std::vector<Format> formats(std::size_t(n * n), Format::zero);
  formats[4 * n + 2] = Format::dense;  // the format of the block (0, 0) is not read: it is there
  assemble(more, blocks, formats);
  EXPECT_EQ(blocks.format(4, 2), Format::dense);
  EXPECT_EQ(blocks.format(3, 0), Format::zero);
  const auto expect_sum = [&](int i, int j) {
    const Matrix<T> sum = Matrix<T>(block_of(i, j)) + added.block(op.row_offset(i), op.col_offset(j), op.row_size(i), op.col_size(j));
    EXPECT_LE((blocks.dense(i, j).matrix() - sum).cwiseAbs().maxCoeff(), tolerance * scale) << i << " " << j;
  };
  expect_sum(0, 0);
  expect_sum(4, 2);
  expect_sum(1, 2);
}

TYPED_TEST(BemBlocks, Errors) {
  using T = TypeParam;
  const Fields<T> f;
  const auto op = f.all();
  BlockMatrix<T> blocks;
  EXPECT_THROW(assemble(op, blocks, {}), std::invalid_argument);
  EXPECT_THROW(assemble(op, blocks, {Format::dense, Format::dense}), std::invalid_argument);
  EXPECT_THROW(assemble(op, blocks, {Format::hierarchical}), std::invalid_argument);
  EXPECT_THROW(assemble(op, blocks, {Format::user}), std::invalid_argument);
  EXPECT_THROW(assemble(op, blocks, {Format::zero}), std::invalid_argument);
  MatrixOptions small;
  small.memory.budget = 64;
  small.memory.residence = Residence::in_core;
  EXPECT_THROW(assemble(op, blocks, {Format::dense}, small), std::runtime_error);
  EXPECT_EQ(blocks.block_rows(), 0);  // left as it was
  // Other blocks, and a block of the user where the operator has terms.
  BlockMatrix<T> other({3, 4}, {7});
  EXPECT_THROW(assemble(op, other, {Format::dense}), std::invalid_argument);
  struct Ones final : MatrixGenerator<T> {
    Index n, m;
    Ones(Index rows, Index cols) : n(rows), m(cols) {}
    Index rows() const override { return n; }
    Index cols() const override { return m; }
    void entries(IndexList, IndexList, MatrixOut<T> out) const override { out.setOnes(); }
  };
  std::vector<Index> sizes;
  for (int i = 0; i < Fields<T>::n; ++i) sizes.push_back(op.row_size(i));
  BlockMatrix<T> user(sizes, sizes);
  user.put(3, 0, std::make_shared<Ones>(sizes[3], sizes[0]));  // no term there: kept
  EXPECT_NO_THROW(assemble(op, user, {Format::dense}));
  EXPECT_EQ(user.format(3, 0), Format::user);
  user.put(0, 0, std::make_shared<Ones>(sizes[0], sizes[0]));
  const Matrix<T> before = user.dense(4, 4).matrix();
  EXPECT_THROW(assemble(op, user, {Format::dense}), std::invalid_argument);
  EXPECT_TRUE(Matrix<T>(user.dense(4, 4).matrix()) == before);
}

/// The Laplace kernel times a number, which counts the pairs of points it receives; `Comparable` gives it an operator==.
template <bool Comparable>
struct Counting {
  using Scalar = double;
  double factor;
  std::atomic<long long>* count;
  int rows() const { return 1; }
  int cols() const { return 1; }
  KernelInfo<double> info() const { return {Singularity::weak, 0, true}; }
  void operator()(const KernelPoints<double, 3>& p, MatrixOut<double> values) const {
    *count += p.x.cols();
    Laplace<double, 3>{}(p, values);
    values *= factor;
  }
  template <bool B = Comparable, class = std::enable_if_t<B>>
  friend bool operator==(const Counting& a, const Counting& b) {
    return a.factor == b.factor;
  }
};

TEST(BemSharing, OneKernelTwoOperators) {
  // Two terms with the same kernel and the same trial operator, and two test operators of the same size; then the
  // transposed case. The block is the sum of the two terms assembled apart.
  const Fields<double> f;
  const FunctionSpace<double, 2, 3> rt(f.a, Family::RT, 0);
  constexpr auto val = Operator::value;
  const auto assembled = [&](bool transposed, bool grad, bool curl) {
    auto op = transposed ? boundary_operator<double>(f.model, {{&rt}}, {{&f.p1}})
                         : boundary_operator<double>(f.model, {{&f.p1}}, {{&rt}});
    for (const Operator scalar : {Operator::grad, Operator::curlS}) {
      if (!(scalar == Operator::grad ? grad : curl)) continue;
      op.add(0, transposed ? val : scalar, 0, transposed ? scalar : val, Side::inside, laplace());
    }
    Matrix<double> a;
    assemble(op, a);
    return a;
  };
  for (const bool transposed : {false, true}) {
    const Matrix<double> both = assembled(transposed, true, true), grad = assembled(transposed, true, false),
                         curl = assembled(transposed, false, true);
    EXPECT_GT(grad.cwiseAbs().maxCoeff(), 1e-3);
    EXPECT_GT(curl.cwiseAbs().maxCoeff(), 1e-3);
    EXPECT_LE((both - grad - curl).cwiseAbs().maxCoeff(), 1e-14 * both.cwiseAbs().maxCoeff()) << transposed;
  }
}

TEST(BemSharing, SharedKernels) {
  // Two fields of the same space: a kernel with an operator== is evaluated once for the four blocks, one without it
  // once per term, and two different kernels are kept apart. The blocks are the same in every case.
  const Fields<double> f;
  const auto run = [&](auto kernel, auto last, std::atomic<long long>& count) {
    auto op = boundary_operator<double>(f.model, {{&f.p1}, {&f.p1}});
    constexpr auto val = Operator::value;
    op.add(0, val, 0, val, Side::inside, kernel)
        .add(0, val, 1, val, Side::inside, kernel, 2.0)
        .add(1, val, 0, val, Side::inside, kernel, -1.0)
        .add(1, val, 1, val, Side::inside, last);
    Matrix<double> a;
    count = 0;
    assemble(op, a);
    return a;
  };
  std::atomic<long long> count{0};
  const Counting<true> shared{1.0, &count}, other{3.0, &count};
  const Counting<false> separate{1.0, &count};
  const Matrix<double> a = run(shared, shared, count);
  const long long once = count;
  const Matrix<double> b = run(separate, separate, count);
  EXPECT_EQ(count, 4 * once);
  EXPECT_TRUE(a == b);
  const Matrix<double> c = run(shared, other, count);
  EXPECT_EQ(count, 2 * once);
  const Index n = f.p1.num_dofs();
  EXPECT_TRUE(c.topRows(n) == a.topRows(n));
  EXPECT_LE((c.bottomRightCorner(n, n) - 3 * a.topLeftCorner(n, n)).cwiseAbs().maxCoeff(), 1e-15);
  EXPECT_LE((a.topRightCorner(n, n) - 2 * a.topLeftCorner(n, n)).cwiseAbs().maxCoeff(), 1e-16);
  EXPECT_LE((a.bottomLeftCorner(n, n) + a.topLeftCorner(n, n)).cwiseAbs().maxCoeff(), 1e-16);
  // The same integral twice in a block: its coefficients add up.
  auto twice = boundary_operator<double>(f.model, {{&f.p1}});
  twice.add(0, Operator::value, 0, Operator::value, Side::inside, shared, 2.0)
      .add(0, Operator::value, 0, Operator::value, Side::inside, shared, 3.0);
  Matrix<double> d;
  count = 0;
  assemble(twice, d);
  EXPECT_EQ(count, once);
  EXPECT_LE((d - 5 * a.topLeftCorner(n, n)).cwiseAbs().maxCoeff(), 1e-15);
}

}  // namespace
}  // namespace fe
