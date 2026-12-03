// Tests of the sparse formats of module 4 (phase 2): Eigen::SparseMatrix of both storage orders, Eigen::Map of CSR and
// CSC arrays, and triplets. Every format must give the result of the dense functions (themselves checked against the
// Lagrange multipliers in test_constraints_dense.cpp), with entries split at random into repeated entries and, for the
// compressed arrays, inner indices in a random order. Also: the pattern kept by the elimination, the entries a Map
// lacks (an error) and a SparseMatrix lacks (inserted), the triplets of an elimination, merge_duplicates, the
// uncompressed mode and other index types, the symmetry and positive definiteness, the edge cases and the errors.

#include <gtest/gtest.h>

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <algorithm>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "constraints_test_helpers.hpp"

namespace fe {
namespace {

using test::make_constraints;
using test::random_lines;
using test::random_matrix;
using test::reference_solution;
using test::relative_error;

template <class T>
class ConstraintsSparse : public ::testing::Test {};
TYPED_TEST_SUITE(ConstraintsSparse, test::Scalars);

template <class T>
using Triplets = std::vector<Eigen::Triplet<T, int>>;
template <class T>
using Csc = Eigen::SparseMatrix<T, Eigen::ColMajor, int>;
template <class T>
using Csr = Eigen::SparseMatrix<T, Eigen::RowMajor, int>;

/// Tolerance of the comparisons with the dense functions: the same sums in another order.
template <class T>
T sparse_tolerance() {
  return test::tolerance<T>(200);
}
/// Tolerance of the comparisons with the reference solution (as in the dense tests).
template <class T>
T solve_tolerance() {
  return test::tolerance<T>(1000);
}

/// A random n x n matrix (test::random_system) whose off-diagonal entries are kept with the probability `density`;
/// the pattern is symmetric when the matrix is.
template <class T>
Matrix<T> random_sparse_system(Index n, unsigned seed, bool symmetric, double density = 0.2) {
  Matrix<T> a = test::random_system<T>(n, seed, symmetric);
  std::mt19937 random(seed + 1000);
  std::uniform_real_distribution<double> unit(0, 1);
  for (Index j = 0; j < n; ++j)
    for (Index i = symmetric ? j + 1 : 0; i < n; ++i) {
      if (i == j || unit(random) < density) continue;
      a(i, j) = 0;
      if (symmetric) a(j, i) = 0;
    }
  return a;
}

/// The non-zero entries of a, each split into 1 to 3 triplets that sum to it, in a random order.
template <class T>
Triplets<T> split_triplets(const Matrix<T>& a, unsigned seed) {
  std::mt19937 random(seed);
  std::uniform_real_distribution<double> unit(0, 1);
  Triplets<T> t;
  for (Index j = 0; j < a.cols(); ++j)
    for (Index i = 0; i < a.rows(); ++i) {
      if (a(i, j) == T(0)) continue;
      const int parts = 1 + static_cast<int>(unit(random) * 3);
      T rest = a(i, j);
      for (int p = 1; p < parts; ++p) {
        const T part = static_cast<T>(unit(random) - 0.5);
        t.emplace_back(static_cast<int>(i), static_cast<int>(j), part);
        rest -= part;
      }
      t.emplace_back(static_cast<int>(i), static_cast<int>(j), rest);
    }
  std::shuffle(t.begin(), t.end(), random);
  return t;
}

/// The sum of the triplets, dense.
template <class T, class I>
Matrix<T> dense_of(const std::vector<Eigen::Triplet<T, I>>& t, Index n) {
  Matrix<T> d = Matrix<T>::Zero(n, n);
  for (const Eigen::Triplet<T, I>& e : t) d(e.row(), e.col()) += e.value();
  return d;
}

/// The sum of the entries of a compressed matrix (repeated entries, any order, compressed or not), dense.
template <class Derived>
Matrix<typename Derived::Scalar> dense_of(const Eigen::SparseCompressedBase<Derived>& a) {
  Matrix<typename Derived::Scalar> d = Matrix<typename Derived::Scalar>::Zero(a.rows(), a.cols());
  for (Index p = 0; p < a.outerSize(); ++p)
    for (typename Derived::InnerIterator it(a.derived(), p); it; ++it) d(it.row(), it.col()) += it.value();
  return d;
}

/// CSR (row_major) or CSC arrays of the user, as a solver library would hold them.
template <class T>
struct Arrays {
  std::vector<int> outer, inner;
  std::vector<T> values;
  int nnz() const { return static_cast<int>(values.size()); }
};

/// The arrays of the triplets, in their order within each row or column: unsorted, repeated entries kept.
template <class T>
Arrays<T> arrays_of(const Triplets<T>& t, Index n, bool row_major) {
  Arrays<T> a;
  a.outer.assign(static_cast<std::size_t>(n) + 1, 0);
  for (const auto& e : t) ++a.outer[static_cast<std::size_t>(row_major ? e.row() : e.col()) + 1];
  for (std::size_t k = 0; k < static_cast<std::size_t>(n); ++k) a.outer[k + 1] += a.outer[k];
  a.inner.resize(t.size());
  a.values.resize(t.size());
  std::vector<int> next(a.outer.begin(), a.outer.end() - 1);
  for (const auto& e : t) {
    const int position = next[static_cast<std::size_t>(row_major ? e.row() : e.col())]++;
    a.inner[static_cast<std::size_t>(position)] = row_major ? e.col() : e.row();
    a.values[static_cast<std::size_t>(position)] = e.value();
  }
  return a;
}

template <class T, int Options>
Eigen::Map<Eigen::SparseMatrix<T, Options, int>> map_of(Arrays<T>& a, Index n) {
  return Eigen::Map<Eigen::SparseMatrix<T, Options, int>>(n, n, a.nnz(), a.outer.data(), a.inner.data(),
                                                         a.values.data());
}

template <class S, class T>
S sparse_of(const Triplets<T>& t, Index n) {
  S s(n, n);
  s.setFromTriplets(t.begin(), t.end());
  return s;
}

/// Zero triplets at the positions that the elimination needs and that a lacks: the positions to which the lines move
/// the entries of a, and the diagonal of the constrained unknowns. Computed independently of the module, from the
/// matrix C of the lines with their values set to zero.
template <class T>
Triplets<T> needed_zeros(const std::vector<test::TestLine<T>>& lines, const Matrix<T>& a) {
  const Index n = a.rows();
  std::vector<test::TestLine<T>> homogeneous = lines;
  for (test::TestLine<T>& line : homogeneous) line.value = T(0);
  const AffineConstraints<T> c = make_constraints(n, homogeneous);
  const std::vector<Index>& free = c.free_dofs();
  const Index nf = static_cast<Index>(free.size());
  const Matrix<T> matrix = expand(c, Matrix<T>::Identity(nf, nf));
  // image[i]: the unknowns that row and column i reach, i itself if free, its masters if constrained.
  std::vector<std::vector<Index>> image(static_cast<std::size_t>(n));
  for (Index i = 0; i < n; ++i) {
    if (!c.is_constrained(i)) {
      image[static_cast<std::size_t>(i)].push_back(i);
      continue;
    }
    for (std::size_t r = 0; r < free.size(); ++r)
      if (matrix(i, static_cast<Index>(r)) != T(0)) image[static_cast<std::size_t>(i)].push_back(free[r]);
  }
  Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic> needed =
      Eigen::Matrix<bool, Eigen::Dynamic, Eigen::Dynamic>::Constant(n, n, false);
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < n; ++i) {
      if (a(i, j) == T(0) || (!c.is_constrained(i) && !c.is_constrained(j))) continue;
      for (const Index p : image[static_cast<std::size_t>(i)])
        for (const Index q : image[static_cast<std::size_t>(j)]) needed(p, q) = true;
    }
  for (Index i = 0; i < n; ++i)
    if (c.is_constrained(i)) needed(i, i) = true;
  Triplets<T> zeros;
  for (Index j = 0; j < n; ++j)
    for (Index i = 0; i < n; ++i)
      if (needed(i, j) && a(i, j) == T(0)) zeros.emplace_back(static_cast<int>(i), static_cast<int>(j), T(0));
  return zeros;
}

/// A random test case: lines, closed constraints, a sparse matrix given as split triplets (with the needed zeros if
/// `closed_pattern`), the dense matrix they sum to, and right sides.
template <class T>
struct Case {
  std::vector<test::TestLine<T>> lines;
  AffineConstraints<T> constraints;
  Triplets<T> triplets;
  Matrix<T> a;
  Matrix<T> b;
};

template <class T>
Case<T> random_case(Index n, unsigned seed, bool symmetric, bool closed_pattern) {
  std::vector<test::TestLine<T>> lines = random_lines<T>(n, seed);
  AffineConstraints<T> constraints = make_constraints(n, lines);
  const Matrix<T> sparse = random_sparse_system<T>(n, seed, symmetric);
  Triplets<T> triplets = split_triplets(sparse, seed + 7);
  if (closed_pattern) {
    const Triplets<T> zeros = needed_zeros(lines, sparse);
    triplets.insert(triplets.end(), zeros.begin(), zeros.end());
  }
  Matrix<T> a = dense_of(triplets, n);
  Matrix<T> b = random_matrix<T>(n, 2, seed + 100);
  return {std::move(lines), std::move(constraints), std::move(triplets), std::move(a), std::move(b)};
}

TYPED_TEST(ConstraintsSparse, ReductionMatchesDense) {
  using T = TypeParam;
  const Index n = 40;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    const Case<T> s = random_case<T>(n, seed, seed % 3 == 0, false);
    const Matrix<T> ar = reduce(s.constraints, s.a);
    const Matrix<T> br = reduce_rhs(s.constraints, s.a, s.b);
    const T tolerance = sparse_tolerance<T>();

    const Csc<T> csc = sparse_of<Csc<T>>(s.triplets, n);
    const Csr<T> csr = sparse_of<Csr<T>>(s.triplets, n);
    const Csc<T> csc_r = reduce(s.constraints, csc);
    const Csr<T> csr_r = reduce(s.constraints, csr);
    EXPECT_LE(relative_error(dense_of(csc_r), ar), tolerance);
    EXPECT_LE(relative_error(dense_of(csr_r), ar), tolerance);
    EXPECT_LE(relative_error(reduce_rhs(s.constraints, csc, s.b), br), tolerance);
    EXPECT_LE(relative_error(reduce_rhs(s.constraints, csr, s.b), br), tolerance);

    // The user's arrays, repeated entries and unsorted inner indices: the result is a SparseMatrix of the same order.
    Arrays<T> csr_arrays = arrays_of(s.triplets, n, true), csc_arrays = arrays_of(s.triplets, n, false);
    const auto csr_map = map_of<T, Eigen::RowMajor>(csr_arrays, n);
    const auto csc_map = map_of<T, Eigen::ColMajor>(csc_arrays, n);
    const Csr<T> csr_map_r = reduce(s.constraints, csr_map);
    const Csc<T> csc_map_r = reduce(s.constraints, csc_map);
    EXPECT_LE(relative_error(dense_of(csr_map_r), ar), tolerance);
    EXPECT_LE(relative_error(dense_of(csc_map_r), ar), tolerance);
    EXPECT_LE(relative_error(reduce_rhs(s.constraints, csr_map, s.b), br), tolerance);
    EXPECT_LE(relative_error(reduce_rhs(s.constraints, csc_map, s.b), br), tolerance);
    EXPECT_TRUE(csr_map_r.isCompressed());

    // Triplets: repeated entries stay repeated.
    const Triplets<T> triplets_r = reduce(s.constraints, s.triplets);
    EXPECT_LE(relative_error(dense_of(triplets_r, static_cast<Index>(s.constraints.free_dofs().size())), ar),
              tolerance);
    EXPECT_LE(relative_error(reduce_rhs(s.constraints, s.triplets, s.b), br), tolerance);

    // A single right side and the version writing into caller storage.
    const Vector<T> b0 = s.b.col(0);
    Vector<T> br0(static_cast<Index>(s.constraints.free_dofs().size()));
    reduce_rhs(s.constraints, csr, b0, br0);
    EXPECT_LE(relative_error(Matrix<T>(br0), Matrix<T>(br.col(0))), tolerance);
    reduce_rhs(s.constraints, s.triplets, b0, br0);
    EXPECT_LE(relative_error(Matrix<T>(br0), Matrix<T>(br.col(0))), tolerance);
  }
}

TYPED_TEST(ConstraintsSparse, EliminationMatchesDense) {
  using T = TypeParam;
  const Index n = 40;
  for (unsigned seed = 1; seed <= 4; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    for (const bool closed : {false, true}) {
      SCOPED_TRACE(closed ? "closed pattern" : "pattern of the matrix");
      const Case<T> s = random_case<T>(n, seed, seed % 3 == 0, closed);
      Matrix<T> ae = s.a, be = s.b;
      eliminate(s.constraints, ae, be);
      const T tolerance = sparse_tolerance<T>();

      Csc<T> csc = sparse_of<Csc<T>>(s.triplets, n);
      Csr<T> csr = sparse_of<Csr<T>>(s.triplets, n);
      Matrix<T> b1 = s.b, b2 = s.b;
      eliminate(s.constraints, csc, b1);
      eliminate(s.constraints, csr, b2);
      EXPECT_LE(relative_error(dense_of(csc), ae), tolerance);
      EXPECT_LE(relative_error(dense_of(csr), ae), tolerance);
      EXPECT_LE(relative_error(b1, be), tolerance);
      EXPECT_LE(relative_error(b2, be), tolerance);
      EXPECT_TRUE(csc.isCompressed());

      Triplets<T> triplets = s.triplets;
      Matrix<T> b3 = s.b;
      eliminate(s.constraints, triplets, b3);
      EXPECT_LE(relative_error(dense_of(triplets, n), ae), tolerance);
      EXPECT_LE(relative_error(b3, be), tolerance);

      if (!closed) continue;  // a Map needs the closed pattern (test MapLacksAnEntry)
      for (const bool row_major : {true, false}) {
        SCOPED_TRACE(row_major ? "CSR map" : "CSC map");
        Arrays<T> arrays = arrays_of(s.triplets, n, row_major);
        Matrix<T> b4 = s.b;
        if (row_major)
          eliminate(s.constraints, map_of<T, Eigen::RowMajor>(arrays, n), b4);
        else
          eliminate(s.constraints, map_of<T, Eigen::ColMajor>(arrays, n), b4);
        const Matrix<T> eliminated = row_major ? dense_of(map_of<T, Eigen::RowMajor>(arrays, n))
                                               : dense_of(map_of<T, Eigen::ColMajor>(arrays, n));
        EXPECT_LE(relative_error(eliminated, ae), tolerance);
        EXPECT_LE(relative_error(b4, be), tolerance);
      }
    }
  }
}

TYPED_TEST(ConstraintsSparse, SolutionsMatchMultipliers) {
  using T = TypeParam;
  const Index n = 40;
  for (unsigned seed = 5; seed <= 7; ++seed) {
    SCOPED_TRACE("seed " + std::to_string(seed));
    const Case<T> s = random_case<T>(n, seed, false, false);
    const Matrix<T> reference = reference_solution(s.a, s.b, s.lines);
    Csc<T> a = sparse_of<Csc<T>>(s.triplets, n);

    // Reduction with a sparse LU factorization.
    Eigen::SparseLU<Csc<T>> lu;
    lu.compute(reduce(s.constraints, a));
    ASSERT_EQ(lu.info(), Eigen::Success);
    const Matrix<T> xr = lu.solve(reduce_rhs(s.constraints, a, s.b));
    EXPECT_LE(relative_error(expand(s.constraints, xr), reference), solve_tolerance<T>());

    // Elimination of the same matrix, its pattern growing where needed.
    Matrix<T> b = s.b;
    eliminate(s.constraints, a, b);
    lu.compute(a);
    ASSERT_EQ(lu.info(), Eigen::Success);
    Matrix<T> x = lu.solve(b);
    distribute(s.constraints, x);
    EXPECT_LE(relative_error(x, reference), solve_tolerance<T>());
  }
}

TYPED_TEST(ConstraintsSparse, PatternKept) {
  using T = TypeParam;
  const Index n = 30;
  const Case<T> s = random_case<T>(n, 3, false, true);

  // A SparseMatrix whose pattern has the needed entries keeps it: same arrays, the cleared entries explicit zeros.
  Csr<T> a = sparse_of<Csr<T>>(s.triplets, n);
  const std::vector<int> outer(a.outerIndexPtr(), a.outerIndexPtr() + n + 1);
  const std::vector<int> inner(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros());
  Matrix<T> b = s.b;
  eliminate(s.constraints, a, b);
  EXPECT_EQ(std::vector<int>(a.outerIndexPtr(), a.outerIndexPtr() + n + 1), outer);
  EXPECT_EQ(std::vector<int>(a.innerIndexPtr(), a.innerIndexPtr() + a.nonZeros()), inner);

  // The arrays of a Map: only the values change.
  Arrays<T> arrays = arrays_of(s.triplets, n, false);
  const Arrays<T> before = arrays;
  Matrix<T> b2 = s.b;
  eliminate(s.constraints, map_of<T, Eigen::ColMajor>(arrays, n), b2);
  EXPECT_EQ(arrays.outer, before.outer);
  EXPECT_EQ(arrays.inner, before.inner);
  EXPECT_NE(arrays.values, before.values);
  // Every entry of a constrained row or column is zero, except one diagonal entry per constrained unknown.
  for (Index p = 0; p < n; ++p)
    for (int k = arrays.outer[static_cast<std::size_t>(p)]; k < arrays.outer[static_cast<std::size_t>(p) + 1]; ++k) {
      const Index i = arrays.inner[static_cast<std::size_t>(k)];
      if ((s.constraints.is_constrained(i) || s.constraints.is_constrained(p)) && i != p)
        EXPECT_EQ(arrays.values[static_cast<std::size_t>(k)], T(0));
    }
}

TYPED_TEST(ConstraintsSparse, MapLacksAnEntry) {
  using T = TypeParam;
  // x_2 = x_0: the entry (1, 2) moves to (1, 0), which the pattern lacks.
  //   [ 4  0  0 ]
  //   [ 0  4 -1 ]
  //   [ 0 -1  4 ]
  Arrays<T> arrays{{0, 1, 3, 5}, {0, 1, 2, 1, 2}, {4, 4, -1, -1, 4}};
  AffineConstraints<T> periodic(3);
  periodic.constrain(2, {{0, T(1)}});
  periodic.close();
  const Arrays<T> before = arrays;
  Matrix<T> b = Matrix<T>::Ones(3, 1);
  try {
    eliminate(periodic, map_of<T, Eigen::RowMajor>(arrays, 3), b);
    ADD_FAILURE() << "no exception";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()),
              "fe: eliminate: the pattern of A has no entry (0, 1), to which the constraint of unknown 2 moves a value; "
              "use an Eigen::SparseMatrix, whose pattern can grow, or the reduction");
  }
  EXPECT_EQ(arrays.values, before.values);  // nothing changed
  EXPECT_EQ(b, Matrix<T>::Ones(3, 1));

  // The same matrix as a SparseMatrix: the entries (0, 1) and (1, 0) are inserted.
  Csr<T> a = map_of<T, Eigen::RowMajor>(arrays, 3);
  eliminate(periodic, a, b);
  Matrix<T> expected(3, 3);
  expected << 8, -1, 0,  //
      -1, 4, 0,          //
      0, 0, 4;           // C^T A C on x_0 and x_1, and the diagonal of x_2 kept
  EXPECT_EQ(dense_of(a), expected);
  EXPECT_EQ(a.nonZeros(), 7);  // the 5 entries, (1, 2) and (2, 1) now explicit zeros, and the 2 inserted
  EXPECT_EQ(b, (Matrix<T>(3, 1) << 2, 1, 0).finished());

  // A Dirichlet line on an unknown whose diagonal entry the pattern lacks.
  Arrays<T> no_diagonal{{0, 1, 2, 3}, {0, 2, 1}, {1, 1, 1}};  // (0, 0), (1, 2), (2, 1)
  AffineConstraints<T> dirichlet(3);
  dirichlet.constrain(1, T(5));
  dirichlet.close();
  Matrix<T> b2 = Matrix<T>::Zero(3, 1);
  EXPECT_THROW(eliminate(dirichlet, map_of<T, Eigen::ColMajor>(no_diagonal, 3), b2), std::invalid_argument);
  Csc<T> grown = map_of<T, Eigen::ColMajor>(no_diagonal, 3);
  eliminate(dirichlet, grown, b2);
  EXPECT_EQ(grown.coeff(1, 1), T(1));  // A_11 = 0: the mean of the absolute non-zero diagonal entries, here 1
  EXPECT_EQ(grown.coeff(2, 1), T(0));
  EXPECT_EQ(b2, (Matrix<T>(3, 1) << 0, 5, -5).finished());
}

TYPED_TEST(ConstraintsSparse, EliminatedTriplets) {
  using T = TypeParam;
  const Index n = 20;
  const Case<T> s = random_case<T>(n, 9, false, false);
  Triplets<T> triplets = s.triplets;
  Matrix<T> b = s.b;
  eliminate(s.constraints, triplets, b);
  // The triplets of the free rows and columns first, unchanged and in their order; the diagonal triplets last.
  Triplets<T> kept;
  for (const auto& t : s.triplets)
    if (!s.constraints.is_constrained(t.row()) && !s.constraints.is_constrained(t.col())) kept.push_back(t);
  ASSERT_GE(triplets.size(), kept.size() + static_cast<std::size_t>(s.constraints.num_constrained()));
  for (std::size_t k = 0; k < kept.size(); ++k) {
    EXPECT_EQ(triplets[k].row(), kept[k].row());
    EXPECT_EQ(triplets[k].col(), kept[k].col());
    EXPECT_EQ(triplets[k].value(), kept[k].value());
  }
  const std::size_t first_diagonal = triplets.size() - static_cast<std::size_t>(s.constraints.num_constrained());
  std::size_t k = first_diagonal;
  for (Index i = 0; i < n; ++i) {
    if (!s.constraints.is_constrained(i)) continue;
    EXPECT_EQ(triplets[k].row(), i);
    EXPECT_EQ(triplets[k].col(), i);
    EXPECT_EQ(triplets[k].value(), s.a(i, i));
    ++k;
  }
  // No other triplet touches a constrained row or column.
  for (std::size_t t = 0; t < first_diagonal; ++t) {
    EXPECT_FALSE(s.constraints.is_constrained(triplets[t].row()));
    EXPECT_FALSE(s.constraints.is_constrained(triplets[t].col()));
  }
}

TYPED_TEST(ConstraintsSparse, MergeDuplicates) {
  using T = TypeParam;
  // The order of op(earlier, later): 10 a + b on 1, 2, 3 gives 123.
  const auto digits = [](T earlier, T later) { return T(10) * earlier + later; };
  Triplets<T> t{{0, 0, 1}, {1, 0, 5}, {0, 0, 2}, {0, 1, 7}, {0, 0, 3}};
  Triplets<T> summed = t;
  merge_duplicates(t, digits);
  ASSERT_EQ(t.size(), 3u);
  EXPECT_EQ(t[0].row(), 0);
  EXPECT_EQ(t[0].col(), 0);
  EXPECT_EQ(t[0].value(), T(123));
  EXPECT_EQ(t[1].col(), 1);
  EXPECT_EQ(t[2].row(), 1);
  merge_duplicates(summed);  // the sum by default
  EXPECT_EQ(summed[0].value(), T(6));

  // CSR arrays of a 2 x 3 matrix: row 0 holds (0, 2), (0, 0), (0, 2), (0, 0); row 1 holds (1, 1).
  Arrays<T> a{{0, 4, 5}, {2, 0, 2, 0, 1}, {1, 2, 3, 4, 5}};
  const Index nnz =
      merge_duplicates(Eigen::Map<Csr<T>>(2, 3, a.nnz(), a.outer.data(), a.inner.data(), a.values.data()), digits);
  EXPECT_EQ(nnz, 3);
  EXPECT_EQ(a.outer, (std::vector<int>{0, 2, 3}));
  EXPECT_EQ(std::vector<int>(a.inner.begin(), a.inner.begin() + 3), (std::vector<int>{0, 2, 1}));
  EXPECT_EQ(std::vector<T>(a.values.begin(), a.values.begin() + 3), (std::vector<T>{24, 13, 5}));

  // Large random case: the sum is that of the triplets, and the arrays are sorted without repeated entries.
  const Matrix<T> sparse = random_sparse_system<T>(30, 4, false);
  const Triplets<T> split = split_triplets(sparse, 5);
  Arrays<T> csc = arrays_of(split, 30, false);
  const Matrix<T> sum = dense_of(map_of<T, Eigen::ColMajor>(csc, 30));
  const Index merged = merge_duplicates(map_of<T, Eigen::ColMajor>(csc, 30));
  Eigen::Map<Csc<T>> result(30, 30, merged, csc.outer.data(), csc.inner.data(), csc.values.data());
  EXPECT_LE(relative_error(dense_of(result), sum), test::tolerance<T>(10));
  EXPECT_EQ(merged, static_cast<Index>((sparse.array() != T(0)).count()));
  for (Index p = 0; p < 30; ++p)
    for (int k = csc.outer[static_cast<std::size_t>(p)] + 1; k < csc.outer[static_cast<std::size_t>(p) + 1]; ++k)
      EXPECT_LT(csc.inner[static_cast<std::size_t>(k) - 1], csc.inner[static_cast<std::size_t>(k)]);

  // An inner index out of range throws before anything changes.
  Arrays<T> bad{{0, 2, 3}, {1, 5, 0}, {1, 2, 3}};
  const Arrays<T> copy = bad;
  EXPECT_THROW(merge_duplicates(map_of<T, Eigen::RowMajor>(bad, 2)), std::invalid_argument);
  EXPECT_EQ(bad.inner, copy.inner);
}

TYPED_TEST(ConstraintsSparse, UncompressedAndOtherIndexTypes) {
  using T = TypeParam;
  const Index n = 25;
  const Case<T> s = random_case<T>(n, 11, false, false);
  Matrix<T> ae = s.a, be = s.b;
  eliminate(s.constraints, ae, be);
  const Matrix<T> ar = reduce(s.constraints, s.a);
  const T tolerance = sparse_tolerance<T>();

  // Eigen's uncompressed mode: room reserved in each column, entries inserted one by one, no makeCompressed().
  Csc<T> uncompressed(n, n);
  uncompressed.reserve(Eigen::VectorXi::Constant(n, static_cast<int>(2 * n)));
  const Csc<T> merged = sparse_of<Csc<T>>(s.triplets, n);
  for (Index j = 0; j < n; ++j)
    for (typename Csc<T>::InnerIterator it(merged, j); it; ++it) uncompressed.insert(it.row(), it.col()) = it.value();
  ASSERT_FALSE(uncompressed.isCompressed());
  EXPECT_LE(relative_error(dense_of(reduce(s.constraints, uncompressed)), ar), tolerance);
  Matrix<T> b = s.b;
  eliminate(s.constraints, uncompressed, b);
  EXPECT_LE(relative_error(dense_of(uncompressed), ae), tolerance);
  EXPECT_LE(relative_error(b, be), tolerance);

  // 64-bit indices (instantiated where used), and a Map of const arrays for the reduction.
  using Csr64 = Eigen::SparseMatrix<T, Eigen::RowMajor, std::int64_t>;
  Csr64 a64(n, n);
  std::vector<Eigen::Triplet<T, std::int64_t>> t64;
  for (const auto& t : s.triplets) t64.emplace_back(t.row(), t.col(), t.value());
  a64.setFromTriplets(t64.begin(), t64.end());
  EXPECT_LE(relative_error(dense_of(reduce(s.constraints, a64)), ar), tolerance);
  EXPECT_LE(relative_error(dense_of(reduce(s.constraints, t64), static_cast<Index>(s.constraints.free_dofs().size())),
                           ar),
            tolerance);
  Matrix<T> b64 = s.b;
  eliminate(s.constraints, a64, b64);
  EXPECT_LE(relative_error(dense_of(a64), ae), tolerance);

  const Arrays<T> arrays = arrays_of(s.triplets, n, true);
  const Eigen::Map<const Csr<T>> constant(n, n, arrays.nnz(), arrays.outer.data(), arrays.inner.data(),
                                          arrays.values.data());
  EXPECT_LE(relative_error(dense_of(reduce(s.constraints, constant)), ar), tolerance);
  EXPECT_LE(relative_error(reduce_rhs(s.constraints, constant, s.b), reduce_rhs(s.constraints, s.a, s.b)), tolerance);
}

TYPED_TEST(ConstraintsSparse, SymmetricPositiveDefinite) {
  using T = TypeParam;
  const Index n = 40;
  // Symmetric lines: the reduced and eliminated matrices of a symmetric positive definite matrix are symmetric positive
  // definite, whatever the lines.
  const Case<T> s = random_case<T>(n, 12, true, false);
  Csc<T> a = sparse_of<Csc<T>>(s.triplets, n);
  const Csc<T> ar = reduce(s.constraints, a);
  EXPECT_LE(relative_error(dense_of(ar), Matrix<T>(dense_of(ar).transpose())), test::tolerance<T>(10));
  Eigen::SimplicialLLT<Csc<T>> llt(ar);
  EXPECT_EQ(llt.info(), Eigen::Success);
  Matrix<T> b = s.b;
  eliminate(s.constraints, a, b);
  EXPECT_LE(relative_error(dense_of(a), Matrix<T>(dense_of(a).transpose())), test::tolerance<T>(10));
  llt.compute(a);
  EXPECT_EQ(llt.info(), Eigen::Success);
  Matrix<T> x = llt.solve(b);
  distribute(s.constraints, x);
  EXPECT_LE(relative_error(x, reference_solution(s.a, s.b, s.lines)), solve_tolerance<T>());
}

TYPED_TEST(ConstraintsSparse, EdgeCases) {
  using T = TypeParam;
  const Index n = 4;
  Triplets<T> t{{0, 0, 2}, {1, 1, 3}, {2, 2, 4}, {3, 3, 5}, {0, 3, 1}, {3, 0, 1}};
  const Csr<T> a = sparse_of<Csr<T>>(t, n);

  // Nothing constrained: the reduction is the matrix itself.
  AffineConstraints<T> none(n);
  none.close();
  EXPECT_EQ(dense_of(reduce(none, a)), dense_of(a));
  // Everything constrained: an empty reduced system, and a diagonal eliminated system.
  AffineConstraints<T> all(n);
  for (Index i = 0; i < n; ++i) all.constrain(i, T(i));
  all.close();
  EXPECT_EQ(reduce(all, a).rows(), 0);
  EXPECT_EQ(reduce(all, t).size(), 0u);
  Csr<T> e = a;
  Matrix<T> b(n, 0);  // no right side
  eliminate(all, e, b);
  const Vector<T> diagonal = (Vector<T>(4) << 2, 3, 4, 5).finished();
  EXPECT_EQ(dense_of(e), Matrix<T>(diagonal.asDiagonal()));
  // An empty matrix of triplets: the diagonal of every constrained unknown is the fallback 1.
  Triplets<T> empty;
  Matrix<T> b2 = Matrix<T>::Zero(n, 1);
  eliminate(all, empty, b2);
  ASSERT_EQ(empty.size(), 4u);
  EXPECT_EQ(empty[3].value(), T(1));
  EXPECT_EQ(b2, (Matrix<T>(4, 1) << 0, 1, 2, 3).finished());
}

TYPED_TEST(ConstraintsSparse, Errors) {
  using T = TypeParam;
  const Index n = 3;
  AffineConstraints<T> open(n);
  open.constrain(0, T(1));
  Triplets<T> t{{0, 0, 1}, {1, 1, 1}, {2, 2, 1}};
  Csc<T> a = sparse_of<Csc<T>>(t, n);
  Matrix<T> b = Matrix<T>::Zero(n, 1);
  EXPECT_THROW(reduce(open, a), std::invalid_argument);
  EXPECT_THROW(reduce(open, t), std::invalid_argument);
  EXPECT_THROW(eliminate(open, a, b), std::invalid_argument);
  open.close();

  // Wrong sizes.
  Csc<T> wrong = sparse_of<Csc<T>>(t, 4);
  EXPECT_THROW(reduce(open, wrong), std::invalid_argument);
  EXPECT_THROW(eliminate(open, wrong, b), std::invalid_argument);
  Matrix<T> b4 = Matrix<T>::Zero(4, 1);
  EXPECT_THROW(eliminate(open, a, b4), std::invalid_argument);
  EXPECT_THROW(eliminate(open, t, b4), std::invalid_argument);
  Matrix<T> br = Matrix<T>::Zero(3, 1);  // 2 free unknowns
  EXPECT_THROW(reduce_rhs(open, a, b, br), std::invalid_argument);

  // Triplets and arrays out of range.
  Triplets<T> outside{{0, 0, 1}, {3, 1, 1}};
  try {
    reduce(open, outside);
    ADD_FAILURE() << "no exception";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()), "fe: reduce: the triplet (3, 1) of A is out of range (3 unknowns)");
  }
  EXPECT_THROW(reduce_rhs(open, outside, b), std::invalid_argument);  // g is not zero, so A is read
  EXPECT_THROW(eliminate(open, outside, b), std::invalid_argument);
  Arrays<T> bad{{0, 1, 2, 3}, {0, 7, 2}, {1, 1, 1}};
  try {
    reduce(open, map_of<T, Eigen::RowMajor>(bad, n));
    ADD_FAILURE() << "no exception";
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()), "fe: reduce: A has the inner index 7 in row 1, out of range (3)");
  }
  EXPECT_THROW(eliminate(open, map_of<T, Eigen::RowMajor>(bad, n), b), std::invalid_argument);
}

}  // namespace
}  // namespace fe
