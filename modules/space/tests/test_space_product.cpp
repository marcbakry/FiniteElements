// Tests of the product spaces (project 5, phase 2): the offsets and the DOFs in both numberings, the component views
// (writable, read-only, complex, inside a larger vector), the values of every field on cells, on facets and across
// them, the local order on the cells along hanging facets, the interpolation and the node values of vector fields
// against module 3 applied copy by copy, the mass matrix of both numberings, and the errors.

#include <gtest/gtest.h>

#include <algorithm>
#include <complex>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "fe/mesh/refinement.hpp"
#include "fe/space/operations.hpp"
#include "fe/space/product_space.hpp"
#include "space_test_helpers.hpp"

namespace fe {
namespace {

using test::contains;
using test::error_of;
using test::mixed_mesh;
using test::scale_of;
using test::shuffled;
using test::triangle_grid;
using test::value_tolerance;

template <class T>
class SpaceProduct : public ::testing::Test {};
TYPED_TEST_SUITE(SpaceProduct, test::Scalars);

static_assert(!std::is_copy_constructible_v<ProductSpace<double, 2>>);
static_assert(std::is_nothrow_move_constructible_v<ProductSpace<double, 2>>);
static_assert(!std::is_copy_constructible_v<ProductValues<double, 2>>);
static_assert(!std::is_constructible_v<ProductValues<double, 2>, ProductSpace<double, 2>&&>);

// --- helpers ---

/// The entries 1000 + i: a value that no interpolation below produces.
template <class Scalar>
Vector<Scalar> sentinel(Index n) {
  Vector<Scalar> u(n);
  for (Index i = 0; i < n; ++i) u(i) = Scalar(static_cast<float>(1000 + i));
  return u;
}

/// Facets on the boundary with every vertex in the plane x0 = 0 get colour 1, the other boundary facets colour 2.
template <class T, int Dim>
void colour_left(Mesh<T, Dim>& mesh) {
  Eigen::Ref<Eigen::VectorXi> colors = mesh.colors(Dim - 1);
  for (Index f = 0; f < mesh.num_entities(Dim - 1); ++f) {
    if (mesh.entity_cells(Dim - 1, f).size() != 1) continue;
    bool left = true;
    for (const Index node : mesh.entity_vertices(Dim - 1, f)) left = left && mesh.nodes()(0, node) == T(0);
    colors(f) = left ? 1 : 2;
  }
}

/// Mass matrix of a space: the integral of phi_i . phi_j, assembled cell by cell (dense, for small meshes).
template <class T, int Dim>
Matrix<T> mass(const FunctionSpace<T, Dim>& space) {
  const Mesh<T, Dim>& mesh = space.mesh();
  Matrix<T> M = Matrix<T>::Zero(space.num_dofs(), space.num_dofs());
  CellValues<T, Dim> values(space);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 4));
    const auto bf = values.bf();
    for (int q = 0; q < values.num_points(); ++q)
      for (int i = 0; i < values.size(); ++i)
        for (int j = 0; j < values.size(); ++j)
          M(values.dofs()[i], values.dofs()[j]) += values.weights()(q) * bf[q].row(i).dot(bf[q].row(j));
  }
  return M;
}

/// Mass matrix of a product: each copy of each field against itself, assembled with ProductValues.
template <class T, int Dim>
Matrix<T> mass(const ProductSpace<T, Dim>& product) {
  const Mesh<T, Dim>& mesh = product.mesh();
  Matrix<T> M = Matrix<T>::Zero(product.num_dofs(), product.num_dofs());
  ProductValues<T, Dim> values(product);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    values.reinit(c, quadrature<T, Dim>(mesh.cell_shape(c), 4));
    const Span<Index> dofs = values.dofs();
    for (int f = 0; f < product.num_fields(); ++f) {
      const CellValues<T, Dim>& field = values.field(f);
      const auto bf = field.bf();
      for (int k = 0; k < product.copies(f); ++k) {
        const int r = values.row(f, k);
        for (int q = 0; q < field.num_points(); ++q)
          for (int i = 0; i < field.size(); ++i)
            for (int j = 0; j < field.size(); ++j)
              M(dofs[r + i], dofs[r + j]) += field.weights()(q) * bf[q].row(i).dot(bf[q].row(j));
      }
    }
  }
  return M;
}

/// Checks the local rows of a ProductValues after a reinit: the blocks one after the other, field after field and copy
/// after copy, and their DOFs those of the CellValues of the field mapped by dof().
template <class T, int Dim, int SpaceDim>
void expect_rows(const ProductValues<T, Dim, SpaceDim>& values, const std::string& where) {
  const ProductSpace<T, Dim, SpaceDim>& product = values.product();
  int row = 0;
  for (int f = 0; f < product.num_fields(); ++f) {
    const CellValues<T, Dim, SpaceDim>& field = values.field(f);
    EXPECT_EQ(field.cell(), values.cell()) << where;
    for (int k = 0; k < product.copies(f); ++k) {
      EXPECT_EQ(values.row(f, k), row) << where << ", field " << f << ", copy " << k;
      for (int i = 0; i < field.size(); ++i)
        EXPECT_EQ(values.dofs()[row + i], product.dof(f, k, field.dofs()[i])) << where << ", field " << f;
      row += field.size();
    }
  }
  EXPECT_EQ(values.size(), row) << where;
}

// --- numbering ---

TYPED_TEST(SpaceProduct, NumberingOfTheExample) {
  using T = TypeParam;
  // The example of the documentation: P1 with 4 DOFs and 2 copies, then P0 with 2 DOFs.
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  ASSERT_EQ(p1.num_dofs(), 4);
  ASSERT_EQ(p0.num_dofs(), 2);
  const ProductSpace<T, 2> by_component({{&p1, 2}, {&p0, 1}});
  const ProductSpace<T, 2> by_node({{&p1, 2}, {&p0, 1}}, Numbering::by_node);
  for (const ProductSpace<T, 2>* product : {&by_component, &by_node}) {
    EXPECT_EQ(&product->mesh(), &mesh);
    EXPECT_EQ(product->num_fields(), 2);
    EXPECT_EQ(&product->space(0), &p1);
    EXPECT_EQ(&product->space(1), &p0);
    EXPECT_EQ(product->copies(0), 2);
    EXPECT_EQ(product->copies(1), 1);
    EXPECT_EQ(product->num_dofs(), 10);
    EXPECT_EQ(product->offset(0), 0);
    EXPECT_EQ(product->size(0), 8);
    EXPECT_EQ(product->offset(1), 8);
    EXPECT_EQ(product->size(1), 2);
    EXPECT_EQ(product->dof(1, 0, 0), 8);
    EXPECT_EQ(product->dof(1, 0, 1), 9);
  }
  EXPECT_EQ(by_component.numbering(), Numbering::by_component);
  EXPECT_EQ(by_node.numbering(), Numbering::by_node);
  for (Index j = 0; j < 4; ++j) {
    EXPECT_EQ(by_component.dof(0, 0, j), j);
    EXPECT_EQ(by_component.dof(0, 1, j), 4 + j);
    EXPECT_EQ(by_node.dof(0, 0, j), 2 * j);
    EXPECT_EQ(by_node.dof(0, 1, j), 2 * j + 1);
  }
}

TYPED_TEST(SpaceProduct, NumberingIsABijection) {
  using T = TypeParam;
  // Taylor-Hood and an H(curl) field with 2 copies, on a mixed mesh: every DOF of the product is reached once, each
  // field in its own range.
  const Mesh<T, 2> mesh = mixed_mesh<T>();
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> n1(mesh, Family::N1, 1);
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&p2, 2}, {&p1, 1}, {&n1, 2}}, numbering);
    EXPECT_EQ(product.num_dofs(), 2 * p2.num_dofs() + p1.num_dofs() + 2 * n1.num_dofs());
    std::vector<int> hits(static_cast<std::size_t>(product.num_dofs()), 0);
    for (int f = 0; f < product.num_fields(); ++f)
      for (int k = 0; k < product.copies(f); ++k)
        for (Index j = 0; j < product.space(f).num_dofs(); ++j) {
          const Index d = product.dof(f, k, j);
          ASSERT_GE(d, product.offset(f));
          ASSERT_LT(d, product.offset(f) + product.size(f));
          ++hits[static_cast<std::size_t>(d)];
        }
    for (const int h : hits) EXPECT_EQ(h, 1);
  }
}

TYPED_TEST(SpaceProduct, MovedProductKeepsItsNumbering) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  ProductSpace<T, 2> product({{&p1, 3}}, Numbering::by_node);
  const ProductSpace<T, 2> moved(std::move(product));
  EXPECT_EQ(moved.num_dofs(), 3 * p1.num_dofs());
  EXPECT_EQ(moved.numbering(), Numbering::by_node);
  EXPECT_EQ(moved.dof(0, 2, 4), 14);
}

// --- component views ---

TYPED_TEST(SpaceProduct, ComponentViews) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  using View = Eigen::Map<Vector<T>, 0, Eigen::InnerStride<>>;
  using ConstView = Eigen::Map<const Vector<T>, 0, Eigen::InnerStride<>>;
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&p1, 2}, {&p0, 1}}, numbering);
    const std::string where = numbering == Numbering::by_component ? "by component" : "by node";

    // Writable: entry j of the view is entry dof(f, k, j) of u, and writing through the view changes only those.
    Vector<T> u = sentinel<T>(10);
    auto uy = product.component(u, 0, 1);
    static_assert(std::is_same_v<decltype(uy), View>);
    EXPECT_EQ(uy.size(), 4) << where;
    EXPECT_EQ(uy.innerStride(), numbering == Numbering::by_component ? 1 : 2) << where;
    for (Index j = 0; j < 4; ++j) EXPECT_EQ(uy(j), u(product.dof(0, 1, j))) << where;
    uy.setZero();
    for (Index i = 0; i < 10; ++i) {
      bool in_uy = false;
      for (Index j = 0; j < 4; ++j) in_uy = in_uy || product.dof(0, 1, j) == i;
      EXPECT_EQ(u(i), in_uy ? T(0) : T(static_cast<float>(1000 + i))) << where << ", entry " << i;
    }
    auto p = product.component(u, 1, 0);
    EXPECT_EQ(p.size(), 2) << where;
    EXPECT_EQ(p(1), T(1009)) << where;

    // Read-only: a const vector, a Map and a Ref of const data, a segment of a const vector.
    const Vector<T> v = sentinel<T>(10);
    const auto vx = product.component(v, 0, 0);
    static_assert(std::is_same_v<std::remove_const_t<decltype(vx)>, ConstView>);
    for (Index j = 0; j < 4; ++j) EXPECT_EQ(vx(j), v(product.dof(0, 0, j))) << where;
    const Eigen::Map<const Vector<T>> map(v.data(), 10);
    static_assert(std::is_same_v<decltype(product.component(map, 0, 1)), ConstView>);
    EXPECT_EQ(product.component(map, 0, 1)(3), v(product.dof(0, 1, 3))) << where;
    const Eigen::Ref<const Vector<T>> ref(v);
    static_assert(std::is_same_v<decltype(product.component(ref, 1, 0)), ConstView>);
    EXPECT_EQ(product.component(ref, 1, 0)(0), T(1008)) << where;

    // A writable Map and Ref.
    Eigen::Map<Vector<T>> writable_map(u.data(), 10);
    product.component(writable_map, 1, 0)(0) = T(-1);
    EXPECT_EQ(u(8), T(-1)) << where;
    Eigen::Ref<Vector<T>> writable_ref(u);
    static_assert(std::is_same_v<decltype(product.component(writable_ref, 0, 0)), View>);
    product.component(writable_ref, 0, 0)(2) = T(-2);
    EXPECT_EQ(u(product.dof(0, 0, 2)), T(-2)) << where;

    // A product placed at entry 3 of a larger system: a segment, writable or not.
    Vector<T> big = sentinel<T>(15);
    product.component(big.segment(3, 10), 0, 1)(2) = T(-3);
    EXPECT_EQ(big(3 + product.dof(0, 1, 2)), T(-3)) << where;
    const Vector<T>& const_big = big;
    static_assert(std::is_same_v<decltype(product.component(const_big.segment(3, 10), 0, 0)), ConstView>);
    EXPECT_EQ(product.component(const_big.segment(3, 10), 0, 0)(1), big(3 + product.dof(0, 0, 1))) << where;

    // Complex vectors, whatever the real type of the spaces.
    Vector<std::complex<T>> z(10);
    for (Index i = 0; i < 10; ++i) z(i) = std::complex<T>(T(static_cast<float>(i)), T(static_cast<float>(-i)));
    auto zy = product.component(z, 0, 1);
    static_assert(std::is_same_v<decltype(zy), Eigen::Map<Vector<std::complex<T>>, 0, Eigen::InnerStride<>>>);
    for (Index j = 0; j < 4; ++j) EXPECT_EQ(zy(j), z(product.dof(0, 1, j))) << where;
    zy(0) = std::complex<T>(T(5), T(6));
    EXPECT_EQ(z(product.dof(0, 1, 0)), std::complex<T>(T(5), T(6))) << where;

    // An Eigen expression assigned to a view: copy 0 becomes copy 1.
    Vector<T> w = sentinel<T>(10);
    product.component(w, 0, 0) = product.component(w, 0, 1);
    for (Index j = 0; j < 4; ++j) EXPECT_EQ(w(product.dof(0, 0, j)), w(product.dof(0, 1, j))) << where;
  }
}

// --- values on cells and facets ---

TYPED_TEST(SpaceProduct, ValuesOnCells) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = shuffled(mixed_mesh<T>());
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> by_component({{&p2, 2}, {&p1, 1}});
  const ProductSpace<T, 2> by_node({{&p2, 2}, {&p1, 1}}, Numbering::by_node);
  ProductValues<T, 2> a(by_component);
  ProductValues<T, 2> b(by_node);
  EXPECT_EQ(&a.product(), &by_component);
  EXPECT_EQ(a.cell(), -1);
  EXPECT_EQ(a.size(), 0);
  CellValues<T, 2> direct(p2);
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(mesh.cell_shape(c), 3);
    a.reinit(c, rule);
    b.reinit(c, PointMatrix<T, 2>(rule.points()));
    direct.reinit(c, rule);
    const std::string where = "cell " + std::to_string(c);
    EXPECT_EQ(a.cell(), c);
    EXPECT_EQ(b.cell(), c);
    expect_rows(a, where + " by component");
    expect_rows(b, where + " by node");
    // The rows do not depend on the numbering, the DOFs do.
    EXPECT_EQ(a.size(), 2 * direct.size() + a.field(1).size()) << where;
    for (int f = 0; f < 2; ++f)
      for (int k = 0; k < by_component.copies(f); ++k) EXPECT_EQ(a.row(f, k), b.row(f, k)) << where;
    EXPECT_EQ(a.row(0), 0);
    // The values of the field are those of a CellValues of its space.
    EXPECT_EQ(a.field(0).num_points(), rule.size()) << where;
    EXPECT_EQ(a.field(0).bf().matrix(), direct.bf().matrix()) << where;
    EXPECT_EQ(a.field(0).grad_bf().matrix(), direct.grad_bf().matrix()) << where;
    EXPECT_EQ(a.field(0).weights(), direct.weights()) << where;
    EXPECT_EQ(b.field(0).bf().matrix(), direct.bf().matrix()) << where;
  }
}

TYPED_TEST(SpaceProduct, FieldsWithTheSameSpaceShareTheirValues) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> product({{&p2, 2}, {&p1, 1}, {&p2, 1}});
  ProductValues<T, 2> values(product);
  EXPECT_EQ(&values.field(0), &values.field(2));
  EXPECT_NE(&values.field(0), &values.field(1));
  EXPECT_EQ(&values.field(0).space(), &p2);
  EXPECT_EQ(&values.field(1).space(), &p1);
  values.reinit(3, quadrature<T, 2>(Shape::triangle, 2));
  expect_rows(values, "cell 3");
  EXPECT_EQ(values.row(2), 2 * 6 + 3);
  EXPECT_EQ(values.size(), 3 * 6 + 3);
}

TYPED_TEST(SpaceProduct, ValuesOnFacetsAndAcross) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = shuffled(triangle_grid<T>(2, 2));
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 1);
  const ProductSpace<T, 2> product({{&p2, 2}, {&rt, 1}}, Numbering::by_node);
  ProductValues<T, 2> values(product);
  CellValues<T, 2> direct(rt);
  const QuadratureRule<T, 1>& rule = quadrature<T, 1>(Shape::line, 3);
  int across = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c)
    for (int f = 0; f < 3; ++f) {
      const std::string where = "cell " + std::to_string(c) + ", facet " + std::to_string(f);
      values.reinit(c, f, rule);
      direct.reinit(c, f, rule);
      EXPECT_EQ(values.cell(), c) << where;
      expect_rows(values, where);
      EXPECT_EQ(values.field(1).bf().matrix(), direct.bf().matrix()) << where;
      EXPECT_EQ(values.field(1).normals(), direct.normals()) << where;
      values.reinit(c, f, PointMatrix<T, 1>(rule.points()));
      EXPECT_EQ(values.field(0).num_points(), rule.size()) << where;
      expect_rows(values, where + " at points");
      if (mesh.neighbours(c, f).size() == 0) continue;
      ++across;
      values.reinit_across(c, f, rule);
      direct.reinit_across(c, f, rule);
      EXPECT_EQ(values.cell(), direct.cell()) << where;
      EXPECT_NE(values.cell(), c) << where;
      expect_rows(values, where + " across");
      EXPECT_EQ(values.field(1).bf().matrix(), direct.bf().matrix()) << where;
      values.reinit_across(c, f, PointMatrix<T, 1>(rule.points()));
      EXPECT_EQ(values.cell(), direct.cell()) << where;
      expect_rows(values, where + " across at points");
    }
  EXPECT_EQ(across, 16);  // 8 interior edges, each seen from both sides
}

TYPED_TEST(SpaceProduct, LocalOrderOnHangingFacets) {
  using T = TypeParam;
  // Taylor-Hood on quadrangles and triangles with hanging edges: the blocks follow the rows of each cell, coarse DOFs
  // included, and the local order is the same in both numberings.
  const Mesh<T, 2> mesh = refine(mixed_mesh<T>(), {1, 3, 8}, Conformity::non_conforming).mesh;
  ASSERT_FALSE(mesh.conforming());
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const ProductSpace<T, 2> by_component({{&p2, 2}, {&p1, 1}});
  const ProductSpace<T, 2> by_node({{&p2, 2}, {&p1, 1}}, Numbering::by_node);
  ProductValues<T, 2> a(by_component);
  ProductValues<T, 2> b(by_node);
  const PointMatrix<T, 2> points = p2.dof_points();
  int along_hanging = 0;
  for (Index c = 0; c < mesh.num_cells(); ++c) {
    const QuadratureRule<T, 2>& rule = quadrature<T, 2>(mesh.cell_shape(c), 3);
    a.reinit(c, rule);
    b.reinit(c, rule);
    const std::string where = "cell " + std::to_string(c);
    expect_rows(a, where + " by component");
    expect_rows(b, where + " by node");
    EXPECT_EQ(a.size(), b.size()) << where;
    EXPECT_EQ(a.row(0, 1), b.row(0, 1)) << where;
    EXPECT_EQ(a.row(1), b.row(1)) << where;
    EXPECT_EQ(a.row(0, 1), static_cast<int>(p2.cell_dofs(c).size())) << where;
    // A cell along a hanging edge has coarse DOFs, whose points lie outside the cell.
    Eigen::AlignedBox<T, 2> box;
    for (const Index node : mesh.cell_nodes(c)) box.extend(mesh.nodes().col(node));
    box.extend(box.min() - Eigen::Matrix<T, 2, 1>::Constant(T(1e-3)));
    box.extend(box.max() + Eigen::Matrix<T, 2, 1>::Constant(T(1e-3)));
    bool coarse = false;
    for (const Index j : a.field(0).dofs()) coarse = coarse || !box.contains(points.col(j));
    along_hanging += coarse ? 1 : 0;
  }
  EXPECT_GT(along_hanging, 0);
}

// --- interpolation and node values ---

/// The fields of the interpolation tests: a P2 velocity (2 copies), a P1 pressure, and an H(curl) field with 2 copies.
template <class T>
struct Fields {
  static void ux(PointsIn<T, 2> x, MatrixOut<T> values) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) values(0, q) = std::sin(x(0, q)) + x(1, q);
  }
  static void uy(PointsIn<T, 2> x, MatrixOut<T> values) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) values(0, q) = x(0, q) * x(1, q) - T(1);
  }
  static void e0(PointsIn<T, 2> x, MatrixOut<T> values) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      values(0, q) = x(1, q);
      values(1, q) = -x(0, q) * x(0, q);
    }
  }
  static void e1(PointsIn<T, 2> x, MatrixOut<T> values) {
    for (Eigen::Index q = 0; q < x.cols(); ++q) {
      values(0, q) = T(1) + x(0, q) * x(1, q);
      values(1, q) = std::cos(x(1, q));
    }
  }
  /// The velocity: ux in row 0, uy in row 1.
  static void velocity(PointsIn<T, 2> x, MatrixOut<T> values) {
    ux(x, values.topRows(1));
    uy(x, values.bottomRows(1));
  }
  /// Both H(curl) copies: e0 in rows 0 and 1, e1 in rows 2 and 3.
  static void curl_pair(PointsIn<T, 2> x, MatrixOut<T> values) {
    e0(x, values.topRows(2));
    e1(x, values.bottomRows(2));
  }
};

template <class T>
T max_difference(const Vector<T>& a, const Vector<T>& b) {
  return a.size() == 0 ? T(0) : (a - b).cwiseAbs().maxCoeff();
}

TYPED_TEST(SpaceProduct, InterpolateCopyByCopy) {
  using T = TypeParam;
  using F = Fields<T>;
  const Mesh<T, 2> mesh = shuffled(mixed_mesh<T>());
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> n1(mesh, Family::N1, 1);
  // The references: module 3, one copy at a time.
  const Vector<T> ux = interpolate(p2, F::ux);
  const Vector<T> uy = interpolate(p2, F::uy);
  const Vector<T> e0 = interpolate(n1, F::e0);
  const Vector<T> e1 = interpolate(n1, F::e1);
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&p2, 2}, {&p1, 1}, {&n1, 2}}, numbering);
    const std::string where = numbering == Numbering::by_component ? "by component" : "by node";
    const Vector<T> start = sentinel<T>(product.num_dofs());
    Vector<T> u = start;
    interpolate(product, 0, F::velocity, u);
    EXPECT_LE(max_difference<T>(product.component(u, 0, 0), ux), value_tolerance<T>()) << where;
    EXPECT_LE(max_difference<T>(product.component(u, 0, 1), uy), value_tolerance<T>()) << where;
    // The other fields are left unchanged.
    EXPECT_EQ(u.segment(product.offset(1), product.num_dofs() - product.offset(1)),
              start.segment(product.offset(1), product.num_dofs() - product.offset(1)))
        << where;
    interpolate(product, 2, F::curl_pair, u);
    EXPECT_LE(max_difference<T>(product.component(u, 2, 0), e0), value_tolerance<T>()) << where;
    EXPECT_LE(max_difference<T>(product.component(u, 2, 1), e1), value_tolerance<T>()) << where;
    EXPECT_EQ(u.segment(product.offset(1), product.size(1)), start.segment(product.offset(1), product.size(1)))
        << where;
    EXPECT_LE(max_difference<T>(product.component(u, 0, 1), uy), value_tolerance<T>()) << where;
  }
}

TYPED_TEST(SpaceProduct, FunctionCalledOncePerCopy) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(2, 2);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  int calls = 0;
  const auto counted = [&calls](PointsIn<T, 2> x, MatrixOut<T> values) {
    ++calls;
    values.setZero();
    for (Eigen::Index q = 0; q < x.cols(); ++q) values(0, q) = x(0, q);
  };
  Vector<T> scalar(p2.num_dofs());
  interpolate(p2, counted, scalar);
  const int module_3 = calls;
  ASSERT_GT(module_3, 0);
  const ProductSpace<T, 2> product({{&p2, 3}});
  Vector<T> u(product.num_dofs());
  calls = 0;
  interpolate(product, 0, counted, u);
  EXPECT_EQ(calls, 3 * module_3);
}

TYPED_TEST(SpaceProduct, InterpolateOnTheBoundary) {
  using T = TypeParam;
  using F = Fields<T>;
  Mesh<T, 2> mesh = triangle_grid<T>(2, 2);
  colour_left(mesh);
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> n1(mesh, Family::N1, 1);
  for (const std::vector<int>& colors : {std::vector<int>{}, std::vector<int>{1}}) {
    for (const Numbering numbering : {Numbering::by_node, Numbering::by_component}) {
      const ProductSpace<T, 2> product({{&n1, 2}, {&p2, 2}}, numbering);
      const std::string where = std::string(numbering == Numbering::by_component ? "by component" : "by node") +
                                (colors.empty() ? ", every boundary facet" : ", colour 1");
      const Vector<T> start = sentinel<T>(product.num_dofs());
      Vector<T> u = start;
      interpolate_boundary(product, 1, F::velocity, u, colors);
      interpolate_boundary(product, 0, F::curl_pair, u, colors);
      // The references: module 3 on each copy of the start vector.
      const auto expected = [&](int f, int k, auto&& g) {
        Vector<T> part = product.component(start, f, k);
        interpolate_boundary(product.space(f), g, part, colors);
        return part;
      };
      EXPECT_LE(max_difference<T>(product.component(u, 1, 0), expected(1, 0, F::ux)), value_tolerance<T>()) << where;
      EXPECT_LE(max_difference<T>(product.component(u, 1, 1), expected(1, 1, F::uy)), value_tolerance<T>()) << where;
      EXPECT_LE(max_difference<T>(product.component(u, 0, 0), expected(0, 0, F::e0)), value_tolerance<T>()) << where;
      EXPECT_LE(max_difference<T>(product.component(u, 0, 1), expected(0, 1, F::e1)), value_tolerance<T>()) << where;
      // Only the boundary DOFs are written.
      const std::vector<Index> boundary = p2.boundary_dofs(colors);
      int changed = 0;
      for (Index j = 0; j < p2.num_dofs(); ++j) {
        const bool on_boundary = std::find(boundary.begin(), boundary.end(), j) != boundary.end();
        for (int k = 0; k < 2; ++k) {
          const Index d = product.dof(1, k, j);
          if (!on_boundary) EXPECT_EQ(u(d), start(d)) << where << ", DOF " << j;
          changed += u(d) != start(d) ? 1 : 0;
        }
      }
      EXPECT_GT(changed, 0) << where;
    }
  }
  // The colours select fewer DOFs than the whole boundary.
  EXPECT_LT(p2.boundary_dofs({1}).size(), p2.boundary_dofs().size());
}

TYPED_TEST(SpaceProduct, NodeValuesOfAVectorField) {
  using T = TypeParam;
  using F = Fields<T>;
  const Mesh<T, 2> mesh = shuffled(mixed_mesh<T>());
  const FunctionSpace<T, 2> p2(mesh, Family::Lagrange, 2);
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> n1(mesh, Family::N1, 1);
  for (const Numbering numbering : {Numbering::by_component, Numbering::by_node}) {
    const ProductSpace<T, 2> product({{&p1, 1}, {&p2, 2}, {&n1, 2}}, numbering);
    Vector<T> u = sentinel<T>(product.num_dofs());
    interpolate(product, 1, F::velocity, u);
    interpolate(product, 2, F::curl_pair, u);
    const Matrix<T> velocity = node_values(product, 1, u);
    ASSERT_EQ(velocity.rows(), 2);
    ASSERT_EQ(velocity.cols(), mesh.num_nodes());
    EXPECT_EQ(velocity.row(0), node_values(p2, Vector<T>(product.component(u, 1, 0))));
    EXPECT_EQ(velocity.row(1), node_values(p2, Vector<T>(product.component(u, 1, 1))));
    // At the nodes (P2 interpolates exactly at the vertices): the velocity itself.
    Matrix<T> exact(2, mesh.num_nodes());
    F::velocity(mesh.nodes(), exact);
    EXPECT_LE((velocity - exact).cwiseAbs().maxCoeff(), value_tolerance<T>());
    const Matrix<T> pair = node_values(product, 2, u);
    ASSERT_EQ(pair.rows(), 4);
    EXPECT_EQ(pair.topRows(2), node_values(n1, Vector<T>(product.component(u, 2, 0))));
    EXPECT_EQ(pair.bottomRows(2), node_values(n1, Vector<T>(product.component(u, 2, 1))));
    const Matrix<T> pressure = node_values(product, 0, u);
    EXPECT_EQ(pressure, node_values(p1, Vector<T>(product.component(u, 0, 0))));
  }
}

// --- assembly ---

TYPED_TEST(SpaceProduct, MassMatrixInBothNumberings) {
  using T = TypeParam;
  // The mass matrix of a product is block diagonal, one block per copy, each the mass matrix of the space of its field;
  // the two numberings give the same matrix with permuted rows and columns.
  const Mesh<T, 2> mesh = refine(triangle_grid<T>(2, 2), {0, 5}, Conformity::non_conforming).mesh;
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  const FunctionSpace<T, 2> rt(mesh, Family::RT, 0);
  const std::vector<Field<T, 2>> fields{{&p1, 2}, {&rt, 1}, {&p0, 3}};
  const ProductSpace<T, 2> by_component(fields);
  const ProductSpace<T, 2> by_node(fields, Numbering::by_node);
  const Matrix<T> A = mass(by_component);
  const Matrix<T> B = mass(by_node);
  Matrix<T> expected = Matrix<T>::Zero(A.rows(), A.cols());
  Eigen::VectorXi permutation(A.rows());
  for (int f = 0; f < 3; ++f) {
    const Matrix<T> M = mass(by_component.space(f));
    for (int k = 0; k < by_component.copies(f); ++k)
      for (Index i = 0; i < M.rows(); ++i) {
        permutation(by_component.dof(f, k, i)) = static_cast<int>(by_node.dof(f, k, i));
        for (Index j = 0; j < M.cols(); ++j) expected(by_component.dof(f, k, i), by_component.dof(f, k, j)) = M(i, j);
      }
  }
  EXPECT_LE((A - expected).cwiseAbs().maxCoeff(), value_tolerance<T>() * scale_of(expected));
  Matrix<T> permuted(A.rows(), A.cols());
  for (Index i = 0; i < A.rows(); ++i)
    for (Index j = 0; j < A.cols(); ++j) permuted(i, j) = B(permutation(i), permutation(j));
  EXPECT_EQ(permuted, A);
}

// --- errors ---

TYPED_TEST(SpaceProduct, Errors) {
  using T = TypeParam;
  const Mesh<T, 2> mesh = triangle_grid<T>(1, 1);
  const Mesh<T, 2> copy = mesh.clone();
  const FunctionSpace<T, 2> p1(mesh, Family::Lagrange, 1);
  const FunctionSpace<T, 2> p0(mesh, Family::DG, 0);
  const FunctionSpace<T, 2> elsewhere(copy, Family::Lagrange, 1);
  EXPECT_EQ(error_of([] { ProductSpace<T, 2> product(std::vector<Field<T, 2>>{}); }),
            "fe: ProductSpace: the list of fields is empty");
  EXPECT_EQ(error_of([&] { ProductSpace<T, 2> product({{&p1, 2}, {nullptr, 1}}); }),
            "fe: ProductSpace: field 1 has no space (a null pointer)");
  EXPECT_EQ(error_of([&] { ProductSpace<T, 2> product({{&p1, 0}}); }),
            "fe: ProductSpace: field 0 has 0 copies; a field needs at least one");
  EXPECT_EQ(error_of([&] { ProductSpace<T, 2> product({{&p1, 2}, {&elsewhere, 1}}); }),
            "fe: ProductSpace: the spaces of fields 0 and 1 are on different mesh objects; a product lies on one mesh");

  const ProductSpace<T, 2> product({{&p1, 2}, {&p0, 1}});
  EXPECT_EQ(error_of([&] { product.space(2); }), "fe: ProductSpace::space: field 2 out of range (2 fields)");
  EXPECT_EQ(error_of([&] { product.copies(-1); }), "fe: ProductSpace::copies: field -1 out of range (2 fields)");
  EXPECT_TRUE(contains(error_of([&] { product.offset(2); }), "ProductSpace::offset: field 2"));
  EXPECT_TRUE(contains(error_of([&] { product.size(2); }), "ProductSpace::size: field 2"));
  EXPECT_EQ(error_of([&] { product.dof(0, 2, 0); }),
            "fe: ProductSpace::dof: copy 2 of field 0 out of range (2 copies)");
  EXPECT_EQ(error_of([&] { product.dof(1, 1, 0); }), "fe: ProductSpace::dof: copy 1 of field 1 out of range (1 copy)");
  EXPECT_EQ(error_of([&] { product.dof(0, 1, 4); }),
            "fe: ProductSpace::dof: DOF 4 of the space of field 0 out of range (4 DOFs)");
  EXPECT_TRUE(contains(error_of([&] { product.dof(0, 0, -1); }), "DOF -1"));

  Vector<T> u = Vector<T>::Zero(9);
  EXPECT_EQ(error_of([&] { product.component(u, 0, 0); }),
            "fe: ProductSpace::component: u has 9 entries, expected the 10 DOFs of the product");
  Vector<T> v = Vector<T>::Zero(10);
  EXPECT_EQ(error_of([&] { product.component(v, 0, 2); }),
            "fe: ProductSpace::component: copy 2 of field 0 out of range (2 copies)");
  EXPECT_TRUE(contains(error_of([&] { product.component(v, 3, 0); }), "ProductSpace::component: field 3"));

  ProductValues<T, 2> values(product);
  EXPECT_EQ(error_of([&] { values.field(2); }), "fe: ProductValues::field: field 2 out of range (2 fields)");
  EXPECT_EQ(error_of([&] { values.row(1, 1); }), "fe: ProductValues::row: copy 1 of field 1 out of range (1 copy)");
  EXPECT_TRUE(contains(error_of([&] { values.reinit(2, quadrature<T, 2>(Shape::triangle, 1)); }), "cell"));

  const auto f = [](PointsIn<T, 2>, MatrixOut<T> out) { out.setZero(); };
  EXPECT_EQ(error_of([&] { interpolate(product, 0, f, u); }),
            "fe: interpolate: u has 9 entries, expected the 10 DOFs of the product");
  EXPECT_EQ(error_of([&] { interpolate_boundary(product, 0, f, u); }),
            "fe: interpolate_boundary: u has 9 entries, expected the 10 DOFs of the product");
  EXPECT_EQ(error_of([&] { node_values(product, 0, u); }),
            "fe: node_values: u has 9 entries, expected the 10 DOFs of the product");
  EXPECT_TRUE(contains(error_of([&] { interpolate(product, 2, f, v); }), "field 2 out of range"));
  EXPECT_TRUE(contains(error_of([&] { node_values(product, -1, v); }), "field -1 out of range"));
}

}  // namespace
}  // namespace fe
