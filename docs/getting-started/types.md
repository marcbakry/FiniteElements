# 3. Common types

The common types are defined in `fe/reference/types.hpp`:

- `fe::PointMatrix<T, Dim>` is `Eigen::Matrix<T, Dim, Eigen::Dynamic>`. It holds a set of points, one per column.
- `fe::PointsIn<T, Dim>` is `Eigen::Ref<const PointMatrix<T, Dim>>`. It is the type of read-only input points, so a function can take a `PointMatrix`, some of its columns or an `Eigen::Map` without a copy.
- `fe::Matrix<T>` is `Eigen::Matrix<T, Dynamic, Dynamic>`, and it holds dense results.
- `fe::Vector<T>` is `Eigen::Matrix<T, Dynamic, 1>`, and it holds dense column vectors.
- `fe::MatrixOut<T>` is `Eigen::Ref<Matrix<T>>`. It is writable output storage that the caller allocates: a `Matrix`, some of its columns or a `Map`.
- `fe::Index` is `std::int64_t`. It holds global numbers, such as the numbers of the mesh vertices and of the global DOFs.
- `fe::Indices` is a read-only view with `size()`, `operator[]` and range-for. The library returns lists of local indices in this form, and their data stays alive as long as the program runs.
- `fe::Orders` holds one order, or one order per direction. It gives polynomial orders and degrees of exactness.

```cpp
// Three points of the plane, one per column.
fe::PointMatrix<double, 2> x(2, 3);
x << 0.0, 0.5, 1.0,   // first coordinates
     0.0, 0.5, 0.0;   // second coordinates
x.col(1);             // (0.5, 0.5): point 1
x(0, 2);              // 1: first coordinate of point 2

const fe::Orders same = 3;        // order 3 in every direction (implicit conversion from int)
const fe::Orders aniso{2, 3};     // quadrangle: order 2 along x, 3 along y
same.size();       // 1: one order given for every direction
same[1];           // 3: an order given once applies to every direction
aniso[1];          // 3
aniso.isotropic(); // false
```
