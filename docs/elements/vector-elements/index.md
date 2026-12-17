# Evaluating H(div) and H(curl) elements

## `HdivElement<T, Dim>` (RT, BDM; Dim = 2 or 3)

For $n$ points, `bf(x)` gives the values, as a `size() x (Dim * n)` matrix, where the columns `Dim * q` to `Dim * q + Dim - 1` are the components at point $q$. `div_bf(x)` gives the divergences, as a `size() x n` matrix. `dof_directions()` is described in the section [Degrees of freedom](../members/degrees-of-freedom.md).

## `HcurlElement<T, Dim>` (N1, N2; Dim = 2 or 3)

For $n$ points, `bf(x)` gives the values, as a `size() x (Dim * n)` matrix. `curl_bf(x)` gives the curls. In 2D, the curl is the scalar $\partial u_y / \partial x - \partial u_x / \partial y$, and the result is a `size() x n` matrix; in 3D, the curl is a vector, and the result is a `size() x (3 * n)` matrix. `dof_directions()` is described in the section [Degrees of freedom](../members/degrees-of-freedom.md).

As for scalar elements, each function also has a non-allocating form: `bf(x, out)`, `div_bf(x, out)` and `curl_bf(x, out)`.

## Examples

```cpp
const fe::HdivElement<double, 2> rt(fe::Family::RT, fe::Shape::triangle, 0);  // RWG / RT0: 3 functions
const fe::PointMatrix<double, 2> x = Eigen::Vector2d(0.25, 0.25);
rt.bf(x);       // [0.25 0.25; 0.75 -0.25; 0.25 -0.75]: (u_x, u_y) of each function
rt.div_bf(x);   // (2, -2, 2)
rt.dof_directions();  // columns (1, 1), (1, 0), (0, -1): facet_normal of edges 0, 1, 2

// The lowest DOF is the flux: u = (1, 2) has fluxes 3, 1, -2 through the scaled normals.
const fe::PointMatrix<double, 2>& X = rt.interpolation_points();
fe::Vector<double> f(2 * X.cols());
for (Eigen::Index j = 0; j < X.cols(); ++j) f.segment<2>(2 * j) = Eigen::Vector2d(1, 2);
rt.interpolation_matrix() * f;   // (3, 1, -2)

const fe::HcurlElement<double, 3> ned(fe::Family::N1, fe::Shape::tetrahedron, 0);  // Whitney: 6 functions
const fe::PointMatrix<double, 3> y = Eigen::Vector3d(0.1, 0.2, 0.3);
ned.bf(y);                    // 6 x 3
ned.curl_bf(y);               // 6 x 3: row i is the curl of function i
ned.curl_bf(y).row(0);        // (2, 0, 0): edge 0 = (2, 3), curl = 2 grad(lambda_2) x grad(lambda_3)
```
