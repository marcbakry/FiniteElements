# 2. Conventions

## Scalar type and dimension

Most functions and classes take two template parameters: `T`, which is `float` or `double`, and `Dim`, which goes from 0 to 3. `Dim` is the dimension of the reference element.

## Reference coordinates

Everything in modules 0 and 1 is defined on the reference elements of [section 4](../reference/reference-elements.md). Mapping a function to a physical cell is up to the caller, with the formulas of [section 11.4](../elements/vector-elements/mapping.md). The meshes of sections [14](../mesh/index.md) to [23](../mesh/refinement.md) give the maps and the Jacobians of their cells, and the function spaces of sections [25](../space/index.md) to [33](../space/performance.md) apply these formulas for you.

## Points are columns

A set of `n` points is a `Dim x n` matrix, with one point per column (`fe::PointMatrix`, [section 3](types.md)).

## One basis function per row

Every evaluation returns one row per basis function. Each point gets one column, or a block of columns for vector values and for derivatives. For $n$ points, the results are laid out as follows:

- The values of scalar elements (`bf`), and the results of `partial_bf`, `laplacian_bf`, `div_bf` and of `curl_bf` in 2D, have the size `size() x n`. Point $q$ is in column $q$.
- The values of vector elements (`bf`), the gradients (`grad_bf`) and the curls in 3D (`curl_bf`) have the size `size() x (Dim * n)`. Point $q$ is in the columns `Dim * q` to `Dim * q + Dim - 1`.
- The Hessians (`hessian_bf`) have the size `size() x (Dim^2 * n)`. Column `Dim^2 * q + Dim * a + b` holds the second derivative $\partial^2 / \partial x_a \, \partial x_b$ at point $q$.

## No copies

Reference elements, quadrature rules and the tables of the elements are built once, cached, and returned by reference. An element object is a light handle on shared tables, so copying it only copies a pointer.

## Errors

Errors throw `std::invalid_argument` with a message that starts with `fe: `. This happens, for example, for an invalid order, an unknown sub-entity, or a family that does not exist on a shape. A `std::logic_error` whose message starts with `fe internal error` would be a bug of the library.

## Threads

The caches are protected by locks, and the evaluations use scratch memory that belongs to each thread, so `const` objects can be shared between threads.
