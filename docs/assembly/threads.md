# 37.6 Threads

The last argument of every `assemble` is a `fe::AssemblyOptions`, whose member `threads` is the number of threads that share the cells: 1 by default, and 0 for one per hardware thread. The threads compute the local matrices of consecutive cells and facets into buffers, and the buffers are added to the storage in the order of the cells. The result is therefore the same as with one thread, to the last bit, whatever the number of threads:

```cpp
const fe::Mesh<double, 2> mesh = square(64, fe::Shape::triangle);     // 8192 triangles
const fe::FunctionSpace<double, 2> V(mesh, fe::Family::Lagrange, 2);  // 16641 DOFs
auto a = fe::bilinear_form<double>(V, V, 4);
a.add(fe::Operator::grad, fe::Operator::grad, mesh).add(fe::Operator::value, fe::Operator::value, mesh);

Eigen::SparseMatrix<double> one, many;
fe::assemble(a, one);
fe::AssemblyOptions options;
options.threads = 0;  // one per hardware thread
fe::assemble(a, many, options);
// the values of one and many are identical
```

Each thread has its own values objects, so the kernels and the material functions are called by several threads at once on different cells. They must not modify shared data without synchronisation. An exception thrown by a kernel or a material function in any thread reaches the caller of `assemble`. The pattern of a sparse matrix is built by one thread, before the local matrices are computed.
