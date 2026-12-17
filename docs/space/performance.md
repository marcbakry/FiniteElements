# 33. Threads and performance

## Threads

A space is read-only after construction, so several threads can share it. Each thread needs its own `CellValues`, because a `CellValues` keeps buffers and the state of its last `reinit`. A parallel assembly splits the cells among the threads, and each thread collects its own entries:

```cpp
const fe::FunctionSpace<double, 2> p2(fine, fe::Family::Lagrange, 2);
constexpr int num_threads = 4;
std::vector<std::vector<Eigen::Triplet<double>>> parts(num_threads);  // the entries of each thread
std::vector<std::thread> threads;
for (int t = 0; t < num_threads; ++t)
  threads.emplace_back([&p2, &parts, t] {
    fe::CellValues<double, 2> values(p2);  // one work object per thread; the space is shared
    const fe::Mesh<double, 2>& cells = p2.mesh();
    for (fe::Index c = t; c < cells.num_cells(); c += num_threads) {  // every num_threads-th cell
      values.reinit(c, fe::quadrature<double, 2>(cells.cell_shape(c), 4));
      const fe::MatrixView<double> B = values.bf().matrix();
      const fe::Matrix<double> local = B * values.weights().asDiagonal() * B.transpose();
      for (int i = 0; i < values.size(); ++i)
        for (int j = 0; j < values.size(); ++j)
          parts[static_cast<std::size_t>(t)].emplace_back(static_cast<int>(values.dofs()[i]),
                                                          static_cast<int>(values.dofs()[j]), local(i, j));
    }
  });
for (std::thread& thread : threads) thread.join();
std::vector<Eigen::Triplet<double>> entries;
for (const auto& part : parts) entries.insert(entries.end(), part.begin(), part.end());
// the same matrix as one thread
```

The first `reinit` with a new rule on a shape computes the basis at its points and stores it in the space. The store is protected by a lock, so threads can do this at the same time.

## Performance

The following points make the assembly fast:

- Use the rules of `fe::quadrature` with `reinit(cell, rule)`. The basis at their points is computed once per element and rule, and every later cell only multiplies it by its Jacobians. By contrast, `reinit(cell, xi)` and `reinit(cell, facet, eta)` evaluate the basis at each call.
- A `CellValues` computes a quantity the first time it is asked after a `reinit`, and only then. For example, a mass matrix never computes gradients.
- Reuse one `CellValues` for all the cells. Its buffers grow to the size of the largest cell, and then they stay.
- Build the local matrices with products of `p.matrix()` rather than with loops over the points. The products are 1.4 to 1.8 times faster in double, and up to 4 times faster in float.
- Most cells of Lagrange spaces have no sign change, no dense transform and no hanging facet. On such a cell, the rows are the functions of the element as they are, and nothing is copied or recombined.
