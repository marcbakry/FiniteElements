# 19. Projection onto a cell

`project(cell, x)` finds, for each point $x_j$, the reference point $\xi^*$ that minimises $|x_j - F(\xi)|$, and its image $F(\xi^*)$. For a point of a cell with `Dim = SpaceDim`, this is the inverse map; on a surface, it is the closest point of the cell. The search starts from the closest node or from the centroid. It uses Newton steps near the solution, damped Gauss-Newton steps elsewhere, and a line search.

```cpp
fe::PointMatrix<double, 2> x(2, 2);
x << 1.2, 3.0,
    0.3, 0.5;
const fe::Projection<double> inside = mesh.project(1, x);
// inside.xi:     (0.2, 0.2) and (1, 0): the second point is outside, its closest point is vertex 1
// inside.points: (1.2, 0.3) and (2, 0.5); inside.failures: 0
fe::ProjectionOptions<double> anywhere;
anywhere.inside = false;          // the map of the cell extended beyond it
mesh.project(1, x, anywhere).xi;  // (0.2, 0.2) and (2, -0.5)
```

`ProjectionOptions` also sets the tolerance on the steps (100 machine epsilons by default) and the maximum number of iterations (50). The writing version, `project(cell, x, xi, points, options)`, returns the number of points that did not converge.
