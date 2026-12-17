# Geometry of cells

The geometry of a cell is evaluated at reference points of its shape (a `Dim x n` matrix), or at the points of a quadrature rule of module 0. For a rule, the mesh evaluates the basis once per kind of cell and keeps it, so later calls only multiply it by the coordinates of the nodes. Each function either writes into storage given by the caller, or returns its result.

```cpp
fe::PointMatrix<double, 2> xi(2, 2);
xi << 0.5, 0.25,
    0.5, 0.25;
mesh.map(1, xi);  // the points F(xi) of the triangle, 2 x 2: (1.5, 0.75) and (1.25, 0.375)
const std::vector<fe::Jacobian<double, 2, 2>> J = mesh.jacobians(1, xi);  // J[0] = [1 0; 0.5 1]
fe::determinants(J);       // det J at each point: 1 1
fe::inverse_transposes(J); // J^-T at each point, which maps the reference gradients: [1 -0.5; 0 1]

// At the points of a rule, into storage allocated once
const fe::QuadratureRule<double, 2>& rule = fe::quadrature<double, 2>(fe::Shape::quadrangle, 2);
fe::Matrix<double> x(2, rule.size());
std::vector<fe::Jacobian<double, 2, 2>> jacobians;
fe::Vector<double> det;
mesh.map(0, rule, x);
mesh.jacobians(0, rule, jacobians);   // resized to the number of points; no allocation once large enough
fe::determinants(jacobians, det);
rule.weights().dot(det);              // 1: the area of the square
```

`fe::Jacobian<T, SpaceDim, Dim>` is the `SpaceDim x Dim` matrix $J$ whose column $a$ is the derivative $\partial F / \partial \xi_a$. On a surface or a line, `determinants` gives the area or length element $\sqrt{\det(J^T J)}$, and `inverse_transposes` gives $J (J^T J)^{-1}$, which maps the reference gradients to the tangential gradients.

`normals(cell, xi)` exists for lines in the plane and for surfaces in space, and returns the points and the unit normals. On a surface, the normal is

$$
n = \frac{J_0 \times J_1}{|J_0 \times J_1|},
$$

where $J_0$ and $J_1$ are the columns of $J$. On a line, it is the normal to the right of the line. The boundary of a mesh ([Meshes from meshes](derived-meshes.md)) is oriented outwards:

```cpp
const fe::DerivedMesh<double, 1, 2> skin = fe::boundary(mesh);
const auto [points, normals] = skin.mesh.normals(0, fe::PointMatrix<double, 1>::Constant(1, 1, 0.5));
// points (0.5, 0), normals (0, -1): the bottom of the square
```

`measure(cell)` integrates $|\det J|$. The result is exact when `Dim = SpaceDim`, because $\det J$ is then a polynomial; here it gives 1 and 0.5. The functions `size(cell, kind)` and `quality(indicator)` describe the cells. The sizes (`fe::CellSize`) are the following:

- `diameter`, the default, is the largest distance between two nodes. It is 1.11803 for the triangle.
- `min_edge` is the length of the shortest edge between vertices. It is 1 for the triangle.
- `equivalent` is $\mathrm{measure}^{1 / \mathrm{Dim}}$.

The qualities (`fe::Quality`) are 1 for the ideal cell:

- `scaled_jacobian` is $\min \det J / \max |\det J|$ over the nodes. It is negative or zero for an inverted cell.
- `mean_ratio` is the [Liu-Joe](../getting-started/references.md#meshes) mean ratio of the vertices. It is 1 and 0.989743 here. On quadrangles, hexahedra and prisms, it is the mean over the corner simplices, and the ideal prism is the right prism on an equilateral triangle, as high as its edges. It throws for pyramids.
- `edge_ratio` is the length of the shortest edge divided by the length of the longest edge. It is 1 and 0.894427 here.
- `radius_ratio` is Dim times the inradius divided by the circumradius. It exists for simplices only.
