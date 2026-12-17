# 20. Orientation and transformations

```cpp
mesh.reverse_orientation(1);  // nodes {1, 2, 4}: vertices 1 and 2 swapped, the geometry unchanged
mesh.orient();                // 1: the triangle is turned back, nodes {1, 4, 2}
mesh.translate(Eigen::Vector2d(-1, 0));
mesh.scale(2.0);              // about the origin (or about a given centre)
mesh.transform(Eigen::Rotation2D<double>(EIGEN_PI / 2).toRotationMatrix());  // x <- A x + b
// node 4 is now at (-1, 2)
```

`reverse_orientation(cell)`, or `reverse_orientation()` for every cell, permutes the nodes, high-order nodes included, by a reflection of the reference element. On simplices, vertices 1 and 2 are swapped; on lines, quadrangles and hexahedra, $x$ becomes $1 - x$. On prisms, vertices 1 and 2 are swapped, and so are vertices 4 and 5. On pyramids, vertices 1 and 3 are swapped.

`orient()` returns the number of cells that it reverses. With `Dim = SpaceDim`, every cell gets a positive $\det J$. On surfaces and lines, each connected part takes the orientation of its lowest-numbered cell, and a closed surface (or a closed line in the plane) is turned outwards. Open, non-orientable or non-manifold parts only give a warning ([section 13](../getting-started/warnings.md)).

A reflection, which is a `transform` with $\det A < 0$, reverses the orientation of the cells.
