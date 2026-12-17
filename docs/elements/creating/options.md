# 8.2 Options

The options are given by `fe::ElementOptions{nodes, space}`. The member `nodes` (`fe::NodeFamily`) chooses the points:

- `standard`, the default, chooses the default points of the family, and it is replaced by the explicit value in the key of the element. It is allowed for every family.
- `equispaced` gives a closed lattice, with the vertices included. It is the default of Lagrange and Serendipity and the only choice of BDM_points and N2_points, and it is also allowed for DG_points.
- `equispaced_open` gives an open lattice, strictly inside the element; these are the [Graglia-Wilton-Peterson](../../getting-started/references.md#finite-elements) points of RT and N1. It is the default of RT_points and N1_points, and it is also allowed for DG_points.
- `gauss_lobatto` gives Gauss-Lobatto points. It is allowed for Lagrange, Serendipity and DG_points on the line, the quadrangle and the hexahedron.
- `gauss` gives Gauss points. It is allowed for DG_points on the line, the quadrangle and the hexahedron, and for RT_points and N1_points on the quadrangle and the hexahedron.
- `padua` gives points based on the [Padua points](../../getting-started/references.md#finite-elements), for $P_p$. It is the default and the only choice of DG_points with $P_p$ on the quadrangle and the hexahedron.

The member `space` (`fe::PolynomialSpace`) matters only for `DG` and `DG_points` on the quadrangle, the hexahedron, the prism and the pyramid. There it is either `tensor` (the default, the space of Lagrange: $Q_p$ on the first two) or `total_degree` ($P_p$). Elsewhere, the family fixes it. On the prism and the pyramid, only the points `standard` and `equispaced` are allowed (and `equispaced_open` for DG_points).

Orders per direction, such as `{2, 3}`, are possible only with the tensor spaces of the quadrangle and the hexahedron. These are the spaces of Lagrange, DG and DG_points with $Q_p$, and of RT, N1 and their point versions.
