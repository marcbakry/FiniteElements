# The module `reference`

!!! abstract "Module 0: `reference`"

    The CMake target is `fe::reference`, and the headers are `fe/reference/*.hpp`, which `fe/fe.hpp` includes. The CMake option is `FE_ENABLE_REFERENCE`, and the module needs Eigen only. The examples of these pages are in `examples/user_guide_examples.cpp`, which ctest runs as `UserGuideExamples`.

This module describes the shapes on which everything else is built: the point, the line, the triangle, the quadrangle, the tetrahedron, the hexahedron, the prism and the pyramid. It gives the vertices, the edges, the faces and the normals of each shape, the way in which two cells agree on a shared edge or face, the quadrature rules, and the orthonormal polynomials. It knows nothing about meshes: every point is a point of a reference element.

- [Section 4](reference-elements.md) describes the reference elements and the numbering of their sub-entities.
- [Section 5](orientation.md) describes the orientation of the edges and faces that several cells share.
- [Section 6](quadrature.md) describes the quadrature rules.
- [Section 7](polynomials.md) describes the orthonormal polynomials and the 1D tools.
