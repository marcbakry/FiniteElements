# The module `elements`

!!! abstract "Module 1: `elements`"

    The CMake target is `fe::elements`, and the headers are `fe/elements/*.hpp`, which `fe/fe.hpp` includes. The CMake option is `FE_ENABLE_ELEMENTS`, and the module needs module 0, [`reference`](../reference/index.md). The examples of these pages are in `examples/user_guide_examples.cpp`, which ctest runs as `UserGuideExamples`.

This module defines the finite elements on the reference elements of module 0. An element is a set of basis functions with their degrees of freedom. The families are Lagrange, serendipity, discontinuous Galerkin, Raviart-Thomas, Brezzi-Douglas-Marini and Nédélec, of any order. The module evaluates the functions and their derivatives at reference points, interpolates a function, restricts an element to an edge or a face, and gives the matrices that make neighbouring cells agree. The module [`space`](../space/index.md) uses these elements on a mesh, and does most of this work for you.

- [Creating finite elements](creating/index.md) explains how to choose a family, an order and options, and how to create an element.
- [Members common to all elements](members/index.md) describes the functions that every element has.
- [Evaluating scalar elements](scalar-elements.md) describes the functions of the scalar elements.
- [Evaluating H(div) and H(curl) elements](vector-elements/index.md) describes the functions of the vector elements, and how to map them to a physical cell.
- [Derivative matrices](derivative-matrices.md) explains how to get the exact matrices of the gradient, the curl and the divergence.
