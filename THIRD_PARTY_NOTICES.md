# Third-party notices

## Quadrature rules on the triangle and the tetrahedron

The tables `modules/reference/src/tables/triangle_tables.cpp` and `modules/reference/src/tables/tetrahedron_tables.cpp` are generated from the data of:

> Z. A. Worku, J. E. Hicken, D. W. Zingg, *Very high-order symmetric positive-interior quadrature rules on triangles and tetrahedra*, arXiv:2409.02027, 2024.

The data is distributed in the folder `pi_quadrature_data` of SummationByParts.jl (https://github.com/OptimalDesignLab/SummationByParts.jl). The files used, degrees 1 to 40 of `pi_quadrature_data/high_precision`, are copied in `tools/quadrature/data/worku_hicken_zingg/`. Their licence:

> The SummationByParts.jl package is licensed under the MIT "Expat" License:
>
> Copyright (c) 2015: Jason Hicken.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Dependencies downloaded by CMake

- Eigen 5 (https://gitlab.com/libeigen/eigen), Mozilla Public License 2.0. When CMake downloads it (no Eigen 5 installed), it is installed together with the framework.
- GoogleTest (https://github.com/google/googletest), BSD 3-Clause License. Used by the tests only, never installed.
