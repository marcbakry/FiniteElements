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

## Optional dependency: openffm

The option `FE_USE_FFM` (OFF by default) compiles the file `modules/bem/src/ffm.cpp` with the headers of openffm, a C++ implementation of the Fast Free Memory method, from the folder given by `FE_FFM_DIR`. The framework contains no copy of openffm and never downloads it. A library `fe_bem` built with the option contains compiled code of openffm, to which its licence applies:

> MIT License
>
> Copyright (c) 2026 marcbakry

The complete text of the licence is in the file `LICENSE` of openffm, and must go with the binaries. Without the option, nothing of openffm is used.

## Optional dependency: oneTBB

The option `FE_USE_TBB` (OFF by default) runs the threads of the modules `linalg` and `bem` on oneAPI Threading Building Blocks (https://github.com/uxlfoundation/oneTBB), Apache License 2.0. It compiles the file `modules/linalg/src/threads.cpp` with the headers of an installed oneTBB, and the programs link its library. The framework contains no copy of oneTBB and never downloads it. A library `fe_linalg` built with the option contains code of these headers, to which the licence applies. Without the option, nothing of oneTBB is used.

## Optional dependencies: BLAS and LAPACK

The option `FE_USE_LAPACK` (OFF by default) runs Eigen's dense kernels on an installed BLAS and LAPACK library, which the programs link. The framework contains no copy of these libraries and never downloads them. Their licences apply to the programs that are distributed with them. CMake accepts any library, such as:

- OpenBLAS (https://github.com/OpenMathLib/OpenBLAS), BSD 3-Clause License.
- The reference LAPACK (https://github.com/Reference-LAPACK/lapack), a modified BSD License.
- Intel oneAPI Math Kernel Library (oneMKL), Intel Simplified Software License, a proprietary licence.
- Accelerate, a part of macOS.

Without the option, nothing of them is used.

## Dependencies downloaded by CMake

- Eigen 5 (https://gitlab.com/libeigen/eigen), Mozilla Public License 2.0. When CMake downloads it (no Eigen 5 installed), it is installed together with the framework.
- GoogleTest (https://github.com/google/googletest), BSD 3-Clause License. Used by the tests only, never installed.
