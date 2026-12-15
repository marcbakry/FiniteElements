#pragma once
/// \file
/// Includes every module of the framework.

// Module 0: reference elements, polynomials and quadrature
#include "fe/reference/orientation.hpp"
#include "fe/reference/polynomials.hpp"
#include "fe/reference/quadrature.hpp"
#include "fe/reference/reference_element.hpp"
#include "fe/reference/types.hpp"
#include "fe/reference/warning.hpp"

// Module 1: finite elements on the reference elements
#if __has_include("fe/elements/derivative_matrix.hpp")
#include "fe/elements/derivative_matrix.hpp"
#include "fe/elements/family.hpp"
#include "fe/elements/finite_element.hpp"
#include "fe/elements/scalar_element.hpp"
#include "fe/elements/vector_elements.hpp"
#endif

// Module 2: meshes
#if __has_include("fe/mesh/mesh.hpp")
#include "fe/mesh/geometry.hpp"
#include "fe/mesh/io.hpp"
#include "fe/mesh/mesh.hpp"
#include "fe/mesh/operations.hpp"
#include "fe/mesh/refinement.hpp"
#include "fe/mesh/types.hpp"
#endif

// Module 3: function spaces on meshes
#if __has_include("fe/space/function_space.hpp")
#include "fe/space/cell_values.hpp"
#include "fe/space/function_space.hpp"
#include "fe/space/operations.hpp"
#include "fe/space/product_space.hpp"
#endif

// Module 4: affine constraints on linear systems
#if __has_include("fe/constraints/affine_constraints.hpp")
#include "fe/constraints/affine_constraints.hpp"
#include "fe/constraints/linear_system.hpp"
#include "fe/constraints/space_constraints.hpp"
#endif

// Module 5: assembly of forms into matrices and right sides
#if __has_include("fe/assembly/forms.hpp")
#include "fe/assembly/assemble.hpp"
#include "fe/assembly/errors.hpp"
#include "fe/assembly/forms.hpp"
#include "fe/assembly/matrix_free.hpp"
#include "fe/assembly/system.hpp"
#endif

// Module linalg (project 6): matrix formats and solvers
#if __has_include("fe/linalg/linalg.hpp")
#include "fe/linalg/linalg.hpp"
#endif

// Module bem (project 6): boundary element methods
#if __has_include("fe/bem/bem.hpp")
#include "fe/bem/bem.hpp"
#endif
