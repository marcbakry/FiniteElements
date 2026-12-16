#pragma once
/// \file
/// Includes every header of module linalg: the matrix formats and the solvers. The module needs Eigen and the three
/// base headers of module 0 only, so it can be used, and copied, without the rest of the framework.

#include "fe/linalg/block_matrix.hpp"
#include "fe/linalg/cluster_tree.hpp"
#include "fe/linalg/decomposition.hpp"
#include "fe/linalg/dense_matrix.hpp"
#include "fe/linalg/files.hpp"
#include "fe/linalg/generator.hpp"
#include "fe/linalg/gmres.hpp"
#include "fe/linalg/hmatrix.hpp"
#include "fe/linalg/memory.hpp"
#include "fe/linalg/options.hpp"
