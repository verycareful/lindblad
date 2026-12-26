// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// joint_diagonalise.hpp - one orthogonal matrix that diagonalises two
//
// INTERNAL header (src/, not include/).

namespace lindblad {
namespace detail {

// Finds a real orthogonal O (determinant +1 or -1) for which OᵀAO and OᵀBO are
// both diagonal.
//
//   A, B = 4 x 4, row-major, real symmetric, and commuting: only then does such
//          an O exist. An antisymmetric part is averaged away, not reported.
//   O    = 4 x 4, row-major, written in full. Column j is the common
//          eigenvector of the j-th diagonal entries, which are in no order.
//
// O is orthogonal to rounding whatever A and B hold, as a product of plane
// rotations. For a pair that commutes only to within d, the off-diagonal
// entries left behind are of the order of d. Nothing is reported when they are
// larger than a caller can use: the caller rebuilds its matrix from O and
// compares.
void joint_diagonalise_4x4(const double* A, const double* B, double* O);

}  // namespace detail
}  // namespace lindblad
