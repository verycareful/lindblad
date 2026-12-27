// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// joint_diagonalise.hpp - one matrix of eigenvectors that diagonalises two
//
// INTERNAL header (src/, not include/).

#include "lindblad/types.hpp"

namespace lindblad {
namespace detail {

// Both functions write a matrix that is unitary to rounding whatever A and B hold,
// as a product of plane rotations. For a pair that commutes only to within d, the
// off-diagonal entries left behind are of the order of d. Nothing is reported when
// they are larger than a caller can use: the caller rebuilds its matrix and compares.
//
// The entries of A and B should be at most about 1, as those of the two parts of a
// unitary are: an off-diagonal entry of a few eps counts as zero.

// Finds a real orthogonal O (determinant +1 or -1) for which OᵀAO and OᵀBO are
// both diagonal.
//
//   A, B = n x n, row-major, real symmetric, and commuting: only then does such
//          an O exist. An antisymmetric part is averaged away, not reported.
//   n    = at least 1
//   O    = n x n, row-major, written in full. Column j is the common
//          eigenvector of the j-th diagonal entries, which are in no order.
void joint_diagonalise(const double* A, const double* B, int n, double* O);

// Finds a unitary Q with QᵀJQ = J, where J = [[0, -I], [I, 0]] in blocks of m, for
// which Q†AQ and Q†BQ are both diagonal.
//
//   A, B = 2m x 2m, row-major, commuting, Hermitian and self-dual: JAᵀJᵀ = A. Every
//          eigenvalue of such a matrix occurs twice. A part that breaks either
//          symmetry is averaged away, not reported.
//   m    = at least 1
//   Q    = 2m x 2m, row-major, written in full. Columns j and j + m belong to the
//          same eigenvalue, the j-th, which are in no order. Its blocks are
//          [[P, R], [-conj(R), conj(P)]] exactly, not to rounding.
void joint_diagonalise_selfdual(const Complex128* A, const Complex128* B, int m,
                                Complex128* Q);

}  // namespace detail
}  // namespace lindblad
