// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// joint_diagonalise.cpp - Jacobi over two symmetric matrices at once
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level
// CMakeLists.txt), so the rotations do not depend on the target.
//
// Diagonalising A alone and then B inside each group of equal eigenvalues of A
// needs a tolerance for 'equal', and every tolerance is wrong for some input:
// two eigenvalues just outside it leave A with eigenvectors that rounding has
// mixed, and B is far from diagonal in them. Choosing each rotation from both
// matrices needs no such decision. A pair that A cannot separate is separated
// by B, and a pair that neither separates is already diagonal in any basis.

#include "joint_diagonalise.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace lindblad {
namespace detail {

namespace {

constexpr int N = 4;

// The size below which a pair of off-diagonal entries counts as zero. It is
// absolute: the caller's matrices are the real and imaginary parts of a
// unitary, whose entries are at most 1.
constexpr double kNegligible = 16.0 * std::numeric_limits<double>::epsilon();

// A bound on the sweeps, not an expected count: convergence is quadratic and
// takes about five.
constexpr int kMaxSweeps = 30;

double off_diagonal_sq(const double (&A)[N][N], const double (&B)[N][N]) {
    double sum = 0.0;
    for (int p = 0; p < N; ++p)
        for (int q = p + 1; q < N; ++q)
            sum += A[p][q] * A[p][q] + B[p][q] * B[p][q];
    return sum;
}

// M <- M·J, with J the rotation by (c, s) in the plane (p, q).
void rotate_columns(double (&M)[N][N], int p, int q, double c, double s) {
    for (int i = 0; i < N; ++i) {
        const double x = M[i][p], y = M[i][q];
        M[i][p] = c * x + s * y;
        M[i][q] = c * y - s * x;
    }
}

// M <- JᵀMJ for a symmetric M.
void rotate_both_sides(double (&M)[N][N], int p, int q, double c, double s) {
    rotate_columns(M, p, q, c, s);
    for (int j = 0; j < N; ++j) {
        const double x = M[p][j], y = M[q][j];
        M[p][j] = c * x + s * y;
        M[q][j] = c * y - s * x;
    }
}

}  // namespace

void joint_diagonalise_4x4(const double* A, const double* B, double* O) {
    double a[N][N], b[N][N], o[N][N];
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            a[i][j] = 0.5 * (A[i * N + j] + A[j * N + i]);
            b[i][j] = 0.5 * (B[i * N + j] + B[j * N + i]);
            o[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    double off = off_diagonal_sq(a, b);
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool rotated = false;
        for (int p = 0; p < N - 1; ++p) {
            for (int q = p + 1; q < N; ++q) {
                if (std::hypot(a[p][q], b[p][q]) <= kNegligible) continue;
                rotated = true;

                // The rotation that minimises A_pq² + B_pq² (Cardoso and
                // Souloumiac 1996, for two real symmetric matrices). Dividing
                // the full angle by 4 puts it in [-π/4, π/4], the smaller of
                // the two that serve, which is what makes the sweeps converge.
                // The equivalent atan2(toff, ton + hypot(ton, toff)) / 2 is
                // atan2(0, 0) when the two diagonal entries are equal, as they
                // are for CX: no rotation, where π/4 is needed.
                const double da = a[p][p] - a[q][q], db = b[p][p] - b[q][q];
                const double oa = 2.0 * a[p][q], ob = 2.0 * b[p][q];
                const double ton = da * da + db * db - oa * oa - ob * ob;
                const double toff = 2.0 * (da * oa + db * ob);
                const double t = 0.25 * std::atan2(toff, ton);
                const double c = std::cos(t), s = std::sin(t);

                rotate_both_sides(a, p, q, c, s);
                rotate_both_sides(b, p, q, c, s);
                rotate_columns(o, p, q, c, s);
            }
        }
        if (!rotated) break;

        // Matrices that commute only approximately keep an off-diagonal part
        // that no rotation removes. Written so that a NaN ends it too.
        const double now = off_diagonal_sq(a, b);
        if (!(now < off)) break;
        off = now;
    }

    for (int i = 0; i < N; ++i) std::copy(o[i], o[i] + N, O + i * N);
}

}  // namespace detail
}  // namespace lindblad
