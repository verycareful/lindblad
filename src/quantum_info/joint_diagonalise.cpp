// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// joint_diagonalise.cpp - Jacobi over two matrices at once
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

#include "strict_matrix.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace lindblad {
namespace detail {

namespace {

using strict::Cx;

// The size below which a pair of off-diagonal entries counts as zero. It is
// absolute: the caller's matrices are the two parts of a unitary, whose entries
// are at most 1.
constexpr double kNegligible = 16.0 * std::numeric_limits<double>::epsilon();

// A bound on the sweeps, not an expected count: convergence is quadratic and
// takes about five for four rows and ten for 64.
constexpr int kMaxSweeps = 30;

// A quaternion u + w·j, which stands for the block [[u, w], [-conj(w), conj(u)]].
struct Quaternion {
    Cx u, w;
};

Quaternion operator+(const Quaternion& a, const Quaternion& b) {
    return {a.u + b.u, a.w + b.w};
}
Quaternion operator*(const Quaternion& a, const Quaternion& b) {
    return {a.u * b.u - a.w * strict::conj(b.w), a.u * b.w + a.w * strict::conj(b.u)};
}
Quaternion operator*(double s, const Quaternion& a) { return {s * a.u, s * a.w}; }
Quaternion conj(const Quaternion& a) { return {strict::conj(a.u), {-a.w.re, -a.w.im}}; }
double norm_sq(const Quaternion& a) { return strict::norm_sq(a.u) + strict::norm_sq(a.w); }
double real_part(const Quaternion& a) { return a.u.re; }

double conj(double a) { return a; }
double norm_sq(double a) { return a * a; }

// The rotation [[c, -conj(s)], [s, c]] of a pair of columns.
template <typename Scalar>
struct Rotation {
    double c;
    Scalar s;
};

// The rotation that minimises |A_pq|² + |B_pq|² for real symmetric matrices
// (Cardoso and Souloumiac 1996). Dividing the full angle by 4 puts it in
// [-π/4, π/4], the smaller of the two that serve, which is what makes the sweeps
// converge. The equivalent atan2(toff, ton + hypot(ton, toff)) / 2 is atan2(0, 0)
// when the two diagonal entries are equal, as they are for CX: no rotation, where
// π/4 is needed.
//   da, db = A_pp - A_qq and B_pp - B_qq
//   ap, bp = A_pq and B_pq
Rotation<double> best_rotation(double da, double db, double ap, double bp) {
    const double oa = 2.0 * ap, ob = 2.0 * bp;
    const double ton = da * da + db * db - oa * oa - ob * ob;
    const double toff = 2.0 * (da * oa + db * ob);
    const double t = 0.25 * std::atan2(toff, ton);
    return {std::cos(t), std::sin(t)};
}

// The same for Hermitian quaternion matrices. A rotation of the pair turns the
// 5-vector h = (A_pp - A_qq, 2·A_pq), the last four its real parts, and any unit
// vector v can be brought to the first axis. The best v is the leading eigenvector
// of hA·hAᵀ + hB·hBᵀ. That has rank two, so v = cos(t)·hA + sin(t)·hB up to its
// length, where t diagonalises the 2 x 2 matrix of the products of hA and hB. Of v
// and -v, the one with v₀ >= 0 is the smaller rotation.
Rotation<Quaternion> best_rotation(double da, double db, const Quaternion& ap,
                                   const Quaternion& bp) {
    const auto dot = [](const Quaternion& a, const Quaternion& b) {
        return a.u.re * b.u.re + a.u.im * b.u.im + a.w.re * b.w.re + a.w.im * b.w.im;
    };
    const double aa = da * da + 4.0 * norm_sq(ap), bb = db * db + 4.0 * norm_sq(bp);
    const double ab = da * db + 4.0 * dot(ap, bp);
    const double t = 0.5 * std::atan2(2.0 * ab, aa - bb);
    const double x = std::cos(t), y = std::sin(t);
    double v0 = x * da + y * db;
    Quaternion rest = (2.0 * x) * ap + (2.0 * y) * bp;
    // Not zero: the caller skips a pair whose off-diagonal entries both vanish, and
    // v is at least as long as the longer of hA and hB.
    const double length = std::sqrt(v0 * v0 + norm_sq(rest));
    const double scale = (v0 < 0.0 ? -1.0 : 1.0) / length;
    v0 *= scale;
    const double c = std::sqrt(0.5 * (1.0 + v0));
    return {c, conj((0.5 * scale / c) * rest)};
}

// Rows p and q of a matrix that is multiplied by the rotation's adjoint from the left.
template <typename Scalar>
void rotate_rows(Scalar* M, std::size_t n, std::size_t p, std::size_t q,
                 const Rotation<Scalar>& r) {
    const Scalar s_conj = conj(r.s), minus_s = -1.0 * r.s;
    Scalar *row_p = M + p * n, *row_q = M + q * n;
    for (std::size_t j = 0; j < n; ++j) {
        const Scalar x = row_p[j], y = row_q[j];
        row_p[j] = r.c * x + s_conj * y;
        row_q[j] = r.c * y + minus_s * x;
    }
}

// Columns p and q of a matrix that is multiplied by the rotation from the right.
template <typename Scalar>
void rotate_columns(Scalar* M, std::size_t n, std::size_t p, std::size_t q,
                    const Rotation<Scalar>& r) {
    const Scalar minus_s_conj = -1.0 * conj(r.s);
    for (std::size_t i = 0; i < n; ++i) {
        Scalar &at_p = M[i * n + p], &at_q = M[i * n + q];
        const Scalar x = at_p, y = at_q;
        at_p = r.c * x + y * r.s;
        at_q = r.c * y + x * minus_s_conj;
    }
}

double real_part(double a) { return a; }

template <typename Scalar>
double off_diagonal_sq(const Scalar* a, const Scalar* b, std::size_t n) {
    double sum = 0.0;
    for (std::size_t p = 0; p < n; ++p)
        for (std::size_t q = p + 1; q < n; ++q)
            sum += norm_sq(a[p * n + q]) + norm_sq(b[p * n + q]);
    return sum;
}

// Rotates until a and b, both Hermitian, are diagonal, and multiplies o by each
// rotation from the right.
template <typename Scalar>
void sweep_until_diagonal(Scalar* a, Scalar* b, Scalar* o, std::size_t n) {
    double off = off_diagonal_sq(a, b, n);
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool rotated = false;
        for (std::size_t p = 0; p + 1 < n; ++p) {
            for (std::size_t q = p + 1; q < n; ++q) {
                const Scalar ap = a[p * n + q], bp = b[p * n + q];
                if (std::sqrt(norm_sq(ap) + norm_sq(bp)) <= kNegligible) continue;
                rotated = true;
                const Rotation<Scalar> r =
                    best_rotation(real_part(a[p * n + p]) - real_part(a[q * n + q]),
                                  real_part(b[p * n + p]) - real_part(b[q * n + q]), ap, bp);
                for (Scalar* M : {a, b}) {
                    rotate_columns(M, n, p, q, r);
                    rotate_rows(M, n, p, q, r);
                }
                rotate_columns(o, n, p, q, r);
            }
        }
        if (!rotated) break;

        // Matrices that commute only approximately keep an off-diagonal part
        // that no rotation removes. Written so that a NaN ends it too.
        const double now = off_diagonal_sq(a, b, n);
        if (!(now < off)) break;
        off = now;
    }
}

// The quaternion matrix nearest to a 2m x 2m matrix that should be Hermitian and
// self-dual: the four entries that each quaternion fixes are averaged.
std::vector<Quaternion> load_selfdual(const Complex128* A, std::size_t m) {
    const auto at = [A, m](std::size_t i, std::size_t j) {
        const Complex128& z = A[i * 2 * m + j];
        return Cx{z.real, z.imag};
    };
    std::vector<Quaternion> out(m * m);
    for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) {
            out[p * m + q].u = 0.25 * (at(p, q) + strict::conj(at(q, p)) +
                                       strict::conj(at(p + m, q + m)) + at(q + m, p + m));
            out[p * m + q].w = 0.25 * (at(p, q + m) - strict::conj(at(p + m, q)) +
                                       strict::conj(at(q + m, p)) - at(q, p + m));
        }
    }
    return out;
}

}  // namespace

void joint_diagonalise(const double* A, const double* B, int n, double* O) {
    const std::size_t rows = static_cast<std::size_t>(n), entries = rows * rows;
    // The two-qubit case needs no allocation: a transpiler pass calls it per gate.
    constexpr std::size_t kOnStack = 16;
    std::array<double, 2 * kOnStack> stack;
    std::vector<double> heap(entries > kOnStack ? 2 * entries : 0);
    double* a = entries > kOnStack ? heap.data() : stack.data();
    double* b = a + entries;
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < rows; ++j) {
            a[i * rows + j] = 0.5 * (A[i * rows + j] + A[j * rows + i]);
            b[i * rows + j] = 0.5 * (B[i * rows + j] + B[j * rows + i]);
            O[i * rows + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    sweep_until_diagonal(a, b, O, rows);
}

void joint_diagonalise_selfdual(const Complex128* A, const Complex128* B, int m,
                                Complex128* Q) {
    const std::size_t rows = static_cast<std::size_t>(m);
    std::vector<Quaternion> a = load_selfdual(A, rows), b = load_selfdual(B, rows);
    std::vector<Quaternion> q(rows * rows);
    for (std::size_t i = 0; i < rows; ++i) q[i * rows + i].u.re = 1.0;
    sweep_until_diagonal(a.data(), b.data(), q.data(), rows);

    const auto put = [Q, rows](std::size_t i, std::size_t j, Cx z) {
        Q[i * 2 * rows + j].real = z.re;
        Q[i * 2 * rows + j].imag = z.im;
    };
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < rows; ++j) {
            const Quaternion& z = q[i * rows + j];
            put(i, j, z.u);
            put(i, j + rows, z.w);
            put(i + rows, j, {-z.w.re, z.w.im});
            put(i + rows, j + rows, strict::conj(z.u));
        }
    }
}

}  // namespace detail
}  // namespace lindblad
