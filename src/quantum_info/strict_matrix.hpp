// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// strict_matrix.hpp - small complex matrices for the units under strict
// floating point
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.
//
// The linker keeps one copy of an inline function, whichever file it came from.
// Arithmetic shared with a file under the project's flags, std::complex and
// Eigen's products included, could therefore run as compiled there. These
// functions exist in strict files alone, so every copy of them is strict.

#include "lindblad/constants.hpp"
#include "lindblad/types.hpp"

#include <array>
#include <cmath>
#include <cstddef>

namespace lindblad {
namespace detail {
namespace strict {

struct Cx {
    double re = 0.0, im = 0.0;
};

inline Cx operator+(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
inline Cx operator-(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }
inline Cx operator*(Cx a, Cx b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
inline Cx operator*(double s, Cx a) { return {s * a.re, s * a.im}; }
inline Cx conj(Cx a) { return {a.re, -a.im}; }
inline double norm_sq(Cx a) { return a.re * a.re + a.im * a.im; }

// e^(i·angle)
inline Cx unit(double angle) { return {std::cos(angle), std::sin(angle)}; }

// N x N, row-major.
template <int N>
struct Mat {
    Cx a[N][N];
};
using Mat2 = Mat<2>;
using Mat4 = Mat<4>;

template <int N>
Mat<N> operator*(const Mat<N>& x, const Mat<N>& y) {
    Mat<N> out;
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < N; ++k)
            for (int j = 0; j < N; ++j)
                out.a[i][j] = out.a[i][j] + x.a[i][k] * y.a[k][j];
    return out;
}

template <int N>
Mat<N> transpose(const Mat<N>& x) {
    Mat<N> out;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) out.a[i][j] = x.a[j][i];
    return out;
}

template <int N>
Mat<N> adjoint(const Mat<N>& x) {
    Mat<N> out;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) out.a[i][j] = conj(x.a[j][i]);
    return out;
}

// data = N·N entries, row-major
template <int N>
Mat<N> load(const Complex128* data) {
    Mat<N> out;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            out.a[i][j] = {data[i * N + j].real, data[i * N + j].imag};
    return out;
}

template <int N>
std::array<Complex128, static_cast<std::size_t>(N) * N> store(const Mat<N>& x) {
    std::array<Complex128, static_cast<std::size_t>(N) * N> out;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            Complex128& z = out[static_cast<std::size_t>(i) * N + j];
            z.real = x.a[i][j].re;
            z.imag = x.a[i][j].im;
        }
    }
    return out;
}

// By 2 x 2 minors of the upper and the lower two rows.
inline Cx determinant(const Mat4& m) {
    const auto minor = [&m](int row, int c0, int c1) {
        return m.a[row][c0] * m.a[row + 1][c1] - m.a[row][c1] * m.a[row + 1][c0];
    };
    return minor(0, 0, 1) * minor(2, 2, 3) - minor(0, 0, 2) * minor(2, 1, 3) +
           minor(0, 0, 3) * minor(2, 1, 2) + minor(0, 1, 2) * minor(2, 0, 3) -
           minor(0, 1, 3) * minor(2, 0, 2) + minor(0, 2, 3) * minor(2, 0, 1);
}

// high ⊗ low: `high` acts on qubit 1 and `low` on qubit 0.
inline Mat4 kron(const Mat2& high, const Mat2& low) {
    Mat4 out;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out.a[i][j] = high.a[i / 2][j / 2] * low.a[i % 2][j % 2];
    return out;
}

// The magic basis, in which a local gate of determinant 1 is real orthogonal
// and XX, YY and ZZ are diagonal.
inline Mat4 magic_basis() {
    constexpr double h = INV_SQRT2;
    Mat4 m;
    m.a[0][0] = {h, 0.0};
    m.a[0][3] = {0.0, h};
    m.a[1][1] = {0.0, h};
    m.a[1][2] = {h, 0.0};
    m.a[2][1] = {0.0, h};
    m.a[2][2] = {-h, 0.0};
    m.a[3][0] = {h, 0.0};
    m.a[3][3] = {0.0, -h};
    return m;
}

}  // namespace strict
}  // namespace detail
}  // namespace lindblad
