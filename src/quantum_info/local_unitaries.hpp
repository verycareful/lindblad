// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// local_unitaries.hpp - one-qubit gates on a state, under strict floating point
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.

#include "strict_matrix.hpp"

#include "lindblad/statevector.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace lindblad {
namespace detail {
namespace strict {

using Amplitudes = std::vector<Cx>;

inline Amplitudes to_amplitudes(const Statevector& sv, double scale) {
    Amplitudes out(sv.dim);
    for (std::size_t i = 0; i < sv.dim; ++i)
        out[i] = {scale * sv.real_parts[i], scale * sv.imag_parts[i]};
    return out;
}

// Applies U to qubit q.
inline void apply_local(Amplitudes& v, const Mat2& U, int q) {
    const std::size_t bit = std::size_t{1} << q;
    for (std::size_t block = 0; block < v.size(); block += 2 * bit) {
        for (std::size_t i = block; i < block + bit; ++i) {
            const Cx a = v[i], b = v[i | bit];
            v[i] = U.a[0][0] * a + U.a[0][1] * b;
            v[i | bit] = U.a[1][0] * a + U.a[1][1] * b;
        }
    }
}

// Applies U[q] to every qubit q.
inline void apply_locals(Amplitudes& v, const std::vector<Mat2>& U) {
    for (std::size_t q = 0; q < U.size(); ++q) apply_local(v, U[q], static_cast<int>(q));
}

// diag(1, e^(i·angle))·U
inline Mat2 phased(const Mat2& U, double angle) {
    Mat2 out = U;
    for (Cx& z : out.a[1]) z = unit(angle) * z;
    return out;
}

inline double norm_of(const Amplitudes& v) {
    double sum = 0.0;
    for (const Cx& z : v) sum += norm_sq(z);
    return std::sqrt(sum);
}

}  // namespace strict
}  // namespace detail
}  // namespace lindblad
