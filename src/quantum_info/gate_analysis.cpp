// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// gate_analysis.cpp - the public analysis of a two-qubit gate
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"

#include "kak.hpp"
#include "strict_matrix.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::strict::Cx;
using detail::strict::Mat2;
using detail::strict::Mat4;

constexpr std::size_t kRows = 4;

// The entries of a two-qubit operator that has passed every check, repaired
// into `storage` when the options ask for that.
//   ctx = the public function, named in a refusal
const Complex128* checked_gate(const Operator& op, const ValidationOptions& validation,
                               const char* ctx, std::vector<Complex128>& storage) {
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    if (rows != kRows)
        detail::throw_structure(ctx, "the operator must be on 2 qubits, got " +
                                         std::to_string(op.n_qubits));
    detail::check_matrix_dim(op.data.size(), rows, ctx, "operator");
    for (std::size_t i = 0; i < op.data.size(); ++i) {
        if (!is_finite_strict(op.data[i].real) || !is_finite_strict(op.data[i].imag))
            detail::throw_structure(ctx, "entry (" + std::to_string(i / rows) + ", " +
                                             std::to_string(i % rows) +
                                             ") is not finite");
    }
    return detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();
}

// m·P for the Paulis, on a 2 x 2 row-major factor.
Mat2 times_x(const Mat2& m) {
    return {{{m.a[0][1], m.a[0][0]}, {m.a[1][1], m.a[1][0]}}};
}
Mat2 times_z(const Mat2& m) {
    return {{{m.a[0][0], -1.0 * m.a[0][1]}, {m.a[1][0], -1.0 * m.a[1][1]}}};
}
Mat2 z_times(const Mat2& m) {
    return {{{m.a[0][0], m.a[0][1]}, {-1.0 * m.a[1][0], -1.0 * m.a[1][1]}}};
}
Mat2 y_times(const Mat2& m) {
    constexpr Cx minus_i{0.0, -1.0}, i{0.0, 1.0};
    return {{{minus_i * m.a[1][0], minus_i * m.a[1][1]}, {i * m.a[0][0], i * m.a[0][1]}}};
}

KakDecomposition decompose(const Operator& op, const KakOptions& options,
                           const char* ctx) {
    if (!is_finite_strict(options.boundary_atol) || options.boundary_atol < 0.0)
        detail::throw_structure(ctx, "boundary_atol must be finite and not negative, got " +
                                         detail::format_residual(options.boundary_atol));
    std::vector<Complex128> storage;
    const Complex128* U = checked_gate(op, options.validation, ctx, storage);

    // A matrix that misses unitarity by d is rebuilt from unitary factors to
    // within a small multiple of d. The cap refuses one for which that says
    // nothing.
    constexpr double kRounding = 256.0 * std::numeric_limits<double>::epsilon();
    constexpr double kPerDeviation = 8.0;
    constexpr double kCap = 1e-6;
    const double deviation = detail::unitarity_deviation(U, kRows);
    const double allowed = std::min(kRounding + kPerDeviation * deviation, kCap);
    const auto core = detail::kak_core(U, allowed, 0.0);
    if (!core)
        detail::raise<RuntimeFailure>(
            ctx, "no decomposition rebuilds the matrix to within " +
                     detail::format_residual(allowed) + " (" +
                     detail::UNITARITY.residual + " = " +
                     detail::format_residual(deviation) + ")");

    Mat2 W0 = detail::strict::load<2>(core->W0.data());
    Mat2 W1 = detail::strict::load<2>(core->W1.data());
    Mat2 V0 = detail::strict::load<2>(core->V0.data());
    Mat2 V1 = detail::strict::load<2>(core->V1.data());
    double phase = core->phase;

    // The core's exponent is negative. Z on qubit 1 anticommutes with XX and YY
    // and commutes with ZZ:
    //     exp(-i(a·XX + b·YY + c·ZZ)) = Z₁·exp(i(a·XX + b·YY - c·ZZ))·Z₁
    // The subtraction from 0 keeps a zero kz positive.
    WeylCoordinates k{core->k[0], core->k[1], 0.0 - core->k[2]};
    V1 = times_z(V1);
    W1 = z_times(W1);

    // exp(i·kx·XX) = i·XX·exp(i(kx - π/2)·XX), and conjugating by Y on qubit 1
    // negates the coefficients of XX and ZZ. XY = iZ on qubit 1, so the phase
    // moves by π in all.
    if (k.kz < 0.0 && k.kx >= PI_4 - options.boundary_atol) {
        k = {PI_2 - k.kx, k.ky, -k.kz};
        V0 = times_x(V0);
        V1 = times_z(V1);
        W1 = y_times(W1);
        phase += PI;
    }

    KakDecomposition out;
    out.phase = std::remainder(phase, TWO_PI);
    out.k = k;
    out.W0 = detail::strict::store(W0);
    out.W1 = detail::strict::store(W1);
    out.V0 = detail::strict::store(V0);
    out.V1 = detail::strict::store(V1);
    return out;
}

}  // namespace

KakDecomposition kak_decomposition(const Operator& op, const KakOptions& options) {
    return decompose(op, options, "QuantumInfo::kak_decomposition");
}

WeylCoordinates weyl_coordinates(const Operator& op, const KakOptions& options) {
    return decompose(op, options, "QuantumInfo::weyl_coordinates").k;
}

MakhlinInvariants makhlin_invariants(const Operator& op,
                                     const ValidationOptions& validation) {
    constexpr const char* ctx = "QuantumInfo::makhlin_invariants";
    std::vector<Complex128> storage;
    const Mat4 u = detail::strict::load<4>(checked_gate(op, validation, ctx, storage));

    const Mat4 basis = detail::strict::magic_basis();
    const Mat4 b = detail::strict::adjoint(basis) * u * basis;
    const Mat4 m = detail::strict::transpose(b) * b;
    Cx trace, trace_of_square;
    for (int i = 0; i < 4; ++i) {
        trace = trace + m.a[i][i];
        for (int j = 0; j < 4; ++j)
            trace_of_square = trace_of_square + m.a[i][j] * m.a[j][i];
    }

    const Cx det = detail::strict::determinant(u);
    const double det_sq = detail::strict::norm_sq(det);
    const Cx trace_sq = trace * trace;
    const Cx inverse = (1.0 / det_sq) * detail::strict::conj(det);
    const Cx g1 = (1.0 / 16.0) * (trace_sq * inverse);
    const Cx g2 = 0.25 * ((trace_sq - trace_of_square) * inverse);
    // Below the smallest normal number the division has lost its digits.
    if (!(det_sq >= std::numeric_limits<double>::min()) || !is_finite_strict(g1.re) ||
        !is_finite_strict(g1.im) || !is_finite_strict(g2.re))
        detail::raise<RuntimeFailure>(ctx, "the matrix has no invariants: |det U|² = " +
                                               detail::format_residual(det_sq));

    MakhlinInvariants out;
    out.g1 = Complex128(g1.re, g1.im);
    out.g2 = g2.re;
    return out;
}

}  // namespace QuantumInfo
}  // namespace lindblad
