// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// state_analysis.cpp - the public analysis of a pure state
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/state_analysis.hpp"

#include "bipartition.hpp"

#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

// Refuses a state with an amplitude that is not finite, judges its norm, and
// returns the factor that a repair multiplies the amplitudes by: 1 without one.
//   ctx = the public function, named in a refusal
double checked_scale(const Statevector& sv, const ValidationOptions& validation,
                     const char* ctx) {
    for (std::size_t i = 0; i < sv.dim; ++i)
        if (!is_finite_strict(sv.real_parts[i]) || !is_finite_strict(sv.imag_parts[i]))
            detail::throw_structure(ctx, "amplitude " + std::to_string(i) + " is not finite");
    if (detail::measurement_unused(validation)) return 1.0;
    const double norm_sq = detail::state_norm_sq(sv.real_parts, sv.imag_parts, sv.dim);
    const bool repair = detail::check_normalized(norm_sq, validation, ctx) &&
                        detail::normalization_repairable(norm_sq, validation, ctx,
                                                         detail::STATE_NORMALIZATION);
    return repair ? 1.0 / std::sqrt(norm_sq) : 1.0;
}

// Column k of a row-major matrix with `cols` columns, as a state. imag_sign = -1
// conjugates it.
Statevector column_state(const std::vector<Complex128>& m, int cols, int k, int n_qubits,
                         double imag_sign) {
    // The input was accepted at its width, and either side is narrower.
    Statevector out(n_qubits, QubitLimit::Lift);
    for (std::size_t i = 0; i < out.dim; ++i) {
        const Complex128& z = m[i * static_cast<std::size_t>(cols) + k];
        out.real_parts[i] = z.real;
        out.imag_parts[i] = imag_sign * z.imag;
    }
    return out;
}

}  // namespace

StateSchmidt schmidt_decomposition(const Statevector& sv, const std::vector<int>& subsystem,
                                   const SchmidtOptions& options,
                                   const ValidationOptions& validation) {
    constexpr const char* ctx = "QuantumInfo::schmidt_decomposition";
    StateSchmidt out;
    out.rest = detail::complement_of(subsystem, sv.n_qubits, ctx);
    const int a_qubits = static_cast<int>(subsystem.size());
    const int b_qubits = static_cast<int>(out.rest.size());
    detail::check_split_size(a_qubits, b_qubits, ctx);
    const double scale = checked_scale(sv, validation, ctx);

    // |ψ⟩ as a matrix M[a, b]. M = U·diag(S)·V†, so b[k] is the conjugate of column
    // k of V.
    const std::vector<std::size_t> row = detail::scattered_indices(subsystem);
    const std::vector<std::size_t> col = detail::scattered_indices(out.rest);
    std::vector<Complex128> matrix;
    matrix.reserve(sv.dim);
    for (const std::size_t r : row)
        for (const std::size_t c : col)
            matrix.emplace_back(scale * sv.real_parts[r | c], scale * sv.imag_parts[r | c]);

    linalg::Svd svd = detail::split_svd(matrix, a_qubits, b_qubits, options);
    out.s = std::move(svd.S);
    out.a.reserve(out.s.size());
    out.b.reserve(out.s.size());
    for (int k = 0; k < svd.k; ++k) {
        out.a.push_back(column_state(svd.U, svd.k, k, a_qubits, 1.0));
        out.b.push_back(column_state(svd.V, svd.k, k, b_qubits, -1.0));
    }
    out.method = svd.method;
    out.verified = svd.verified;
    return out;
}

}  // namespace QuantumInfo
}  // namespace lindblad
