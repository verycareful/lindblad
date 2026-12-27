// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// gate_states.cpp - a gate as a state, and split across a cut
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"

#include "analysis_checks.hpp"
#include "bipartition.hpp"

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

// 2^(bits/2)
double root_of_power(int bits) { return std::sqrt(std::ldexp(1.0, bits)); }

// Column k of a row-major matrix with `cols` columns, as an operator on n_qubits
// qubits whose entry (out, in) is at out·2^n_qubits + in, times `scale`.
// imag_sign = -1 conjugates it.
Operator column_operator(const std::vector<Complex128>& m, int cols, int k, int n_qubits,
                         double scale, double imag_sign) {
    std::vector<Complex128> data(std::size_t{1} << 2 * n_qubits);
    for (std::size_t i = 0; i < data.size(); ++i) {
        const Complex128& z = m[i * static_cast<std::size_t>(cols) + k];
        data[i].real = scale * z.real;
        data[i].imag = scale * imag_sign * z.imag;
    }
    return Operator(std::move(data), n_qubits);
}

}  // namespace

Statevector choi_state(const Operator& op, const ValidationOptions& validation) {
    constexpr const char* ctx = "QuantumInfo::choi_state";
    if (op.n_qubits < 1 || op.n_qubits > MAX_CHOI_QUBITS)
        detail::throw_structure(ctx, "the operator must be on 1 to " +
                                         std::to_string(MAX_CHOI_QUBITS) + " qubits, got " +
                                         std::to_string(op.n_qubits));
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    // The state, and the copy a repair makes.
    constexpr std::uint64_t kCopies = 2;
    detail::check_memory(detail::complex_bytes(kCopies * rows * rows), 0, ctx);
    std::vector<Complex128> storage;
    const Complex128* U =
        detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();

    const double root = root_of_power(op.n_qubits);
    Statevector out(2 * op.n_qubits);
    for (std::size_t in = 0; in < rows; ++in) {
        for (std::size_t o = 0; o < rows; ++o) {
            out.real_parts[in * rows + o] = U[o * rows + in].real / root;
            out.imag_parts[in * rows + o] = U[o * rows + in].imag / root;
        }
    }
    return out;
}

OperatorSchmidt operator_schmidt(const Operator& op, const std::vector<int>& subsystem,
                                 const SchmidtOptions& options) {
    constexpr const char* ctx = "QuantumInfo::operator_schmidt";
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    OperatorSchmidt out;
    out.rest = detail::complement_of(subsystem, op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    const int a_qubits = static_cast<int>(subsystem.size());
    const int b_qubits = static_cast<int>(out.rest.size());
    detail::check_split_size(2 * a_qubits, 2 * b_qubits, ctx);

    // U as a matrix M[(out_A, in_A), (out_B, in_B)], whose rows are the entries of an
    // operator on A and whose columns those of one on B. M = W·diag(S)·V†, so B[k] is
    // the conjugate of column k of V.
    const std::vector<std::size_t> on_a = detail::scattered_indices(subsystem);
    const std::vector<std::size_t> on_b = detail::scattered_indices(out.rest);
    std::vector<Complex128> matrix;
    matrix.reserve(op.data.size());
    for (const std::size_t out_a : on_a)
        for (const std::size_t in_a : on_a)
            for (const std::size_t out_b : on_b)
                for (const std::size_t in_b : on_b)
                    matrix.push_back(op.data[(out_a | out_b) * rows + (in_a | in_b)]);

    const linalg::Svd svd = detail::split_svd(matrix, 2 * a_qubits, 2 * b_qubits, options);
    // The columns have norm 1 and the factors 2^(qubits/2), so s takes what is left.
    const double root = root_of_power(op.n_qubits);
    out.s.reserve(svd.S.size());
    out.A.reserve(svd.S.size());
    out.B.reserve(svd.S.size());
    for (int k = 0; k < svd.k; ++k) {
        out.s.push_back(svd.S[k] / root);
        out.A.push_back(column_operator(svd.U, svd.k, k, a_qubits, root_of_power(a_qubits), 1.0));
        out.B.push_back(column_operator(svd.V, svd.k, k, b_qubits, root_of_power(b_qubits), -1.0));
    }
    out.method = svd.method;
    out.verified = svd.verified;
    return out;
}

}  // namespace QuantumInfo
}  // namespace lindblad
