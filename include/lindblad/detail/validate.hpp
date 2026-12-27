// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/detail/report.hpp"
#include "lindblad/detail/text.hpp"
#include "lindblad/types.hpp"

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

// =============================================================================
// detail::validate — shared fail-loud checks for backend apply-primitives
// =============================================================================
// The low-level public primitives (gates::apply_*, DensityMatrix::apply_gate,
// StabilizerState gates, MPS gates, the qudit apply-primitives) touch raw memory
// via a caller-supplied index: `1ULL << q` for statevector kernels, `ipow(d, q)`
// strides for the qudit layer, direct tableau columns for Clifford. An
// out-of-range index there is undefined behaviour (shift-width overflow,
// out-of-bounds strided writes), not a loud error.
//
// These helpers make Class A (index bounds) and Class B (operand structure)
// fail-loud at every primitive, matching the circuit layer's contract
// (QuantumCircuit::validate_qubit): std::out_of_range for bounds,
// std::invalid_argument for structure, same message wording. They raise
// lindblad::OutOfRange and lindblad::InvalidArgument, which are those std
// types.
//
// Cost: each check is a handful of integer comparisons at the O(2^n) kernel
// entry, NOT per-amplitude. Next to the amplitude sweep it is a rounding error.
// The throw itself lives in a cold [[noreturn]] helper so the hot path is a
// single predict-not-taken branch.
//
// The checks throw, so any primitive that calls them must NOT be `noexcept`
// (a throw from a noexcept function calls std::terminate).

namespace lindblad {
namespace detail {

// -----------------------------------------------------------------------------
// Cold throw helpers (kept out-of-line-ish via [[noreturn]] so the check sites
// stay branch-only on the common path)
// -----------------------------------------------------------------------------

[[noreturn]] inline void throw_index_oor(const char* ctx, const char* noun,
                                         long long idx, long long n) {
    raise<OutOfRange>(ctx, std::string(noun) + " index " + std::to_string(idx) +
                               " out of range [0, " + std::to_string(n) + ")");
}

[[noreturn]] inline void throw_not_distinct(const char* ctx, const char* noun) {
    raise<InvalidArgument>(ctx, std::string(noun) + " must be distinct");
}

[[noreturn]] inline void throw_bad_size(const char* ctx, const char* what,
                                        long long expected, long long got) {
    raise<InvalidArgument>(ctx, std::string(what) + " must have " +
                                    std::to_string(expected) + " entries, got " +
                                    std::to_string(got));
}

[[noreturn]] inline void throw_structure(const char* ctx, const std::string& msg) {
    raise<InvalidArgument>(ctx, msg);
}

// -----------------------------------------------------------------------------
// Class A — index bounds (0 <= idx < n)
// -----------------------------------------------------------------------------

// Qubit index into an n-qubit register. `ctx` is the primitive name (a string
// literal), used to prefix the message, e.g. "h: qubit index 99 out of range
// [0, 3)".
inline void check_qubit(int q, int n, const char* ctx) {
    if (q < 0 || q >= n) throw_index_oor(ctx, "qubit", q, n);
}

// Qudit index into an n-qudit register.
inline void check_qudit(int q, int n, const char* ctx) {
    if (q < 0 || q >= n) throw_index_oor(ctx, "qudit", q, n);
}

// Every entry of a qubit list must be in range.
inline void check_qubits(const std::vector<int>& qs, int n, const char* ctx) {
    for (int q : qs)
        if (q < 0 || q >= n) throw_index_oor(ctx, "qubit", q, n);
}

// Every entry of a qudit list must be in range.
inline void check_qudits(const std::vector<int>& qs, int n, const char* ctx) {
    for (int q : qs)
        if (q < 0 || q >= n) throw_index_oor(ctx, "qudit", q, n);
}

// -----------------------------------------------------------------------------
// Class B — operand structure (distinctness, operand count, dimension match)
// -----------------------------------------------------------------------------

// Two operands that must not alias (a strided kernel over an aliased pair
// silently corrupts state).
inline void check_distinct2(int a, int b, const char* ctx,
                            const char* noun = "qubits") {
    if (a == b) throw_not_distinct(ctx, noun);
}

// Pairwise distinctness over a small operand list (O(k^2), k is the gate arity).
inline void check_all_distinct(const std::vector<int>& qs, const char* ctx,
                               const char* noun = "qubits") {
    for (size_t i = 0; i < qs.size(); ++i)
        for (size_t j = i + 1; j < qs.size(); ++j)
            if (qs[i] == qs[j]) throw_not_distinct(ctx, noun);
}

// A supplied dense matrix (row-major) acting on `k` qubits/qudits of local
// dimension `local_dim` must hold exactly (local_dim^k)^2 entries.
inline void check_matrix_dim(size_t got, size_t rows, const char* ctx,
                             const char* what = "matrix") {
    const size_t expected = rows * rows;
    if (got != expected)
        throw_bad_size(ctx, what, static_cast<long long>(expected),
                       static_cast<long long>(got));
}

// The widest operator whose size, (2^n)^2 entries, a size_t holds: 2n has to
// stay below its width.
inline constexpr int MAX_MATRIX_QUBITS =
    (std::numeric_limits<std::size_t>::digits - 1) / 2;

// The rows, 2^n_qubits, of an operator on `n_qubits` qubits. Refuses a width
// that has no such number, for which the shift would be undefined or the size
// would wrap to 0, the size of no data at all.
inline size_t matrix_rows(int n_qubits, const char* ctx) {
    if (n_qubits < 0 || n_qubits > MAX_MATRIX_QUBITS)
        throw_structure(ctx, "n_qubits must be in [0, " +
                                 std::to_string(MAX_MATRIX_QUBITS) + "], got " +
                                 std::to_string(n_qubits));
    return size_t{1} << n_qubits;
}

// The members of a DensityMatrix must describe one matrix: `dim` = 2^n_qubits rows
// and dim * dim entries. All three are public, so every call that reads one asks
// this first.
inline void check_density_matrix(int n_qubits, size_t dim, size_t entries,
                                 const char* ctx) {
    const size_t rows = matrix_rows(n_qubits, ctx);
    if (dim != rows)
        throw_structure(ctx, "a density matrix on " + std::to_string(n_qubits) +
                                 " qubits must have dim " + std::to_string(rows) +
                                 ", got " + std::to_string(dim));
    check_matrix_dim(entries, rows, ctx, "density matrix");
}

// A supplied vector/list must hold exactly `expected` entries.
inline void check_size(size_t got, size_t expected, const char* ctx,
                       const char* what) {
    if (got != expected)
        throw_bad_size(ctx, what, static_cast<long long>(expected),
                       static_cast<long long>(got));
}

// Generic structural predicate with a custom message tail.
inline void check_require(bool ok, const char* ctx, const std::string& msg) {
    if (!ok) throw_structure(ctx, msg);
}

// A circuit a simulator runs must have a qubit. A register of none has one
// state and one outcome, so a run of it computes nothing a caller could want,
// and every run() refuses it with this one wording, at every shot count,
// before it touches any state.
inline void check_circuit_has_qubits(int n_qubits, const char* ctx) {
    check_require(n_qubits >= 1, ctx,
                  "the circuit must have at least 1 qubit (got " +
                      std::to_string(n_qubits) + ")");
}

// The loss an MPS run accepts is a share of the state, so a value outside
// [0, 1], NaN included, has no meaning.
// max_loss = MPSSimulator::Options::max_loss, LocalBackend::Config::max_loss,
//            QuditMPS::max_loss or QuditMPSOptions::max_loss
inline void check_max_loss(const char* ctx, double max_loss) {
    check_require(is_finite_strict(max_loss) && max_loss >= 0.0 && max_loss <= 1.0, ctx,
                  "max_loss must be in [0, 1], got " + double_text(max_loss, 6));
}

// A channel must supply at least one Kraus operator.
//
// This is structural rather than physical, and so is checked here rather than
// left to the trace-preservation residual. Sum over no operators is the zero
// matrix, so an empty set fuses to an all-zero superoperator, zeroes the
// addressed sub-blocks of rho and drives the trace to 0. What comes back is
// not a state, and every expectation value, probability and fidelity read from
// it afterwards is meaningless.
//
// Being Class B, the rejection does not consult ValidationOptions. That is the
// point: Validation::Ignore means the caller accepts a channel whose physics is
// slightly off, and it must not be readable as consent to annihilate the state.
inline void check_kraus_nonempty(size_t n_ops, const char* ctx) {
    check_require(n_ops > 0, ctx, "channel has no Kraus operators");
}

} // namespace detail
} // namespace lindblad
