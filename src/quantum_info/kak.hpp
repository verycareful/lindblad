// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// kak.hpp - the KAK decomposition of a two-qubit gate
//
// INTERNAL header (src/, not include/). ConsolidateBlocks and the QASM
// exporters build their circuits from it, and gate_analysis.hpp is its public
// face.

#include "lindblad/types.hpp"

#include <array>
#include <optional>

namespace lindblad {
namespace detail {

// U = e^(i·phase) · (V1 ⊗ V0) · exp(-i(k₀·XX + k₁·YY + k₂·ZZ)) · (W1 ⊗ W0)
//
// Factor 0 acts on qubit 0 and every factor is 2 x 2, row-major and unitary.
// The sign in the exponent is that of the rotation gates, so the interaction is
// RXX(2k₀)·RYY(2k₁)·RZZ(2k₂). The public functions use exp(+i(...)).
//
// π/4 >= k₀ >= k₁ >= |k₂|, where each comparison between coordinates holds to
// within the call's order_atol. At k₀ = π/4 the points with k₂
// and -k₂ are the same gate up to local ones, and either may be returned.
struct KakCore {
    double phase;
    std::array<double, 3> k;
    std::array<Complex128, 4> W0, W1, V0, V1;
    double rebuild_error;  // max |U - the product above|, over the entries
};

// U          = 16 entries, row-major, qubit 0 the least significant bit
// allowed    = the largest rebuild_error accepted
// order_atol = two coordinates closer than this are left in the order they were
//              found. Exchanging them costs a Clifford on each side of both
//              qubits, which a circuit would pay for a difference of rounding;
//              0 orders them exactly.
//
// nullopt when no choice of signs and order is consistent, when a local factor
// cannot be computed, or when the product misses U by more than `allowed`. A U
// with a non-finite entry always gives nullopt.
std::optional<KakCore> kak_core(const Complex128* U, double allowed, double order_atol);

}  // namespace detail
}  // namespace lindblad
