// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/operators.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <array>

// =============================================================================
// gate_analysis - what a two-qubit gate does, up to local gates
// =============================================================================
// The KAK decomposition of a two-qubit gate, its Weyl coordinates and its local
// invariants, computed under strict floating point with no contraction, so the
// error bounds below hold in every build.
//
// A local gate is a one-qubit gate on each qubit. Two gates that differ only by
// local gates before and after, and by a global phase, have the same Weyl
// coordinates and the same Makhlin invariants, and the other way round.
//
// Refused with InvalidArgument, whatever the validation options say:
//   - an operator that is not on two qubits, or whose data is not 16 entries
//   - an entry that is NaN or infinite
//   - a boundary_atol that is negative, NaN or infinite
// A matrix that is not unitary goes by the ValidationOptions. Repair::Attempt
// analyses the nearest unitary instead. RuntimeFailure when what was accepted
// still has no answer. No result is ever empty.
//
// eps = 2^-52. 'Tested' is a bound this library's tests hold the function to, on
// random gates and on the special points: evidence, not a proof.

namespace lindblad {

// -----------------------------------------------------------------------------
// Results
// -----------------------------------------------------------------------------

// The coordinates of the interaction exp(-i(kx·XX + ky·YY + kz·ZZ)), in radians,
// reduced so that each class of locally equivalent gates has one point:
//
//     π/4 >= kx >= ky >= |kz|
//
// CX and CZ are (π/4, 0, 0), iSWAP is (π/4, π/4, 0), SWAP is (π/4, π/4, π/4).
// The sign is that of the rotation gates, which take twice the coordinate: the
// interaction is RXX(2kx)·RYY(2ky)·RZZ(2kz). With exp(+i(...)) instead, the same
// class has kz of the opposite sign.
//
// At kx = π/4 the points with kz and -kz are the same class, and the one with
// kz >= 0 is returned (see KakOptions::boundary_atol).
struct WeylCoordinates {
    double kx = 0.0, ky = 0.0, kz = 0.0;
};

// U = e^(i·phase) · (V1 ⊗ V0) · exp(-i(kx·XX + ky·YY + kz·ZZ)) · (W1 ⊗ W0)
//
// Factor 0 acts on qubit 0 and factor 1 on qubit 1. The W factors act first.
// Each is a 2 x 2 unitary, row-major. phase is in [-π, π]. The coordinates are
// unique, but the phase and the factors are not: another choice can give the
// same gate.
struct KakDecomposition {
    double phase = 0.0;
    WeylCoordinates k;
    std::array<Complex128, 4> W0, W1, V0, V1;
};

// The two numbers that name a class of locally equivalent gates without a choice
// of representative. The identity is (1, 3), CX (0, 1), iSWAP (0, -1), SWAP
// (-1, -3).
struct MakhlinInvariants {
    Complex128 g1;
    double g2 = 0.0;
};

// -----------------------------------------------------------------------------
// Options
// -----------------------------------------------------------------------------
struct KakOptions {
    ValidationOptions validation{};

    // How far below π/4 kx still counts as on the boundary, in radians. There,
    // a point with kz < 0 is replaced by (π/2 - kx, ky, -kz), which is the same
    // class exactly, so kx can then exceed π/4 by at most this. Without it, two
    // copies of one gate that differ by rounding could return kz of opposite
    // signs. 0 joins the two only at kx = π/4 itself.
    //
    // A gate accepted with an error of validation.atol can carry a coordinate
    // error of that size. Raise this with it: for gates known to 1e-8, both
    // should be above 1e-8.
    double boundary_atol = DEFAULT_PHYSICAL_ATOL;
};

namespace QuantumInfo {

// -----------------------------------------------------------------------------
// kak_decomposition, weyl_coordinates
// -----------------------------------------------------------------------------
//   op      = a two-qubit gate
//   options = see KakOptions
//
// The gate is rebuilt from the result and compared with op before anything is
// returned. An entry that differs by more than 256·eps + 8·max|U†U - I|, or by
// more than 1e-6, throws RuntimeFailure under every policy: a matrix that far
// from unitary has no such decomposition.
//
// Tested: for a gate that is unitary to rounding, each coordinate is within
// 1024·eps of the true one.
KakDecomposition kak_decomposition(const Operator& op, const KakOptions& options = {});

// The coordinates of kak_decomposition(op, options), with the same refusals.
WeylCoordinates weyl_coordinates(const Operator& op, const KakOptions& options = {});

// -----------------------------------------------------------------------------
// makhlin_invariants
// -----------------------------------------------------------------------------
//   op         = a two-qubit gate
//   validation = what happens when op is not unitary
//
// With m = (M†UM)ᵀ(M†UM), where M is the magic basis:
//     g1 = tr²(m) / (16·det U)        g2 = Re[(tr²(m) - tr(m²)) / (4·det U)]
//
// The sign of Im g1 separates a gate from its inverse where they differ: it is
// -1/4 for √SWAP, at (π/8, π/8, π/8), and +1/4 for its inverse. In general it
// is -sin(4kx)·sin(4ky)·sin(4kz)/4.
//
// Computed from the matrix alone, without the decomposition. RuntimeFailure when
// det U is zero or too small to divide by, which a policy other than Throw can
// let through.
MakhlinInvariants makhlin_invariants(const Operator& op,
                                     const ValidationOptions& validation = {});

}  // namespace QuantumInfo
}  // namespace lindblad
