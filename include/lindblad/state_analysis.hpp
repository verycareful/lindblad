// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <vector>

// =============================================================================
// state_analysis - how a pure state is entangled
// =============================================================================
// The Schmidt decomposition of a state across any split of its qubits, and the
// three-tangle of a state on three. Computed under strict floating point with no
// contraction; the decomposition is that of linalg::svd.
//
// Refused with InvalidArgument, whatever the validation options say:
//   - a state on a number of qubits the function does not take
//   - an amplitude that is NaN or infinite
//   - a subsystem that is empty, holds every qubit, or names one twice
//   - a call that needs more memory than this machine reports available
// A qubit that does not exist throws OutOfRange. A state whose norm is not 1 goes
// by the ValidationOptions, and Repair::Attempt analyses the rescaled state. No
// result is ever empty.
//
// eps = 2^-52. 'Tested' is a bound this library's tests hold the function to:
// evidence, not a proof.

namespace lindblad {

// -----------------------------------------------------------------------------
// SchmidtOptions - the factorisation behind a Schmidt decomposition
// -----------------------------------------------------------------------------
// The settings of the MPS simulators, with the same names, defaults and meaning
// (SVDMethod, SvdRejection and SvdReport in types.hpp). They are handed to
// linalg::svd, which names itself in what it reports.
//
//   svd_method     the kernel. A coefficient far below the largest may have no
//                  correct digit with any of them but Jacobi, which is as accurate
//                  for small ones when the matrix is well conditioned up to a
//                  scaling of its rows or columns (linalg.hpp).
//   svd_rejection  what a factorisation that fails its check gets. WARNING: Ignore
//                  reports nothing, and only `verified` in the result tells that
//                  the terms may not rebuild the input.
//   svd_report     whether a repair is warned about.
//
// There is no svd_accept_gram: the Gram route loses small singular values, and here
// those are the result.
struct SchmidtOptions {
    SVDMethod svd_method = SVDMethod::BDC;
    SvdRejection svd_rejection = SvdRejection::Fix;
    SvdReport svd_report = SvdReport::Warn;
};

// |ψ⟩ = Σ_k s[k] · |a[k]⟩ ⊗ |b[k]⟩, where a[k] is on the qubits of `subsystem` and
// b[k] on those of `rest`. The a[k] are orthonormal, and so are the b[k]. The
// squares of s are the eigenvalues of the reduced state of either side, so they
// sum to 1 for a normalised state.
struct StateSchmidt {
    std::vector<double> s;          // min(2^|A|, 2^|B|) values, descending, zeros included
    std::vector<Statevector> a, b;  // qubit i of a[k] is subsystem[i], of b[k] rest[i]
    std::vector<int> rest;          // the qubits not in subsystem, ascending
    // The kernel that produced it: the one asked for, or Jacobi after a repair.
    SVDMethod method = SVDMethod::BDC;
    // false only under SvdRejection::Ignore, for factors that failed the check.
    bool verified = true;
};

namespace QuantumInfo {

// -----------------------------------------------------------------------------
// schmidt_decomposition
// -----------------------------------------------------------------------------
//   sv         = a state on at least two qubits
//   subsystem  = the qubits of one side, in any order; bit i of an index into a[k]
//                is subsystem[i]
//   options    = see SchmidtOptions
//   validation = what happens when sv is not normalised
//
// The phases of a[k] and b[k] are not unique, only their product is. For a repeated
// coefficient, neither are the states: any orthonormal basis of their space serves.
//
// With N = max(2^|A|, 2^|B|), tested: the terms rebuild |ψ⟩ to within
// 64·N·eps·‖ψ‖ in norm, and each s[k] is within 64·N·eps·s[0] of the true one.
// The second is the tolerance to count a Schmidt rank with.
StateSchmidt schmidt_decomposition(const Statevector& sv, const std::vector<int>& subsystem,
                                   const SchmidtOptions& options = {},
                                   const ValidationOptions& validation = {});

// -----------------------------------------------------------------------------
// three_tangle
// -----------------------------------------------------------------------------
//   sv         = a state on exactly three qubits
//   validation = what happens when sv is not normalised
//
// The entanglement shared by all three qubits and by no two of them, from 0 to 1:
// 4·|d1 - 2·d2 + 4·d3|, a polynomial of degree four in the amplitudes (Coffman, Kundu
// and Wootters, Phys. Rev. A 61, 052306 (2000)). It is 1 for GHZ and 0 for W and for
// any state that is a product across some split. Local unitaries, a permutation of the
// qubits and a global phase change nothing.
//
// Tested: within 64·eps of the true value for a state normalised to rounding. The
// bound is absolute, so a value of that size does not prove that the state is of the
// W type. RuntimeFailure when a state let through by the policy makes it overflow.
double three_tangle(const Statevector& sv, const ValidationOptions& validation = {});

}  // namespace QuantumInfo
}  // namespace lindblad
