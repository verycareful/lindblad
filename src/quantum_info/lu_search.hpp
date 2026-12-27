// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// lu_search.hpp - one-qubit gates that bring one state as close as possible to another
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.

#include "local_unitaries.hpp"

#include <random>
#include <vector>

namespace lindblad {
namespace detail {

// One-qubit gates U, a phase, and ‖psi - e^(i·phase)·U·phi‖ as computed from them. The phase
// is the best one for these gates.
struct LocalMatch {
    std::vector<strict::Mat2> locals;
    double phase = 0.0;
    double distance = 0.0;
};

// The unitary factor of the polar decomposition of E, the unitary nearest to it. The identity
// for E = 0.
//   singular_sum = written: the sum of the singular values of E
strict::Mat2 unitary_factor(const strict::Mat2& E, double& singular_sum);

// Measures the given gates.
LocalMatch measured_match(const strict::Amplitudes& psi, const strict::Amplitudes& phi,
                          std::vector<strict::Mat2> locals);

// Brings a match that is already close to the nearest minimum of the distance, by damped
// Gauss-Newton steps on all gates and the phase at once. The distance never grows. Once it
// is within `enough`, steps are taken only while each at least halves it.
LocalMatch polished_match(const strict::Amplitudes& psi, const strict::Amplitudes& phi,
                          LocalMatch start, double enough);

// From one random start: replaces the gate on each qubit in turn by the best one for the
// others, so that |⟨psi|U|phi⟩| never falls, until it is near its largest value or stops
// growing. Near it, polishes. Two starts can end at different maxima.
LocalMatch searched_match(const strict::Amplitudes& psi, const strict::Amplitudes& phi,
                          int n_qubits, std::mt19937_64& rng, double enough);

}  // namespace detail
}  // namespace lindblad
