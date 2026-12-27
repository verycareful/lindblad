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

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

// =============================================================================
// state_analysis - how a pure state is entangled
// =============================================================================
// The Schmidt decomposition of a state across any split of its qubits, the three-tangle
// of a state on three, the standard form of a state up to one-qubit gates, and whether
// two states differ only by those. Computed under strict floating point with no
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

// -----------------------------------------------------------------------------
// StandardForm - one representative of a state up to local unitaries
// -----------------------------------------------------------------------------
// state = e^(i·phase) · (locals[n-1] ⊗ ... ⊗ locals[0]) |ψ⟩
struct StandardForm {
    Statevector state;
    std::vector<std::array<Complex128, 4>> locals;  // on qubit q, row-major
    double phase = 0.0;
};

// 2^-26, the square root of eps. See StandardFormOptions::atol.
inline constexpr double DEFAULT_STANDARD_FORM_ATOL = 0x1p-26;

struct StandardFormOptions {
    ValidationOptions validation{};

    // What counts as zero, in three places:
    //   - a reduced state whose eigenvalues are at most this far apart is maximally mixed,
    //     and refused
    //   - an amplitude of at most this size fixes no phase
    //   - an angle within this of the open end of its range is moved to the other end
    //
    // An error d in the state moves the form by about d / t when the smallest gap or
    // amplitude it relies on is t, and passing over an amplitude of size t costs about t.
    // For a state known to rounding, the square root of eps makes the two equal: the form
    // is then good to about 1e-8 at worst, and to rounding for a state whose gaps and
    // amplitudes are not small. For a state known to d, use the square root of d.
    double atol = DEFAULT_STANDARD_FORM_ATOL;
};

// -----------------------------------------------------------------------------
// LuVerdict, LuReason, LuOptions, LuResult - equivalence under one-qubit gates
// -----------------------------------------------------------------------------
// The distance between two states |ψ⟩ and |φ⟩ is the least
// ‖ |ψ⟩ - e^(iα)·(U[n-1] ⊗ ... ⊗ U[0])|φ⟩ ‖ over all one-qubit gates U and phases α.
//
//   Equivalent    gates that reach LuOptions::atol are in the result.
//   Inequivalent  no gates reach it.
//   Undecided     neither was shown. It says nothing about which is likelier.
enum class LuVerdict { Equivalent, Inequivalent, Undecided };

// What the verdict rests on.
//
//   Rebuilt              Equivalent: the gates were applied and the distance measured.
//   InvariantDiffers     Inequivalent: a number that one-qubit gates cannot change differs by
//                        more than atol allows.
//   CandidatesExhausted  Inequivalent: the axes of every qubit are fixed, and none of the ways
//                        that leaves to turn |φ⟩ into |ψ⟩ works.
//   FreeRotation         Undecided: some qubit has no axis that the invariants could show, as
//                        each qubit of a Bell pair, and the random search found no gates.
//   GapTooSmall          Undecided: there is an axis, or a difference, but it is too small
//                        next to atol to be relied on. A smaller atol can decide it when the
//                        states are known that well.
enum class LuReason {
    Rebuilt,
    InvariantDiffers,
    CandidatesExhausted,
    FreeRotation,
    GapTooSmall
};

// The enumerators' names, for diagnostics.
constexpr const char* to_string(LuVerdict v) noexcept {
    switch (v) {
        case LuVerdict::Equivalent:   return "Equivalent";
        case LuVerdict::Inequivalent: return "Inequivalent";
        case LuVerdict::Undecided:    return "Undecided";
    }
    return "LuVerdict(?)";
}
constexpr const char* to_string(LuReason r) noexcept {
    switch (r) {
        case LuReason::Rebuilt:             return "Rebuilt";
        case LuReason::InvariantDiffers:    return "InvariantDiffers";
        case LuReason::CandidatesExhausted: return "CandidatesExhausted";
        case LuReason::FreeRotation:        return "FreeRotation";
        case LuReason::GapTooSmall:         return "GapTooSmall";
    }
    return "LuReason(?)";
}

// The most qubits local_unitary_equivalence takes under QubitLimit::Enforce, and under
// QubitLimit::Lift. locally_equivalent takes gates on half as many.
inline constexpr int ENFORCED_MAX_LU_QUBITS = 8;
inline constexpr int LIFTED_MAX_LU_QUBITS = 10;
inline constexpr int max_lu_qubits(QubitLimit limit) {
    return limit == QubitLimit::Lift ? LIFTED_MAX_LU_QUBITS : ENFORCED_MAX_LU_QUBITS;
}

// Among 432 kinds of three-qubit gates, the hardest that needs the search is found by 4267 of
// 40000 starts. At the lower 95% limit of that rate, this many all miss with a chance below
// 10⁻⁶. A state that is a product of such parts is harder: their rates multiply.
inline constexpr int DEFAULT_LU_STARTS = 130;
inline constexpr std::uint64_t DEFAULT_LU_SEED = 1;

struct LuOptions {
    ValidationOptions validation{};

    // The largest distance that counts as equal. Both verdicts are about it: a pair a little
    // further apart is Inequivalent when that can be shown, and Undecided otherwise. For
    // states known to an error d, use a few times d.
    double atol = DEFAULT_PHYSICAL_ATOL;

    // Random starts of the search that runs when the axes do not decide. It can only find
    // Equivalent: with too few, an equivalent pair can come out Undecided, never Inequivalent.
    // 0 leaves the search out.
    int starts = DEFAULT_LU_STARTS;

    // Of those starts. The same seed gives the same result; 0 draws one from
    // std::random_device.
    std::uint64_t seed = DEFAULT_LU_SEED;

    QubitLimit qubit_limit = QubitLimit::Enforce;
};

struct LuResult {
    LuVerdict verdict = LuVerdict::Undecided;
    LuReason reason = LuReason::FreeRotation;
    std::string detail;  // the numbers behind the reason, as text
    // The least distance that was reached: at most atol for Equivalent. Infinity when no
    // gates were tried.
    double error = std::numeric_limits<double>::infinity();
    // |ψ⟩ = e^(i·phase)·(locals[n-1] ⊗ ... ⊗ locals[0])|φ⟩ to within error. The gates have
    // determinant 1 and are row-major. Empty unless Equivalent.
    double phase = 0.0;
    std::vector<std::array<Complex128, 4>> locals;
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

// -----------------------------------------------------------------------------
// standard_form
// -----------------------------------------------------------------------------
//   sv      = a state none of whose one-qubit reduced states is maximally mixed
//   options = see StandardFormOptions
//
// The same state for every state that differs from sv by one-qubit gates and a global
// phase, after Kraus, Phys. Rev. Lett. 104, 020504 (2010):
//   - the reduced state of every qubit is diagonal, with the larger eigenvalue first
//   - going through the amplitudes in the order of their index, each one whose phase the
//     earlier ones leave free is real and positive. Where they leave d values for it,
//     2π/d apart, it has the one in (-π/d, π/d].
//
// The locals need not be the same for two such states: a gate that leaves the state alone
// can always be added.
//
// InvalidArgument when a reduced state is maximally mixed, since the form is then not
// unique. That is every qubit of the state of a gate (choi_state), and of GHZ. Use
// local_unitary_equivalence for those, and to decide whether two states are equivalent
// at all: two forms are equal only to within an error that depends on the state (see
// StandardFormOptions::atol).
//
// The phases are solved for in exact integers, so that the rounding does not grow with d,
// which runs into the thousands for a state with few amplitudes on many qubits.
// RuntimeFailure when those integers pass 60 bits.
//
// Tested: the locals rebuild the form from sv to within 64·n·eps in norm. The forms of two
// copies of a state with n + 4 random amplitudes, on up to 18 qubits, are within 1e-11.
StandardForm standard_form(const Statevector& sv, const StandardFormOptions& options = {});

// -----------------------------------------------------------------------------
// local_unitary_equivalence
// -----------------------------------------------------------------------------
//   psi, phi = states on the same number of qubits, 1 to
//              max_lu_qubits(options.qubit_limit)
//   options  = see LuOptions
//
// Whether two states differ only by one-qubit gates and a global phase, and by which. A
// permutation of the qubits is not tried.
//
// First, each qubit's axes are read off sums of squared correlations, which one-qubit gates
// can only rotate (after Kraus, Phys. Rev. A 82, 032121 (2010)). When every qubit has one,
// what is left is which axes are turned over, 2^n ways, and a system of equations for the
// phases, solved in integers modulo 2π. That decides without chance. Otherwise gates are
// searched for from random starts.
//
// Inequivalent is a proof up to the rounding bounds used: every step assumes that gates
// within atol exist, carries the error that allows, and stops at a contradiction.
//
// When the axes decide, it takes about a millisecond at 6 qubits, 10 at 8 and 100 at 10. A
// search that finds nothing takes about 0.1 s at 8 qubits and 1 s at 10, and longer for states
// on which it converges slowly.
//
// InvalidArgument when the widths differ or an option is out of range. RuntimeFailure when
// states let through by the policy make the correlations overflow.
LuResult local_unitary_equivalence(const Statevector& psi, const Statevector& phi,
                                   const LuOptions& options = {});

}  // namespace QuantumInfo
}  // namespace lindblad
