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
#include "lindblad/state_analysis.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

// =============================================================================
// gate_analysis - what a gate does
// =============================================================================
// For a two-qubit gate: the KAK decomposition, the Weyl coordinates and the local
// invariants. For a gate on any number of qubits: its Pauli transfer matrix, the
// state that holds it, its Schmidt decomposition across a split of the qubits, and how
// much it entangles on average. And random gates to try them on. The analysis is computed under strict floating point
// with no contraction, so the error bounds below hold in every build. The random
// gates come from linalg::qr, whose last digits can differ between builds.
//
// A local gate is a one-qubit gate on each qubit. Two gates that differ only by
// local gates before and after, and by a global phase, have the same Weyl
// coordinates and the same Makhlin invariants, and the other way round.
//
// Refused with InvalidArgument, whatever the validation options say:
//   - an operator on a number of qubits the function does not take, or whose
//     data is not 4^n entries
//   - an entry that is NaN or infinite
//   - an option outside its range
//   - a subsystem that is empty, holds every qubit, or names one twice
// A qubit that does not exist throws OutOfRange.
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

// R[P,Q] = Tr(P·U·Q·U†) / 2^n for the Pauli strings P and Q on n qubits: column Q
// holds U·Q·U† written in Pauli strings. It is real, orthogonal when U is unitary,
// and the global phase of U drops out.
//
// A string's index is the sum over the qubits q of digit_q·4^q, with I, X, Y and
// Z as 0, 1, 2 and 3. On two qubits, X on qubit 0 alone is 1 and Z on qubit 1
// alone is 12.
struct PauliTransferMatrix {
    int n_qubits = 0;
    std::vector<double> data;  // 4^n x 4^n, row-major: R[P,Q] is data[P·4^n + Q]
};

// U = Σ_k s[k] · A[k] ⊗ B[k], where A[k] is on the qubits of `subsystem` and B[k] on
// those of `rest`.
//
// The factors are scaled as Pauli strings are: Tr(A[j]†·A[k]) = 2^|A| for j = k and 0
// otherwise, and the same for B. So Σ s[k]² = Tr(U†U) / 2^n, which is 1 for a unitary.
// CX has two terms of 1/√2 and SWAP four of 1/2, across their one split.
struct OperatorSchmidt {
    std::vector<double> s;       // min(4^|A|, 4^|B|) values, descending, zeros included
    std::vector<Operator> A, B;  // qubit i of A[k] is subsystem[i], of B[k] rest[i]
    std::vector<int> rest;       // the qubits not in subsystem, ascending
    // The kernel that produced it: the one asked for, or Jacobi after a repair.
    SVDMethod method = SVDMethod::BDC;
    // false only under SvdRejection::Ignore, for factors that failed the check.
    bool verified = true;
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

// The widest gate pauli_transfer_matrix takes under QubitLimit::Enforce, whose
// result is 128 MiB, and under QubitLimit::Lift, whose result is 32 GiB.
inline constexpr int ENFORCED_MAX_TRANSFER_QUBITS = 6;
inline constexpr int LIFTED_MAX_TRANSFER_QUBITS = 8;
inline constexpr int max_transfer_qubits(QubitLimit limit) {
    return limit == QubitLimit::Lift ? LIFTED_MAX_TRANSFER_QUBITS
                                     : ENFORCED_MAX_TRANSFER_QUBITS;
}

// The entries of the result a thread must get before another one helps, when
// TransferMatrixOptions::min_entries_per_thread is 0. An entry takes about 5 ns,
// so this is some 40 us of work, against the tens of microseconds it can take to
// start a team.
inline constexpr std::size_t DEFAULT_MIN_TRANSFER_ENTRIES_PER_THREAD = 8192;

struct TransferMatrixOptions {
    ValidationOptions validation{};

    // Lifting never bypasses max_memory_mb.
    QubitLimit qubit_limit = QubitLimit::Enforce;

    // The most OpenMP threads the call may use; 0 leaves OpenMP's own choice
    // (OMP_NUM_THREADS, else every core) and 1 is serial. Negative values are
    // refused. The result has the same bits on any number of threads.
    int max_parallel_threads = 0;

    // The call uses min(threads available, 16^n / this) threads, and runs
    // serially when that is one. 0 is DEFAULT_MIN_TRANSFER_ENTRIES_PER_THREAD.
    std::size_t min_entries_per_thread = 0;

    // The most memory the call may use, in MiB (2^20 bytes). 0 is automatic: the
    // memory this machine reports available, or FALLBACK_MEMORY_CAP_MB when it
    // gives no coherent reading. NO_MEMORY_CAP means no cap.
    std::uint64_t max_memory_mb = 0;
};

// The widest gate entangling_power takes under QubitLimit::Enforce, and under
// QubitLimit::Lift, where the mean over all splits takes seconds.
inline constexpr int ENFORCED_MAX_ENTANGLING_QUBITS = 6;
inline constexpr int LIFTED_MAX_ENTANGLING_QUBITS = 8;
inline constexpr int max_entangling_qubits(QubitLimit limit) {
    return limit == QubitLimit::Lift ? LIFTED_MAX_ENTANGLING_QUBITS
                                     : ENFORCED_MAX_ENTANGLING_QUBITS;
}

struct EntanglingPowerOptions {
    ValidationOptions validation{};
    QubitLimit qubit_limit = QubitLimit::Enforce;
};

// The widest gate choi_state takes: its state is on twice as many qubits.
inline constexpr int MAX_CHOI_QUBITS = 15;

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
// 1024·eps of the true one, or of the equivalent point (π/2 - kx, ky, -kz) in the
// two cases where rounding decides which of them is returned:
//   - kx is within boundary_atol of π/4 and kz is zero to rounding. The two points
//     then differ by at most 2·boundary_atol, in kx.
//   - π/4 - kx equals boundary_atol to rounding, whatever kz is. The two points
//     then have kz of opposite signs.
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
// |det U|² is zero, or too small or too large to divide by, which a policy other
// than Throw can let through.
MakhlinInvariants makhlin_invariants(const Operator& op,
                                     const ValidationOptions& validation = {});

// -----------------------------------------------------------------------------
// pauli_transfer_matrix
// -----------------------------------------------------------------------------
//   op      = a gate on up to max_transfer_qubits(options.qubit_limit) qubits
//   options = see TransferMatrixOptions
//
// A gate that is wider than that, or that needs more memory than the cap, is
// refused with InvalidArgument before anything is allocated. Under a validation
// policy that lets a matrix U that is not unitary through, the result is that of
// the map Q -> U·Q·U† and is not orthogonal. RuntimeFailure when its entries are so
// large that the products could overflow.
//
// The work grows as n·16^n, for 16^n entries. Tested: for a gate that is unitary
// to rounding, each entry is within 64·eps of the true one.
PauliTransferMatrix pauli_transfer_matrix(const Operator& op,
                                          const TransferMatrixOptions& options = {});

// -----------------------------------------------------------------------------
// choi_state
// -----------------------------------------------------------------------------
//   op         = a gate on 1 to MAX_CHOI_QUBITS qubits
//   validation = what happens when op is not unitary
//
// The state on 2n qubits that holds the gate: U applied to one half of n maximally
// entangled pairs. Qubits 0 to n-1 are the outputs of U and qubits n to 2n-1 its
// inputs:
//
//     amplitude[out + in·2^n] = U[out, in] / √(2^n)
//
// So a gate V on qubits 0 to n-1 turns the state of U into that of V·U, and V on
// qubits n to 2n-1 turns it into that of U·Vᵀ.
//
// Each amplitude is within 2·eps of the true one, relatively. Under a policy that
// lets a matrix that is not unitary through, the state has norm² Tr(U†U) / 2^n.
Statevector choi_state(const Operator& op, const ValidationOptions& validation = {});

// -----------------------------------------------------------------------------
// operator_schmidt
// -----------------------------------------------------------------------------
//   op        = a matrix on at least two qubits. Any finite one is decomposed,
//               unitary or not
//   subsystem = the qubits of the A side, in any order; bit i of an index into A[k]
//               is subsystem[i], so that circuit.unitary(A[k].data, subsystem) puts
//               a unitary factor back
//   options   = see SchmidtOptions
//
// The phases of A[k] and B[k] are not unique, only their product is. For a repeated
// coefficient, neither are the factors.
//
// With N = max(4^|A|, 4^|B|) and ‖·‖ the Frobenius norm, tested: the terms rebuild U
// to within 64·N·eps·‖U‖, and each s[k] is within 64·N·eps·s[0] of the true one.
// The second is the tolerance to count an operator Schmidt rank with. The time grows
// as max(4^|A|, 4^|B|)·min(4^|A|, 4^|B|)².
OperatorSchmidt operator_schmidt(const Operator& op, const std::vector<int>& subsystem,
                                 const SchmidtOptions& options = {});

// -----------------------------------------------------------------------------
// entangling_power
// -----------------------------------------------------------------------------
//   op        = a gate on 2 to max_entangling_qubits(options.qubit_limit) qubits
//   subsystem = the qubits of one side of a split, in any order. The other side gives
//               the same value
//   options   = the validation policy and the qubit limit
//
// How much the gate entangles an input that is not: the mean, over product states
// drawn uniformly on every qubit, of the one-tangle 2·(1 - Tr ρ²) of the output, where
// ρ is its reduced state on the subsystem. Without a subsystem, the mean of that over
// all 2^(n-1) - 1 splits of the qubits, which does not tell which split entangles.
//
// 0 for a local gate, 4/9 for CX and 10/27 for CCZ. For two qubits it is twice the
// value of the convention that takes 1 - Tr ρ². Local gates before and after, and a
// global phase, change nothing. Linowski, Rajchel-Mieldzioć and Życzkowski, J. Phys. A
// 53, 125303 (2020).
//
// The mean is exact, not sampled: four states of each qubit average as all of them do,
// so 4^n inputs are enough. The time grows by about 20 with each qubit. Tested: for a gate that is unitary to rounding, within
// 64·2^n·eps of the true value, so a gate that entangles nothing can return a value of
// that size, of either sign.
//
// Under a policy that lets a matrix that is not unitary through, ρ is not normalised
// and the value is only what the formula gives. RuntimeFailure when it overflows.
double entangling_power(const Operator& op, const EntanglingPowerOptions& options = {});
double entangling_power(const Operator& op, const std::vector<int>& subsystem,
                        const EntanglingPowerOptions& options = {});

// -----------------------------------------------------------------------------
// random_unitary, random_local_unitary
// -----------------------------------------------------------------------------
//   n_qubits = at least 1
//   seed     = the same seed gives the same gate; 0 draws one from
//              std::random_device
//
// random_unitary draws from the Haar measure, under which no gate is preferred
// over any other: multiplying the draw by a fixed unitary does not change its
// distribution. random_local_unitary puts an independent Haar draw on each qubit,
// so the gate entangles nothing.
//
// Refused with InvalidArgument: fewer than one qubit, and a matrix that, with the
// working copies it takes, does not fit in the memory this machine reports
// available. The time of random_unitary grows as 8^n.
//
// Tested up to 6 qubits: max|U†U - I| <= 64·2^n·eps. Across compilers and math
// libraries a seed gives the same gate to rounding, not to the bit.
Operator random_unitary(int n_qubits, std::uint64_t seed = 0);
Operator random_local_unitary(int n_qubits, std::uint64_t seed = 0);

}  // namespace QuantumInfo
}  // namespace lindblad
