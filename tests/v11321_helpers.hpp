// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// Helpers shared by the 1.1.32.1 suites, which pin automatic threading,
// cost-based fusion and parallel shots.
//
// Nothing here assumes how many threads, caches or processors the host has:
// a suite asks hw:: and skips, by name, what the host cannot show it.
//
// They are compiled once per test binary, in v11321_helpers.cpp.

#include "lindblad/circuit.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"

#include <cstddef>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace v11321 {

// =============================================================================
// Teams
// =============================================================================

// The team sizes a result is compared over: 1, 2, 3, 5 and every thread
// available, ascending, those this host does not have left out.
std::vector<int> teams();

// =============================================================================
// Bit-for-bit comparison
// =============================================================================
// True when both states hold the same bytes. A negative zero differs from a
// positive one, and a NaN equals itself.

bool same_bits(const lindblad::Statevector& a, const lindblad::Statevector& b);
bool same_bits(const lindblad::DensityMatrix& a, const lindblad::DensityMatrix& b);
// The whole tableau, destabilizers included: two tableaux of one stabilizer
// state can differ here.
bool same_bits(const lindblad::StabilizerState& a, const lindblad::StabilizerState& b);
// Every site tensor and its bonds. The chain's counters are not compared.
bool same_bits(const lindblad::MPSState& a, const lindblad::MPSState& b);

// =============================================================================
// Circuits
// =============================================================================
// Clifford throughout, so all four simulators run them. Qubit q is measured
// into clbit q. Clbit 0 reads 1 in every shot and clbit n - 1 is a fair coin,
// so a register read back to front shows.

// Runs shot by shot: a mid-circuit measure, two gates conditioned on it and a
// reset come before the measures.
// n      = qubits, 3 or more
// clbits = classical bits, n or more; the mid-circuit measure writes the
//          highest, which with clbits == n qubit n - 1 then overwrites
lindblad::QuantumCircuit trajectory(int n, int clbits);

// Sampled from one final state: measures at the end only.
// n = qubits, 3 or more
lindblad::QuantumCircuit terminal(int n);

// =============================================================================
// Costs
// =============================================================================

// Fusion costs under which a merged block is always cheaper than the gates it
// replaces.
lindblad::StatevectorSimulator::FusionCosts merging_costs();

// A coherent set of threading costs for team sizes 1 to available_threads().
// region_seconds = one parallel region, the same at every size
// pass_seconds   = seconds per amplitude of any pass on one thread; t threads
//                  take 1/t of it
lindblad::ThreadingCosts costs_with(double region_seconds, double pass_seconds);

// =============================================================================
// ScopedAffinity - the calling thread held to some processors for a scope
// =============================================================================
// Threads the caller starts while it lives inherit the mask. ok() is false
// where the platform has no such call, or refused it: the caller then skips.
class ScopedAffinity {
public:
    // processors = the numbering of hw::llc_domains()
    explicit ScopedAffinity(const std::vector<std::size_t>& processors);
    ~ScopedAffinity();
    ScopedAffinity(const ScopedAffinity&) = delete;
    ScopedAffinity& operator=(const ScopedAffinity&) = delete;

    bool ok() const noexcept { return ok_; }

private:
    struct Mask;
    std::unique_ptr<Mask> old_;
    bool ok_ = false;
};

// =============================================================================
// ScopedBlockTime - how long the calling thread's workers spin, for a scope
// =============================================================================
// LLVM's OpenMP runtime reports a block time of 0 once the process has more
// threads than processors, unless the calling thread set one. Where the runtime
// reports none (GCC's), there is none to hold and this does nothing.
#if defined(_OPENMP) && defined(KMP_VERSION_MAJOR)
class ScopedBlockTime {
public:
    explicit ScopedBlockTime(int ms) : previous_(kmp_get_blocktime()) { kmp_set_blocktime(ms); }
    ~ScopedBlockTime() { kmp_set_blocktime(previous_); }
    ScopedBlockTime(const ScopedBlockTime&) = delete;
    ScopedBlockTime& operator=(const ScopedBlockTime&) = delete;

private:
    int previous_;
};
#else
class ScopedBlockTime {
public:
    explicit ScopedBlockTime(int) {}
    ~ScopedBlockTime() {}
};
#endif

}  // namespace v11321
