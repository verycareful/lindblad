// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "v11321_helpers.hpp"

#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#if defined(__linux__)
#include <sched.h>
#endif

using namespace lindblad;

namespace v11321 {

// =============================================================================
// Teams
// =============================================================================

std::vector<int> teams() {
    const int available = static_cast<int>(hw::available_threads());
    std::vector<int> sizes{1, 2, 3, 5, available};
    std::erase_if(sizes, [available](int t) { return t > available; });
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

// =============================================================================
// Bit-for-bit comparison
// =============================================================================

namespace {

// The tableau's storage is private and nothing public returns it. Access
// checks do not apply to the arguments of an explicit instantiation, so one
// can hand a member pointer to a friend function: Expose defines, for each
// tag, the function the tag declares.
struct TableauBits {
    using type = std::vector<std::uint64_t> StabilizerState::*;
    friend type member_of(TableauBits);
};
struct TableauPhases {
    using type = std::vector<std::uint8_t> StabilizerState::*;
    friend type member_of(TableauPhases);
};
template <class Tag, typename Tag::type Member>
struct Expose {
    friend typename Tag::type member_of(Tag) { return Member; }
};
template struct Expose<TableauBits, &StabilizerState::tab>;
template struct Expose<TableauPhases, &StabilizerState::ph>;

bool same_bytes(const std::vector<Complex128>& a, const std::vector<Complex128>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(Complex128)) == 0);
}

}  // namespace

bool same_bits(const Statevector& a, const Statevector& b) {
    return a.n_qubits == b.n_qubits && a.dim == b.dim &&
           std::memcmp(a.real_parts, b.real_parts, a.dim * sizeof(double)) == 0 &&
           std::memcmp(a.imag_parts, b.imag_parts, a.dim * sizeof(double)) == 0;
}

bool same_bits(const DensityMatrix& a, const DensityMatrix& b) {
    return a.n_qubits == b.n_qubits && same_bytes(a.data, b.data);
}

bool same_bits(const StabilizerState& a, const StabilizerState& b) {
    const auto bits = member_of(TableauBits{});
    const auto phases = member_of(TableauPhases{});
    return a.n_qubits == b.n_qubits && a.*bits == b.*bits && a.*phases == b.*phases;
}

bool same_bits(const MPSState& a, const MPSState& b) {
    const std::vector<MPSTensor>& s = a.tensors();
    const std::vector<MPSTensor>& t = b.tensors();
    return std::equal(s.begin(), s.end(), t.begin(), t.end(),
                      [](const MPSTensor& x, const MPSTensor& y) {
                          return x.bond_left == y.bond_left && x.bond_right == y.bond_right &&
                                 same_bytes(x.data, y.data);
                      });
}

// =============================================================================
// Circuits
// =============================================================================

QuantumCircuit trajectory(int n, int clbits) {
    if (n < 3 || clbits < n)
        throw std::invalid_argument("v11321::trajectory needs n >= 3 and clbits >= n");
    QuantumCircuit qc(n, clbits);
    for (int q = 0; q < n; q += 2) qc.h(q);
    for (int q = 1; q < n; q += 3) qc.s(q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);

    const int mid = clbits - 1;
    qc.measure(0, mid);
    // Qubit 0 leaves this pair in |1> whichever way the measure went.
    qc.add_if(mid, 0, Instruction::GateType::X, {0});
    qc.add_if(mid, 1, Instruction::GateType::X, {1});
    qc.reset(2);
    // A fresh coin on qubit 2, folded into the top qubit.
    qc.h(2);
    if (n > 3) qc.cx(2, n - 1);
    qc.h(1).s(1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

QuantumCircuit terminal(int n) {
    if (n < 3) throw std::invalid_argument("v11321::terminal needs n >= 3");
    QuantumCircuit qc(n, n);
    qc.x(0);
    for (int q = 1; q < n; q += 2) qc.h(q);
    for (int q = 1; q < n; q += 3) qc.s(q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// =============================================================================
// Costs
// =============================================================================

StatevectorSimulator::FusionCosts merging_costs() {
    // In units of one H gate's pass over the state.
    constexpr double kBlock = 1.0 / 128.0;
    StatevectorSimulator::FusionCosts costs;
    std::fill(std::begin(costs.dense), std::end(costs.dense), kBlock);
    costs.diagonal = kBlock;
    costs.controlled_phase = 1.0;
    return costs;
}

ThreadingCosts costs_with(double region_seconds, double pass_seconds) {
    ThreadingCosts costs;
    std::vector<double> pass;
    const int available = static_cast<int>(hw::available_threads());
    for (int t = 1; t <= available; ++t) {
        costs.team_sizes.push_back(t);
        costs.region_seconds.push_back(region_seconds);
        pass.push_back(pass_seconds / t);
    }
    costs.in_cache.streaming = pass;
    costs.in_cache.diagonal = pass;
    costs.in_cache.dense.fill(pass);
    costs.shared = costs.in_cache;
    // The dense blocks have no memory-bound figure of their own
    // (ThreadingCosts in types.hpp).
    costs.memory_bound.streaming = pass;
    costs.memory_bound.diagonal = pass;
    return costs;
}

// =============================================================================
// ScopedAffinity
// =============================================================================

#if defined(__linux__)
struct ScopedAffinity::Mask {
    cpu_set_t set;
};

ScopedAffinity::ScopedAffinity(const std::vector<std::size_t>& processors)
    : old_(std::make_unique<Mask>()) {
    if (::sched_getaffinity(0, sizeof(cpu_set_t), &old_->set) != 0) return;
    cpu_set_t wanted;
    CPU_ZERO(&wanted);
    for (const std::size_t p : processors) {
        if (p >= static_cast<std::size_t>(CPU_SETSIZE)) return;
        CPU_SET(p, &wanted);
    }
    ok_ = ::sched_setaffinity(0, sizeof wanted, &wanted) == 0;
}

ScopedAffinity::~ScopedAffinity() {
    if (ok_) ::sched_setaffinity(0, sizeof(cpu_set_t), &old_->set);
}
#else
struct ScopedAffinity::Mask {};

ScopedAffinity::ScopedAffinity(const std::vector<std::size_t>&) {}
ScopedAffinity::~ScopedAffinity() = default;
#endif

}  // namespace v11321
