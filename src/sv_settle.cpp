// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/sv_settle.hpp"

#include <algorithm>

namespace lindblad {
namespace detail {

namespace {

// The splitmix64 finaliser: every input bit reaches every output bit.
std::uint64_t mix64(std::uint64_t z) noexcept {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

}  // namespace

// =============================================================================
// SettleKeyBuilder
// =============================================================================

// The two chains fold each value in with different constants and rotations,
// so a collision needs both 64-bit chains to collide at once.
void SettleKeyBuilder::add(std::uint64_t v) noexcept {
    lo_ = mix64(lo_ ^ (v + 0x9e3779b97f4a7c15ULL));
    hi_ = mix64(((hi_ << 17) | (hi_ >> 47)) ^ (v * 0xff51afd7ed558ccdULL + 0x632be59bd9b4e019ULL));
}

// Each instruction's fields are framed by their counts, so two instructions
// cannot run into each other's operands.
void SettleKeyBuilder::add_structure(const QuantumCircuit& circuit) {
    add(static_cast<std::uint64_t>(circuit.n_qubits));
    add(static_cast<std::uint64_t>(circuit.n_clbits));
    add(circuit.instructions.size());
    for (const Instruction& inst : circuit.instructions) {
        add(static_cast<std::uint64_t>(inst.type));
        add(inst.qubits.size());
        for (const int q : inst.qubits) add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(q)));
        add(inst.clbits.size());
        for (const int c : inst.clbits) add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(c)));
        add(inst.has_condition ? 1 : 0);
        if (inst.has_condition) {
            add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(inst.condition_clbit)));
            add(static_cast<std::uint64_t>(static_cast<std::uint32_t>(inst.condition_value)));
        }
        // An unresolved parameter is not fused and a resolved one is: the
        // pass count differs between the two.
        add(inst.param_exprs.empty() ? 0 : 1);
    }
}

// =============================================================================
// SettleRegistry
// =============================================================================

SettleRegistry& SettleRegistry::instance() {
    static SettleRegistry registry;
    return registry;
}

SettleTicket SettleRegistry::ticket(const SettleKey& key, TeamSettling mode,
                                    const SettleCostInputs& cost) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    if (e.settled.team.threads > 0) return {SettleStep::UseSettled, e.settled};
    if (e.settling) return {SettleStep::Busy, {}};
    bool now = mode == TeamSettling::FirstCall;
    if (!now && e.accumulated_seconds > 0.0) {
        const double stretch =
            std::max(cost.sample_seconds_floor, e.pass_seconds * static_cast<double>(cost.sample_passes));
        const double estimate = static_cast<double>(cost.candidates) *
                                    static_cast<double>(cost.stretches_per_candidate) * stretch +
                                static_cast<double>(cost.uncalibrated) * e.calibration_seconds + cost.wait_seconds;
        now = e.accumulated_seconds >= estimate;
    }
    if (!now) return {SettleStep::Pending, {}};
    e.settling = true;
    return {SettleStep::Settle, {}};
}

void SettleRegistry::settle_done(const SettleKey& key, SettledTeam winner) {
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.settled = winner;
    e.settling = false;
}

void SettleRegistry::settle_abandon(const SettleKey& key) {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_[key].settling = false;
}

void SettleRegistry::charge(const SettleKey& key, double run_seconds, double passes) {
    if (!(run_seconds > 0.0)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.accumulated_seconds += run_seconds;
    if (passes > 0.0) e.pass_seconds = run_seconds / passes;
}

void SettleRegistry::charge_calibration(const SettleKey& key, double seconds) {
    if (!(seconds > 0.0)) return;
    std::lock_guard<std::mutex> lock(mutex_);
    Entry& e = entries_[key];
    e.calibration_seconds = std::max(e.calibration_seconds, seconds);
}

}  // namespace detail
}  // namespace lindblad
