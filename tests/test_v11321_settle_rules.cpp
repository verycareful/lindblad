// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the rules that decide when a circuit is settled, on which team, and
// when it is weighed again (team_settle.hpp).
//
// Every rule with a clock is tested on figures the test hands in. They are
// binary fractions of each other, so the sums the rules compare are exact.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/shot_split.hpp"
#include "lindblad/detail/team_settle.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace lindblad::detail;

namespace {

using GT = Instruction::GateType;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// By its bits: this file may be compiled with -ffast-math, which lets a
// comparison with infinity be folded away.
bool is_infinite(double x) {
    return std::bit_cast<std::uint64_t>(x) ==
           std::bit_cast<std::uint64_t>(std::numeric_limits<double>::infinity());
}

// =============================================================================
// Figures for the watch
// =============================================================================

constexpr double kCost = 1.0;
// The shortest wait after a weighing of kCost.
const double kInterval = kCost / SETTLE_AGAIN_SHARE;
// Runs in a quarter of it, each an exact fraction of it.
constexpr int kRunsPerBlock = 16;
const double kRun = kInterval / static_cast<double>(SETTLE_WATCH_BLOCKS * kRunsPerBlock);

// The run time, in runs of `seconds`, until the watch is due; stops at `limit`.
double until_due(SettleWatch& watch, double seconds, double limit = 1000.0 * kInterval) {
    double spent = 0.0;
    while (!watch.due() && spent < limit) {
        watch.run(seconds);
        spent += seconds;
    }
    return spent;
}

// A quarter of an interval of runs that take `slower` times kRun each.
void block_of(SettleWatch& watch, int slower) {
    for (int i = 0; i < kRunsPerBlock / slower; ++i) watch.run(slower * kRun);
}

// A watch whose next weighing is 2^doublings intervals away.
SettleWatch patient(int doublings) {
    SettleWatch watch;
    watch.restart(kCost, false);
    for (int i = 0; i < doublings; ++i) watch.restart(kCost, true);
    return watch;
}

// =============================================================================
// Keys and teams for the registry
// =============================================================================

// The registry is the process's own, so every test takes keys no other has.
SettleKey fresh_key() {
    static std::atomic<std::uint64_t> next{0};
    return {++next, 0x5e771e};
}

constexpr SettledTeam kSix{{6, TeamLayout::Packed}, 1};
constexpr SettledTeam kTwelve{{12, TeamLayout::Packed}, 1};

SettleRegistry& registry() { return SettleRegistry::instance(); }

SettleStep step_of(const SettleKey& key, TeamSettling mode, const SettleCostInputs& cost = {}) {
    return registry().ticket(key, mode, cost).step;
}

// A key settled on kSix by a weighing of kCost.
SettleKey settled_key(TeamSettling mode) {
    const SettleKey key = fresh_key();
    registry().charge(key, kCost, 1.0);
    EXPECT_EQ(step_of(key, mode), SettleStep::Settle);
    EXPECT_EQ(registry().settle_done(key, kSix, kCost), TeamSettlingStatus::SettledNow);
    return key;
}

// =============================================================================
// Structures
// =============================================================================

Instruction instruction(GT type, std::vector<int> qubits, std::vector<int> clbits = {}) {
    Instruction inst;
    inst.type = type;
    inst.qubits = std::move(qubits);
    inst.clbits = std::move(clbits);
    return inst;
}

Instruction conditioned(Instruction inst, int clbit, int value) {
    inst.has_condition = true;
    inst.condition_clbit = clbit;
    inst.condition_value = value;
    return inst;
}

// Never run, only hashed: an instruction may be one no simulator takes.
SettleKey key_of(int qubits, int clbits, const std::vector<Instruction>& instructions) {
    QuantumCircuit qc(qubits, clbits);
    qc.instructions = instructions;
    SettleKeyBuilder builder;
    builder.add_structure(qc);
    return builder.key();
}

bool same_key(const SettleKey& a, const SettleKey& b) { return a.lo == b.lo && a.hi == b.hi; }

std::vector<TeamChoice> packed(const std::vector<int>& sizes) {
    std::vector<TeamChoice> out;
    for (const int t : sizes) out.push_back({t, TeamLayout::Packed});
    return out;
}

}  // namespace

// =============================================================================
// SettleWatch - when a settled circuit is weighed again
// =============================================================================

TEST(V11321SettleRules, ACircuitNeverWeighedIsNotDue) {
    SettleWatch watch;
    EXPECT_FALSE(watch.due());
    for (int i = 0; i < 1000; ++i) watch.run(kInterval);
    EXPECT_FALSE(watch.due());
}

TEST(V11321SettleRules, TheWaitIsTheWeighingsCostOverItsShare) {
    SettleWatch watch;
    watch.restart(kCost, false);
    EXPECT_EQ(until_due(watch, kRun), kInterval);
    watch.restart(4.0 * kCost, false);
    EXPECT_EQ(until_due(watch, kRun), 4.0 * kInterval);
}

TEST(V11321SettleRules, TheWaitDoublesWhileTheSameTeamWinsAndResetsOnASwitch) {
    SettleWatch watch;
    watch.restart(kCost, false);
    double wait = kInterval;
    for (int i = 0; i < 5; ++i) {
        SCOPED_TRACE("won again " + std::to_string(i) + " times");
        EXPECT_EQ(until_due(watch, kRun), wait);
        watch.restart(kCost, true);
        wait *= 2.0;
    }
    watch.restart(kCost, false);
    EXPECT_EQ(until_due(watch, kRun), kInterval);
}

TEST(V11321SettleRules, OneRunLongerThanTheWaitMakesItDue) {
    SettleWatch watch;
    watch.restart(kCost, false);
    watch.run(3.0 * kInterval);
    EXPECT_TRUE(watch.due());
}

TEST(V11321SettleRules, SlowerRunsEndALongWait) {
    // One interval at the usual speed and then twice slower: known once every
    // quarter of the last interval is slow.
    SettleWatch watch = patient(6);
    for (std::size_t b = 0; b < SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 1);
    EXPECT_FALSE(watch.due());
    EXPECT_EQ(until_due(watch, 2.0 * kRun), kInterval);

    // The same after many usual intervals: what counts is the last one.
    watch = patient(6);
    for (std::size_t b = 0; b < 5 * SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 1);
    EXPECT_FALSE(watch.due());
    EXPECT_EQ(until_due(watch, 2.0 * kRun), kInterval);
}

TEST(V11321SettleRules, RunsAreHeldAgainstTheirOwnSpread) {
    // A quarter of the first interval was four times slower than the rest, so
    // runs twice slower are within what the circuit does. Runs eight times
    // slower are not.
    const auto uneven = [] {
        SettleWatch watch = patient(6);
        block_of(watch, 1);
        block_of(watch, 4);
        block_of(watch, 1);
        block_of(watch, 1);
        return watch;
    };
    SettleWatch watch = uneven();
    for (std::size_t b = 0; b < 4 * SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 2);
    EXPECT_FALSE(watch.due());
    watch = uneven();
    for (std::size_t b = 0; b < SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 8);
    EXPECT_TRUE(watch.due());
}

TEST(V11321SettleRules, OneUsualQuarterKeepsTheWait) {
    SettleWatch watch = patient(6);
    for (std::size_t b = 0; b < SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 1);
    for (int i = 0; i < 4; ++i) {
        for (std::size_t b = 0; b + 1 < SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 2);
        block_of(watch, 1);
    }
    EXPECT_FALSE(watch.due());
}

TEST(V11321SettleRules, FasterRunsKeepTheWait) {
    SettleWatch watch = patient(3);
    double spent = 0.0;
    for (std::size_t b = 0; b < SETTLE_WATCH_BLOCKS; ++b) block_of(watch, 1);
    spent += kInterval + until_due(watch, kRun / 2.0);
    EXPECT_EQ(spent, 8.0 * kInterval);
}

TEST(V11321SettleRules, AWeighingThatDidNotFinishWaitsAsLongAgain) {
    for (const int doublings : {0, 2}) {
        SettleWatch watch = patient(doublings);
        const double wait = std::ldexp(kInterval, doublings);
        EXPECT_EQ(until_due(watch, kRun), wait);
        watch.postpone();
        EXPECT_FALSE(watch.due());
        EXPECT_EQ(until_due(watch, kRun), wait);
    }
}

// =============================================================================
// settle_pick - which candidate wins
// =============================================================================

TEST(V11321SettleRules, TheLowestMedianWinsAndTheFirstOnATie) {
    // The second is fastest in one round and slowest in another.
    EXPECT_EQ(settle_pick({{3, 4, 5}, {1, 5, 9}, {2, 3, 8}}, std::nullopt), 2u);
    EXPECT_EQ(settle_pick({{1, 2, 3}, {1, 2, 3}, {0, 2, 2}}, std::nullopt), 0u);
    EXPECT_EQ(settle_pick({{1, 2, 3}}, std::nullopt), 0u);
}

TEST(V11321SettleRules, AHeldTeamLeavesOnlyForOneClearOfIt) {
    // The winner's slowest round against the held team's fastest.
    EXPECT_EQ(settle_pick({{2, 2.5, 3}, {1, 1.5, 1.75}}, 0), 1u);
    EXPECT_EQ(settle_pick({{2, 2.5, 3}, {1, 1.5, 2}}, 0), 0u) << "level at the edge";
    EXPECT_EQ(settle_pick({{2, 2.5, 3}, {1, 1.5, 4}}, 0), 0u) << "the rounds overlap";
    EXPECT_EQ(settle_pick({{2, 2.5, 3}, {1, 1.5, 4}}, 1), 1u) << "the held one is the fastest";
    EXPECT_EQ(settle_pick({{1, 2, 9}, {4, 5, 6}, {3, 3, 3.5}}, 1), 1u)
        << "the winner is not clear of it, and the one that is did not win";
}

TEST(V11321SettleRules, ACandidateThatThrewNeverWinsOverOneThatRan) {
    const SettleRounds threw;
    EXPECT_EQ(settle_pick({threw, {5, 6, 7}, threw}, std::nullopt), 1u);
    EXPECT_EQ(settle_pick({threw, {5, 6, 7}}, 0), 1u) << "the held one threw";
    EXPECT_EQ(settle_pick({{5, 6, 7}, threw}, 0), 0u);
    // With no figure at all the sweep's own choice or the held team stays.
    EXPECT_EQ(settle_pick({threw, threw, threw}, std::nullopt), 0u);
    EXPECT_EQ(settle_pick({threw, threw, threw}, 1), 1u);
}

// =============================================================================
// SettleRegistry - what a run does about its circuit
// =============================================================================

TEST(V11321SettleRules, AutoSettlesOnceItsRunsHavePaidForIt) {
    SettleCostInputs in;
    in.candidates = 3;
    in.stretches_per_candidate = 8;
    in.sample_seconds_floor = 1.0 / 512;
    in.sample_passes = 32;
    in.uncalibrated = 2;
    in.wait_seconds = 0.5;
    constexpr double kSeconds = 0.25;
    constexpr double kPasses = 64.0;

    const SettleKey key = fresh_key();
    EXPECT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Pending) << "nothing ran yet";
    // The dearest calibration is the estimate, whatever came after it.
    registry().charge_calibration(key, 0.5);
    registry().charge_calibration(key, 0.25);
    const double stretch = kSeconds / kPasses * static_cast<double>(in.sample_passes);
    const double estimate =
        in.candidates * in.stretches_per_candidate * stretch + in.uncalibrated * 0.5 + 0.5;
    double paid = 0.0;
    while (paid + kSeconds < estimate) {
        registry().charge(key, kSeconds, kPasses);
        paid += kSeconds;
        ASSERT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Pending) << paid;
    }
    registry().charge(key, kSeconds, kPasses);
    EXPECT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Settle);
}

TEST(V11321SettleRules, AStretchCostsAtLeastItsFloor) {
    SettleCostInputs in;
    in.candidates = 2;
    in.stretches_per_candidate = 4;
    in.sample_seconds_floor = 0.125;
    in.sample_passes = 1;
    const SettleKey key = fresh_key();
    // 2 * 4 * 0.125 = 1 second, at passes far shorter than the floor.
    registry().charge(key, 0.5, 1024.0);
    EXPECT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Pending);
    registry().charge(key, 0.0, 1024.0);
    EXPECT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Pending);
    registry().charge(key, 0.5, 1024.0);
    EXPECT_EQ(step_of(key, TeamSettling::Auto, in), SettleStep::Settle);
}

TEST(V11321SettleRules, FirstCallSettlesOnTheFirstTicket) {
    SettleCostInputs dear;
    dear.candidates = 4;
    dear.stretches_per_candidate = 8;
    dear.sample_seconds_floor = 1000.0;
    const SettleKey key = fresh_key();
    EXPECT_EQ(step_of(key, TeamSettling::FirstCall, dear), SettleStep::Settle);
}

TEST(V11321SettleRules, OneThreadSettlesWhileTheOthersRunOn) {
    const SettleKey key = fresh_key();
    ASSERT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Settle);
    for (const TeamSettling mode : {TeamSettling::FirstCall, TeamSettling::Auto}) {
        const SettleTicket other = registry().ticket(key, mode, {});
        EXPECT_EQ(other.step, SettleStep::Busy);
        EXPECT_FALSE(other.settled.known());
    }
    EXPECT_EQ(registry().settle_done(key, kSix, kCost), TeamSettlingStatus::SettledNow);
    const SettleTicket after = registry().ticket(key, TeamSettling::FirstCall, {});
    EXPECT_EQ(after.step, SettleStep::UseSettled);
    EXPECT_TRUE(after.settled == kSix);
}

TEST(V11321SettleRules, AnAbandonedSettlingIsTriedAgain) {
    const SettleKey key = fresh_key();
    ASSERT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Settle);
    registry().settle_abandon(key);
    EXPECT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Settle);
}

TEST(V11321SettleRules, KeysAreSettledApart) {
    const SettleKey a = fresh_key();
    const SettleKey b{a.lo, a.hi + 1};
    ASSERT_EQ(step_of(a, TeamSettling::FirstCall), SettleStep::Settle);
    ASSERT_EQ(step_of(b, TeamSettling::FirstCall), SettleStep::Settle);
    registry().settle_done(a, kSix, kCost);
    registry().settle_done(b, kTwelve, kCost);
    EXPECT_TRUE(registry().ticket(a, TeamSettling::FirstCall, {}).settled == kSix);
    EXPECT_TRUE(registry().ticket(b, TeamSettling::FirstCall, {}).settled == kTwelve);
}

TEST(V11321SettleRules, OnlyAdaptiveWeighsASettledCircuitAgain) {
    for (const TeamSettling mode : {TeamSettling::Auto, TeamSettling::FirstCall}) {
        SCOPED_TRACE(to_string(mode));
        const SettleKey key = settled_key(mode);
        registry().charge(key, 1000.0 * kInterval, 1.0);
        const SettleTicket ticket = registry().ticket(key, mode, {});
        EXPECT_EQ(ticket.step, SettleStep::UseSettled);
        EXPECT_TRUE(ticket.settled == kSix);
    }
    const SettleKey key = settled_key(TeamSettling::Adaptive);
    registry().charge(key, kInterval - kRun, 1.0);
    EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::UseSettled);
    registry().charge(key, kRun, 1.0);
    const SettleTicket again = registry().ticket(key, TeamSettling::Adaptive, {});
    EXPECT_EQ(again.step, SettleStep::Settle);
    EXPECT_TRUE(again.settled == kSix) << "the team it holds comes with the ticket";
}

TEST(V11321SettleRules, ACircuitWeighedAgainIsKeptOrSwitched) {
    const SettleKey key = settled_key(TeamSettling::Adaptive);
    const auto weigh_after = [&](double intervals) {
        registry().charge(key, intervals * kInterval - kRun, 1.0);
        EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::UseSettled);
        registry().charge(key, kRun, 1.0);
        EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::Settle);
        // Meanwhile the other threads have the team settled before.
        const SettleTicket other = registry().ticket(key, TeamSettling::Adaptive, {});
        EXPECT_EQ(other.step, SettleStep::UseSettled);
        EXPECT_TRUE(other.settled == kSix);
    };
    weigh_after(1);
    EXPECT_EQ(registry().settle_done(key, kSix, kCost), TeamSettlingStatus::Kept);
    weigh_after(2);
    registry().settle_abandon(key);
    EXPECT_TRUE(registry().ticket(key, TeamSettling::Adaptive, {}).settled == kSix);
    weigh_after(2);
    // As many threads, but two shots at a time: another choice.
    const SettledTeam split{kSix.team, 2};
    EXPECT_EQ(registry().settle_done(key, split, kCost), TeamSettlingStatus::Switched);
    EXPECT_TRUE(registry().ticket(key, TeamSettling::Adaptive, {}).settled == split);
    registry().charge(key, kInterval, 1.0);
    EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::Settle)
        << "a switch brings the wait back to one interval";
    EXPECT_EQ(registry().settle_done(key, kTwelve, kCost), TeamSettlingStatus::Switched);
}

TEST(V11321SettleRules, AGuardAbandonsWhatItDidNotFinish) {
    const SettleKey key = fresh_key();
    ASSERT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Settle);
    try {
        const SettleGuard guard(key);
        EXPECT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Busy);
        throw std::runtime_error("the settling fails");
    } catch (const std::runtime_error&) {
    }
    ASSERT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::Settle);
    {
        SettleGuard guard(key);
        EXPECT_EQ(guard.done(kSix), TeamSettlingStatus::SettledNow);
    }
    EXPECT_EQ(step_of(key, TeamSettling::FirstCall), SettleStep::UseSettled);
}

TEST(V11321SettleRules, AGuardsLifeIsTheWeighingsCost) {
    const SettleKey key = fresh_key();
    registry().charge(key, kCost, 1.0);
    ASSERT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::Settle);
    constexpr std::chrono::milliseconds kHeld(20);
    const auto t0 = Clock::now();
    {
        SettleGuard guard(key);
        std::this_thread::sleep_for(kHeld);
        guard.done(kSix);
    }
    const double most = seconds_since(t0);
    const double least = std::chrono::duration<double>(kHeld).count();
    registry().charge(key, 0.99 * least / SETTLE_AGAIN_SHARE, 1.0);
    EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::UseSettled);
    registry().charge(key, 1.01 * most / SETTLE_AGAIN_SHARE, 1.0);
    EXPECT_EQ(step_of(key, TeamSettling::Adaptive), SettleStep::Settle);
}

// =============================================================================
// SettleKeyBuilder - which circuits share a team
// =============================================================================

TEST(V11321SettleRules, AnglesAndMatrixEntriesAreNotPartOfTheKey) {
    const auto circuit = [](double angle, double phase) {
        QuantumCircuit qc(3, 3);
        qc.ry(angle, 0).rz(2.0 * angle, 2).cx(0, 2).cp(angle / 3.0, 1, 2);
        qc.unitary({{1, 0}, {0, 0}, {0, 0}, {std::cos(phase), std::sin(phase)}}, {1}, "p");
        qc.measure(0, 2);
        return qc;
    };
    const QuantumCircuit a = circuit(0.3, 0.1), b = circuit(1.7, 2.2);
    EXPECT_TRUE(same_key(key_of(3, 3, a.instructions), key_of(3, 3, b.instructions)));
}

TEST(V11321SettleRules, EveryPartOfTheStructureChangesTheKey) {
    const Instruction h0 = instruction(GT::H, {0});
    const Instruction cx = instruction(GT::CX, {0, 2});
    const Instruction measure = instruction(GT::MEASURE, {1}, {2});
    const Instruction if_x = conditioned(instruction(GT::X, {1}), 0, 1);
    const Instruction ccx = instruction(GT::CCX, {0, 1, 2});
    Instruction open = instruction(GT::RX, {0});
    Instruction open_wide = instruction(GT::CCX, {0, 1, 2});
    open.param_exprs.emplace_back();
    open_wide.param_exprs.emplace_back();
    constexpr int kWide = 1 << 26;  // the first qubit too large for the packed form

    const std::vector<std::pair<std::string, SettleKey>> keys = {
        {"as it is", key_of(3, 3, {h0, cx, measure, if_x, ccx})},
        {"a wider register", key_of(4, 3, {h0, cx, measure, if_x, ccx})},
        {"a wider classical register", key_of(3, 4, {h0, cx, measure, if_x, ccx})},
        {"registers exchanged", key_of(4, 5, {h0})},
        {"registers exchanged back", key_of(5, 4, {h0})},
        {"another order", key_of(3, 3, {cx, h0, measure, if_x, ccx})},
        {"another gate", key_of(3, 3, {instruction(GT::X, {0}), cx, measure, if_x, ccx})},
        {"another qubit", key_of(3, 3, {instruction(GT::H, {1}), cx, measure, if_x, ccx})},
        {"control and target exchanged",
         key_of(3, 3, {h0, instruction(GT::CX, {2, 0}), measure, if_x, ccx})},
        {"another measured qubit",
         key_of(3, 3, {h0, cx, instruction(GT::MEASURE, {0}, {2}), if_x, ccx})},
        {"another clbit written",
         key_of(3, 3, {h0, cx, instruction(GT::MEASURE, {1}, {1}), if_x, ccx})},
        {"no condition", key_of(3, 3, {h0, cx, measure, instruction(GT::X, {1}), ccx})},
        {"another condition bit",
         key_of(3, 3, {h0, cx, measure, conditioned(instruction(GT::X, {1}), 1, 1), ccx})},
        {"another condition value",
         key_of(3, 3, {h0, cx, measure, conditioned(instruction(GT::X, {1}), 0, 0), ccx})},
        {"another wide gate",
         key_of(3, 3, {h0, cx, measure, if_x, instruction(GT::CCZ, {0, 1, 2})})},
        {"a wide gate's qubits in another order",
         key_of(3, 3, {h0, cx, measure, if_x, instruction(GT::CCX, {0, 2, 1})})},
        {"one instruction less", key_of(3, 3, {h0, cx, measure, if_x})},
        {"no instruction", key_of(3, 3, {})},
        {"a bound angle", key_of(3, 3, {instruction(GT::RX, {0})})},
        {"an open angle", key_of(3, 3, {open})},
        {"a wide gate bound", key_of(3, 3, {ccx})},
        {"a wide gate open", key_of(3, 3, {open_wide})},
        // The unused operand of a packed instruction reads as qubit 0.
        {"one operand", key_of(3, 3, {instruction(GT::H, {1})})},
        {"two operands", key_of(3, 3, {instruction(GT::H, {1, 0})})},
        // An operand that does not fit its field is not cut to it.
        {"qubit 0 alone", key_of(3, 3, {h0})},
        {"a qubit past the packed form", key_of(3, 3, {instruction(GT::H, {kWide})})},
        {"its last qubit", key_of(3, 3, {instruction(GT::H, {kWide - 1})})},
    };
    for (std::size_t i = 0; i < keys.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            // Either half alone tells them apart: the two chains are independent.
            EXPECT_NE(keys[i].second.lo, keys[j].second.lo) << keys[i].first << ", " << keys[j].first;
            EXPECT_NE(keys[i].second.hi, keys[j].second.hi) << keys[i].first << ", " << keys[j].first;
        }
    }
}

TEST(V11321SettleRules, APackedInstructionIsNotReadAsPartOfAFramedOne) {
    // An instruction of three operands goes into the key as its type, its
    // operand count, the operands, and four counts and flags. Were an
    // instruction of none (type 0) packed as a plain 0, these two circuits
    // would give one sequence of values: 0 3 3 1 2 0 0 0 0.
    const auto type = [](int t) { return static_cast<GT>(t); };
    const SettleKey a =
        key_of(4, 0, {instruction(type(0), {3, 1, 2}), instruction(type(0), {})});
    const SettleKey b =
        key_of(4, 0, {instruction(type(0), {}), instruction(type(3), {1, 2, 0})});
    EXPECT_FALSE(same_key(a, b));
}

TEST(V11321SettleRules, WhatARunAddsChangesTheKeyInOrder) {
    const auto of = [](const std::vector<std::uint64_t>& values) {
        SettleKeyBuilder builder;
        for (const std::uint64_t v : values) builder.add(v);
        return builder.key();
    };
    EXPECT_TRUE(same_key(of({1, 2}), of({1, 2})));
    EXPECT_FALSE(same_key(of({1, 2}), of({2, 1})));
    EXPECT_FALSE(same_key(of({1}), of({1, 0}))) << "a zero counts";
    EXPECT_FALSE(same_key(of({}), of({0})));
}

// =============================================================================
// The trial's sample and its cost
// =============================================================================

TEST(V11321SettleRules, TheWindowsSpreadOverTheWholeWalk) {
    for (const bool memory_bound : {false, true}) {
        for (const std::size_t count : {1u, 2u, 7u, 8u, 9u, 15u, 63u, 64u, 65u, 100u, 1001u}) {
            SCOPED_TRACE(std::to_string(count) + " passes" + (memory_bound ? ", memory bound" : ""));
            // Pass k of the walk is instruction 3 k + 1.
            std::vector<std::size_t> passes(count);
            for (std::size_t k = 0; k < count; ++k) passes[k] = 3 * k + 1;
            const SettleSample s = settle_sample(passes, memory_bound);
            EXPECT_EQ(s.passes, passes);
            const std::size_t windows = std::min<std::size_t>(SETTLE_WINDOWS, count);
            ASSERT_EQ(s.starts.size(), windows);
            const std::size_t longest = memory_bound ? 1 : SETTLE_WINDOW_PASSES;
            EXPECT_EQ(s.length, std::clamp<std::size_t>(count / windows, 1, longest));
            EXPECT_EQ(s.starts.front(), 0u);
            for (std::size_t w = 0; w < windows; ++w) {
                // Window w begins where the w-th equal share of the walk does.
                EXPECT_LE(s.starts[w] * windows, w * count);
                EXPECT_GT((s.starts[w] + 1) * windows, w * count);
                EXPECT_LE(s.starts[w] + s.length, w + 1 < windows ? s.starts[w + 1] : count);
            }
            EXPECT_DOUBLE_EQ(s.scale * static_cast<double>(windows * s.length),
                             static_cast<double>(count));
        }
    }
    const SettleSample none = settle_sample({}, false);
    EXPECT_TRUE(none.starts.empty());
    EXPECT_EQ(none.length, 0u);
}

TEST(V11321SettleRules, AStateIsMemoryBoundPastTwiceEveryCache) {
    const double caches =
        static_cast<double>(hw::llc_bytes()) * static_cast<double>(hw::llc_instances());
    if (!(caches > 0.0)) {
        EXPECT_FALSE(settle_memory_bound(std::numeric_limits<double>::max()));
        GTEST_SKIP() << "the L3 size is not known here";
    }
    EXPECT_FALSE(settle_memory_bound(SETTLE_MEMORY_OVER_LLC * caches));
    EXPECT_TRUE(settle_memory_bound(SETTLE_MEMORY_OVER_LLC * caches + 16.0));
}

TEST(V11321SettleRules, TheCostOfATeamsTrialCountsItsStretchesAndPasses) {
    const std::vector<TeamChoice> candidates = packed({1, 2, 4});
    const SettleCostInputs in = settle_team_cost(candidates, 1000, false);
    EXPECT_EQ(in.candidates, candidates.size());
    EXPECT_EQ(in.uncalibrated, 0u);
    EXPECT_EQ(in.sample_seconds_floor, SETTLE_STRETCH);
    EXPECT_EQ(in.sample_passes, static_cast<std::size_t>(SETTLE_WINDOWS * SETTLE_WINDOW_PASSES));
    // Two to find the stretch, and an untimed and a timed one a round.
    EXPECT_EQ(in.stretches_per_candidate, 2 + 2 * SETTLE_ROUNDS);
    EXPECT_EQ(settle_team_cost(candidates, 1000, true).sample_passes,
              static_cast<std::size_t>(SETTLE_WINDOWS));
    EXPECT_EQ(settle_team_cost(candidates, 5, false).sample_passes, 5u);
    EXPECT_EQ(settle_team_cost(candidates, 0, false).sample_passes, 0u);
}

TEST(V11321SettleRules, TheCostOfAShapesTrialIsAShotOnEveryWorker) {
    const SettleCostInputs in = settle_split_cost({{1, 1}, {4, 2}, {2, 6}}, 50);
    EXPECT_EQ(in.candidates, 3u);
    EXPECT_EQ(in.stretches_per_candidate, 1 + SPLIT_ROUNDS);
    EXPECT_EQ(in.sample_passes, 4u * 50u);
    EXPECT_EQ(in.wait_seconds, worker_spin_seconds().value_or(0.0));
}

TEST(V11321SettleRules, WaitingForWorkersHasAFiniteCost) {
    // Also where the runtime does not say how long its workers spin: they are
    // then not waited for, and settling still ends.
    const int all = static_cast<int>(hw::available_threads());
    const std::optional<double> spin = worker_spin_seconds();
    constexpr int kStages = 6;
    EXPECT_EQ(LeftoverWorkers::most_seconds(packed({all}), kStages), 0.0)
        << "a team of every thread leaves no worker out";
    const double narrow = LeftoverWorkers::most_seconds(packed({1, all}), kStages);
    if (all == 1) GTEST_SKIP() << "one thread leaves no worker over";
    // No placement is in force here, so nothing can be moved out of the way.
    EXPECT_EQ(narrow, spin ? *spin * kStages : 0.0);
    EXPECT_EQ(settle_team_cost(packed({1, all}), 10, false).wait_seconds,
              spin ? *spin * (3 + SETTLE_ROUNDS) : 0.0);
}

TEST(V11321SettleRules, ANarrowTeamWaitsForAWiderOnesWorkers) {
    const int all = static_cast<int>(hw::available_threads());
    if (all < 2) GTEST_SKIP() << "one thread leaves no worker over";
    const std::optional<double> spin = worker_spin_seconds();
    const auto t0 = Clock::now();
    LeftoverWorkers leftover;
    EXPECT_FALSE(leftover.clear_for({all, TeamLayout::Unplaced}));
    const bool waited = leftover.clear_for({1, TeamLayout::Unplaced});
    if (!spin) {
        EXPECT_FALSE(waited);
        GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
    }
    EXPECT_GE(seconds_since(t0), *spin) << "the widest team may have run just now";
    EXPECT_FALSE(leftover.clear_for({1, TeamLayout::Unplaced})) << "they sleep already";
    // A team no wider leaves nobody in the way.
    leftover.ran({1, TeamLayout::Unplaced});
    EXPECT_FALSE(leftover.clear_for({1, TeamLayout::Unplaced}));
    const auto t1 = Clock::now();
    leftover.ran({all, TeamLayout::Unplaced});
    (void)leftover.clear_for({1, TeamLayout::Unplaced});
    EXPECT_GE(seconds_since(t1), *spin);
}

// =============================================================================
// The trial's order and rounds
// =============================================================================

TEST(V11321SettleRules, EveryCandidateIsTakenOnce) {
    const int all = static_cast<int>(hw::available_threads());
    const std::vector<TeamChoice> candidates = {{all, TeamLayout::Spread},
                                                {1, TeamLayout::Packed},
                                                {all, TeamLayout::Packed},
                                                {1, TeamLayout::Spread}};
    const std::vector<std::size_t> order = settle_order(candidates);
    ASSERT_EQ(order.size(), candidates.size());
    EXPECT_EQ(std::set<std::size_t>(order.begin(), order.end()).size(), candidates.size());
    if (all == 1) GTEST_SKIP() << "teams of one size have no smallest";
    // Nothing is placed here, so leftover workers are waited out: smallest team
    // first, and equal ones as they came.
    EXPECT_EQ(order, (std::vector<std::size_t>{1, 3, 0, 2}));
}

TEST(V11321SettleRules, WhereWorkersCanMoveTheOrderIsAsGiven) {
    const ScopedPlacement placement(ThreadPlacement::Auto);
    const std::vector<TeamChoice> candidates = packed({2, 1});
    if (!std::all_of(candidates.begin(), candidates.end(), leftover_workers_can_park))
        GTEST_SKIP() << "no placement with a domain to spare here";
    EXPECT_EQ(settle_order(candidates), (std::vector<std::size_t>{0, 1}));
}

TEST(V11321SettleRules, TheRoundsWeighTheScaledTimes) {
    // Every candidate's call is the same, and what a call stands for differs by
    // a factor no disturbance comes near.
    const int all = static_cast<int>(hw::available_threads());
    const std::vector<TeamChoice> candidates = {
        {all, TeamLayout::Unplaced}, {1, TeamLayout::Unplaced}, {1, TeamLayout::Packed}};
    constexpr double kFar = 1e9;
    for (const std::optional<std::size_t> held :
         {std::optional<std::size_t>{}, std::optional<std::size_t>{0}}) {
        for (std::size_t fastest = 0; fastest < candidates.size(); ++fastest) {
            SCOPED_TRACE("fastest " + std::to_string(fastest) + (held ? ", held 0" : ""));
            std::vector<int> selected(candidates.size(), 0);
            std::size_t current = candidates.size();
            bool called_unselected = false;
            SettleTrial trial;
            trial.select = [&](std::size_t i) {
                current = i;
                ++selected[i];
            };
            trial.call = [&] {
                called_unselected = called_unselected || current == candidates.size();
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            };
            trial.scale.assign(candidates.size(), kFar);
            trial.scale[fastest] = 1.0;
            LeftoverWorkers leftover;
            EXPECT_EQ(settle_rounds(candidates, trial, leftover, held), fastest);
            EXPECT_FALSE(called_unselected);
            // Once for its stretch's length, then once a round.
            EXPECT_EQ(selected, std::vector<int>(candidates.size(), 1 + SETTLE_ROUNDS));
        }
    }
}

TEST(V11321SettleRules, TheRoundsKeepAHeldTeamOnATie) {
    // At a scale of 0 every round of every candidate takes nothing.
    const std::vector<TeamChoice> candidates = packed({1, 1, 1});
    SettleTrial trial;
    trial.select = [](std::size_t) {};
    trial.call = [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); };
    trial.scale.assign(candidates.size(), 0.0);
    LeftoverWorkers leftover;
    EXPECT_EQ(settle_rounds(candidates, trial, leftover, std::nullopt), 0u);
    EXPECT_EQ(settle_rounds(candidates, trial, leftover, 1), 1u);
    EXPECT_EQ(settle_rounds(candidates, trial, leftover, 2), 2u);
}

TEST(V11321SettleRules, ShapesAreTakenFewestThreadsFirst) {
    const TeamChoice one_team{12, TeamLayout::Packed};
    EXPECT_EQ(shape_threads({1, 1}, one_team), 12) << "{1, 1} is the single team";
    EXPECT_EQ(shape_threads({4, 1}, one_team), 4);
    EXPECT_EQ(shape_threads({2, 5}, one_team), 10);
    const std::vector<SplitShape> shapes = {{1, 1}, {4, 6}, {2, 5}, {4, 1}, {2, 6}, {5, 2}};
    EXPECT_EQ(shapes_fewest_first(shapes, one_team),
              (std::vector<std::size_t>{3, 2, 5, 0, 4, 1}));
}

TEST(V11321SettleRules, AShotThatThrowsHasNoFigure) {
    for (const bool while_made : {false, true}) {
        int calls = 0;
        const SettleRounds r = settle_shape_seconds(
            {1, 1}, 10, [&]() -> std::function<void()> {
                if (while_made) throw std::runtime_error("no worker state");
                return [&] {
                    if (++calls == 2) throw std::runtime_error("the shot fails");
                };
            });
        EXPECT_TRUE(is_infinite(r.fastest));
        EXPECT_TRUE(is_infinite(r.median));
        EXPECT_TRUE(is_infinite(r.slowest));
    }
}

TEST(V11321SettleRules, AShapesRoundsAreOrderedAndCountTheRunsChunks) {
    constexpr int kChunks = 1000;
    constexpr std::chrono::microseconds kShot(200);
    const SettleRounds r = settle_shape_seconds({1, 1}, kChunks, [&]() -> std::function<void()> {
        return [&] { std::this_thread::sleep_for(kShot); };
    });
    EXPECT_LE(r.fastest, r.median);
    EXPECT_LE(r.median, r.slowest);
    // A sleep is never shorter than asked.
    EXPECT_GE(r.fastest, kChunks * std::chrono::duration<double>(kShot).count());
}

// =============================================================================
// settled_index - the held choice among those weighed
// =============================================================================

TEST(V11321SettleRules, ASettledTeamIsFoundAmongTheCandidates) {
    const std::vector<TeamChoice> candidates = {
        {12, TeamLayout::Spread}, {6, TeamLayout::Packed}, {12, TeamLayout::Packed}};
    EXPECT_EQ(settled_index(candidates, kSix), 1u);
    EXPECT_EQ(settled_index(candidates, kTwelve), 2u) << "the layout is part of a team";
    EXPECT_EQ(settled_index(candidates, {{4, TeamLayout::Packed}, 1}), std::nullopt)
        << "no longer listed";
    EXPECT_EQ(settled_index(candidates, SettledTeam{}), std::nullopt) << "none settled";
    EXPECT_EQ(settled_index(std::vector<TeamChoice>{}, kSix), std::nullopt);

    const std::vector<SplitShape> shapes = {{1, 1}, {2, 6}, {4, 6}, {4, 3}};
    EXPECT_EQ(settled_index(shapes, {{6, TeamLayout::Packed}, 4}), 2u);
    EXPECT_EQ(settled_index(shapes, {{3, TeamLayout::Packed}, 4}), 3u);
    EXPECT_EQ(settled_index(shapes, {{1, TeamLayout::Packed}, 1}), 0u);
    EXPECT_EQ(settled_index(shapes, {{3, TeamLayout::Packed}, 2}), std::nullopt);
    EXPECT_EQ(settled_index(shapes, SettledTeam{}), std::nullopt);
}
