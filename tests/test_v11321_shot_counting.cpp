// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - how a run keeps its counts (ShotCounting) changes no count, on any
// simulator, shot team or width of register, and a cutoff that is no fraction
// is refused.

#include <gtest/gtest.h>

#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lindblad;
using v11321::Shots;

namespace {

struct Mode {
    ShotCounting counting;
    double distinct_fraction;
};

// Every mode, Auto with the default cutoff (0), one most chunks pass and one
// none can.
const std::vector<Mode>& modes() {
    static const std::vector<Mode> all{{ShotCounting::Auto, 0.0},
                                       {ShotCounting::Auto, 0.1},
                                       {ShotCounting::Auto, 1.0},
                                       {ShotCounting::Packed, 0.0},
                                       {ShotCounting::PackedPerChunk, 0.0},
                                       {ShotCounting::Strings, 0.0}};
    return all;
}

std::string text(const Mode& mode, int team) {
    return std::string(to_string(mode.counting)) + ", fraction " +
           std::to_string(mode.distinct_fraction) + ", team " + std::to_string(team);
}

// Every mode on one thread, on two and on the automatic team against strings
// on one thread. Returns those counts.
template <class Sim>
v11321::Counts expect_same_counts_in_every_mode(const Sim& sim, const QuantumCircuit& qc,
                                                int shots) {
    constexpr std::uint64_t kSeed = 11;
    Shots s;
    s.team = 1;
    s.counting = ShotCounting::Strings;
    const auto reference = sim.run(qc, shots, kSeed, s);
    const v11321::Counts want = v11321::sorted(reference.counts);
    EXPECT_EQ(v11321::total(reference.counts), shots);
    for (const auto& [key, n] : want)
        EXPECT_EQ(key.size(), static_cast<std::size_t>(qc.n_clbits)) << key;
    for (const Mode& mode : modes()) {
        for (const int team : {1, 2, 0}) {
            s.team = team;
            s.counting = mode.counting;
            s.distinct_fraction = mode.distinct_fraction;
            EXPECT_TRUE(v11321::sorted(sim.run(qc, shots, kSeed, s).counts) == want)
                << Sim::name << ", " << text(mode, team) << ", " << qc.n_clbits << " clbits, "
                << want.size() << " outcomes";
        }
    }
    return want;
}

template <class Sim>
class V11321ShotCounting : public ::testing::Test {
protected:
    Sim sim;
};
using Simulators =
    ::testing::Types<v11321::Sv, v11321::Dm, v11321::Clifford, v11321::Mps>;
TYPED_TEST_SUITE(V11321ShotCounting, Simulators);

}  // namespace

// Either side of the widest register an integer key holds. The highest clbit
// takes the measurement halfway, so the bits above 63 are not all 0.
TYPED_TEST(V11321ShotCounting, EveryModeCountsEveryWidthAlike) {
    constexpr int kPacked = detail::ShotCounts::PACKED_MAX_WIDTH;
    for (const int clbits : {kPacked - 1, kPacked, kPacked + 1, kPacked + 6}) {
        const v11321::Counts counts = expect_same_counts_in_every_mode(
            this->sim, v11321::trajectory(3, clbits), 1300);
        bool highest = false;
        for (const auto& [key, n] : counts) {
            highest = highest || key.front() == '1';
            EXPECT_EQ(key.back(), '1') << "clbit 0 in " << key;
        }
        EXPECT_TRUE(highest) << "clbit " << clbits - 1 << " never read 1";
    }
}

TYPED_TEST(V11321ShotCounting, EveryModeCountsAnyMixOfOutcomesAlike) {
    // Every shot an outcome of its own.
    EXPECT_EQ(expect_same_counts_in_every_mode(this->sim, v11321::coins(60, 60), 1300).size(),
              1300u);
    // Two outcomes.
    EXPECT_EQ(expect_same_counts_in_every_mode(this->sim, v11321::coins(2, 1), 1300).size(), 2u);
    // Two thousand, each about four times: a chunk of 16 shots looks distinct
    // to Auto, and the run is not.
    const std::size_t repeated =
        expect_same_counts_in_every_mode(this->sim, v11321::coins(11, 11), 8000).size();
    EXPECT_GT(repeated, 1024u);
    EXPECT_LE(repeated, 2048u);
}

TYPED_TEST(V11321ShotCounting, EveryModeLeavesTheSameRecordOfAFailure) {
    constexpr int kShots = 1300;
    constexpr int kFailed = 777;
    const QuantumCircuit qc = v11321::trajectory(3, 5);
    const auto fail = [&](const Mode& mode, int team) {
        Shots s;
        s.team = team;
        s.counting = mode.counting;
        s.distinct_fraction = mode.distinct_fraction;
        RunPlan plan = v11321::unsaved();
        plan.observations.observe(Anchor::every_instruction(),
                                  std::make_shared<v11321::Thrower>(kFailed, 3));
        return v11321::record_of<std::runtime_error>(
            [&] { (void)this->sim.run(qc, kShots, 5, s, plan); });
    };
    const auto want = fail({ShotCounting::Strings, 0.0}, 1);
    ASSERT_TRUE(want.has_value());
    EXPECT_EQ(want->shots_completed, kFailed);
    EXPECT_EQ(v11321::total(want->counts), kFailed);
    for (const Mode& mode : modes()) {
        for (const int team : {1, 2, 0}) {
            SCOPED_TRACE(text(mode, team));
            const auto got = fail(mode, team);
            ASSERT_TRUE(got.has_value());
            v11321::expect_same_record(*got, *want);
        }
    }
}

TYPED_TEST(V11321ShotCounting, ACutoffThatIsNoFractionIsRefusedBeforeTheFirstGate) {
    constexpr double kInf = std::numeric_limits<double>::infinity();
    for (const double bad : {-0.1, std::nextafter(1.0, 2.0), 1.5, kInf, -kInf,
                             std::numeric_limits<double>::quiet_NaN()}) {
        for (const int shots : {0, 1300}) {
            for (const QuantumCircuit& qc : {v11321::trajectory(3, 3), v11321::terminal(3)}) {
                Shots s;
                s.distinct_fraction = bad;
                const std::string message =
                    v11321::refused_before_the_first_gate(this->sim, qc, shots, s);
                EXPECT_TRUE(v11311::contains(message, "shot_counting_distinct_fraction"))
                    << bad << ": " << message;
            }
        }
    }
}
