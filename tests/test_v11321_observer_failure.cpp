// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - a watched run that fails, and what its observers may allocate: the
// observers and the record hold the firings a run on one thread would have
// reached, and each thread's copies answer to the memory that is left for them.

#include <gtest/gtest.h>

#include "lindblad/detail/chunk_observers.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lindblad;
using detail::bytes_text;
using v11321::Shots;

namespace {

template <class Sim>
class V11321ObserverFailure : public ::testing::Test {};
using Simulators =
    ::testing::Types<v11321::Sv, v11321::Dm, v11321::Clifford, v11321::Mps>;
TYPED_TEST_SUITE(V11321ObserverFailure, Simulators);

void expect_firings_up_to(const BundleWriter& observer, int shot, int last_instruction,
                          int instructions) {
    ASSERT_EQ(observer.count(),
              static_cast<std::size_t>(shot) * static_cast<std::size_t>(instructions) +
                  static_cast<std::size_t>(last_instruction + 1));
    for (std::size_t k = 0; k < observer.count(); ++k) {
        const FiringPoint& p = observer.point(k);
        ASSERT_EQ(p.shot, static_cast<int>(k) / instructions) << "firing " << k;
        ASSERT_EQ(p.instruction, static_cast<int>(k) % instructions) << "firing " << k;
    }
}

}  // namespace

// =============================================================================
// V11321ObserverFailure - an observer that throws in a chunk above 0
// =============================================================================

TYPED_TEST(V11321ObserverFailure, TheObserversHoldTheFiringsBeforeTheThrow) {
    constexpr int kShots = 1300;
    constexpr int kFailed = 777;
    constexpr int kAt = 3;
    ASSERT_GT(kFailed / detail::chunk_shots(kShots).chunk, 0);
    const QuantumCircuit qc = v11321::trajectory(4, 4);
    const int gates = static_cast<int>(qc.instructions.size());

    std::optional<FailedRun> serial;
    std::vector<int> team_list{1};
    for (const int team : v11321::teams_beside_serial()) team_list.push_back(team);
    for (const int team : team_list) {
        SCOPED_TRACE(std::string(TypeParam::name) + ", team " + std::to_string(team));
        RunPlan plan = v11321::unsaved();
        const auto before = std::make_shared<ClassicalRegisterObserver>("before");
        const auto thrower = std::make_shared<v11321::Thrower>(kFailed, kAt);
        const auto after = std::make_shared<ClassicalRegisterObserver>("after");
        plan.observations.observe(Anchor::every_instruction(), before);
        plan.observations.observe(Anchor::every_instruction(), thrower);
        plan.observations.observe(Anchor::every_instruction(), after);
        Shots s;
        s.team = team;
        auto record = v11321::record_of<std::runtime_error>(
            [&] { (void)TypeParam{}.run(qc, kShots, 5, s, plan); });
        ASSERT_TRUE(record.has_value());
        ASSERT_TRUE(record->where.has_value());
        EXPECT_EQ(record->where->shot, kFailed);
        EXPECT_EQ(record->shots_completed, kFailed);
        EXPECT_EQ(v11321::total(record->counts), kFailed);

        // The observer attached before the thrower saw the instruction it threw
        // at, the one attached after did not; neither holds a later shot.
        expect_firings_up_to(*before, kFailed, kAt, gates);
        expect_firings_up_to(*after, kFailed, kAt - 1, gates);
        EXPECT_EQ(thrower->calls(), std::int64_t{kFailed} * gates + kAt + 1);

        // The labelled ones reached the record too.
        const ObservationBundle& bundle = record->observations;
        ASSERT_EQ(bundle.size(), before->count() + after->count());
        for (std::size_t k = 0; k < before->count(); ++k) {
            const FiringPoint& p = before->point(k);
            const std::string label =
                "before@" + std::to_string(p.instruction) + "#" + std::to_string(p.shot);
            ASSERT_TRUE(bundle.contains(label)) << label;
            ASSERT_EQ(bundle.integers(label), before->clbits(k)) << label;
        }

        if (!serial) {
            serial = std::move(record);
            continue;
        }
        v11321::expect_same_record(*record, *serial);
        for (const std::string& label : serial->observations.labels())
            ASSERT_EQ(bundle.integers(label), serial->observations.integers(label)) << label;
    }
}

// =============================================================================
// V11321ObserverBudget - what a team thread's observers may allocate
// =============================================================================

TEST(V11321ObserverBudget, AThreadIsHeldToItsShareOrToWhatTheStatesLeave) {
    constexpr std::uint64_t kCap = 10'000;
    constexpr std::uint64_t kHeld = 1'500;   // what the run holds with one state
    constexpr std::uint64_t kState = 1'000;
    const char* const who = "V11321ObserverBudget";
    detail::ShotTeam team;
    team.threads = 4;

    EXPECT_FALSE(detail::team_budget(false, team, kCap, kHeld, kState, who).has_value());

    const auto shared = detail::team_budget(true, team, kCap, kHeld, kState, who);
    ASSERT_TRUE(shared.has_value());
    EXPECT_EQ(shared->cap(), kCap);
    EXPECT_EQ(shared->live(), kHeld + 3 * kState) << "every thread's state is there";

    team.share_bytes = 2'375;
    const auto fixed = detail::team_budget(true, team, kCap, kHeld, kState, who);
    ASSERT_TRUE(fixed.has_value());
    EXPECT_EQ(fixed->cap(), team.share_bytes);
    EXPECT_EQ(fixed->live(), kState) << "its own state is there";

    // A size that saturates stays over any cap.
    team.share_bytes = 0;
    constexpr std::uint64_t kMost = std::numeric_limits<std::uint64_t>::max();
    EXPECT_EQ(detail::team_budget(true, team, kCap, kHeld, kMost / 2, who)->live(), kMost);
}

// An observer that needs the dense amplitudes of a chain gets them on every
// thread of a team, while the run's memory allows.
TEST(V11321ObserverBudget, AWatchedTeamConvertsItsChains) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    const v11311::WarningCapture quiet;
    constexpr int kShots = 1300;
    const auto observer = std::make_shared<ProbabilityObserver>();
    RunPlan plan;
    plan.options.cost = Cost::Unlimited;
    plan.observations.observe(Anchor::at_end(), observer);
    Shots s;
    s.team = v11321::available();
    const auto got = v11321::Mps{}.run(v11321::measured_midway(6), kShots, 5, s, plan);
    EXPECT_GT(got.execution.shot_threads, 1);
    EXPECT_EQ(observer->count(), static_cast<std::size_t>(kShots));
}

// The same copy against a thread's share of the cap: it fits the whole cap and
// not half of it.
TEST(V11321ObserverBudget, ACopyOverAThreadsShareFailsTheRunAndNamesTheShare) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    const v11311::WarningCapture quiet;
    constexpr int kQubits = 18;
    constexpr int kBond = 2;
    const MPSState product(kQubits, kBond);
    const std::uint64_t copy =
        StateView(StateForm::MPS, &product, kQubits).conversion_bytes(StateForm::Statevector);
    const std::uint64_t mebibyte = std::uint64_t{1} << 20;
    const std::uint64_t cap_mb = copy / mebibyte + 1;
    // A watched run holds the chain of its result, two entries to a site, beside
    // the shares.
    const std::uint64_t held = 2 * std::uint64_t{kQubits} * sizeof(Complex128);
    const std::uint64_t share = (cap_mb * mebibyte - held) / 2;
    ASSERT_LT(share, copy);

    v11321::Mps sim;
    sim.max_bond_dim = kBond;
    const auto run = [&](ShotMemory memory, int team) {
        const auto observer = std::make_shared<ProbabilityObserver>();
        RunPlan plan = v11321::unsaved();
        plan.options.cost = Cost::Unlimited;
        plan.observations.observe(Anchor::at_end(), observer);
        Shots s;
        s.team = team;
        s.memory = memory;
        s.cap_mb = cap_mb;
        (void)sim.run(v11321::two_coins(kQubits, true), 2, 5, s, plan);
        EXPECT_EQ(observer->count(), 2u);
    };
    run(ShotMemory::FixedShare, 1);
    run(ShotMemory::Shrink, 2);
    const auto error = v11311::thrown<RuntimeFailure>([&] { run(ShotMemory::FixedShare, 2); });
    ASSERT_TRUE(error.has_value());
    EXPECT_TRUE(v11311::contains(error->what(), bytes_text(copy))) << error->what();
    EXPECT_TRUE(v11311::contains(error->what(), "cap of " + bytes_text(share))) << error->what();
    EXPECT_TRUE(v11311::contains(error->what(), "ProbabilityObserver")) << error->what();
}
