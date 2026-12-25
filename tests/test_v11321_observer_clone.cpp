// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - which thread calls an observer: one that says how it is split lets
// its run use a team, and any other keeps the whole run on the caller's thread.

#include <gtest/gtest.h>

#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using v11321::Shots;

namespace {

using Threads = std::set<std::thread::id>;

// =============================================================================
// Observers of a caller's own
// =============================================================================

// Derived from an observer that clones, overriding observe alone: the clone()
// it inherits makes the base class.
class InheritsClone : public ClassicalRegisterObserver {
public:
    void observe(const ObservationContext& ctx) override {
        ++calls;
        threads.insert(std::this_thread::get_id());
        ClassicalRegisterObserver::observe(ctx);
    }
    std::int64_t calls = 0;
    Threads threads;
};

// The same with a clone and a merge of its own.
class ClonesItself : public InheritsClone {
public:
    std::unique_ptr<Observer> clone() const override { return std::make_unique<ClonesItself>(); }
    void merge(Observer& other) override {
        auto& from = dynamic_cast<ClonesItself&>(other);
        calls += from.calls;
        threads.insert(from.threads.begin(), from.threads.end());
        ClassicalRegisterObserver::merge(other);
    }
};

// Clones, and leaves merge() to the base.
class ClonesWithoutMerge : public Observer {
public:
    void observe(const ObservationContext&) override {}
    std::unique_ptr<Observer> clone() const override {
        return std::make_unique<ClonesWithoutMerge>();
    }
};

// Declines to be split, as an observer does that says nothing about it.
class SaysNothing : public Observer {
public:
    void observe(const ObservationContext&) override {
        ++calls;
        threads.insert(std::this_thread::get_id());
    }
    std::int64_t calls = 0;
    Threads threads;
};

// Never produces anything on any run, so the pre-flight drops it.
class NeverReads : public SaysNothing {
public:
    bool preflight(const PreflightContext&) override { return false; }
};

RunPlan watching(const ObserverPtr& first, const ObserverPtr& second = nullptr) {
    RunPlan plan;
    plan.observations.observe(Anchor::at_end(), first);
    if (second) plan.observations.observe(Anchor::at_end(), second);
    return plan;
}

template <class Sim>
class V11321ObserverClone : public ::testing::Test {
protected:
    // A run of `shots` shots on `team` threads; returns how many walked them.
    int threads_of(const RunPlan& plan, int shots, int team) {
        Shots s;
        s.team = team;
        return Sim{}.run(v11321::trajectory(4, 4), shots, 7, s, plan).execution.shot_threads;
    }
    const Threads caller{std::this_thread::get_id()};
};
using Simulators =
    ::testing::Types<v11321::Sv, v11321::Dm, v11321::Clifford, v11321::Mps>;
TYPED_TEST_SUITE(V11321ObserverClone, Simulators);

constexpr int kShots = 4000;

}  // namespace

TYPED_TEST(V11321ObserverClone, AnInheritedCloneKeepsTheRunOnTheCallersThread) {
    for (const int team : {1, 0, v11321::available()}) {
        SCOPED_TRACE("team " + std::to_string(team));
        const auto observer = std::make_shared<InheritsClone>();
        EXPECT_EQ(this->threads_of(watching(observer), kShots, team), 1);
        EXPECT_EQ(observer->calls, kShots) << "an override skipped";
        EXPECT_EQ(observer->count(), static_cast<std::size_t>(kShots));
        EXPECT_EQ(observer->threads, this->caller);
    }
}

TYPED_TEST(V11321ObserverClone, ACloneOfItsOwnClassGetsEveryFiringOnATeam) {
    for (const int team : {1, 0, v11321::available()}) {
        SCOPED_TRACE("team " + std::to_string(team));
        const auto observer = std::make_shared<ClonesItself>();
        const int threads = this->threads_of(watching(observer), kShots, team);
        EXPECT_EQ(observer->calls, kShots);
        EXPECT_EQ(observer->count(), static_cast<std::size_t>(kShots));
        if (team > 1) {
            EXPECT_GT(threads, 1) << "an observer that clones kept the run on one thread";
        }
        EXPECT_LE(observer->threads.size(), static_cast<std::size_t>(threads));
    }
}

TYPED_TEST(V11321ObserverClone, AnObserverThatCannotBeSplitIsCalledOnTheCallersThread) {
    const int team = v11321::available();
    constexpr int kFew = 40;  // a StateObserver keeps every state

    Threads callback_threads;
    int callback_calls = 0;
    const auto callback = std::make_shared<CallbackObserver>([&](const ObservationContext& ctx) {
        EXPECT_EQ(ctx.shot, callback_calls) << "out of shot order";
        ++callback_calls;
        callback_threads.insert(std::this_thread::get_id());
    });
    EXPECT_EQ(this->threads_of(watching(callback), kShots, team), 1);
    EXPECT_EQ(callback_calls, kShots);
    EXPECT_EQ(callback_threads, this->caller);

    const auto silent = std::make_shared<SaysNothing>();
    EXPECT_EQ(this->threads_of(watching(silent), kShots, team), 1);
    EXPECT_EQ(silent->calls, kShots);
    EXPECT_EQ(silent->threads, this->caller);

    const auto state = std::make_shared<StateObserver>();
    EXPECT_EQ(this->threads_of(watching(state), kFew, team), 1);
    EXPECT_EQ(state->count(), static_cast<std::size_t>(kFew));

    const auto beside = std::make_shared<ClonesItself>();
    EXPECT_EQ(this->threads_of(watching(beside, std::make_shared<StateObserver>()), kFew, team), 1);
    EXPECT_EQ(beside->calls, kFew);
    EXPECT_EQ(beside->threads, this->caller);
}

TYPED_TEST(V11321ObserverClone, ARunInsideAParallelRegionStaysOnItsThread) {
    bool active = false;
    int threads = 0;
    const auto observer = std::make_shared<ClonesItself>();
    Threads mine;
#ifdef _OPENMP
    // OpenMP would give a nested team here, so staying on one thread is the
    // library's own doing.
    const int levels = omp_get_max_active_levels();
    omp_set_max_active_levels(2);
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
            active = omp_in_parallel() != 0;
            mine.insert(std::this_thread::get_id());
            if (active) threads = this->threads_of(watching(observer), kShots, 2);
        }
    }
    omp_set_max_active_levels(levels);
#endif
    if (!active) GTEST_SKIP() << "the runtime gave no second thread";
    EXPECT_EQ(threads, 1);
    EXPECT_EQ(observer->calls, kShots);
    EXPECT_EQ(observer->threads, mine);
}

// Making a clone can be dear, so a run makes one to learn whether the observer
// clones and one to a chunk, whatever has to fit beside its team. One that
// declines is asked once.
TYPED_TEST(V11321ObserverClone, ARunMakesOneCloneToAChunkAndOneToLearnWhetherItCan) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    class Counted : public Observer {
    public:
        Counted(std::shared_ptr<std::atomic<int>> asked, bool declines)
            : asked_(std::move(asked)), declines_(declines) {}
        void observe(const ObservationContext&) override {}
        std::unique_ptr<Observer> clone() const override {
            ++*asked_;
            return declines_ ? nullptr : std::make_unique<Counted>(asked_, false);
        }
        void merge(Observer&) override {}

    private:
        std::shared_ptr<std::atomic<int>> asked_;
        bool declines_;
    };
    constexpr int kRun = 1300;
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::SerialIfShort,
                                    ShotMemory::Exact, ShotMemory::FixedShare}) {
        for (const bool declines : {false, true}) {
            SCOPED_TRACE(std::string(to_string(memory)) + (declines ? ", declines" : ", clones"));
            const auto asked = std::make_shared<std::atomic<int>>(0);
            const auto observer = std::make_shared<Counted>(asked, declines);
            RunPlan plan;
            plan.observations.observe(Anchor::at_start(), observer);
            plan.observations.observe(Anchor::at_end(), observer);
            Shots s;
            s.team = 2;
            s.memory = memory;
            (void)TypeParam{}.run(v11321::trajectory(4, 4), kRun, 7, s, plan);
            EXPECT_LE(asked->load(), 1 + (declines ? 0 : detail::chunk_shots(kRun).count));
        }
    }
}

// An observer the pre-flight drops has no say in the team, whatever it would
// have answered.
TYPED_TEST(V11321ObserverClone, ADroppedObserverKeepsNoRunOffItsTeam) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::Exact, ShotMemory::FixedShare}) {
        SCOPED_TRACE(to_string(memory));
        const RunPlan plan =
            watching(std::make_shared<NeverReads>(), std::make_shared<v11321::CallCounter>());
        Shots s;
        s.team = 2;
        s.memory = memory;
        const auto got = TypeParam{}.run(v11321::trajectory(4, 4), kShots, 7, s, plan);
        EXPECT_EQ(got.execution.shot_threads, 2);
    }
}

TYPED_TEST(V11321ObserverClone, AnObserverThatClonesHasToSayHowItMerges) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";
    const auto error = v11311::thrown<InternalError>([&] {
        RunPlan plan = watching(std::make_shared<ClonesWithoutMerge>());
        plan.options.save_failed_runs = RunPlan::Options::SaveFailedRuns::DoNotSave;
        (void)this->threads_of(plan, 600, 2);
    });
    ASSERT_TRUE(error.has_value());
    EXPECT_TRUE(v11311::contains(error->what(), "merge()")) << error->what();
}

// =============================================================================
// V11321ObserverContract - the questions a run asks of its observers
// =============================================================================

TEST(V11321ObserverContract, TheDefaultMergeIsAnInternalError) {
    ClonesWithoutMerge one, other;
    const auto error = v11311::thrown<InternalError>([&] { one.merge(other); });
    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->entry_point(), "Observer::merge");
}

TEST(V11321ObserverContract, ACloneOfAnotherClassDeclines) {
    EXPECT_EQ(detail::clone_for_team(InheritsClone{}), nullptr);
    EXPECT_EQ(detail::clone_for_team(SaysNothing{}), nullptr);
    EXPECT_EQ(detail::clone_for_team(StateObserver{}), nullptr);
    EXPECT_NE(detail::clone_for_team(ClonesItself{}), nullptr);
    EXPECT_NE(detail::clone_for_team(ClassicalRegisterObserver{}), nullptr);
}

TEST(V11321ObserverContract, NoBuiltInObserverMergesAnotherKind) {
    PurityObserver purity;
    ProbabilityObserver probability;
    EXPECT_TRUE(v11311::thrown<InternalError>([&] { purity.merge(probability); }).has_value());
    EXPECT_TRUE(v11311::thrown<InternalError>([&] { probability.merge(purity); }).has_value());
}

TEST(V11321ObserverContract, ADroppedObserverLeavesItsAnchorUnwatched) {
    QuantumCircuit qc = v11321::trajectory(3, 3);
    qc.instructions[2].label = "here";
    const auto runs = [&](const Anchor& anchor, bool beside) {
        RunPlan plan;
        const auto kept = std::make_shared<v11321::CallCounter>();
        plan.observations.observe(anchor, std::make_shared<NeverReads>());
        if (beside) plan.observations.observe(anchor, kept);
        detail::ObservationRunner runner(plan, qc, StateForm::Statevector, "V11321ObserverContract");
        return runner.active();
    };
    for (const Anchor& anchor : {Anchor::after_instruction(1), Anchor::after_label("here")}) {
        EXPECT_FALSE(runs(anchor, false)) << "an emptied anchor keeps the run watched";
        EXPECT_TRUE(runs(anchor, true)) << "the other observer of the anchor went with it";
    }
}

TEST(V11321ObserverContract, ARunForksWhenEveryObserverLeftClones) {
    const QuantumCircuit qc = v11321::trajectory(3, 3);
    const auto forks = [&](const RunPlan& plan) {
        detail::ObservationRunner runner(plan, qc, StateForm::Statevector, "V11321ObserverContract");
        const bool first = runner.forkable();
        EXPECT_EQ(runner.forkable(), first);
        return first;
    };
    const auto clones = std::make_shared<ClonesItself>();
    EXPECT_FALSE(forks(RunPlan{})) << "nothing is watched";
    EXPECT_FALSE(forks(watching(std::make_shared<NeverReads>()))) << "nothing is left to watch";
    EXPECT_TRUE(forks(watching(clones)));
    EXPECT_TRUE(forks(watching(clones, std::make_shared<PurityObserver>())));
    EXPECT_FALSE(forks(watching(clones, std::make_shared<SaysNothing>())));
    EXPECT_FALSE(forks(watching(std::make_shared<InheritsClone>(), clones)));
    EXPECT_TRUE(forks(watching(clones, std::make_shared<NeverReads>())))
        << "an observer the pre-flight dropped has no say";
}
