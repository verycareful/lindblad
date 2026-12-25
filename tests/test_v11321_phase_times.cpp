// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - where a statevector run spent its time (PhaseTimes).
//
// A clock reading is compared only with a span that contains it, or with exactly
// 0 where the documentation gives a phase nothing.

#include <gtest/gtest.h>

#include "lindblad/observation.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;

namespace {

using Clock = std::chrono::steady_clock;

struct Timed {
    PhaseTimes phases;
    double wall = 0.0;  // measured round the call
    StatevectorSimulator::Result result;
};

struct Case {
    std::string name;
    QuantumCircuit circuit;
    int shots;
    int team = 1;
    bool observed = false;
};

QuantumCircuit unmeasured(int n) {
    QuantumCircuit qc(n, 0);
    v11321::rotations(qc, 0);
    v11321::rotations(qc, 1);
    return qc;
}

QuantumCircuit sampled(int n) {
    QuantumCircuit qc(n, n);
    v11321::rotations(qc, 0);
    v11321::rotations(qc, 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// One for each way a run goes from its circuit to its counts.
std::vector<Case> cases() {
    return {{"a trajectory, no shots", v11321::measured_midway(6), 0},
            {"one state sampled", sampled(8), 500},
            {"no measurement, sampled", unmeasured(8), 500},
            {"no measurement, no shots", unmeasured(8), 0},
            {"shot by shot", v11321::measured_midway(6), 300},
            {"shot by shot on two threads", v11321::measured_midway(6), 300, 2},
            {"observed", v11321::measured_midway(6), 40, 1, true}};
}

Timed timed(const Case& c, bool fused, bool record = true) {
    StatevectorSimulator sim;
    sim.options.record_phase_times = record;
    sim.options.max_parallel_shots = c.team;
    sim.options.fusion_enable = fused;
    sim.options.fusion_costs = v11321::merging_costs();
    RunPlan plan = v11321::unsaved();
    if (c.observed)
        plan.observations.observe(Anchor::every_instruction(),
                                  std::make_shared<v11321::CallCounter>());
    Timed t;
    const auto t0 = Clock::now();
    t.result = sim.run(c.circuit, c.shots, 11, plan);
    t.wall = std::chrono::duration<double>(Clock::now() - t0).count();
    EXPECT_EQ(t.result.phase_times.has_value(), record);
    if (t.result.phase_times) t.phases = *t.result.phase_times;
    return t;
}

}  // namespace

TEST(V11321PhaseTimes, NothingIsRecordedUnlessAsked) {
    EXPECT_FALSE(StatevectorSimulator().run(sampled(4), 10, 1).phase_times.has_value());
}

TEST(V11321PhaseTimes, ThePhasesTileTheRun) {
    for (const Case& c : cases())
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(c.name + (fused ? ", fused" : ""));
            const Timed t = timed(c, fused);
            const PhaseTimes& p = t.phases;
            for (const double phase : {p.setup, p.fusion, p.evolution, p.sampling, p.final_copy}) {
                EXPECT_TRUE(std::isfinite(phase));
                EXPECT_GE(phase, 0.0);
            }
            EXPECT_DOUBLE_EQ(p.total(),
                             p.setup + p.fusion + p.evolution + p.sampling + p.final_copy);
            EXPECT_GT(p.setup, 0.0);
            EXPECT_GT(p.evolution, 0.0);
            EXPECT_GT(p.final_copy, 0.0);
            EXPECT_LE(p.total(), t.wall) << "a span inside the call";
            // The run's own time starts later and ends earlier. It is read from
            // another clock, whose rate may be adjusted by parts in a thousand.
            EXPECT_GE(p.total(), t.result.simulation_time_seconds * 0.999)
                << "some of the run is in no phase";
        }
}

TEST(V11321PhaseTimes, FusionIsChargedOnlyWhereItRan) {
    for (const Case& c : cases()) {
        SCOPED_TRACE(c.name);
        EXPECT_EQ(timed(c, false).phases.fusion, 0.0);
        // Watching a run keeps its gates as they were written.
        const double fusion = timed(c, true).phases.fusion;
        if (c.observed) {
            EXPECT_EQ(fusion, 0.0);
        } else {
            EXPECT_GT(fusion, 0.0);
        }
    }
}

TEST(V11321PhaseTimes, SamplingIsChargedWhereOneThreadSampled) {
    for (const Case& c : cases()) {
        SCOPED_TRACE(c.name);
        const Timed t = timed(c, false);
        if (t.result.execution.shot_threads > 1) {
            EXPECT_EQ(t.phases.sampling, 0.0) << "one clock cannot divide several threads' time";
        } else if (c.shots > 0) {
            EXPECT_GT(t.phases.sampling, 0.0);
        }
    }
}

TEST(V11321PhaseTimes, RecordingChangesNoBit) {
    for (const Case& c : cases())
        for (const bool fused : {false, true}) {
            SCOPED_TRACE(c.name + (fused ? ", fused" : ""));
            v11321::expect_same_run(timed(c, fused, true).result, timed(c, fused, false).result);
        }
}
