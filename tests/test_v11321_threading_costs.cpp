// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - ThreadingCosts: which sets are refused, and what a measured one
// holds.
//
// A figure is never compared with another: a measurement is held to its shape
// (one finite, positive entry per team size), to being kept, and to what
// the OpenMP runtime itself says about its block time.

#include <gtest/gtest.h>

#include "lindblad/backends/local_backend.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

using namespace lindblad;
using backends::LocalBackend;
using detail::ThreadingParts;

namespace {

constexpr const char* kContext = "V11321ThreadingCosts";

// =============================================================================
// Faults
// =============================================================================

struct Fault {
    std::string names;  // what the refusal has to say
    std::function<void(ThreadingCosts&)> put;
};

std::vector<Fault> faults() {
    using C = ThreadingCosts;
    std::vector<Fault> out = {
        {"team_sizes (the first must be 1)",
         [](C& c) { for (int& t : c.team_sizes) ++t; }},
        {"team_sizes (not strictly ascending)", [](C& c) { c.team_sizes[2] = c.team_sizes[1]; }},
        {"team_sizes (not strictly ascending)",
         [](C& c) { std::swap(c.team_sizes[1], c.team_sizes[2]); }},
        {"region_seconds (2 entries for 3 team sizes)", [](C& c) { c.region_seconds.pop_back(); }},
        {"region_seconds (0 entries", [](C& c) { c.region_seconds.clear(); }},
        {"in_cache.streaming (4 entries", [](C& c) { c.in_cache.streaming.push_back(1e-9); }},
        {"in_cache.diagonal (2 entries", [](C& c) { c.in_cache.diagonal.pop_back(); }},
        {"block_time_ms (negative)", [](C& c) { c.block_time_ms = -1; }},
        {"cold_region_seconds (1 entries", [](C& c) { c.cold_region_seconds = {1e-6}; }},
        {"cold_region_seconds (an entry",
         [](C& c) { c.cold_region_seconds = {1e-6, 0.0, 1e-6}; }},
        {"shared.diagonal (0 entries", [](C& c) { c.shared.diagonal.clear(); }},
        {"shared.streaming (0 entries", [](C& c) { c.shared.streaming.clear(); }},
        {"shared.streaming (an entry", [](C& c) { c.shared.streaming[1] = -1e-9; }},
        {"memory_bound.diagonal (0 entries", [](C& c) { c.memory_bound.diagonal.clear(); }},
        {"memory_bound.streaming (0 entries", [](C& c) { c.memory_bound.streaming.clear(); }},
        {"memory_bound.diagonal (an entry", [](C& c) { c.memory_bound.diagonal[2] = 0.0; }},
        {"memory_bound.dense (must stay empty)",
         [](C& c) { c.memory_bound.dense[3] = c.memory_bound.streaming; }},
    };
    for (std::size_t k = 0; k < 6; ++k) {
        const std::string entry = "dense[" + std::to_string(k) + "]";
        out.push_back({"in_cache." + entry + " (2 entries",
                       [k](C& c) { c.in_cache.dense[k].pop_back(); }});
        out.push_back({"shared." + entry + " (2 entries",
                       [k](C& c) { c.shared.dense[k].pop_back(); }});
    }
    for (const double bad : {0.0, -1e-9, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        out.push_back({"region_seconds (an entry is not finite and positive)",
                       [bad](C& c) { c.region_seconds[1] = bad; }});
        out.push_back({"in_cache.streaming (an entry", [bad](C& c) { c.in_cache.streaming[0] = bad; }});
        out.push_back({"in_cache.diagonal (an entry", [bad](C& c) { c.in_cache.diagonal[2] = bad; }});
        out.push_back({"in_cache.dense[4] (an entry", [bad](C& c) { c.in_cache.dense[4][1] = bad; }});
    }
    return out;
}

// A coherent set for team sizes 1, 2 and 3, whatever this machine has.
ThreadingCosts coherent() {
    ThreadingCosts c;
    c.team_sizes = {1, 2, 3};
    c.region_seconds = {1e-6, 2e-6, 3e-6};
    const std::vector<double> pass{3e-9, 2e-9, 1e-9};
    c.in_cache.streaming = c.in_cache.diagonal = pass;
    c.in_cache.dense.fill(pass);
    c.shared = c.in_cache;
    c.memory_bound.streaming = c.memory_bound.diagonal = pass;
    return c;
}

// =============================================================================
// Every entry point that takes a set
// =============================================================================

struct EntryPoint {
    std::string name;
    std::function<void(const ThreadingCosts&, const RunPlan&)> call;
    bool observable = true;  // takes a RunPlan
};

template <class Sim>
EntryPoint run_of() {
    return {Sim::entry_point, [](const ThreadingCosts& costs, const RunPlan& plan) {
                Sim sim;
                sim.options.threading_costs = costs;
                (void)sim.run(v11321::trajectory(3, 3), 5, 7, {}, plan);
            }};
}

std::vector<EntryPoint> entry_points() {
    std::vector<EntryPoint> out = {run_of<v11321::Sv>(), run_of<v11321::Dm>(),
                                   run_of<v11321::Clifford>(), run_of<v11321::Mps>()};
    out.push_back({"StatevectorSimulator::simulate_circuit",
                   [](const ThreadingCosts& costs, const RunPlan&) {
                       StatevectorSimulator sim;
                       sim.options.threading_costs = costs;
                       Statevector state(2);
                       const Statevector untouched(2);
                       QuantumCircuit qc(2, 0);
                       qc.h(0);
                       try {
                           sim.simulate_circuit(state, qc);
                       } catch (...) {
                           EXPECT_TRUE(v11321::same_bits(state, untouched)) << "a gate ran";
                           throw;
                       }
                   },
                   false});
    out.push_back({"StatevectorSimulator::eval_expectation",
                   [](const ThreadingCosts& costs, const RunPlan&) {
                       StatevectorSimulator sim;
                       sim.options.threading_costs = costs;
                       QuantumCircuit qc(2, 0);
                       qc.h(0);
                       (void)sim.eval_expectation(
                           qc, SparsePauliOp::from_list({{"ZI", Complex128(1.0, 0.0)}}));
                   },
                   false});
    for (const auto& [name, type] :
         {std::pair{v11321::Sv::entry_point, LocalBackend::SimType::STATEVECTOR},
          std::pair{v11321::Dm::entry_point, LocalBackend::SimType::DENSITY_MATRIX},
          std::pair{v11321::Clifford::entry_point, LocalBackend::SimType::CLIFFORD},
          std::pair{v11321::Mps::entry_point, LocalBackend::SimType::MPS}})
        out.push_back({name,
                       [type = type](const ThreadingCosts& costs, const RunPlan&) {
                           LocalBackend::Config config;
                           config.simulator = type;
                           config.threading_costs = costs;
                           (void)LocalBackend(config).run(v11321::trajectory(3, 3), 5, 7);
                       },
                       false});
    return out;
}

void expect_refused_everywhere(const Fault& fault) {
    ThreadingCosts costs = coherent();
    fault.put(costs);
    for (const EntryPoint& entry : entry_points()) {
        SCOPED_TRACE(entry.name + ", " + fault.names);
        (void)take_failed_run();
        const auto counter = std::make_shared<v11321::CallCounter>();
        RunPlan plan = v11321::unsaved();
        if (entry.observable) plan.observations.observe(Anchor::every_instruction(), counter);
        const auto error =
            v11311::thrown<InvalidArgument>([&] { entry.call(costs, plan); });
        EXPECT_EQ(counter->calls(), 0) << "instructions executed before the refusal";
        EXPECT_FALSE(take_failed_run().has_value()) << "a refusal left a record";
        if (!error) continue;
        EXPECT_EQ(error->entry_point(), entry.name);
        v11311::expect_message(*error, {"threading_costs", fault.names});
    }
}

// =============================================================================
// Measured sets
// =============================================================================

void expect_whole(const std::vector<double>& figures, std::size_t sizes, const char* name) {
    EXPECT_EQ(figures.size(), sizes) << name;
    for (const double x : figures) {
        EXPECT_TRUE(std::isfinite(x)) << name;
        EXPECT_GT(x, 0.0) << name;
    }
}

bool same_figures(const ThreadingCosts::Passes& a, const ThreadingCosts::Passes& b) {
    return a.streaming == b.streaming && a.diagonal == b.diagonal && a.dense == b.dense;
}

void expect_identical(const ThreadingCosts& a, const ThreadingCosts& b) {
    EXPECT_EQ(a.team_sizes, b.team_sizes);
    EXPECT_EQ(a.region_seconds, b.region_seconds);
    EXPECT_EQ(a.block_time_ms, b.block_time_ms);
    EXPECT_EQ(a.cold_region_seconds, b.cold_region_seconds);
    EXPECT_TRUE(same_figures(a.in_cache, b.in_cache));
    EXPECT_TRUE(same_figures(a.shared, b.shared));
    EXPECT_TRUE(same_figures(a.memory_bound, b.memory_bound));
    EXPECT_EQ(a.memory_bound_note, b.memory_bound_note);
}

// The sizes the documentation names, from the machine's own figures.
std::vector<int> documented_sizes() {
    const std::size_t all = hw::available_threads();
    const std::size_t domain = hw::threads_per_llc() > 0 ? hw::threads_per_llc() : all;
    std::set<std::size_t> sizes{1, 2, 4, domain, hw::physical_cores(), all};
    if (hw::smt_width() > 0) sizes.insert(domain / hw::smt_width());
    std::vector<int> out;
    for (const std::size_t s : sizes)
        if (s >= 1 && s <= all) out.push_back(static_cast<int>(s));
    return out;
}

// A measurement is kept for one block time, so a test that compares two holds
// it.
using v11321::ScopedBlockTime;

}  // namespace

// =============================================================================
// What is refused
// =============================================================================

TEST(V11321ThreadingCosts, ASetThatDoesNotHoldTogetherIsRefusedEverywhere) {
    for (const Fault& fault : faults()) expect_refused_everywhere(fault);
}

TEST(V11321ThreadingCosts, FiguresWithoutTeamSizesAreRefused) {
    // Something was set, so it is not the default-constructed value that has
    // each run measure what it needs.
    expect_refused_everywhere(
        {"coherent: team_sizes is empty", [](ThreadingCosts& c) { c.team_sizes.clear(); }});
}

TEST(V11321ThreadingCosts, AValueWithAnyOneFieldSetIsNotUnset) {
    EXPECT_TRUE(ThreadingCosts{}.unset());

    const auto expect_set = [](const std::string& field,
                               const std::function<void(ThreadingCosts&)>& put) {
        ThreadingCosts costs;
        put(costs);
        EXPECT_FALSE(costs.unset()) << field;
    };
    expect_set("team_sizes", [](ThreadingCosts& c) { c.team_sizes = {1}; });
    expect_set("region_seconds", [](ThreadingCosts& c) { c.region_seconds = {1e-6}; });
    expect_set("block_time_ms", [](ThreadingCosts& c) { c.block_time_ms = 0; });
    expect_set("cold_region_seconds", [](ThreadingCosts& c) { c.cold_region_seconds = {1e-6}; });
    expect_set("memory_bound_note", [](ThreadingCosts& c) { c.memory_bound_note = "note"; });
    for (const auto& [name, member] : {std::pair{"in_cache", &ThreadingCosts::in_cache},
                                       std::pair{"shared", &ThreadingCosts::shared},
                                       std::pair{"memory_bound", &ThreadingCosts::memory_bound}}) {
        const std::string pass = name;
        expect_set(pass + ".streaming",
                   [m = member](ThreadingCosts& c) { (c.*m).streaming = {1e-9}; });
        expect_set(pass + ".diagonal",
                   [m = member](ThreadingCosts& c) { (c.*m).diagonal = {1e-9}; });
        for (std::size_t k = 0; k < 6; ++k)
            expect_set(pass + ".dense[" + std::to_string(k) + "]",
                       [m = member, k](ThreadingCosts& c) { (c.*m).dense[k] = {1e-9}; });
    }
}

TEST(V11321ThreadingCosts, EveryFaultOfASetIsNamedAtOnce) {
    ThreadingCosts costs = coherent();
    costs.region_seconds.pop_back();
    costs.in_cache.dense[5][0] = 0.0;
    costs.memory_bound.streaming.clear();
    const std::string problem = detail::threading_costs_problem(costs);
    for (const char* name : {"region_seconds", "in_cache.dense[5]", "memory_bound.streaming"})
        EXPECT_TRUE(v11311::contains(problem, name)) << name << " in " << problem;
}

TEST(V11321ThreadingCosts, ACoherentOrUnsetSetIsAccepted) {
    std::vector<ThreadingCosts> accepted{ThreadingCosts{}, coherent()};
    // The parts that may be absent, each absent on its own.
    accepted.push_back(coherent());
    accepted.back().shared = {};
    accepted.push_back(coherent());
    accepted.back().shared.dense[2].clear();
    accepted.push_back(coherent());
    accepted.back().memory_bound = {};
    accepted.push_back(coherent());
    accepted.back().block_time_ms = 0;
    accepted.back().cold_region_seconds = {1e-5, 1e-5, 1e-5};
    // One team size.
    accepted.push_back(ThreadingCosts{});
    accepted.back().team_sizes = {1};
    accepted.back().region_seconds = accepted.back().in_cache.streaming =
        accepted.back().in_cache.diagonal = {1e-9};
    accepted.back().in_cache.dense.fill({1e-9});
    for (std::size_t i = 0; i < accepted.size(); ++i)
        for (const EntryPoint& entry : entry_points()) {
            SCOPED_TRACE(entry.name + ", set " + std::to_string(i));
            EXPECT_NO_THROW(entry.call(accepted[i], v11321::unsaved()));
        }
}

TEST(V11321ThreadingCosts, ASetChangesNoResult) {
    const auto check = [](auto sim) {
        SCOPED_TRACE(sim.name);
        for (const QuantumCircuit& qc : {v11321::trajectory(5, 5), v11321::terminal(5)}) {
            const auto unset = sim.run(qc, 300, 7, {});
            for (const ThreadingCosts& costs :
                 {coherent(), v11321::costs_with(1e-12, 1e-6), v11321::costs_with(1.0, 1e-9)}) {
                sim.options.threading_costs = costs;
                v11321::expect_same_run(sim.run(qc, 300, 7, {}), unset);
            }
            sim.options.threading_costs = {};
        }
    };
    check(v11321::Sv{});
    check(v11321::Dm{});
    check(v11321::Clifford{});
    check(v11321::Mps{});
}

// =============================================================================
// What is measured
// =============================================================================

TEST(V11321ThreadingCosts, TheTeamSizesComeFromTheMachine) {
    EXPECT_EQ(detail::threading_team_sizes(), documented_sizes());
#ifdef _OPENMP
    for (const int cap : {1, 2, 3, 5}) {
        const detail::ScopedThreadCap held(cap, kContext);
        const std::vector<int> sizes = detail::threading_team_sizes();
        EXPECT_EQ(sizes, documented_sizes()) << "under a limit of " << cap;
        EXPECT_EQ(sizes.front(), 1);
        EXPECT_EQ(sizes.back(), cap);
    }
#endif
}

TEST(V11321ThreadingCosts, AMeasuredSetIsWholeAndKept) {
    for (const int cap : {0, 2}) {
        SCOPED_TRACE("limit " + std::to_string(cap));
        const ScopedBlockTime same(200);
        const detail::ScopedThreadCap held(cap, kContext);
        const ThreadingCosts costs = StatevectorSimulator::measured_threading_costs();
        EXPECT_EQ(detail::threading_costs_problem(costs), "");
        EXPECT_EQ(costs.team_sizes, detail::threading_team_sizes());
        EXPECT_EQ(costs.team_sizes.back(), static_cast<int>(hw::available_threads()));
        const std::size_t n = costs.team_sizes.size();
        expect_whole(costs.region_seconds, n, "region_seconds");
        for (const auto& [name, passes] : {std::pair{"in_cache", &costs.in_cache},
                                           std::pair{"shared", &costs.shared}}) {
            expect_whole(passes->streaming, n, name);
            expect_whole(passes->diagonal, n, name);
            for (const auto& dense : passes->dense) expect_whole(dense, n, name);
        }
        // Measured with a reason to be empty, never empty without one.
        if (costs.memory_bound_note.empty()) {
            expect_whole(costs.memory_bound.streaming, n, "memory_bound");
            expect_whole(costs.memory_bound.diagonal, n, "memory_bound");
        } else {
            EXPECT_TRUE(costs.memory_bound.streaming.empty()) << costs.memory_bound_note;
            EXPECT_TRUE(costs.memory_bound.diagonal.empty()) << costs.memory_bound_note;
        }
        for (const auto& dense : costs.memory_bound.dense) EXPECT_TRUE(dense.empty());
        expect_identical(StatevectorSimulator::measured_threading_costs(), costs);
    }
}

TEST(V11321ThreadingCosts, OnlyThePartsAskedForAreMeasured) {
#if defined(__linux__) && defined(_OPENMP)
    // One processor and one thread: a key of the store no other test uses.
    cpu_set_t mask;
    if (::sched_getaffinity(0, sizeof mask, &mask) != 0)
        GTEST_SKIP() << "the affinity mask cannot be read";
    if (omp_get_proc_bind() != omp_proc_bind_false) GTEST_SKIP() << "OpenMP binding is in force";
    std::size_t last = 0;
    for (std::size_t p = 0; p < static_cast<std::size_t>(CPU_SETSIZE); ++p)
        if (CPU_ISSET(p, &mask)) last = p;
    const v11321::ScopedAffinity one({last});
    if (!one.ok()) GTEST_SKIP() << "the affinity mask cannot be set";
    const detail::ScopedThreadCap held(1, kContext);

    const ThreadingCosts region = detail::measure_threading_costs(ThreadingParts::Region);
    if (!region.in_cache.streaming.empty()) GTEST_SKIP() << "this process already measured the rest";
    expect_whole(region.region_seconds, 1, "region_seconds");
    EXPECT_TRUE(region.shared.streaming.empty());
    EXPECT_TRUE(region.memory_bound.streaming.empty());
    EXPECT_TRUE(region.memory_bound_note.empty()) << "nobody asked for it";

    const ThreadingCosts light = detail::measure_threading_costs(ThreadingParts::InCache);
    EXPECT_EQ(light.region_seconds, region.region_seconds) << "measured again";
    expect_whole(light.in_cache.streaming, 1, "in_cache.streaming");
    EXPECT_TRUE(light.in_cache.dense[0].empty());

    // Room for one MiB less than the scratch state needs, then for all of it.
    const std::uint64_t scratch = detail::threading_memory_scratch_bytes();
    const std::uint64_t mib = detail::mib_to_bytes(1);
    if (scratch <= mib) GTEST_SKIP() << "no L3 size, so nothing to measure beyond the caches";
    ASSERT_EQ(scratch % mib, 0u);
    EXPECT_GE(scratch, 2 * hw::llc_bytes() * hw::llc_instances()) << "it has to outgrow the caches";
    const ThreadingCosts shut =
        StatevectorSimulator::measured_threading_costs(false, scratch / mib - 1);
    EXPECT_EQ(detail::threading_costs_problem(shut), "");
    EXPECT_TRUE(shut.memory_bound.streaming.empty());
    EXPECT_TRUE(shut.memory_bound.diagonal.empty());
    for (const std::string& needle : {std::string("memory cap"), std::to_string(scratch / mib - 1),
                                      std::to_string(scratch / mib)})
        EXPECT_TRUE(v11311::contains(shut.memory_bound_note, needle)) << shut.memory_bound_note;

    const ThreadingCosts open = StatevectorSimulator::measured_threading_costs(false, scratch / mib);
    if (v11311::contains(open.memory_bound_note, "operating system"))
        GTEST_SKIP() << open.memory_bound_note;
    EXPECT_EQ(open.memory_bound_note, "");
    expect_whole(open.memory_bound.streaming, 1, "memory_bound.streaming");
    expect_whole(open.memory_bound.diagonal, 1, "memory_bound.diagonal");
    // Once measured, a tighter cap takes nothing away.
    expect_identical(StatevectorSimulator::measured_threading_costs(false, 1), open);
#else
    GTEST_SKIP() << "needs OpenMP and a thread's affinity mask (Linux)";
#endif
}

TEST(V11321ThreadingCosts, SeveralFirstCallersReadOneMeasurement) {
#ifdef _OPENMP
    // A limit no other suite takes, so the store has no entry for it yet.
    std::array<ThreadingCosts, 4> read;
    std::vector<std::thread> callers;
    for (ThreadingCosts& mine : read)
        callers.emplace_back([&mine] {
            const ScopedBlockTime same(200);
            const detail::ScopedThreadCap held(7, kContext);
            mine = detail::measure_threading_costs(ThreadingParts::Region);
        });
    for (std::thread& t : callers) t.join();
    expect_whole(read[0].region_seconds, read[0].team_sizes.size(), "region_seconds");
    for (const ThreadingCosts& other : read) expect_identical(other, read[0]);
#else
    GTEST_SKIP() << "no OpenMP in this build";
#endif
}

// =============================================================================
// The block time
// =============================================================================

TEST(V11321ThreadingCosts, TheBlockTimeIsTheRuntimesOwn) {
    const ThreadingCosts costs = detail::measure_threading_costs(ThreadingParts::Region);
#if defined(_OPENMP) && defined(KMP_VERSION_MAJOR)
    ASSERT_TRUE(costs.block_time_ms.has_value());
    EXPECT_EQ(*costs.block_time_ms, kmp_get_blocktime());
    const auto spin = detail::worker_spin_seconds();
    ASSERT_EQ(spin.has_value(), kmp_get_blocktime() != std::numeric_limits<int>::max());
    if (spin) {
        EXPECT_GT(*spin, kmp_get_blocktime() * 1e-3) << "a worker is asleep only after it";
    }
#else
    EXPECT_FALSE(costs.block_time_ms.has_value());
    EXPECT_FALSE(detail::worker_spin_seconds().has_value());
    EXPECT_FALSE(detail::threading_cold_regions_quick());
    EXPECT_TRUE(detail::measure_threading_costs(ThreadingParts::ColdRegions)
                    .cold_region_seconds.empty())
        << "nothing says how long to wait";
#endif
}

TEST(V11321ThreadingCosts, ColdRegionsAreMeasuredWhenAskedForOrQuick) {
#if defined(_OPENMP) && defined(KMP_VERSION_MAJOR)
    const detail::ScopedThreadCap held(2, kContext);
    const std::size_t sizes = detail::threading_team_sizes().size();
    {
        // Workers that sleep at once leave nothing to wait out.
        const ScopedBlockTime sleeps(0);
        EXPECT_TRUE(detail::threading_cold_regions_quick());
        const ThreadingCosts costs = StatevectorSimulator::measured_threading_costs();
        EXPECT_EQ(costs.block_time_ms, 0);
        expect_whole(costs.cold_region_seconds, sizes, "cold_region_seconds");
    }
    {
        // Seven samples a size, each past 60 ms, are more than the tenth of a
        // second an unasked measurement may wait. What was asked for is kept, so
        // a repetition in this process takes a block time of its own.
        static int next_ms = 60;
        const int block_ms = next_ms++;
        const ScopedBlockTime spins(block_ms);
        EXPECT_FALSE(detail::threading_cold_regions_quick());
        const ThreadingCosts unasked = StatevectorSimulator::measured_threading_costs();
        EXPECT_EQ(unasked.block_time_ms, block_ms);
        EXPECT_TRUE(unasked.cold_region_seconds.empty());
        const ThreadingCosts asked = StatevectorSimulator::measured_threading_costs(true);
        expect_whole(asked.cold_region_seconds, sizes, "cold_region_seconds");
        EXPECT_EQ(asked.region_seconds, unasked.region_seconds) << "the rest was measured again";
    }
#else
    GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
#endif
}

// =============================================================================
// Between the sizes
// =============================================================================

TEST(V11321ThreadingCosts, AFigureIsReadBetweenItsSizes) {
    const std::vector<int> sizes{1, 2, 6, 14};
    const std::vector<double> values{8.0, 4.0, 2.0, 10.0};
    const auto at = [&](int t) { return detail::threading_interpolate(sizes, values, t); };
    for (std::size_t i = 0; i < sizes.size(); ++i) EXPECT_EQ(at(sizes[i]), values[i]);
    EXPECT_DOUBLE_EQ(at(3), 3.5);
    EXPECT_DOUBLE_EQ(at(5), 2.5);
    EXPECT_DOUBLE_EQ(at(12), 8.0);
    // Outside them, the nearest one.
    EXPECT_EQ(at(0), 8.0);
    EXPECT_EQ(at(15), 10.0);
    EXPECT_EQ(at(1000), 10.0);
    EXPECT_EQ(detail::threading_interpolate({1}, {5.0}, 3), 5.0);
}
