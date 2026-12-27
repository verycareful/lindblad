// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the options LocalBackend hands to the simulator a run reaches,
// the report it hands back, and the constructors that take options.
//
// What reached a simulator is read from the record of a failed run, which names
// every option of it. A Clifford run without observers has no way to fail once
// it has begun, so that simulator's options are read from what they do.

#include <gtest/gtest.h>

#include "lindblad/backends/local_backend.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace lindblad;
using backends::LocalBackend;
using v11321::Clifford;
using v11321::Dm;
using v11321::Mps;
using v11321::Shots;
using v11321::Sv;
using Config = LocalBackend::Config;
using Type = LocalBackend::SimType;
using Options = std::map<std::string, std::string>;

namespace {

constexpr std::uint64_t kSeed = 7;

LocalBackend backend(Type type, const std::function<void(Config&)>& set = {}) {
    Config config;
    config.simulator = type;
    if (set) set(config);
    return LocalBackend(config);
}

// A NaN gate after a measurement, on every shot. Narrower than any memory cap
// or thread limit a test sets.
QuantumCircuit failing() {
    QuantumCircuit qc(3, 3);
    qc.h(0).cx(0, 1);
    qc.measure(0, 0);
    v11321::poison(qc, 1);
    qc.measure(1, 1);
    return qc;
}

// The options a failing run's record names, the plan's left out.
Options named_by(const std::optional<FailedRun>& record) {
    Options out;
    if (record)
        for (const auto& [name, value] : record->options)
            if (name.rfind("plan.", 0) != 0) out[name] = value;
    return out;
}
Options reached(LocalBackend through) {
    return named_by(
        v11321::record_of<RuntimeFailure>([&] { (void)through.run(failing(), 5, kSeed); }));
}

// The names that differ between two records, with the second's value.
Options changed(const Options& from, const Options& to) {
    Options out;
    for (const auto& [name, value] : to)
        if (!from.contains(name) || from.at(name) != value) out[name] = value;
    for (const auto& [name, value] : from)
        if (!to.contains(name)) out[name] = "(absent)";
    return out;
}

// One field of Config: what it is called in a record, a value that is not its
// default, and the simulators that have the option.
struct Field {
    std::string name;
    std::string value;
    std::function<void(Config&)> set;
    bool sv = true, dm = true, mps = true;
};

std::vector<Field> fields() {
    const ThreadingCosts costs = v11321::costs_with(1e-6, 1e-9);
    std::string sizes;
    for (const int t : costs.team_sizes) sizes += (sizes.empty() ? "" : ",") + std::to_string(t);
    const StatevectorSimulator::FusionCosts merging = v11321::merging_costs();
    std::string fusion = "\"dense=";
    for (std::size_t k = 0; k < std::size(merging.dense); ++k)
        fusion += (k ? "," : "") + detail::option_value(merging.dense[k]);
    fusion += " diagonal=" + detail::option_value(merging.diagonal) +
              " controlled_phase=" + detail::option_value(merging.controlled_phase) + "\"";
    constexpr double kFraction = 0.25;
    return {
        {"max_parallel_threads", "1", [](Config& c) { c.max_parallel_threads = 1; }},
        {"threading_costs", "\"set for team sizes " + sizes + "\"",
         [=](Config& c) { c.threading_costs = costs; }},
        {"team_settling", "\"FirstCall\"",
         [](Config& c) { c.team_settling = TeamSettling::FirstCall; }},
        {"max_memory_mb", "4096", [](Config& c) { c.max_memory_mb = 4096; }},
        {"prefix_reuse", "\"Off\"", [](Config& c) { c.prefix_reuse = PrefixReuse::Off; }},
        {"max_parallel_shots", "1", [](Config& c) { c.max_parallel_shots = 1; }},
        {"shot_memory", "\"SerialIfShort\"",
         [](Config& c) { c.shot_memory = ShotMemory::SerialIfShort; }},
        {"shot_counting", "\"Strings\"", [](Config& c) { c.shot_counting = ShotCounting::Strings; }},
        {"shot_counting_distinct_fraction", detail::option_value(kFraction),
         [](Config& c) { c.shot_counting_distinct_fraction = kFraction; }},
        {"min_amplitudes_per_thread", "4096",
         [](Config& c) { c.min_amplitudes_per_thread = 4096; }, true, true, false},
        {"thread_placement", "\"None\"",
         [](Config& c) { c.thread_placement = ThreadPlacement::None; }, true, true, false},
        {"shot_team_min_cached_states", "3",
         [](Config& c) { c.shot_team_min_cached_states = 3; }, true, true, false},
        {"qubit_limit", "\"Lift\"", [](Config& c) { c.qubit_limit = QubitLimit::Lift; }, true, false,
         true},
        {"fusion_enable", "false", [](Config& c) { c.fusion_enable = false; }, true, false, false},
        {"fusion_threshold", "2", [](Config& c) { c.fusion_threshold = 2; }, true, false, false},
        {"fusion_max_qubit", "3", [](Config& c) { c.fusion_max_qubit = 3; }, true, false, false},
        {"fusion_costs", fusion, [=](Config& c) { c.fusion_costs = merging; }, true, false, false},
        {"fusion_calibration", "\"OneThread\"",
         [](Config& c) {
             c.fusion_calibration = StatevectorSimulator::FusionCalibration::OneThread;
         },
         true, false, false},
        {"max_bond_dim", "5", [](Config& c) { c.mps_bond_dim = 5; }, false, false, true},
        {"max_loss", "0.25", [](Config& c) { c.max_loss = 0.25; }, false, false, true},
        {"loss_response", "\"Throw\"",
         [](Config& c) { c.loss_response = LossResponse::Throw; }, false, false, true},
    };
}

struct Target {
    Type type;
    const char* name;
    bool Field::*has;
};
const std::vector<Target> kTargets = {{Type::STATEVECTOR, "statevector", &Field::sv},
                                      {Type::DENSITY_MATRIX, "density matrix", &Field::dm},
                                      {Type::MPS, "mps", &Field::mps}};

}  // namespace

TEST(V11321BackendOptions, EveryFieldReachesTheSimulatorsThatHaveIt) {
    // A field added to Config stops this from compiling until it is listed.
    const auto [simulator, selection, threads, grain, placement, settling, costs, memory, shots,
                shot_memory,
                cached, counting, fraction, prefix, fuses, threshold, widest, fusion, calibration,
                bond, loss, response, limit] = Config{};
    constexpr std::size_t kFieldsBesideTheSelection = 21;
    const std::vector<Field> all = fields();
    ASSERT_EQ(all.size(), kFieldsBesideTheSelection);
    (void)std::tie(simulator, selection, threads, grain, placement, settling, costs, memory, shots,
                   shot_memory);
    (void)std::tie(cached, counting, fraction, prefix, fuses, threshold, widest, fusion, calibration,
                   bond, loss, response, limit);

    for (const Target& target : kTargets) {
        SCOPED_TRACE(target.name);
        const Options plain = reached(backend(target.type));
        ASSERT_FALSE(plain.empty());
        Options every;
        for (const Field& field : all) {
            SCOPED_TRACE(field.name);
            Options want;
            if (field.*target.has) want[field.name] = field.value;
            every.insert(want.begin(), want.end());
            EXPECT_EQ(changed(plain, reached(backend(target.type, field.set))), want);
        }
        // All at once, none in another's place.
        EXPECT_EQ(changed(plain, reached(backend(target.type,
                                                 [&](Config& c) {
                                                     for (const Field& f : all) f.set(c);
                                                 }))),
                  every);
    }
}

TEST(V11321BackendOptions, ACliffordRunFollowsTheConfiguration) {
    const QuantumCircuit walked = v11321::trajectory(6, 6), sampled = v11321::terminal(6);
    constexpr int kShots = 4000;
    const auto report = [&](const QuantumCircuit& qc, const std::function<void(Config&)>& set) {
        return backend(Type::CLIFFORD, set).run(qc, kShots, kSeed).execution;
    };
    const auto refused = [&](const std::function<void(Config&)>& set) {
        const auto error = v11311::thrown<InvalidArgument>([&] { (void)report(walked, set); });
        return error ? std::string(error->what()) : std::string("(accepted)");
    };
    EXPECT_EQ(report(walked, [](Config& c) { c.max_parallel_threads = 1; }).threads_available, 1u);
    if (hw::available_threads() < 2) GTEST_SKIP() << "one thread has no team to choose";
    // One set of costs under which a team pays, so that what else is set decides.
    const ThreadingCosts free = v11321::costs_with(1e-12, 1e-9);
    const auto costs_too = [&](const std::function<void(Config&)>& set) {
        return report(walked, [&](Config& c) {
            c.threading_costs = free;
            if (set) set(c);
        });
    };
    const ExecutionReport priced = costs_too({});
    ASSERT_TRUE(priced.threading_costs.has_value());
    EXPECT_EQ(priced.threading_costs->region_seconds, free.region_seconds);
    EXPECT_FALSE(report(walked, {}).threading_costs.has_value());

    EXPECT_EQ(report(sampled, [](Config& c) { c.team_settling = TeamSettling::Off; }).sampling_settling,
              TeamSettlingStatus::Off);
    EXPECT_NE(report(sampled, {}).sampling_settling, TeamSettlingStatus::Off);

    EXPECT_EQ(report(walked, [](Config& c) { c.max_parallel_shots = 2; }).shot_threads, 2);
    EXPECT_GT(priced.shot_threads, 1) << "these costs give a team";
    if (hw::llc_bytes() > 0) {
        constexpr std::size_t kMoreThanFit = std::numeric_limits<std::uint32_t>::max();
        EXPECT_EQ(
            costs_too([](Config& c) { c.shot_team_min_cached_states = kMoreThanFit; }).shot_threads, 1);
    }
    // Exact needs a team by name, and no thread's state fits a share of nothing.
    EXPECT_NE(refused([](Config& c) { c.shot_memory = ShotMemory::Exact; }), "(accepted)");
    const QuantumCircuit wide = v11321::trajectory(6000, 6000);  // some megabytes of tableau
    const auto capped = v11311::thrown<InvalidArgument>([&] {
        (void)backend(Type::CLIFFORD, [](Config& c) {
            c.max_memory_mb = 12;
            c.max_parallel_shots = 2;
            c.shot_memory = ShotMemory::Exact;
        }).run(wide, 2, kSeed);
    });
    ASSERT_TRUE(capped.has_value()) << "a team over the cap was accepted";
    EXPECT_NE(std::string(capped->what()).find("12"), std::string::npos) << capped->what();
}

TEST(V11321BackendOptions, TheReportIsTheSimulators) {
    // Costs that are set: nothing of the report depends on a measurement.
    const ThreadingCosts costs = v11321::costs_with(1e-6, 1e-9);
    const auto compare = [&](const auto& sim_type, Type type, const QuantumCircuit& qc) {
        SCOPED_TRACE(std::string(sim_type.name) + ", " + std::to_string(qc.n_qubits) + " qubits");
        auto sim = sim_type;
        sim.options.threading_costs = costs;
        Shots s;
        s.team = 1;
        const auto direct = sim.run(qc, 200, kSeed, s);
        const auto through = backend(type, [&](Config& c) {
                                 c.threading_costs = costs;
                                 c.max_parallel_shots = 1;
                                 c.fusion_enable = false;
                                 c.mps_bond_dim = Mps{}.max_bond_dim;
                             }).run(qc, 200, kSeed);
        EXPECT_EQ(through.counts, direct.counts);
        EXPECT_GT(through.simulation_time_seconds, 0.0);
        const ExecutionReport &a = through.execution, &b = direct.execution;
        EXPECT_EQ(a.threads_available, b.threads_available);
        EXPECT_EQ(a.team_rule, b.team_rule);
        EXPECT_EQ(a.parallel_grain, b.parallel_grain);
        ASSERT_EQ(a.threading_costs.has_value(), b.threading_costs.has_value());
        if (a.threading_costs) {
            EXPECT_EQ(a.threading_costs->team_sizes, b.threading_costs->team_sizes);
            EXPECT_EQ(a.threading_costs->region_seconds, b.threading_costs->region_seconds);
        }
        ASSERT_EQ(a.kernel_teams.size(), b.kernel_teams.size());
        for (std::size_t i = 0; i < a.kernel_teams.size(); ++i) {
            const KernelTeamUse &x = a.kernel_teams[i], &y = b.kernel_teams[i];
            EXPECT_EQ(x.pass_class, y.pass_class);
            EXPECT_EQ(x.decisions, y.decisions);
            EXPECT_EQ(x.histogram, y.histogram);
            EXPECT_EQ(x.grain_fallbacks, y.grain_fallbacks);
        }
        EXPECT_EQ(a.placement, b.placement);
        EXPECT_EQ(a.team_settling, b.team_settling);
        EXPECT_EQ(a.settling_candidates, b.settling_candidates);
        EXPECT_EQ(a.shot_threads, b.shot_threads);
        EXPECT_EQ(a.threads_per_shot, b.threads_per_shot);
        EXPECT_EQ(a.sampling_threads, b.sampling_threads);
        EXPECT_EQ(a.sampling_settling, b.sampling_settling);
        EXPECT_EQ(a.sampling_candidates, b.sampling_candidates);
    };
    for (const QuantumCircuit& qc : {v11321::trajectory(6, 6), v11321::terminal(6)}) {
        compare(Sv{}, Type::STATEVECTOR, qc);
        compare(Dm{}, Type::DENSITY_MATRIX, qc);
        compare(Clifford{}, Type::CLIFFORD, qc);
        compare(Mps{}, Type::MPS, qc);
    }
}

TEST(V11321BackendOptions, WhatASimulatorRefusesTheBackendRefuses) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    struct Bad {
        const char* what;
        std::function<void(Config&)> set;
        Shots same;
    };
    const auto shots = [](const std::function<void(Shots&)>& set) {
        Shots s;
        set(s);
        return s;
    };
    const std::vector<Bad> bad = {
        {"a negative thread limit", [](Config& c) { c.max_parallel_threads = -1; },
         shots([](Shots& s) { s.max_threads = -1; })},
        {"a negative shot team", [](Config& c) { c.max_parallel_shots = -1; },
         shots([](Shots& s) { s.team = -1; })},
        {"Exact without a team", [](Config& c) { c.shot_memory = ShotMemory::Exact; },
         shots([](Shots& s) { s.memory = ShotMemory::Exact; })},
        {"a fraction above 1", [](Config& c) { c.shot_counting_distinct_fraction = 1.5; },
         shots([](Shots& s) { s.distinct_fraction = 1.5; })},
        {"a negative fraction", [](Config& c) { c.shot_counting_distinct_fraction = -0.5; },
         shots([](Shots& s) { s.distinct_fraction = -0.5; })},
        {"a fraction that is no number",
         [=](Config& c) { c.shot_counting_distinct_fraction = nan; },
         shots([=](Shots& s) { s.distinct_fraction = nan; })},
    };
    const QuantumCircuit qc = v11321::trajectory(4, 4);
    const auto both_refuse = [&](const auto& sim, Type type) {
        for (const Bad& b : bad) {
            SCOPED_TRACE(std::string(sim.name) + ", " + b.what);
            (void)take_failed_run();
            EXPECT_TRUE(v11311::thrown<InvalidArgument>([&] { (void)sim.run(qc, 5, kSeed, b.same); })
                            .has_value());
            EXPECT_TRUE(v11311::thrown<InvalidArgument>(
                            [&] { (void)backend(type, b.set).run(qc, 5, kSeed); })
                            .has_value());
            EXPECT_FALSE(take_failed_run().has_value()) << "a refusal left a record";
        }
    };
    both_refuse(Sv{}, Type::STATEVECTOR);
    both_refuse(Dm{}, Type::DENSITY_MATRIX);
    both_refuse(Clifford{}, Type::CLIFFORD);
    both_refuse(Mps{}, Type::MPS);
    EXPECT_TRUE(v11311::thrown<InvalidArgument>([&] {
                    (void)backend(Type::STATEVECTOR, [](Config& c) {
                        c.fusion_max_qubit = 9;
                    }).run(qc, 5, kSeed);
                }).has_value());
}

// =============================================================================
// Constructors and saved records
// =============================================================================

namespace {

// Options of `Sim`, each one of 1.1.32.0 away from its default.
template <class Sim>
auto unusual() {
    auto options = Sim{}.options;
    options.max_parallel_threads = 1;
    options.threading_costs = v11321::costs_with(1e-6, 1e-9);
    options.team_settling = TeamSettling::Adaptive;
    options.max_memory_mb = 2048;
    options.prefix_reuse = PrefixReuse::Manual;
    options.max_parallel_shots = 1;
    options.shot_memory = ShotMemory::Exact;
    options.shot_counting = ShotCounting::Packed;
    options.shot_counting_distinct_fraction = 0.125;
    if constexpr (!std::is_same_v<Sim, Mps>) options.shot_team_min_cached_states = 5;
    if constexpr (std::is_same_v<Sim, Sv> || std::is_same_v<Sim, Dm>) {
        options.min_amplitudes_per_thread = 512;
        options.thread_placement = ThreadPlacement::None;
    }
    return options;
}

// Fails at the first instruction, on every simulator.
RunPlan stopped_at_once() {
    RunPlan plan;
    plan.observations.observe(Anchor::after_instruction(0), std::make_shared<v11321::Thrower>(0, 0));
    return plan;
}

template <class Sim, class Built>
auto call(Built& sim, const RunPlan& plan) {
    const QuantumCircuit qc = v11321::trajectory(3, 3);
    if constexpr (std::is_same_v<Sim, Dm>) return sim.run(qc, NoiseModel{}, 5, kSeed, plan);
    else if constexpr (std::is_same_v<Sim, Mps>) return sim.run(qc, 8, 5, kSeed, plan);
    else return sim.run(qc, 5, kSeed, plan);
}

template <class Sim, class Simulator>
void check_constructor_and_record() {
    SCOPED_TRACE(Sim::name);
    const v11311::TempDir dir("constructed");
    RunPlan plan = stopped_at_once();
    plan.options.failed_run_dir = dir.path();
    const auto record = [&](Simulator& sim) {
        return v11321::record_of<std::runtime_error>([&] { (void)call<Sim>(sim, plan); });
    };
    Simulator built(unusual<Sim>()), assigned, plain;
    assigned.options = unusual<Sim>();
    const auto from_built = record(built);
    ASSERT_TRUE(from_built.has_value());
    EXPECT_EQ(named_by(from_built), named_by(record(assigned)));
    EXPECT_GE(changed(named_by(record(plain)), named_by(from_built)).size(), 9u)
        << "every option set is named";

    ASSERT_TRUE(from_built->saved_to.has_value()) << "the record was not saved";
    const FailedRun loaded = load_failed_run(*from_built->saved_to);
    EXPECT_EQ(loaded.options, from_built->options);
}

}  // namespace

TEST(V11321BackendOptions, AConstructorKeepsItsOptionsAndASavedRecordToo) {
    check_constructor_and_record<Sv, StatevectorSimulator>();
    check_constructor_and_record<Dm, DensityMatrixSimulator>();
    check_constructor_and_record<Clifford, CliffordSimulator>();
    check_constructor_and_record<Mps, MPSSimulator>();
}

TEST(V11321BackendOptions, ABatchGivesEachCircuitItsOwnRun) {
    const std::vector<QuantumCircuit> circuits = {v11321::terminal(4), v11321::trajectory(5, 5),
                                                  v11321::terminal(6)};
    for (const Type type :
         {Type::STATEVECTOR, Type::DENSITY_MATRIX, Type::CLIFFORD, Type::MPS, Type::AUTO}) {
        SCOPED_TRACE(static_cast<int>(type));
        const auto batch = backend(type).run_batch(circuits, 300, kSeed);
        ASSERT_EQ(batch.size(), circuits.size());
        for (std::size_t i = 0; i < circuits.size(); ++i)
            EXPECT_EQ(batch[i].counts, backend(type).run(circuits[i], 300, kSeed).counts);
    }
}

TEST(V11321BackendOptions, TheCallersThreadLimitIsBackAfterEveryRun) {
#ifdef _OPENMP
    const int before = omp_get_max_threads();
    if (before < 2) GTEST_SKIP() << "one thread leaves nothing to limit";
    for (const Type type : {Type::STATEVECTOR, Type::DENSITY_MATRIX, Type::CLIFFORD, Type::MPS}) {
        SCOPED_TRACE(static_cast<int>(type));
        const auto one = [](Config& c) { c.max_parallel_threads = 1; };
        const auto result = backend(type, one).run(v11321::trajectory(4, 4), 20, kSeed);
        EXPECT_EQ(result.execution.threads_available, 1u);
        EXPECT_EQ(omp_get_max_threads(), before);
        if (type == Type::CLIFFORD) continue;  // its runs have no way to fail once begun
        EXPECT_FALSE(reached(backend(type, one)).empty());
        EXPECT_EQ(omp_get_max_threads(), before) << "after a failure";
    }
#endif
}
