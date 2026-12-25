// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// Runs compared over shot teams, for the 1.1.32.1 suites of the four
// simulators' shot loops and of the observers that follow them.
//
// The oracle is the run on one thread (max_parallel_shots = 1): every team has
// to give its counts, its final state bit for bit, and on a failure its record.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observation.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace v11321 {

// =============================================================================
// What a comparison runs over
// =============================================================================

inline const std::vector<std::uint64_t>& seeds() {
    static const std::vector<std::uint64_t> values{1, 0xDEADBEEF};
    return values;
}

// No shot, one, two, either side of the largest run whose chunks hold one shot
// each, and a run of several shots to a chunk whose last chunk is short.
inline const std::vector<int>& shot_counts() {
    static const std::vector<int> values{0, 1, 2, lindblad::SHOT_CHUNK_TARGET - 1,
                                         lindblad::SHOT_CHUNK_TARGET + 1, 1300};
    return values;
}

// The automatic team (0), then every named one above one thread.
inline std::vector<int> teams_beside_serial() {
    std::vector<int> out{0};
    for (const int t : teams())
        if (t > 1) out.push_back(t);
    return out;
}

inline int available() { return static_cast<int>(lindblad::hw::available_threads()); }

// The options of a run that the shot loops read, the same on every simulator.
struct Shots {
    int team = 0;
    lindblad::ShotMemory memory = lindblad::ShotMemory::Shrink;
    std::uint64_t cap_mb = 0;
    int max_threads = 0;
    lindblad::ShotCounting counting = lindblad::ShotCounting::Auto;
    double distinct_fraction = 0.0;
    lindblad::PrefixReuse prefix = lindblad::PrefixReuse::Hardware;
};

template <class Options>
Options with(Options options, const Shots& s) {
    options.max_parallel_shots = s.team;
    options.shot_memory = s.memory;
    options.max_memory_mb = s.cap_mb;
    options.max_parallel_threads = s.max_threads;
    options.shot_counting = s.counting;
    options.shot_counting_distinct_fraction = s.distinct_fraction;
    options.prefix_reuse = s.prefix;
    return options;
}

// =============================================================================
// The four simulators behind one call
// =============================================================================
// counts_idle_threads = ExecutionReport::shot_threads counts a thread of the
// team that found no chunk left; an MPS run counts the threads that built a chain.
// Each holds what it does not share with the others. The statevector's fusion
// is off: a plan priced on the machine may change the last bits of a state.

struct Sv {
    using State = lindblad::Statevector;
    static constexpr const char* name = "statevector";
    static constexpr bool counts_idle_threads = true;
    static constexpr const char* entry_point = "StatevectorSimulator::run";
    lindblad::StatevectorSimulator::Options options = [] {
        lindblad::StatevectorSimulator::Options o;
        o.fusion_enable = false;
        return o;
    }();

    lindblad::StatevectorSimulator::Result run(const lindblad::QuantumCircuit& qc, int shots,
                                               std::uint64_t seed, const Shots& s,
                                               const lindblad::RunPlan& plan = {}) const {
        lindblad::StatevectorSimulator sim;
        sim.options = with(options, s);
        return sim.run(qc, shots, seed, plan);
    }
};

struct Dm {
    using State = lindblad::DensityMatrix;
    static constexpr const char* name = "density matrix";
    static constexpr bool counts_idle_threads = true;
    static constexpr const char* entry_point = "DensityMatrixSimulator::run";
    lindblad::DensityMatrixSimulator::Options options;
    lindblad::NoiseModel noise;

    lindblad::DensityMatrixSimulator::Result run(const lindblad::QuantumCircuit& qc, int shots,
                                                 std::uint64_t seed, const Shots& s,
                                                 const lindblad::RunPlan& plan = {}) const {
        lindblad::DensityMatrixSimulator sim;
        sim.options = with(options, s);
        return sim.run(qc, noise, shots, seed, plan);
    }
};

struct Clifford {
    using State = lindblad::StabilizerState;
    static constexpr const char* name = "clifford";
    static constexpr bool counts_idle_threads = true;
    static constexpr const char* entry_point = "CliffordSimulator::run";
    lindblad::CliffordSimulator::Options options;

    lindblad::CliffordSimulator::Result run(const lindblad::QuantumCircuit& qc, int shots,
                                            std::uint64_t seed, const Shots& s,
                                            const lindblad::RunPlan& plan = {}) const {
        lindblad::CliffordSimulator sim;
        sim.options = with(options, s);
        return sim.run(qc, shots, seed, plan);
    }
};

struct Mps {
    using State = lindblad::MPSState;
    static constexpr const char* name = "mps";
    static constexpr bool counts_idle_threads = false;
    static constexpr const char* entry_point = "MPSSimulator::run";
    lindblad::MPSSimulator::Options options;
    int max_bond_dim = 8;

    lindblad::MPSSimulator::Result run(const lindblad::QuantumCircuit& qc, int shots,
                                       std::uint64_t seed, const Shots& s,
                                       const lindblad::RunPlan& plan = {}) const {
        lindblad::MPSSimulator sim;
        sim.options = with(options, s);
        return sim.run(qc, max_bond_dim, shots, seed, plan);
    }
};

// =============================================================================
// Comparing successful runs
// =============================================================================

using Counts = std::map<std::string, int>;

inline Counts sorted(const std::unordered_map<std::string, int>& counts) {
    return {counts.begin(), counts.end()};
}

inline std::int64_t total(const std::unordered_map<std::string, int>& counts) {
    std::int64_t sum = 0;
    for (const auto& [key, n] : counts) sum += n;
    return sum;
}

// What an MPS run's splits add up to. svd_time_ns is a clock reading and is
// left out.
inline void expect_same_profile(const lindblad::MPSState& a, const lindblad::MPSState& b) {
    EXPECT_EQ(a.svd_call_count(), b.svd_call_count());
    EXPECT_EQ(a.jacobi_rescue_count(), b.jacobi_rescue_count());
    EXPECT_EQ(a.gram_fallback_count(), b.gram_fallback_count());
    EXPECT_EQ(a.ignored_rejection_count(), b.ignored_rejection_count());
    EXPECT_EQ(a.truncation_error(), b.truncation_error());
    EXPECT_EQ(a.floor_rejected_weight(), b.floor_rejected_weight());
}

template <class Result>
void expect_same_run(const Result& got, const Result& serial) {
    EXPECT_EQ(sorted(got.counts), sorted(serial.counts));
    EXPECT_TRUE(same_bits(got.final_state, serial.final_state)) << "the final states differ";
    if constexpr (std::is_same_v<std::decay_t<decltype(got.final_state)>, lindblad::MPSState>)
        expect_same_profile(got.final_state, serial.final_state);
}

// The run on every team against the one on one thread, over seeds() and
// `shots_list`. `s` holds everything but the team; `team_list` is compared with
// one thread. A named team also has to form, or the comparison shows nothing.
template <class Sim>
void expect_same_on_every_team(const Sim& sim, const lindblad::QuantumCircuit& qc,
                               Shots s = {},
                               const std::vector<int>& team_list = teams_beside_serial(),
                               const std::vector<int>& shots_list = shot_counts()) {
    int widest = 0;
    for (const int shots : shots_list) {
        for (const std::uint64_t seed : seeds()) {
            Shots one = s;
            one.team = 1;
            if (one.memory == lindblad::ShotMemory::Exact) one.memory = lindblad::ShotMemory::Shrink;
            const auto serial = sim.run(qc, shots, seed, one);
            ASSERT_EQ(total(serial.counts), shots) << Sim::name << ", seed " << seed;
            for (const int team : team_list) {
                SCOPED_TRACE(std::string(Sim::name) + ", " + std::to_string(shots) +
                             " shots, seed " + std::to_string(seed) + ", team " +
                             std::to_string(team) + ", " + to_string(s.memory));
                s.team = team;
                const auto got = sim.run(qc, shots, seed, s);
                expect_same_run(got, serial);
                const int threads =
                    std::max(got.execution.shot_threads, got.execution.sampling_threads);
                if (team > 1 && shots > 0) {
                    const int named = std::min(team, lindblad::detail::chunk_shots(shots).count);
                    if (Sim::counts_idle_threads || got.execution.sampling_threads > 0) {
                        EXPECT_EQ(threads, named) << "the shots did not run on the team named";
                    } else {
                        EXPECT_LE(threads, named);
                    }
                }
                widest = std::max(widest, threads);
                if (::testing::Test::HasFailure()) return;
            }
        }
    }
    if (team_list.back() > 1) {
        EXPECT_GT(widest, 1) << Sim::name << ": no run was shared";
    }
}

// =============================================================================
// Circuits
// =============================================================================
// Not Clifford, for the simulators that take any gate. The angles differ on
// every qubit, so no outcome distribution reads the same back to front.

// A rotation on every qubit and a chain of entanglers.
inline void rotations(lindblad::QuantumCircuit& qc, int salt) {
    const int n = qc.n_qubits;
    for (int q = 0; q < n; ++q)
        qc.ry(lindblad::PI * (q + 1 + salt) / (n + 2 + salt), q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
}

// A measurement halfway, and every qubit measured at the end.
inline lindblad::QuantumCircuit measured_midway(int n) {
    lindblad::QuantumCircuit qc(n, n);
    rotations(qc, 0);
    qc.measure(0, 0);
    rotations(qc, 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// Two gates conditioned on a measurement, into a register twice as wide as the
// qubits. Clifford but for one rotation.
inline lindblad::QuantumCircuit feedforward() {
    using GT = lindblad::Instruction::GateType;
    lindblad::QuantumCircuit qc(3, 6);
    qc.h(0);
    qc.ry(lindblad::PI / 3, 2);
    qc.measure(0, 0);
    qc.add_if(0, 1, GT::X, {1});
    qc.add_if(0, 0, GT::H, {2});
    for (int q = 0; q < 3; ++q) qc.measure(q, q + 3);
    return qc;
}

// Two resets of entangled qubits. mid = a measurement before them, which every
// simulator then walks shot by shot (a reset alone is a channel on the density
// matrix).
inline lindblad::QuantumCircuit with_resets(bool mid) {
    lindblad::QuantumCircuit qc(4, 4);
    rotations(qc, 2);
    if (mid) qc.measure(1, 1);
    qc.reset(0);
    qc.reset(2);
    rotations(qc, 3);
    qc.measure_all();
    return qc;
}

// A reset and no measurement: each shot samples the qubits.
inline lindblad::QuantumCircuit reset_without_measure(int n) {
    lindblad::QuantumCircuit qc(n, 0);
    rotations(qc, 4);
    qc.reset(1);
    rotations(qc, 5);
    return qc;
}

// Two entangled qubits of n, whose shots stay cheap however wide the state is.
// mid = a measurement of qubit 0 before them, so the shots are walked one by one.
inline lindblad::QuantumCircuit two_coins(int n, bool mid) {
    lindblad::QuantumCircuit qc(n, n);
    qc.h(0);
    if (mid) qc.measure(0, 2);
    qc.h(1);
    qc.cx(1, 0);
    qc.measure(0, 0);
    qc.measure(1, 1);
    return qc;
}

// One qubit teleported through a Bell pair and turned back: clbit 2 reads 0 in
// every shot, clbits 0 and 1 are fair coins.
inline lindblad::QuantumCircuit teleportation() {
    using GT = lindblad::Instruction::GateType;
    lindblad::QuantumCircuit qc(3, 3);
    qc.h(0);
    qc.h(1);
    qc.cx(1, 2);
    qc.cx(0, 1);
    qc.h(0);
    qc.measure(0, 0);
    qc.measure(1, 1);
    qc.add_if(1, 1, GT::X, {2});
    qc.add_if(0, 1, GT::Z, {2});
    qc.h(2);
    qc.measure(2, 2);
    return qc;
}

template <class Sim>
void expect_teleportation_never_errs(const Sim& sim) {
    std::vector<int> team_list = teams_beside_serial();
    team_list.push_back(1);
    for (const int team : team_list) {
        SCOPED_TRACE(std::string(Sim::name) + ", team " + std::to_string(team));
        Shots s;
        s.team = team;
        const auto counts = sorted(sim.run(teleportation(), 1300, 7, s).counts);
        EXPECT_EQ(counts.size(), 4u) << "both coins fall both ways";
        for (const auto& [key, n] : counts)
            EXPECT_EQ(key.front(), '0') << "clbit 2 in " << key;
    }
}

// `rounds` fair coins, tossed one after another on one qubit, coin k into clbit
// k modulo the width, in a register of `clbits`.
inline lindblad::QuantumCircuit coins(int rounds, int clbits) {
    lindblad::QuantumCircuit qc(1, clbits);
    for (int k = 0; k < rounds; ++k) {
        qc.h(0);
        qc.measure(0, k % clbits);
    }
    return qc;
}

// =============================================================================
// Failing runs
// =============================================================================

// A gate that puts NaN into the amplitudes of any state it acts on.
inline void poison(lindblad::QuantumCircuit& qc, int qubit) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    qc.unitary({{nan, 0}, {0, 0}, {0, 0}, {1, 0}}, {qubit}, "nan",
               lindblad::ValidationOptions{lindblad::Validation::Ignore});
}

// Fails at the first shot whose mid-circuit measurement reads 1, which happens
// with probability 1 / one_in.
inline lindblad::QuantumCircuit rarely_poisoned(int one_in) {
    lindblad::QuantumCircuit qc(2, 2);
    qc.ry(2.0 * std::asin(std::sqrt(1.0 / one_in)), 0);
    qc.measure(0, 0);
    poison(qc, 1);
    qc.instructions.back().set_condition(0, 1);
    qc.measure(1, 1);
    return qc;
}

// Every shot completes and leaves a state that is not finite: the poisoned gate
// comes after the last measurement, on the qubit it measured, so the shots are
// walked one by one.
inline lindblad::QuantumCircuit poisoned_at_the_end() {
    lindblad::QuantumCircuit qc(2, 2);
    qc.h(0);
    qc.measure(0, 0);
    poison(qc, 0);
    return qc;
}

// One evolution serves every shot, and its state is not finite when the shots
// are to be drawn from it.
inline lindblad::QuantumCircuit poisoned_before_sampling(int n) {
    lindblad::QuantumCircuit qc(n, n);
    rotations(qc, 0);
    poison(qc, 0);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// Throws a std::runtime_error when it is called at one shot and instruction, and
// counts its calls. It clones, so its run may use a team.
class Thrower : public lindblad::Observer {
public:
    Thrower(int shot, int instruction) : shot_(shot), instruction_(instruction) {}
    void observe(const lindblad::ObservationContext& ctx) override {
        ++calls_;
        if (ctx.shot == shot_ && ctx.instruction_index == instruction_)
            throw std::runtime_error("thrown at shot " + std::to_string(shot_));
    }
    std::unique_ptr<lindblad::Observer> clone() const override {
        return std::make_unique<Thrower>(shot_, instruction_);
    }
    void merge(lindblad::Observer& other) override {
        calls_ += dynamic_cast<Thrower&>(other).calls_;
    }
    std::int64_t calls() const { return calls_; }

private:
    int shot_;
    int instruction_;
    std::int64_t calls_ = 0;
};

inline lindblad::RunPlan unsaved() {
    lindblad::RunPlan plan;
    plan.options.save_failed_runs = lindblad::RunPlan::Options::SaveFailedRuns::DoNotSave;
    return plan;
}

// The record of a run that has to fail with exactly E.
template <class E, class Fn>
std::optional<lindblad::FailedRun> record_of(Fn&& run) {
    (void)lindblad::take_failed_run();
    if (!v11311::thrown<E>(std::forward<Fn>(run))) return std::nullopt;
    std::optional<lindblad::FailedRun> record = lindblad::take_failed_run();
    EXPECT_TRUE(record.has_value()) << "the failed run left no record";
    return record;
}

// Everything a record says but the options, which name the team.
inline void expect_same_record(const lindblad::FailedRun& got, const lindblad::FailedRun& want) {
    ASSERT_TRUE(want.where.has_value());
    v11311::expect_point(got.where, want.where->shot, want.where->instruction, want.where->gate,
                         want.where->qubits);
    EXPECT_EQ(got.entry_point, want.entry_point);
    EXPECT_EQ(got.shots_requested, want.shots_requested);
    EXPECT_EQ(got.shots_completed, want.shots_completed);
    EXPECT_EQ(got.seed, want.seed);
    EXPECT_EQ(got.exception_type, want.exception_type);
    EXPECT_EQ(got.message, want.message);
    EXPECT_EQ(sorted(got.counts), sorted(want.counts));
    ASSERT_EQ(got.state.index(), want.state.index());
    std::visit(
        [&](const auto& state) {
            using State = std::decay_t<decltype(state)>;
            if constexpr (!std::is_same_v<State, std::monostate>) {
                EXPECT_TRUE(same_bits(state, std::get<State>(want.state)))
                    << "the failing shots' states differ";
            }
        },
        got.state);
}

// A gate of NaN reached by one shot in 300, whose first lies in a chunk above 0,
// leaves the record of a run on one thread, whichever chunks finished first.
template <class Sim>
void expect_same_failure_on_every_team(const Sim& sim, Shots s = {}) {
    constexpr int kShots = 4000;
    constexpr std::uint64_t kSeed = 99;
    const lindblad::QuantumCircuit qc = rarely_poisoned(300);
    s.team = 1;
    const auto want = record_of<lindblad::RuntimeFailure>(
        [&] { (void)sim.run(qc, kShots, kSeed, s, unsaved()); });
    ASSERT_TRUE(want.has_value());
    ASSERT_TRUE(want->where.has_value());
    ASSERT_GE(want->where->shot, lindblad::detail::chunk_shots(kShots).chunk)
        << "the failing shot has to lie above chunk 0";
    EXPECT_EQ(want->shots_completed, want->where->shot);
    EXPECT_EQ(total(want->counts), want->shots_completed);
    EXPECT_TRUE(std::holds_alternative<typename Sim::State>(want->state));
    for (const int team : teams_beside_serial()) {
        SCOPED_TRACE(std::string(Sim::name) + ", team " + std::to_string(team));
        s.team = team;
        const auto got = record_of<lindblad::RuntimeFailure>(
            [&] { (void)sim.run(qc, kShots, kSeed, s, unsaved()); });
        ASSERT_TRUE(got.has_value());
        expect_same_record(*got, *want);
    }
}

// Every shot completes and the final-state check refuses what they leave: the
// record names the last shot, with all of them completed.
template <class Sim>
void expect_the_final_check_names_the_last_shot(const Sim& sim) {
    constexpr int kShots = 1300;
    std::vector<int> team_list = teams_beside_serial();
    team_list.push_back(1);
    for (const lindblad::PrefixReuse prefix :
         {lindblad::PrefixReuse::Off, lindblad::PrefixReuse::Hardware}) {
        for (const int team : team_list) {
            SCOPED_TRACE(std::string(Sim::name) + ", team " + std::to_string(team) +
                         (prefix == lindblad::PrefixReuse::Off ? ", no snapshot" : ""));
            Shots s;
            s.team = team;
            s.prefix = prefix;
            const auto record = record_of<lindblad::RuntimeFailure>(
                [&] { (void)sim.run(poisoned_at_the_end(), kShots, 7, s, unsaved()); });
            ASSERT_TRUE(record.has_value());
            ASSERT_TRUE(record->where.has_value());
            EXPECT_EQ(record->where->shot, kShots - 1);
            EXPECT_EQ(record->shots_completed, kShots);
            EXPECT_EQ(total(record->counts), kShots);
        }
    }
}

// A failure while sampling belongs to no shot, so the record names none.
template <class Sim>
void expect_a_sampling_failure_names_no_shot(const Sim& sim, const lindblad::QuantumCircuit& qc) {
    std::vector<int> team_list = teams_beside_serial();
    team_list.push_back(1);
    for (const int team : team_list) {
        SCOPED_TRACE(std::string(Sim::name) + ", team " + std::to_string(team));
        Shots s;
        s.team = team;
        const auto record = record_of<lindblad::RuntimeFailure>(
            [&] { (void)sim.run(qc, 1300, 7, s, unsaved()); });
        ASSERT_TRUE(record.has_value());
        ASSERT_TRUE(record->where.has_value());
        EXPECT_EQ(record->where->shot, -1);
        EXPECT_EQ(record->where->instruction, -1);
        EXPECT_EQ(record->shots_completed, 0);
        EXPECT_TRUE(record->counts.empty());
        EXPECT_TRUE(std::holds_alternative<typename Sim::State>(record->state));
    }
}

// Throws a std::runtime_error when the run ends, after the shots were drawn.
class EndThrower : public lindblad::Observer {
public:
    void observe(const lindblad::ObservationContext&) override {}
    void end_run() override { throw std::runtime_error("thrown at the end of the run"); }
    std::unique_ptr<lindblad::Observer> clone() const override {
        return std::make_unique<EndThrower>();
    }
    void merge(lindblad::Observer&) override {}
};

// A failure after the shots of a finished state were drawn: the record holds
// their counts and says that all of them completed.
template <class Sim>
void expect_a_failure_after_sampling_keeps_the_shots(const Sim& sim,
                                                     const lindblad::QuantumCircuit& qc) {
    constexpr int kShots = 1300;
    lindblad::RunPlan plan = unsaved();
    plan.observations.observe(lindblad::Anchor::at_end(), std::make_shared<EndThrower>());
    for (const int team : {0, 1}) {
        SCOPED_TRACE(std::string(Sim::name) + ", team " + std::to_string(team));
        Shots s;
        s.team = team;
        const auto record = record_of<std::runtime_error>(
            [&] { (void)sim.run(qc, kShots, 7, s, plan); });
        ASSERT_TRUE(record.has_value());
        EXPECT_EQ(record->shots_requested, kShots);
        EXPECT_EQ(record->shots_completed, kShots);
        EXPECT_EQ(total(record->counts), kShots);
        EXPECT_TRUE(std::holds_alternative<typename Sim::State>(record->state));
    }
}

// The same failure in a run of no shots, whose one walk gives the final state
// and counts nothing.
template <class Sim>
void expect_a_failure_without_shots_records_none(const Sim& sim, const lindblad::QuantumCircuit& qc) {
    SCOPED_TRACE(Sim::name);
    lindblad::RunPlan plan = unsaved();
    plan.observations.observe(lindblad::Anchor::at_end(), std::make_shared<EndThrower>());
    const auto record =
        record_of<std::runtime_error>([&] { (void)sim.run(qc, 0, 7, Shots{}, plan); });
    ASSERT_TRUE(record.has_value());
    EXPECT_EQ(record->shots_requested, 0);
    EXPECT_EQ(record->shots_completed, 0);
    EXPECT_TRUE(record->counts.empty());
    EXPECT_TRUE(std::holds_alternative<typename Sim::State>(record->state));
}

// =============================================================================
// Refusals
// =============================================================================

// Counts the calls to it and to its clones, so watching keeps no run off a team.
class CallCounter : public lindblad::Observer {
public:
    explicit CallCounter(std::shared_ptr<std::atomic<int>> calls = std::make_shared<std::atomic<int>>(0))
        : calls_(std::move(calls)) {}
    void observe(const lindblad::ObservationContext&) override { ++*calls_; }
    std::unique_ptr<lindblad::Observer> clone() const override {
        return std::make_unique<CallCounter>(calls_);
    }
    void merge(lindblad::Observer&) override {}
    int calls() const { return *calls_; }

private:
    std::shared_ptr<std::atomic<int>> calls_;
};

// The message of a run that has to be refused as an InvalidArgument of its own
// entry point before any instruction executes: an observer on every instruction
// is never called and no record is left.
template <class Sim>
std::string refused_before_the_first_gate(const Sim& sim, const lindblad::QuantumCircuit& qc,
                                          int shots, const Shots& s) {
    (void)lindblad::take_failed_run();
    const auto counter = std::make_shared<CallCounter>();
    lindblad::RunPlan watched = unsaved();
    watched.observations.observe(lindblad::Anchor::every_instruction(), counter);
    std::string message;
    for (const lindblad::RunPlan& plan : {unsaved(), watched}) {
        const auto error = v11311::thrown<lindblad::InvalidArgument>(
            [&] { (void)sim.run(qc, shots, 5, s, plan); });
        if (!error) return {};
        EXPECT_EQ(error->entry_point(), Sim::entry_point);
        EXPECT_FALSE(lindblad::take_failed_run().has_value()) << "a refusal left a record";
        if (message.empty()) message = error->what();
    }
    EXPECT_EQ(counter->calls(), 0) << "instructions executed before the refusal";
    return message;
}

// A negative team is refused, for a run of no shots too.
template <class Sim>
void expect_a_negative_team_refused(const Sim& sim, const lindblad::QuantumCircuit& qc,
                                    const std::vector<int>& shots_list = {0, 1300}) {
    for (const int shots : shots_list) {
        SCOPED_TRACE(std::string(Sim::name) + ", " + std::to_string(shots) + " shots");
        Shots s;
        s.team = -3;
        const std::string message = refused_before_the_first_gate(sim, qc, shots, s);
        EXPECT_TRUE(v11311::contains(message, "Options::max_parallel_shots must be >= 0 (0 = "
                                              "automatic, 1 = serial), got -3"))
            << message;
    }
}

// ShotMemory::Exact is refused when no team is named for it to hold.
template <class Sim>
void expect_exact_without_a_team_refused(const Sim& sim, const lindblad::QuantumCircuit& qc,
                                         const std::vector<int>& shots_list = {1300}) {
    for (const int shots : shots_list) {
        SCOPED_TRACE(std::string(Sim::name) + ", " + std::to_string(shots) + " shots");
        Shots s;
        s.memory = lindblad::ShotMemory::Exact;
        const std::string message = refused_before_the_first_gate(sim, qc, shots, s);
        EXPECT_TRUE(v11311::contains(message, "ShotMemory::Exact")) << message;
        EXPECT_TRUE(v11311::contains(message, "max_parallel_shots")) << message;
    }
}

// Two shot threads under a cap whose room beside what the run holds is less
// than one more thread's state. Exact and FixedShare refuse, naming the bytes;
// Shrink and SerialIfShort run on one thread, with its results.
//   held       = bytes the run holds with one thread
//   per_thread = bytes of one thread's working state
//   s          = the run's other options
template <class Sim>
void expect_a_short_cap_answered(const Sim& sim, const lindblad::QuantumCircuit& qc, int shots,
                                 std::uint64_t cap_mb, std::uint64_t held,
                                 std::uint64_t per_thread, Shots s = {}) {
    using lindblad::detail::bytes_text;
    using lindblad::ShotMemory;
    const std::uint64_t cap = lindblad::detail::mib_to_bytes(cap_mb);
    ASSERT_GE(cap, held);
    ASSERT_LT(cap - held, per_thread) << "a second thread would fit";
    s.team = 2;
    s.cap_mb = cap_mb;

    s.memory = ShotMemory::Exact;
    const std::string exact = refused_before_the_first_gate(sim, qc, shots, s);
    for (const std::string& needle :
         {std::string("ShotMemory::Exact"), bytes_text(per_thread), bytes_text(held), bytes_text(cap)})
        EXPECT_TRUE(v11311::contains(exact, needle)) << "[" << needle << "] in " << exact;

    s.memory = ShotMemory::FixedShare;
    const std::uint64_t left = cap - held + per_thread;
    const std::string share = refused_before_the_first_gate(sim, qc, shots, s);
    for (const std::string& needle : {std::string("ShotMemory::FixedShare"), bytes_text(left),
                                      bytes_text(left / 2), bytes_text(per_thread)})
        EXPECT_TRUE(v11311::contains(share, needle)) << "[" << needle << "] in " << share;

    Shots one = s;
    one.team = 1;
    one.memory = ShotMemory::Shrink;
    const auto serial = sim.run(qc, shots, 5, one);
    for (const ShotMemory memory : {ShotMemory::Shrink, ShotMemory::SerialIfShort}) {
        SCOPED_TRACE(to_string(memory));
        s.memory = memory;
        const auto got = sim.run(qc, shots, 5, s);
        EXPECT_EQ(std::max(got.execution.shot_threads, got.execution.sampling_threads), 1);
        expect_same_run(got, serial);
    }
}

// A run whose observer cannot be cloned walks its shots on one thread, so a
// named team its cap has no room for is not refused.
template <class Sim>
void expect_an_uncloned_observer_needs_no_room(const Sim& sim, const lindblad::QuantumCircuit& qc,
                                               std::uint64_t cap_mb) {
    class Uncloned : public lindblad::Observer {
    public:
        void observe(const lindblad::ObservationContext&) override {}
    };
    for (const lindblad::ShotMemory memory :
         {lindblad::ShotMemory::Exact, lindblad::ShotMemory::FixedShare}) {
        SCOPED_TRACE(to_string(memory));
        Shots s;
        s.team = 2;
        s.memory = memory;
        s.cap_mb = cap_mb;
        lindblad::RunPlan plan = unsaved();
        EXPECT_THROW((void)sim.run(qc, 2, 5, s, plan), lindblad::InvalidArgument);
        plan.observations.observe(lindblad::Anchor::at_end(), std::make_shared<Uncloned>());
        EXPECT_NO_THROW(EXPECT_EQ(sim.run(qc, 2, 5, s, plan).execution.shot_threads, 1));
    }
}

}  // namespace v11321
