// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.2 - which simulator LocalBackend's AUTO picks, and the limit on what
// an MPS run's truncation may discard (#185).
//
// The circuits are mirrors: random layers, their exact inverse, then X on
// qubits 0 and 3. The exact outcome is one bitstring with probability 1, so
// any other count is an error of the simulator.

#include <gtest/gtest.h>

#include "lindblad/backends/local_backend.hpp"
#include "lindblad/circuit.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace lindblad;
using backends::LocalBackend;
using v11311::expect_message;
using v11311::thrown;
using v11311::WarningCapture;
using v11321::teams;

namespace {

constexpr std::uint64_t kSeed = 11;

// The random layers of a mirror and their inverse, with no X and no measure.
QuantumCircuit echo(int n, int layers, int clbits) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> angle(0.1, 3.0);
    std::vector<std::vector<double>> y(layers), z(layers);
    QuantumCircuit qc(n, clbits);
    for (int l = 0; l < layers; ++l) {
        for (int q = 0; q < n; ++q) {
            y[l].push_back(angle(rng));
            z[l].push_back(angle(rng));
            qc.ry(y[l][q], q);
            qc.rz(z[l][q], q);
        }
        for (int q = l % 2; q + 1 < n; q += 2) qc.cx(q, q + 1);
    }
    for (int l = layers - 1; l >= 0; --l) {
        for (int q = l % 2; q + 1 < n; q += 2) qc.cx(q, q + 1);
        for (int q = 0; q < n; ++q) {
            qc.rz(-z[l][q], q);
            qc.ry(-y[l][q], q);
        }
    }
    return qc;
}

QuantumCircuit mirror(int n, int layers) {
    QuantumCircuit qc = echo(n, layers, n);
    qc.x(0);
    qc.x(3);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// The mirror's one outcome. Qubit 0 is the rightmost character.
std::string answer(int n) {
    std::string bits(static_cast<std::size_t>(n), '0');
    bits[static_cast<std::size_t>(n - 1)] = '1';
    bits[static_cast<std::size_t>(n - 4)] = '1';
    return bits;
}

// Gates whose turns the tableau does not have, and no entanglement: a circuit
// of any width that every simulator but Clifford can run.
QuantumCircuit product(int n) {
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) qc.rx(0.3 + 0.1 * q, q);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

// Which simulator AUTO gives `qc`, taken from the result.
LocalBackend::SimType chosen(const QuantumCircuit& qc, int shots,
                             const LocalBackend::Config& config = {}) {
    return LocalBackend(config).run(qc, shots, kSeed).simulator;
}

// A register of 12 qubits whose echo needs more than kNarrow bonds and no more
// than kWide, the most a register of 12 can use.
constexpr int kQubits = 12, kLayers = 12, kNarrow = 8, kWide = 64;

MPSSimulator simulator(LossResponse response, double max_loss = MPS_LOSS_DEFAULT) {
    MPSSimulator sim;
    sim.options.loss_response = response;
    sim.options.max_loss = max_loss;
    return sim;
}

// Clbit 0 is a fair coin. Where it reads 1 the shot runs the echo, which
// kNarrow bonds truncate, and where it reads 0 the shot is a product state: so
// exactly the shots that read 1 lose anything.
QuantumCircuit coin_then_echo() {
    QuantumCircuit qc(kQubits, 1);
    qc.h(0);
    qc.measure(0, 0);
    for (Instruction inst : echo(kQubits, kLayers, 1).instructions) {
        inst.has_condition = true;
        inst.condition_clbit = 0;
        inst.condition_value = 1;
        qc.instructions.push_back(std::move(inst));
    }
    return qc;
}

}  // namespace

// =============================================================================
// What AUTO chooses
// =============================================================================

TEST(V11332AutoSelect, ADeepCircuitPastTwentyQubitsIsExact) {
    constexpr int kWideRegister = 22, kShots = 1000;
    const auto r = LocalBackend().run(mirror(kWideRegister, 30), kShots, kSeed);
    ASSERT_TRUE(r.counts.contains(answer(kWideRegister)));
    EXPECT_EQ(r.counts.at(answer(kWideRegister)), kShots);
    EXPECT_EQ(r.counts.size(), 1u);
    EXPECT_EQ(r.simulator, LocalBackend::SimType::STATEVECTOR);
    EXPECT_EQ(r.loss, 0.0);
    EXPECT_EQ(r.shots_over_max_loss, 0);
    EXPECT_FALSE(r.fidelity_estimate.has_value());
    EXPECT_FALSE(r.fidelity_lower_bound.has_value());
}

TEST(V11332AutoSelect, TheMemoryCapDecidesExactlyWhereTheStatevectorRefuses) {
    // 16 qubits are 2^16 amplitudes of 16 bytes: 1 MiB to the byte. A run that
    // samples needs its sampler's arrays beside them, and one of no shots does
    // not.
    LocalBackend::Config capped;
    capped.max_memory_mb = 1;
    constexpr int kOneMib = 16;
    EXPECT_EQ(chosen(product(kOneMib), 0, capped), LocalBackend::SimType::STATEVECTOR);
    EXPECT_EQ(chosen(product(kOneMib), 100, capped), LocalBackend::SimType::MPS);
    EXPECT_EQ(chosen(product(kOneMib - 1), 100, capped), LocalBackend::SimType::STATEVECTOR);

    // The statevector itself draws the line in the same place.
    capped.simulator = LocalBackend::SimType::STATEVECTOR;
    EXPECT_EQ(chosen(product(kOneMib), 0, capped), LocalBackend::SimType::STATEVECTOR);
    (void)thrown<InvalidArgument>([&] { (void)chosen(product(kOneMib), 100, capped); });
}

TEST(V11332AutoSelect, ARegisterOverTheQubitLimitGoesToMps) {
    LocalBackend::Config uncapped;
    uncapped.max_memory_mb = NO_MEMORY_CAP;
    EXPECT_EQ(chosen(product(ENFORCED_MAX_QUBITS + 1), 10, uncapped), LocalBackend::SimType::MPS);
}

TEST(V11332AutoSelect, NoiseAndCliffordCircuitsKeepTheirSimulators) {
    QuantumCircuit bell(2, 2);
    bell.h(0).cx(0, 1).measure_all();
    EXPECT_EQ(chosen(bell, 10), LocalBackend::SimType::CLIFFORD);
    LocalBackend noisy;
    noisy.noise_model.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.1, 1), "h");
    EXPECT_EQ(noisy.run(bell, 10, kSeed).simulator, LocalBackend::SimType::DENSITY_MATRIX);
}

TEST(V11332AutoSelect, AValueOutsideTheEnumIsACallerMistake) {
    LocalBackend::Config config;
    config.auto_select = static_cast<LocalBackend::AutoSelect>(9);
    const auto e = thrown<InvalidArgument>([&] { (void)chosen(product(3), 10, config); });
    ASSERT_TRUE(e.has_value());
    expect_message(*e, {"LocalBackend::run", "Config::auto_select holds 9"});
}

// =============================================================================
// One chain for every shot
// =============================================================================

TEST(V11332MpsLoss, ARunPastTheDefaultLimitWarnsOnce) {
    constexpr int kShots = 200;
    WarningCapture warnings;
    const auto r = MPSSimulator().run(mirror(kQubits, kLayers), kNarrow, kShots, kSeed);
    ASSERT_EQ(warnings.messages().size(), 1u);
    EXPECT_EQ(warnings.count("MPSSimulator::run: truncation discarded an estimated "), 1u);
    EXPECT_EQ(warnings.count("over max_loss = 0.01"), 1u);
    EXPECT_GT(r.loss, MPS_LOSS_DEFAULT);
    EXPECT_EQ(r.shots_over_max_loss, kShots);
    // One pass and no collapse, so the chain still has its estimate.
    ASSERT_TRUE(r.final_state.fidelity_estimate().has_value());
    EXPECT_DOUBLE_EQ(r.loss, 1.0 - *r.final_state.fidelity_estimate());
}

TEST(V11332MpsLoss, ARunThatKeepsItsStateReportsNothing) {
    WarningCapture warnings;
    const auto r = simulator(LossResponse::Throw, MPS_LOSS_STRICT)
                       .run(mirror(kQubits, kLayers), kWide, 200, kSeed);
    EXPECT_TRUE(warnings.messages().empty());
    EXPECT_LT(r.loss, MPS_LOSS_STRICT);
    EXPECT_EQ(r.shots_over_max_loss, 0);
    EXPECT_EQ(r.counts.at(answer(kQubits)), 200);
}

TEST(V11332MpsLoss, ThrowStopsAtTheInstructionThatPassedTheLimit) {
    const QuantumCircuit qc = mirror(kQubits, kLayers);
    RunPlan plan;  // a run saved to disk leaves its state there
    plan.options.save_failed_runs = RunPlan::Options::SaveFailedRuns::DoNotSave;
    (void)take_failed_run();
    const auto e = thrown<RuntimeFailure>([&] {
        (void)simulator(LossResponse::Throw).run(qc, kNarrow, 200, kSeed, plan);
    });
    const std::optional<FailedRun> record = take_failed_run();
    ASSERT_TRUE(e.has_value());
    expect_message(*e, {"MPSSimulator::run", "max_loss = 0.01"});
    ASSERT_TRUE(e->where().has_value());
    const int at = e->where()->instruction;
    EXPECT_EQ(e->where()->shot, -1) << "one pass serves every shot";

    // The circuit up to that instruction is over the limit, and up to the one
    // before it is not.
    const auto loss_through = [&](int last) {
        QuantumCircuit part(kQubits, kQubits);
        for (int i = 0; i <= last; ++i)
            part.instructions.push_back(qc.instructions[static_cast<std::size_t>(i)]);
        return simulator(LossResponse::Ignore).run(part, kNarrow, 0, kSeed).loss;
    };
    ASSERT_GT(at, 0);
    EXPECT_GT(loss_through(at), MPS_LOSS_DEFAULT);
    EXPECT_LE(loss_through(at - 1), MPS_LOSS_DEFAULT);

    // The partial chain is kept, as for any failure during a run.
    ASSERT_TRUE(record.has_value());
    ASSERT_TRUE(std::holds_alternative<MPSState>(record->state));
    EXPECT_GT(std::get<MPSState>(record->state).discarded_share(), MPS_LOSS_DEFAULT);
}

TEST(V11332MpsLoss, IgnoreSaysNothingAndStillFillsTheResult) {
    WarningCapture warnings;
    const auto r =
        simulator(LossResponse::Ignore).run(mirror(kQubits, kLayers), kNarrow, 200, kSeed);
    EXPECT_TRUE(warnings.messages().empty());
    EXPECT_GT(r.loss, MPS_LOSS_DEFAULT);
    EXPECT_EQ(r.shots_over_max_loss, 200);
}

TEST(V11332MpsLoss, ALossEqualToTheLimitIsAccepted) {
    const QuantumCircuit qc = mirror(kQubits, kLayers);
    const double loss = simulator(LossResponse::Ignore).run(qc, kNarrow, 0, kSeed).loss;
    WarningCapture warnings;
    EXPECT_EQ(simulator(LossResponse::Warn, loss).run(qc, kNarrow, 0, kSeed).shots_over_max_loss, 0);
    EXPECT_TRUE(warnings.messages().empty());
    const double below = std::nextafter(loss, 0.0);
    // A run of no shots counts its one chain.
    EXPECT_EQ(simulator(LossResponse::Warn, below).run(qc, kNarrow, 0, kSeed).shots_over_max_loss, 1);
    EXPECT_EQ(warnings.messages().size(), 1u);
}

TEST(V11332MpsLoss, WhatSeedingDiscardsCounts) {
    // The echo's halfway state needs more bonds than kNarrow.
    const QuantumCircuit whole = echo(kQubits, kLayers, kQubits);
    QuantumCircuit half(kQubits, kQubits);
    half.instructions.assign(whole.instructions.begin(),
                             whole.instructions.begin() +
                                 static_cast<std::ptrdiff_t>(whole.instructions.size() / 2));
    RunPlan plan;
    plan.initial = InitialState::from(
        std::make_shared<const Statevector>(StatevectorSimulator().run(half, 0, kSeed).final_state));
    // No gate follows, so nothing but the seeding can pass the limit.
    QuantumCircuit after(kQubits, kQubits);
    for (int q = 0; q < kQubits; ++q) after.measure(q, q);
    for (const int shots : {0, 20}) {
        SCOPED_TRACE(shots);
        EXPECT_GT(simulator(LossResponse::Ignore).run(after, kNarrow, shots, kSeed, plan).loss,
                  MPS_LOSS_DEFAULT);
        (void)thrown<RuntimeFailure>([&] {
            (void)simulator(LossResponse::Throw).run(after, kNarrow, shots, kSeed, plan);
        });
    }
}

// =============================================================================
// A chain for every shot
// =============================================================================

TEST(V11332MpsLoss, TheWorstShotIsJudgedAndTheShotsOverTheLimitCounted) {
    constexpr int kShots = 300;
    const QuantumCircuit qc = coin_then_echo();
    std::optional<double> loss;
    for (const int team : teams()) {
        SCOPED_TRACE(team);
        WarningCapture warnings;
        MPSSimulator sim;
        sim.options.max_parallel_shots = team;
        const auto r = sim.run(qc, kNarrow, kShots, kSeed);
        const int ones = r.counts.at("1");
        ASSERT_GT(ones, 0);
        ASSERT_LT(ones, kShots);
        EXPECT_EQ(r.shots_over_max_loss, ones);
        EXPECT_GT(r.loss, MPS_LOSS_DEFAULT);
        // Every shot collapsed, which ends the estimate and not the loss.
        EXPECT_FALSE(r.final_state.fidelity_estimate().has_value());
        if (!loss) loss = r.loss;
        EXPECT_EQ(r.loss, *loss);
        ASSERT_EQ(warnings.messages().size(), 1u);
        EXPECT_EQ(warnings.count("in the worst of 300 shots, " + std::to_string(ones) +
                                 " of which passed max_loss = 0.01"),
                  1u);
    }
}

TEST(V11332MpsLoss, ThrowNamesTheSameShotOnEveryTeam) {
    const QuantumCircuit qc = coin_then_echo();
    std::optional<std::pair<int, int>> first;
    for (const int team : teams()) {
        SCOPED_TRACE(team);
        MPSSimulator sim = simulator(LossResponse::Throw);
        sim.options.max_parallel_shots = team;
        const auto e =
            thrown<RuntimeFailure>([&] { (void)sim.run(qc, kNarrow, 300, kSeed); });
        ASSERT_TRUE(e.has_value());
        ASSERT_TRUE(e->where().has_value());
        const std::pair at{e->where()->shot, e->where()->instruction};
        EXPECT_GE(at.first, 0);
        if (!first) first = at;
        EXPECT_EQ(at, *first);
    }
}

TEST(V11332MpsLoss, WhatTheSharedPrefixDiscardsCountsInEveryShot) {
    constexpr int kShots = 40;
    QuantumCircuit qc = echo(kQubits, kLayers, 1);
    qc.measure(0, 0);
    qc.x(0);  // so the measure is not terminal
    for (const PrefixReuse reuse : {PrefixReuse::Hardware, PrefixReuse::Off}) {
        SCOPED_TRACE(to_string(reuse));
        MPSSimulator quiet = simulator(LossResponse::Ignore);
        quiet.options.prefix_reuse = reuse;
        const auto r = quiet.run(qc, kNarrow, kShots, kSeed);
        EXPECT_GT(r.loss, MPS_LOSS_DEFAULT);
        EXPECT_EQ(r.shots_over_max_loss, kShots);

        MPSSimulator strict = simulator(LossResponse::Throw);
        strict.options.prefix_reuse = reuse;
        const auto e = thrown<RuntimeFailure>([&] { (void)strict.run(qc, kNarrow, kShots, kSeed); });
        ASSERT_TRUE(e.has_value());
        ASSERT_TRUE(e->where().has_value());
        // The shared prefix belongs to no shot.
        EXPECT_EQ(e->where()->shot, reuse == PrefixReuse::Off ? 0 : -1);
    }
}

// =============================================================================
// The settings
// =============================================================================

TEST(V11332MpsLoss, AShareOutsideZeroToOneIsRefused) {
    const QuantumCircuit qc = product(3);
    for (const double bad : {-0.1, 1.1, quiet_nan_strict(), std::numeric_limits<double>::infinity()}) {
        SCOPED_TRACE(bad);
        const auto direct = thrown<InvalidArgument>(
            [&] { (void)simulator(LossResponse::Ignore, bad).run(qc, kNarrow, 5, kSeed); });
        ASSERT_TRUE(direct.has_value());
        expect_message(*direct, {"MPSSimulator::run", "max_loss must be in [0, 1]"});
        // Whichever simulator would run: this one is the statevector's.
        LocalBackend::Config config;
        config.max_loss = bad;
        const auto through = thrown<InvalidArgument>([&] { (void)chosen(qc, 5, config); });
        ASSERT_TRUE(through.has_value());
        expect_message(*through, {"LocalBackend::run", "max_loss must be in [0, 1]"});
    }
    WarningCapture warnings;
    (void)simulator(LossResponse::Warn, 1.0).run(mirror(kQubits, kLayers), 1, 5, kSeed);
    EXPECT_TRUE(warnings.messages().empty()) << "1 accepts any loss";
}

TEST(V11332MpsLoss, TheBackendHandsOverTheLimitAndTheFigures) {
    const QuantumCircuit qc = mirror(kQubits, kLayers);
    LocalBackend::Config config;
    config.simulator = LocalBackend::SimType::MPS;
    config.mps_bond_dim = kNarrow;
    WarningCapture warnings;
    const auto through = LocalBackend(config).run(qc, 50, kSeed);
    EXPECT_EQ(warnings.messages().size(), 1u);
    const auto direct = simulator(LossResponse::Ignore).run(qc, kNarrow, 50, kSeed);
    EXPECT_EQ(through.simulator, LocalBackend::SimType::MPS);
    EXPECT_EQ(through.loss, direct.loss);
    EXPECT_EQ(through.shots_over_max_loss, 50);
    EXPECT_EQ(through.fidelity_estimate, direct.final_state.fidelity_estimate());
    EXPECT_EQ(through.fidelity_lower_bound, direct.final_state.fidelity_lower_bound());
    ASSERT_TRUE(through.fidelity_estimate.has_value());

    config.loss_response = LossResponse::Throw;
    (void)thrown<RuntimeFailure>([&] { (void)LocalBackend(config).run(qc, 50, kSeed); });
    config.max_loss = 1.0;
    EXPECT_EQ(LocalBackend(config).run(qc, 50, kSeed).shots_over_max_loss, 0);
}

TEST(V11332MpsLoss, TheDefaultsAndTheNames) {
    EXPECT_EQ(MPSSimulator::Options{}.max_loss, MPS_LOSS_DEFAULT);
    EXPECT_EQ(MPSSimulator::Options{}.loss_response, LossResponse::Warn);
    EXPECT_EQ(LocalBackend::Config{}.max_loss, MPS_LOSS_DEFAULT);
    EXPECT_EQ(LocalBackend::Config{}.loss_response, LossResponse::Warn);
    EXPECT_EQ(LocalBackend::Config{}.auto_select, LocalBackend::AutoSelect::ExactFirst);
    EXPECT_LT(MPS_LOSS_STRICT, MPS_LOSS_DEFAULT);
    EXPECT_LT(MPS_LOSS_DEFAULT, MPS_LOSS_LENIENT);
    EXPECT_STREQ(to_string(LossResponse::Throw), "Throw");
    EXPECT_STREQ(to_string(LossResponse::Warn), "Warn");
    EXPECT_STREQ(to_string(LossResponse::Ignore), "Ignore");
    EXPECT_STREQ(to_string(LocalBackend::AutoSelect::ExactFirst), "ExactFirst");
    EXPECT_STREQ(to_string(LocalBackend::SimType::STATEVECTOR), "STATEVECTOR");
    EXPECT_STREQ(to_string(LocalBackend::SimType::DENSITY_MATRIX), "DENSITY_MATRIX");
    EXPECT_STREQ(to_string(LocalBackend::SimType::CLIFFORD), "CLIFFORD");
    EXPECT_STREQ(to_string(LocalBackend::SimType::MPS), "MPS");
    EXPECT_STREQ(to_string(LocalBackend::SimType::AUTO), "AUTO");
}
