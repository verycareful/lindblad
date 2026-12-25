// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - gate fusion decided by cost: what a fused run computes, when a
// plan is built, and what fixes it.
//
// Nothing public says which gates were merged. A merged block multiplies its
// members into one matrix, which rounds differently from applying them one by
// one, so on mergeable() below a run was fused exactly when its state differs
// in some bit from the run with fusion off.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using v11321::merging_costs;
using v11321::same_bits;
using v11321::teams;
using Options = StatevectorSimulator::Options;
using FusionCosts = StatevectorSimulator::FusionCosts;
using FusionCalibration = StatevectorSimulator::FusionCalibration;

namespace {

constexpr std::uint64_t kSeed = 11;

// Costs under which no block is ever cheaper than its gates.
FusionCosts prohibitive_costs() {
    constexpr double kBlock = 1e6;
    FusionCosts costs;
    std::fill(std::begin(costs.dense), std::end(costs.dense), kBlock);
    costs.diagonal = kBlock;
    costs.controlled_phase = 1.0;
    return costs;
}

Options unfused() {
    Options o;
    o.fusion_enable = false;
    return o;
}

Options with_costs(const FusionCosts& costs) {
    Options o;
    o.fusion_costs = costs;
    return o;
}

StatevectorSimulator::Result run(const Options& options, const QuantumCircuit& qc, int shots = 0,
                                 const RunPlan& plan = {}) {
    return StatevectorSimulator(options).run(qc, shots, kSeed, plan);
}

// =============================================================================
// Circuits
// =============================================================================

// One long stretch of gates whose products round.
QuantumCircuit mergeable(int n, int clbits = 0) {
    QuantumCircuit qc(n, clbits);
    for (int layer = 0; layer < 4; ++layer) {
        for (int q = 0; q < n; ++q) qc.ry(0.37 + 0.11 * q + 0.7 * layer, q).rz(1.3 - 0.2 * q, q);
        for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    }
    return qc;
}

// `count` rotations of one qubit in a row: merged, one pass replaces them all.
void one_qubit_stretch(QuantumCircuit& qc, int count) {
    for (int k = 0; k < count; ++k) {
        if (k % 2 == 0) qc.rx(0.31 + 0.01 * k, 0);
        else qc.ry(0.77 - 0.01 * k, 0);
    }
}

// Never two fusable gates in a row.
QuantumCircuit without_a_stretch(int n) {
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) {
        qc.ry(0.4 + 0.3 * q, q);
        qc.barrier();
    }
    qc.mcx({0, 1}, 2);
    qc.rx(0.9, 1);
    qc.mcp(0.6, {0, 2});
    return qc;
}

std::vector<Complex128> random_two_qubit_unitary(std::mt19937_64& rng) {
    using C = std::complex<double>;
    std::normal_distribution<double> part;
    std::vector<C> a(16);
    for (C& z : a) z = C(part(rng), part(rng));
    // Gram-Schmidt on the columns, twice: once leaves an error that grows with
    // how close two columns were.
    for (int c = 0; c < 4; ++c) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < c; ++p) {
                C dot = 0.0;
                for (int r = 0; r < 4; ++r) dot += std::conj(a[r * 4 + p]) * a[r * 4 + c];
                for (int r = 0; r < 4; ++r) a[r * 4 + c] -= dot * a[r * 4 + p];
            }
        }
        double norm = 0.0;
        for (int r = 0; r < 4; ++r) norm += std::norm(a[r * 4 + c]);
        for (int r = 0; r < 4; ++r) a[r * 4 + c] /= std::sqrt(norm);
    }
    std::vector<Complex128> out;
    for (const C& z : a) out.push_back(Complex128(z.real(), z.imag()));
    return out;
}

// `gates` gates of one, two and three qubits and two-qubit matrices.
void random_gates(QuantumCircuit& qc, int gates, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> angle(-PI, PI);
    std::vector<int> q(static_cast<std::size_t>(qc.n_qubits));
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<int>(i);
    for (int g = 0; g < gates; ++g) {
        std::shuffle(q.begin(), q.end(), rng);
        const auto kind = rng() % (qc.n_qubits >= 3 ? 11 : 10);
        const double a = angle(rng);
        switch (kind) {
            case 0: qc.h(q[0]); break;
            case 1: qc.rz(a, q[0]); break;
            case 2: qc.rx(a, q[0]); break;
            case 3: qc.u(a, angle(rng), angle(rng), q[0]); break;
            case 4: qc.cx(q[0], q[1]); break;
            case 5: qc.cz(q[0], q[1]); break;
            case 6: qc.cp(a, q[0], q[1]); break;
            case 7: qc.swap(q[0], q[1]); break;
            case 8: qc.rzz(a, q[0], q[1]); break;
            case 9: qc.unitary(random_two_qubit_unitary(rng), {q[0], q[1]}); break;
            default: qc.ccx(q[0], q[1], q[2]); break;
        }
    }
}

double worst_difference(const Statevector& a, const Statevector& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.dim; ++i)
        worst = std::max({worst, std::abs(a.real_parts[i] - b.real_parts[i]),
                          std::abs(a.imag_parts[i] - b.imag_parts[i])});
    return worst;
}

// Both runs apply the same product of unitaries, each gate rounding a few
// units in the last place on amplitudes no larger than one.
double tolerance(const QuantumCircuit& qc) {
    return 32.0 * static_cast<double>(qc.instructions.size()) * std::numeric_limits<double>::epsilon();
}

struct Named {
    std::string name;
    Options options;
};

std::vector<Named> fused_ways() {
    Options forced;
    forced.fusion_threshold = 2;
    return {{"automatic", Options{}}, {"threshold 2", forced}, {"pinned costs", with_costs(merging_costs())}};
}

}  // namespace

// =============================================================================
// What a fused run computes
// =============================================================================

TEST(V11321Fusion, AFusedRunIsTheUnfusedOneToRounding) {
    std::mt19937_64 rng(0xF1);
    bool merged = false;
    for (int n = 2; n <= 12; n += 2) {
        for (const int gates : {15, 60, 130}) {
            QuantumCircuit qc(n, 0);
            random_gates(qc, gates, rng);
            const auto plain = run(unfused(), qc);
            for (const Named& way : fused_ways()) {
                SCOPED_TRACE(way.name + ", " + std::to_string(n) + " qubits, " + std::to_string(gates) + " gates");
                const auto fused = run(way.options, qc);
                EXPECT_LE(worst_difference(fused.final_state, plain.final_state), tolerance(qc));
                merged = merged || !same_bits(fused.final_state, plain.final_state);
            }
        }
    }
    EXPECT_TRUE(merged) << "nothing was fused, so nothing was compared";
}

TEST(V11321Fusion, AFusedRunCountsWhatTheUnfusedOneDoes) {
    std::mt19937_64 rng(0xF2);
    for (const int n : {3, 6, 9}) {
        QuantumCircuit qc(n, n);
        random_gates(qc, 40, rng);
        qc.measure(0, 0);
        random_gates(qc, 40, rng);
        for (int q = 0; q < n; ++q) qc.measure(q, q);
        const auto plain = run(unfused(), qc, 200);
        for (const Named& way : fused_ways()) {
            SCOPED_TRACE(way.name + ", " + std::to_string(n) + " qubits");
            const auto fused = run(way.options, qc, 200);
            EXPECT_EQ(fused.counts, plain.counts);
            EXPECT_LE(worst_difference(fused.final_state, plain.final_state), tolerance(qc));
        }
    }
}

// =============================================================================
// When a plan is built
// =============================================================================

TEST(V11321Fusion, SetCostsWithoutAFigureTheRunNeedsAreRefused) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const auto options = [](const FusionCosts& costs, int widest) {
        Options o = with_costs(costs);
        o.fusion_max_qubit = widest;
        return o;
    };
    const auto refusal = [&](const FusionCosts& costs) {
        const auto error = v11311::thrown<InvalidArgument>(
            [&] { (void)run(options(costs, 3), mergeable(6)); });
        return error ? std::string(error->what()) : std::string();
    };
    for (const double bad : {0.0, -1.0, nan, inf}) {
        SCOPED_TRACE(bad);
        FusionCosts dense = merging_costs(), diagonal = dense, phase = dense, two = dense;
        dense.dense[2] = bad;
        diagonal.diagonal = bad;
        phase.controlled_phase = bad;
        two.dense[0] = two.diagonal = bad;
        EXPECT_TRUE(v11311::contains(refusal(dense), " dense[2] "));
        EXPECT_TRUE(v11311::contains(refusal(diagonal), " diagonal "));
        EXPECT_TRUE(v11311::contains(refusal(phase), " controlled_phase "));
        EXPECT_TRUE(v11311::contains(refusal(two), " dense[0] diagonal "))
            << "every entry at fault is named";
        EXPECT_NO_THROW((void)run(options(dense, 2), mergeable(6)))
            << "no block of the run is three qubits wide";
    }
    EXPECT_TRUE(v11311::thrown<InvalidArgument>([] {
                    (void)StatevectorSimulator::measured_fusion_costs(0);
                }).has_value());
}

TEST(V11321Fusion, CostsDecideWhetherGatesMerge) {
    const QuantumCircuit qc = mergeable(6);
    const auto plain = run(unfused(), qc);
    EXPECT_FALSE(same_bits(run(with_costs(merging_costs()), qc).final_state, plain.final_state))
        << "a block that costs next to nothing was not formed";
    EXPECT_TRUE(same_bits(run(with_costs(prohibitive_costs()), qc).final_state, plain.final_state))
        << "a block dearer than its gates was formed";
}

TEST(V11321Fusion, NoStretchMeansNoTimeInFusion) {
    const QuantumCircuit qc = without_a_stretch(4);
    Options off = unfused();
    off.record_phase_times = true;
    const auto plain = run(off, qc);
    ASSERT_TRUE(plain.phase_times.has_value());
    EXPECT_EQ(plain.phase_times->fusion, 0.0);
    for (Named way : fused_ways()) {
        SCOPED_TRACE(way.name);
        way.options.record_phase_times = true;
        const auto got = run(way.options, qc);
        ASSERT_TRUE(got.phase_times.has_value());
        // A threshold engages the pre-pass by name, so it looks for blocks and
        // finds none; without one it is not entered.
        if (way.options.fusion_threshold == 0) {
            EXPECT_EQ(got.phase_times->fusion, 0.0);
        }
        EXPECT_TRUE(same_bits(got.final_state, plain.final_state));
    }
}

TEST(V11321Fusion, FusionSwitchedOffIgnoresTheCosts) {
    const QuantumCircuit qc = mergeable(6);
    Options off = with_costs(merging_costs());
    off.fusion_enable = false;
    off.fusion_threshold = 2;
    EXPECT_TRUE(same_bits(run(off, qc).final_state, run(unfused(), qc).final_state));
}

// Composing 40 matrices to save 39 passes over four amplitudes: a member's
// composition alone applies the gate to as many. The automatic rule counts
// that and leaves the gates; a named engagement does not count it and merges.
TEST(V11321Fusion, ComposingIsWeighedUnlessFusionWasAskedFor) {
    QuantumCircuit qc(2, 0);
    qc.h(1);
    qc.barrier();
    one_qubit_stretch(qc, 40);
    const auto plain = run(unfused(), qc);
    EXPECT_TRUE(same_bits(run(Options{}, qc).final_state, plain.final_state))
        << "composing cost more than it saved";
    Options asked;
    asked.fusion_threshold = 2;
    EXPECT_FALSE(same_bits(run(asked, qc).final_state, plain.final_state));
    EXPECT_FALSE(same_bits(run(with_costs(merging_costs()), qc).final_state, plain.final_state));
}

TEST(V11321Fusion, AThresholdIsTheFewestQubitsThatFuse) {
    const QuantumCircuit qc = mergeable(6);
    const auto plain = run(unfused(), qc);
    Options o = with_costs(merging_costs());
    o.fusion_threshold = 6;
    EXPECT_FALSE(same_bits(run(o, qc).final_state, plain.final_state));
    o.fusion_threshold = 7;
    EXPECT_TRUE(same_bits(run(o, qc).final_state, plain.final_state));
}

// The stretch before the first measurement runs once per run under prefix
// reuse, however many shots follow, so it is priced alike at one shot and two.
TEST(V11321Fusion, AStretchBeforeTheFirstMeasureFusesAtTwoShotsAsAtOne) {
    constexpr int kQubits = 18;
    QuantumCircuit qc(kQubits, 2);
    for (int q = 1; q < kQubits; ++q) {
        qc.ry(0.2 + 0.1 * q, q);
        qc.barrier();
    }
    one_qubit_stretch(qc, 60);
    qc.measure(1, 0);
    qc.barrier();
    qc.rx(0.4, 2);
    qc.measure(1, 1);

    Options o;
    o.prefix_reuse = PrefixReuse::Manual;
    o.max_parallel_shots = 1;
    o.team_settling = TeamSettling::Off;
    Options off = o;
    off.fusion_enable = false;
    const auto fused_at = [&](int shots) {
        return !same_bits(run(o, qc, shots).final_state, run(off, qc, shots).final_state);
    };
    EXPECT_TRUE(fused_at(1)) << "59 passes over 2^18 amplitudes are worth more than composing 60 gates";
    EXPECT_TRUE(fused_at(2));
}

// =============================================================================
// Runs that execute the circuit as written
// =============================================================================

TEST(V11321Fusion, AnObservedRunFusesOnlyWhenToldToKeepFusion) {
    const QuantumCircuit qc = mergeable(6);
    const Options merging = with_costs(merging_costs());
    const auto plain = run(unfused(), qc);
    const auto watched = [&](RunPlan::Options::Fusion fusion) {
        RunPlan plan;
        plan.options.fusion = fusion;
        plan.observations.observe(
            Anchor::at_end(), std::make_shared<CallbackObserver>([](const ObservationContext&) {}));
        return run(merging, qc, 0, plan);
    };
    EXPECT_TRUE(same_bits(watched(RunPlan::Options::Fusion::Suppress).final_state, plain.final_state));
    EXPECT_TRUE(same_bits(watched(RunPlan::Options::Fusion::Keep).final_state,
                          run(merging, qc).final_state));
}

TEST(V11321Fusion, SimulateCircuitAndEvalExpectationNeverFuse) {
    const QuantumCircuit qc = mergeable(6);
    const auto plain = run(unfused(), qc);
    StatevectorSimulator merging(with_costs(merging_costs()));
    ASSERT_FALSE(same_bits(merging.run(qc, 0, kSeed).final_state, plain.final_state));

    Statevector evolved(6);
    merging.simulate_circuit(evolved, qc);
    EXPECT_TRUE(same_bits(evolved, plain.final_state));

    const SparsePauliOp op = SparsePauliOp::from_list(
        {{"XYZIXZ", Complex128(0.7, 0.0)}, {"ZZIYYI", Complex128(-0.4, 0.0)}});
    EXPECT_EQ(std::bit_cast<std::uint64_t>(merging.eval_expectation(qc, op)),
              std::bit_cast<std::uint64_t>(op.expectation_value(plain.final_state)));
}

// =============================================================================
// Set costs fix the plan
// =============================================================================

TEST(V11321Fusion, SetCostsGiveTheSameBitsHoweverTheRunIsShared) {
    const QuantumCircuit qc = mergeable(9);
    const Options pinned = with_costs(merging_costs());
    const auto first = run(pinned, qc);
    ASSERT_FALSE(same_bits(first.final_state, run(unfused(), qc).final_state));
    for (const int threads : teams()) {
        for (const std::size_t grain : {std::size_t{0}, std::size_t{1}}) {
            for (const int shots : {0, 1, 500}) {
                for (const int threshold : {0, 2}) {
                    SCOPED_TRACE(testing::Message() << threads << " threads, grain " << grain << ", "
                                                    << shots << " shots, threshold " << threshold);
                    Options o = pinned;
                    o.max_parallel_threads = threads;
                    o.min_amplitudes_per_thread = grain;
                    o.fusion_threshold = threshold;
                    EXPECT_TRUE(same_bits(run(o, qc, shots).final_state, first.final_state));
                }
            }
        }
    }
}

TEST(V11321Fusion, SetCostsGiveAPerShotRunTheSameBitsOnEveryShotTeam) {
    constexpr int kQubits = 7;
    QuantumCircuit qc = mergeable(kQubits, kQubits);
    qc.measure(0, 0);
    for (int q = 0; q < kQubits; ++q) qc.ry(0.6 + 0.1 * q, q).rx(0.3, q);
    for (int q = 0; q < kQubits; ++q) qc.measure(q, q);
    Options o = with_costs(merging_costs());
    o.max_parallel_shots = 1;
    const auto serial = run(o, qc, 150);
    for (const int team : teams()) {
        SCOPED_TRACE(team);
        o.max_parallel_shots = team;
        const auto got = run(o, qc, 150);
        EXPECT_EQ(got.counts, serial.counts);
        EXPECT_TRUE(same_bits(got.final_state, serial.final_state));
    }
}

// =============================================================================
// Measured costs
// =============================================================================

TEST(V11321Fusion, MeasuredCostsAreUsableAndKept) {
    for (const FusionCalibration calibration :
         {FusionCalibration::Hybrid, FusionCalibration::OneThread, FusionCalibration::RunThreads}) {
        SCOPED_TRACE(static_cast<int>(calibration));
        const auto measure = [calibration] {
            return StatevectorSimulator::measured_fusion_costs(10, calibration);
        };
        const FusionCosts costs = measure();
        const FusionCosts again = measure();
        EXPECT_FALSE(costs.unset());
        for (std::size_t k = 0; k < std::size(costs.dense); ++k) {
            EXPECT_TRUE(costs.dense[k] > 0.0 && costs.dense[k] < std::numeric_limits<double>::max()) << k;
            EXPECT_EQ(costs.dense[k], again.dense[k]) << k;
        }
        EXPECT_TRUE(costs.diagonal > 0.0 && costs.diagonal < std::numeric_limits<double>::max());
        EXPECT_TRUE(costs.controlled_phase > 0.0 &&
                    costs.controlled_phase < std::numeric_limits<double>::max());
        EXPECT_EQ(costs.diagonal, again.diagonal);
        EXPECT_EQ(costs.controlled_phase, again.controlled_phase);
        // What a run would measure is what a run accepts.
        EXPECT_NO_THROW((void)run(with_costs(costs), mergeable(6)));
    }
}

// Costs a run measured on the model's teams are no answer for the grain rule's.
// A measurement runs passes for a fixed time whatever the machine, and a kept
// one is looked up, so the first call after the model's run shows which it was.
TEST(V11321Fusion, AModelRunAndAGrainRunKeepTheirOwnCosts) {
    // A grain no other caller has, so that nothing is on record under it.
    static std::size_t own_grain = 4099;
    const detail::ScopedParallelGrain grain(own_grain++);
    constexpr int kQubits = 10;

    Options modelled;
    modelled.fusion_threshold = 2;  // measures without weighing whether it pays
    // Every width measured_fusion_costs() gives, so that nothing is left to add
    // to an entry the two should not share.
    modelled.fusion_max_qubit = static_cast<int>(std::size(FusionCosts{}.dense));
    (void)run(modelled, mergeable(kQubits));

    const auto seconds = [] {
        const auto start = std::chrono::steady_clock::now();
        (void)StatevectorSimulator::measured_fusion_costs(kQubits);
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const double first = seconds();
    double kept = seconds();
    for (int k = 0; k < 5; ++k) kept = std::min(kept, seconds());
    EXPECT_GT(first, 10.0 * kept) << "the grain rule was given the model's costs";
}
