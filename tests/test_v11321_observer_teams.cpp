// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - observers on a shot team: every built-in observer ends a run with
// the readings, in the order and under the labels, of a run on one thread, and
// a chunk's clones are made, begun and folded back once.

#include <gtest/gtest.h>

#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_shots.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

using namespace lindblad;
using v11321::Shots;

namespace {

constexpr int kQubits = 4;

// A mid-circuit measurement, two conditioned gates and a reset, on a state that
// is not Clifford where the simulator takes one.
QuantumCircuit watched_circuit(bool clifford) {
    QuantumCircuit qc(kQubits, kQubits);
    if (!clifford) v11321::rotations(qc, 0);
    for (const Instruction& inst : v11321::trajectory(kQubits, kQubits).instructions)
        qc.instructions.push_back(inst);
    return qc;
}

// =============================================================================
// Watch - one of every built-in observer that clones
// =============================================================================
struct Watch {
    std::shared_ptr<ProbabilityObserver> probability;
    std::shared_ptr<AmplitudeObserver> amplitude;      // null on the density matrix
    std::shared_ptr<ExpectationObserver> expectation;
    std::shared_ptr<PurityObserver> purity;
    std::shared_ptr<ClassicalRegisterObserver> clbits;
    std::shared_ptr<EntropyObserver> entropy;
    std::shared_ptr<BondDimensionObserver> bond;       // these two on MPS only
    std::shared_ptr<TruncationObserver> truncation;
    RunPlan plan;
};

template <class Sim>
Watch watch() {
    Watch w;
    // The states are tiny, and the guard would omit what is larger than they are.
    w.plan.options.cost = Cost::Unlimited;
    ObservationPlan& on = w.plan.observations;
    w.probability = std::make_shared<ProbabilityObserver>("probability");
    on.observe(Anchor::at_start(), w.probability);
    on.observe(Anchor::after_each_measurement(), w.probability);
    if constexpr (!std::is_same_v<Sim, v11321::Dm>) {
        w.amplitude = std::make_shared<AmplitudeObserver>(std::vector<std::size_t>{1, 6}, "amplitude");
        on.observe(Anchor::after_each_measurement(), w.amplitude);
    }
    w.expectation =
        std::make_shared<ExpectationObserver>(SparsePauliOp({PauliString("IXZZ")}), "expectation");
    on.observe(Anchor::at_start(), w.expectation);
    on.observe(Anchor::after_each_measurement(), w.expectation);
    w.purity = std::make_shared<PurityObserver>("purity");
    on.observe(Anchor::at_end(), w.purity);
    w.clbits = std::make_shared<ClassicalRegisterObserver>("clbits");
    on.observe(Anchor::every_instruction(), w.clbits);
    w.entropy = std::make_shared<EntropyObserver>(std::vector<int>{0, 1}, 2.0, "entropy");
    on.observe(Anchor::before_each_measurement(), w.entropy);
    if constexpr (std::is_same_v<Sim, v11321::Mps>) {
        w.bond = std::make_shared<BondDimensionObserver>("bond");
        w.truncation = std::make_shared<TruncationObserver>("truncation");
        on.observe(Anchor::after_each_measurement(), w.bond);
        on.observe(Anchor::at_end(), w.truncation);
    }
    return w;
}

// =============================================================================
// Readings - everything a watched run left, bit for bit
// =============================================================================
struct Readings {
    std::map<std::string, std::vector<std::tuple<int, int, std::string>>> points;
    std::map<std::string, std::vector<std::uint64_t>> values;
    std::vector<std::string> bundle_labels;
    std::map<std::string, std::vector<std::uint64_t>> bundle;
};

void put(std::vector<std::uint64_t>& out, double v) { out.push_back(std::bit_cast<std::uint64_t>(v)); }
void put(std::vector<std::uint64_t>& out, int v) { out.push_back(static_cast<std::uint64_t>(v)); }
void put(std::vector<std::uint64_t>& out, const Complex128& v) { put(out, v.real); put(out, v.imag); }
template <class T>
void put(std::vector<std::uint64_t>& out, const std::vector<T>& values) {
    out.push_back(values.size());
    for (const T& v : values) put(out, v);
}

Readings readings(const Watch& w, const ObservationBundle& bundle) {
    Readings out;
    const auto take = [&](const BundleWriter* observer, auto&& value) {
        if (observer == nullptr) return;
        auto& points = out.points[observer->label()];
        auto& values = out.values[observer->label()];
        for (std::size_t k = 0; k < observer->count(); ++k) {
            const FiringPoint& p = observer->point(k);
            points.emplace_back(p.shot, p.instruction, p.anchor);
            value(values, k);
        }
    };
    using Bits = std::vector<std::uint64_t>;
    take(w.probability.get(), [&](Bits& v, std::size_t k) { put(v, w.probability->probabilities(k)); });
    take(w.amplitude.get(), [&](Bits& v, std::size_t k) { put(v, w.amplitude->amplitudes(k)); });
    take(w.expectation.get(), [&](Bits& v, std::size_t k) { put(v, w.expectation->value(k)); });
    take(w.purity.get(), [&](Bits& v, std::size_t k) { put(v, w.purity->value(k)); });
    take(w.clbits.get(), [&](Bits& v, std::size_t k) { put(v, w.clbits->clbits(k)); });
    take(w.entropy.get(), [&](Bits& v, std::size_t k) {
        put(v, w.entropy->value(k));
        put(v, w.entropy->is_entanglement(k) ? 1 : 0);
    });
    take(w.bond.get(), [&](Bits& v, std::size_t k) { put(v, w.bond->bond_dimensions(k)); });
    take(w.truncation.get(), [&](Bits& v, std::size_t k) { put(v, w.truncation->values()[k]); });

    out.bundle_labels = bundle.labels();
    for (const std::string& label : out.bundle_labels) {
        std::visit(
            [&](const auto& payload) {
                using Payload = std::decay_t<decltype(payload)>;
                if constexpr (std::is_same_v<Payload, std::string> ||
                              std::is_same_v<Payload, ObservationBundle::StatePayload>)
                    ADD_FAILURE() << label << " holds no reading of these observers";
                else
                    put(out.bundle[label], payload);
            },
            bundle.payload(label));
    }
    return out;
}

// The vectors run to tens of thousands of entries, so a difference is reported
// by its label.
template <class Map>
void expect_same_entries(const Map& got, const Map& want, const char* what) {
    ASSERT_EQ(got.size(), want.size()) << what;
    int reported = 0;
    for (const auto& [label, values] : want) {
        const auto at = got.find(label);
        ASSERT_TRUE(at != got.end()) << what << " lacks " << label;
        if (at->second != values && ++reported <= 5) ADD_FAILURE() << what << " of " << label << " differ";
    }
}

int measurements(const QuantumCircuit& qc) {
    return static_cast<int>(std::count_if(
        qc.instructions.begin(), qc.instructions.end(),
        [](const Instruction& inst) { return inst.type == Instruction::GateType::MEASURE; }));
}

// =============================================================================
// Ledger - what happens to an observer and its clones
// =============================================================================
class Ledger : public Observer {
public:
    struct Calls {
        int clones = 0;
        int clone_begins = 0;
        int clone_ends = 0;
        int merges = 0;
        int begins = 0;
        int ends = 0;
        std::vector<std::pair<int, int>> begun_with;
    };
    explicit Ledger(std::shared_ptr<Calls> calls, bool wanted = true, bool is_clone = false)
        : calls_(std::move(calls)), wanted_(wanted), is_clone_(is_clone) {}

    bool preflight(const PreflightContext&) override { return wanted_; }
    void begin_run(int n_qubits, int n_shots) override {
        ++(is_clone_ ? calls_->clone_begins : calls_->begins);
        if (is_clone_) calls_->begun_with.emplace_back(n_qubits, n_shots);
    }
    void observe(const ObservationContext&) override {}
    void end_run() override { ++(is_clone_ ? calls_->clone_ends : calls_->ends); }
    std::unique_ptr<Observer> clone() const override {
        ++calls_->clones;
        return std::make_unique<Ledger>(calls_, wanted_, true);
    }
    void merge(Observer&) override { ++calls_->merges; }

private:
    std::shared_ptr<Calls> calls_;
    bool wanted_;
    bool is_clone_;
};

template <class Sim>
class V11321ObserverTeams : public ::testing::Test {};
using Simulators =
    ::testing::Types<v11321::Sv, v11321::Dm, v11321::Clifford, v11321::Mps>;
TYPED_TEST_SUITE(V11321ObserverTeams, Simulators);

}  // namespace

// =============================================================================
// V11321ObserverTeams - a watched run on every team
// =============================================================================

TYPED_TEST(V11321ObserverTeams, EveryObserverReadsWhatItReadsOnOneThread) {
    const v11311::WarningCapture quiet;  // Cost::Unlimited announces each conversion
    const TypeParam sim;
    const QuantumCircuit qc = watched_circuit(std::is_same_v<TypeParam, v11321::Clifford>);
    const std::size_t gates = qc.instructions.size();
    const std::size_t measures = static_cast<std::size_t>(measurements(qc));
    for (const int shots : {1, 5, 600, 1300}) {
        const std::size_t walks = static_cast<std::size_t>(shots);
        for (const std::uint64_t seed : v11321::seeds()) {
            SCOPED_TRACE(std::string(TypeParam::name) + ", " + std::to_string(shots) +
                         " shots, seed " + std::to_string(seed));
            Shots s;
            s.team = 1;
            const Watch serial = watch<TypeParam>();
            const auto want_run = sim.run(qc, shots, seed, s, serial.plan);
            const Readings want = readings(serial, want_run.observations);

            // How often each fires, from the circuit.
            EXPECT_EQ(serial.probability->count(), walks * (1 + measures));
            EXPECT_EQ(serial.expectation->count(), walks * (1 + measures));
            EXPECT_EQ(serial.purity->count(), walks);
            EXPECT_EQ(serial.clbits->count(), walks * gates);
            EXPECT_EQ(serial.entropy->count(), walks * measures);
            if (serial.amplitude) {
                EXPECT_EQ(serial.amplitude->count(), walks * measures);
            }
            if (serial.bond) {
                EXPECT_EQ(serial.bond->count(), walks * measures);
                EXPECT_EQ(serial.truncation->count(), walks);
            }
            // One label to a firing, plain where there was one alone.
            for (int shot = 0; shot < shots; ++shot) {
                const std::string label =
                    shots == 1 ? "purity"
                               : "purity@" + std::to_string(gates - 1) + "#" + std::to_string(shot);
                ASSERT_TRUE(want_run.observations.contains(label)) << label;
            }

            for (const int team : v11321::teams_beside_serial()) {
                SCOPED_TRACE("team " + std::to_string(team));
                s.team = team;
                const Watch shared = watch<TypeParam>();
                const auto got_run = sim.run(qc, shots, seed, s, shared.plan);
                v11321::expect_same_run(got_run, want_run);
                const Readings got = readings(shared, got_run.observations);
                expect_same_entries(got.points, want.points, "the firing points");
                expect_same_entries(got.values, want.values, "the readings");
                EXPECT_TRUE(got.bundle_labels == want.bundle_labels) << "the bundle's labels differ";
                expect_same_entries(got.bundle, want.bundle, "the bundle entries");
                if (this->HasFailure()) return;
            }
        }
    }
}

// =============================================================================
// V11321ObserverForks - one chunk's clones
// =============================================================================

TEST(V11321ObserverForks, AForkClonesEachObserverOnceAndBeginsItPerAttachment) {
    constexpr int kShots = 1300;
    const auto twice = std::make_shared<Ledger::Calls>();
    const auto dropped = std::make_shared<Ledger::Calls>();
    RunPlan plan;
    const auto observer = std::make_shared<Ledger>(twice);
    plan.observations.observe(Anchor::at_start(), observer);
    plan.observations.observe(Anchor::every_instruction(), observer);
    plan.observations.observe(Anchor::at_end(), std::make_shared<Ledger>(dropped, false));
    const QuantumCircuit qc = watched_circuit(true);
    detail::ObservationRunner runner(plan, qc, StateForm::Statevector, "V11321ObserverForks");
    runner.begin_run(kQubits, kShots);
    EXPECT_EQ(twice->clones, 0);

    const auto fork = runner.fork(nullptr);
    ASSERT_NE(fork, nullptr);
    EXPECT_EQ(twice->clones, 1) << "an observer on two anchors is one observer";
    const std::vector<std::pair<int, int>> begun(2, {kQubits, kShots});
    EXPECT_EQ(twice->begun_with, begun) << "begun once per attachment, as the run was";
    runner.merge(*fork);
    EXPECT_EQ(twice->merges, 1);
    runner.end_run();
    EXPECT_EQ(twice->clone_ends, 0) << "a clone's run is never ended";
    EXPECT_GT(twice->ends, 0);

    EXPECT_EQ(dropped->clones, 0) << "the pre-flight dropped it";
    EXPECT_EQ(dropped->merges, 0);
}

// The same through a run: the clones a run begins it folds back, and it ends
// none of them.
TEST(V11321ObserverForks, ARunFoldsBackEveryCloneItBegins) {
    if (v11321::available() < 2) GTEST_SKIP() << "needs two threads";

    class Atomic : public Observer {
    public:
        struct Calls {
            std::atomic<int> begins{0}, ends{0}, merges{0};
        };
        Atomic(std::shared_ptr<Calls> calls, bool is_clone) : calls_(std::move(calls)), is_clone_(is_clone) {}
        void begin_run(int, int) override { calls_->begins += is_clone_ ? 1 : 0; }
        void observe(const ObservationContext&) override {}
        void end_run() override { calls_->ends += is_clone_ ? 1 : 0; }
        std::unique_ptr<Observer> clone() const override {
            return std::make_unique<Atomic>(calls_, true);
        }
        void merge(Observer&) override { ++calls_->merges; }

    private:
        std::shared_ptr<Calls> calls_;
        bool is_clone_;
    };

    constexpr int kShots = 1300;
    const auto calls = std::make_shared<Atomic::Calls>();
    RunPlan plan;
    plan.observations.observe(Anchor::at_end(), std::make_shared<Atomic>(calls, false));
    Shots s;
    s.team = 2;
    (void)v11321::Sv{}.run(watched_circuit(false), kShots, 5, s, plan);
    EXPECT_EQ(calls->begins, detail::chunk_shots(kShots).count) << "one clone to a chunk";
    EXPECT_EQ(calls->merges, detail::chunk_shots(kShots).count);
    EXPECT_EQ(calls->ends, 0);
}

// A clone reads what its original reads: the same indices, observable, region
// and Renyi order, under the same label.
TEST(V11321ObserverForks, ACloneKeepsWhatItsOriginalWatches) {
    // No two qubits alike, and no spectrum flat, so that another index, region,
    // observable or order reads otherwise.
    Statevector state(3);
    StatevectorSimulator sim;
    QuantumCircuit qc(3, 3);
    v11321::rotations(qc, 2);
    for (const Instruction& inst : qc.instructions) sim.apply_instruction(state, inst);
    const StateView view(StateForm::Statevector, &state, 3);
    RunPlan plan;
    plan.options.cost = Cost::Unlimited;  // a reduced matrix is larger than this state
    const std::string anchor = "end";
    const std::vector<int> clbits{1, 0, 1};
    const auto fire = [&](Observer& observer) {
        observer.observe(ObservationContext{.state = view,
                                            .anchor = anchor,
                                            .instruction_index = 0,
                                            .shot = 0,
                                            .n_shots = 1,
                                            .clbits = clbits,
                                            .plan = plan,
                                            .bundle = nullptr});
    };
    // Fires the original too, so the original is read in a later statement.
    const auto cloned = [&]<class Kind>(Kind& original) {
        std::unique_ptr<Observer> copy = detail::clone_for_team(original);
        Kind* typed = dynamic_cast<Kind*>(copy.get());
        EXPECT_NE(typed, nullptr);
        EXPECT_EQ(copy->label(), original.label());
        fire(original);
        // Made before the original fired and after: neither holds its results.
        std::unique_ptr<Observer> late = detail::clone_for_team(original);
        EXPECT_EQ(dynamic_cast<Kind&>(*late).count(), 0u);
        fire(*copy);
        EXPECT_EQ(typed->count(), 1u);
        return std::unique_ptr<Kind>(static_cast<Kind*>(copy.release()));
    };

    ProbabilityObserver probability("a");
    const auto probabilities = cloned(probability);
    EXPECT_EQ(probabilities->probabilities(), probability.probabilities());

    AmplitudeObserver amplitude({5, 2}, "b");
    const auto amplitudes = cloned(amplitude);
    EXPECT_EQ(amplitudes->indices(), (std::vector<std::size_t>{5, 2}));
    ASSERT_EQ(amplitudes->amplitudes().size(), 2u);
    EXPECT_EQ(amplitudes->amplitudes()[0].real, state.real_parts[5]);
    EXPECT_EQ(amplitudes->amplitudes()[1].real, state.real_parts[2]);

    ExpectationObserver expectation(SparsePauliOp({PauliString("IXZ")}), "c");
    const auto expectations = cloned(expectation);
    EXPECT_EQ(expectations->values(), expectation.values());

    PurityObserver purity("d");
    const auto purities = cloned(purity);
    EXPECT_EQ(purities->values(), purity.values());

    ClassicalRegisterObserver bits("e");
    EXPECT_EQ(cloned(bits)->clbits(), clbits);

    EntropyObserver entropy({0}, 2.0, "f");
    EntropyObserver other_order({0}, 1.0);
    EntropyObserver other_region({2}, 2.0);
    fire(other_order);
    fire(other_region);
    const auto entropies = cloned(entropy);
    EXPECT_EQ(entropies->values(), entropy.values());
    EXPECT_NE(entropy.value(), other_order.value());
    EXPECT_NE(entropy.value(), other_region.value());

    for (const char* label : {"", "g"}) {
        const BondDimensionObserver bond(label);
        const TruncationObserver truncation(label);
        EXPECT_EQ(detail::clone_for_team(bond)->label(), label);
        EXPECT_EQ(detail::clone_for_team(truncation)->label(), label);
    }
}
