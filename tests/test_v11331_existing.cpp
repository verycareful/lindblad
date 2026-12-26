// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - the callers of the KAK core and of the checked SVD: ConsolidateBlocks,
// the QASM exporters and the two MPS layers. And the sizes that Operator,
// KrausChannel and DensityMatrix refuse at the limits of the width.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/dag.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/linalg.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/qudit/qudit_gates.hpp"
#include "lindblad/qudit/qudit_mps.hpp"
#include "lindblad/qudit/qudit_statevector.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/transpiler.hpp"
#include "lindblad/validation.hpp"
#include "v11301_mps_oracle.hpp"
#include "v11331_helpers.hpp"
#include "v11331_reference_data.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace v11331;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1333ULL;
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr SVDMethod kMethods[] = {SVDMethod::Jacobi, SVDMethod::BDC, SVDMethod::EigenJacobi,
                                  SVDMethod::EigenBDC};

// The rounding of a circuit's operator: each gate moves an entry by a few eps.
double rounding(const QuantumCircuit& qc) {
    return 64.0 * kEps * static_cast<double>((1 << qc.n_qubits) + qc.instructions.size());
}

// Lets a call warn without printing it.
struct Quiet {
    Quiet() { set_warning_handler([](const std::string&) {}); }
    ~Quiet() { set_warning_handler({}); }
};

Matrix operator_of(const QuantumCircuit& qc) { return to_matrix(Operator::from_circuit(qc).data); }

// max |x - e^(iα)·y| for the α that brings y nearest to x.
double difference_up_to_phase(const Matrix& x, Matrix y) {
    Cx overlap;
    for (std::size_t i = 0; i < x.size(); ++i) overlap = overlap + conj(y[i]) * x[i];
    const Real length = size(overlap);
    if (!(length > 0)) return kInf;
    for (Cx& z : y) z = Cx{overlap.re / length, overlap.im / length} * z;
    return worst_difference(x, y);
}

// `gate` on the qubits `low` and `high` of a register of n, `low` its bit 0.
Matrix embedded(const Matrix& gate, int low, int high, int n) {
    const int rows = 1 << n, touched = 1 << low | 1 << high;
    const auto local = [&](int k) { return (k >> low & 1) + 2 * (k >> high & 1); };
    Matrix out(static_cast<std::size_t>(rows) * rows);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < rows; ++j)
            if ((i & ~touched) == (j & ~touched)) out[i * rows + j] = gate[local(i) * 4 + local(j)];
    return out;
}

QuantumCircuit consolidated(const QuantumCircuit& qc) {
    return ConsolidateBlocks().run(DAGCircuit::from_circuit(qc), TranspilationContext{}).to_circuit();
}

int count_2q(const QuantumCircuit& qc) {
    return static_cast<int>(std::count_if(qc.instructions.begin(), qc.instructions.end(),
                                          [](const Instruction& i) { return i.qubits.size() == 2; }));
}

// Gates, qubits, and the bits of the angles and of the matrices.
bool same_instructions(const QuantumCircuit& a, const QuantumCircuit& b) {
    return std::equal(
        a.instructions.begin(), a.instructions.end(), b.instructions.begin(), b.instructions.end(),
        [](const Instruction& x, const Instruction& y) {
            return x.type == y.type && x.qubits == y.qubits && x.params == y.params &&
                   x.matrix.size() == y.matrix.size() &&
                   (x.matrix.size() == 0 ||
                    std::memcmp(x.matrix.data(), y.matrix.data(),
                                x.matrix.size() * sizeof(Complex128)) == 0);
        });
}

int below(int n, std::mt19937_64& rng) { return static_cast<int>(rng() % n); }
double next_angle(std::mt19937_64& rng) { return TWO_PI * next_unit(rng) - PI; }

void append_1q(QuantumCircuit& qc, int q, std::mt19937_64& rng) {
    const double theta = next_angle(rng), phi = next_angle(rng), lambda = next_angle(rng);
    qc.u(theta, phi, lambda, q);
}

void append_2q(QuantumCircuit& qc, int a, int b, std::mt19937_64& rng) {
    const double angle = next_angle(rng);
    switch (below(8, rng)) {
        case 0: qc.cx(a, b); break;
        case 1: qc.cz(a, b); break;
        case 2: qc.swap(a, b); break;
        case 3: qc.iswap(a, b); break;
        case 4: qc.rxx(angle, a, b); break;
        case 5: qc.ryy(angle, a, b); break;
        case 6: qc.rzz(angle, a, b); break;
        default: qc.unitary(to_operator(haar(4, rng)).data, {a, b});
    }
}

// Runs of 1 to 6 gates on one ordered pair. Between them, and among them where the
// register has room, single-qubit gates; now and then a gate on the pair reversed.
QuantumCircuit runs_of_gates(int n, std::mt19937_64& rng) {
    constexpr int kRuns = 8, kLongest = 6;
    QuantumCircuit qc(n);
    for (int run = 0; run < kRuns; ++run) {
        const int a = below(n, rng);
        const int b = (a + 1 + below(n - 1, rng)) % n;
        for (int left = 1 + below(kLongest, rng); left > 0; --left) {
            append_2q(qc, a, b, rng);
            const int other = below(n, rng);
            if (other != a && other != b) append_1q(qc, other, rng);
        }
        if (below(3, rng) == 0) append_2q(qc, b, a, rng);
        append_1q(qc, below(n, rng), rng);
    }
    return qc;
}

}  // namespace

// =============================================================================
// ConsolidateBlocks
// =============================================================================

// A run that the pass cannot shorten is left as it is, so a second pass over its
// output finds nothing to do.
TEST(V11331Existing, ConsolidateBlocksKeepsTheUnitary) {
    int shortened = 0;
    for (int seed = 0; seed < sweep_seeds(20); ++seed) {
        for (int n = 2; n <= 4; ++n) {
            SCOPED_TRACE("seed " + std::to_string(seed) + ", " + std::to_string(n) + " qubits");
            std::mt19937_64 rng(kSeed + 10 * seed + n);
            const QuantumCircuit in = runs_of_gates(n, rng);
            const QuantumCircuit out = consolidated(in);
            EXPECT_LE(difference_up_to_phase(operator_of(in), operator_of(out)), rounding(in));
            EXPECT_LE(count_2q(out), count_2q(in));
            EXPECT_TRUE(same_instructions(consolidated(out), out));
            shortened += count_2q(out) < count_2q(in);
        }
    }
    EXPECT_GT(shortened, 0) << "no circuit had a run to consolidate";
}

// =============================================================================
// QASM
// =============================================================================

namespace {

constexpr int kRegister = 3, kLow = 2, kHigh = 0;  // neither in order nor neighbours

QuantumCircuit holding(const std::vector<Complex128>& gate, ValidationOptions validation = {}) {
    QuantumCircuit qc(kRegister);
    qc.unitary(gate, {kLow, kHigh}, "", validation);
    return qc;
}

std::string qasm2(const QuantumCircuit& qc) {
    QasmExportOptions options;
    options.unitary_lowering = UnitaryLowering::Always;
    options.accept_global_phase_loss = true;
    return qc.to_qasm2(options);
}

// The angle of the text's gphase statement, 0 without one. The parser drops it, since
// a circuit is defined up to its global phase.
double global_phase_in(const std::string& text) {
    const std::string statement = "gphase(";
    const std::size_t at = text.find(statement);
    return at == std::string::npos ? 0.0 : std::strtod(text.c_str() + at + statement.size(), nullptr);
}

// `allowed` holds for an entry of the operator, and `allowed_phase` for the angle of
// the phase that QASM 3 writes.
void expect_round_trip(const std::vector<Complex128>& gate, double allowed, double allowed_phase) {
    const Matrix want = embedded(to_matrix(gate), kLow, kHigh, kRegister);
    const QuantumCircuit in = holding(gate);
    EXPECT_LE(difference_up_to_phase(want, operator_of(QuantumCircuit::from_qasm2(qasm2(in)))),
              allowed);

    const std::string text = in.to_qasm3();
    Matrix got = operator_of(QuantumCircuit::from_qasm3(text));
    const Cx phase = unit(global_phase_in(text));
    for (Cx& z : got) z = phase * z;
    EXPECT_LE(worst_difference(want, got), allowed + allowed_phase);
}

}  // namespace

TEST(V11331Existing, QasmRoundTripKeepsATwoQubitUnitary) {
    const Quiet quiet;
    ASSERT_FALSE(reference::kGates.empty());
    // A decomposition's own bound, and as much for each of the up to seven gates written.
    constexpr double kAllowed = 8.0 * 256.0 * kEps;
    for (const reference::Gate& g : reference::kGates) {
        SCOPED_TRACE(g.name);
        std::vector<Complex128> gate;
        for (std::size_t i = 0; i < g.unitary.size(); i += 2)
            gate.emplace_back(g.unitary[i], g.unitary[i + 1]);
        expect_round_trip(gate, kAllowed, 0.0);
    }

    // Next to a wall a rotation can be small enough to be left out: up to 1e-10 for each
    // of the three coordinates and the four local gates, and 1e-9 for the phase.
    constexpr double kLeftOut = 7.0 * 1e-10, kPhaseLeftOut = 1e-9;
    for (const WallGate& g : gates_near_the_walls(kSeed)) {
        SCOPED_TRACE(g.name);
        expect_round_trip(g.op.data, kAllowed + kLeftOut, kPhaseLeftOut);
    }
}

// =============================================================================
// Matrices that are not unitary
// =============================================================================

namespace {

constexpr int kBlock = 4;  // a run this long is always shortened when it can be

QuantumCircuit run_of(const std::vector<std::vector<Complex128>>& gates, ValidationOptions validation) {
    QuantumCircuit qc(kRegister);
    for (const auto& gate : gates) qc.unitary(gate, {kLow, kHigh}, "", validation);
    return qc;
}

std::vector<Complex128> times(double factor, std::vector<Complex128> m) {
    for (Complex128& z : m) z = Complex128(factor * z.real, factor * z.imag);
    return m;
}

void expect_no_export(const QuantumCircuit& qc) {
    for (const auto& [name, write] :
         {std::pair<const char*, std::string (*)(const QuantumCircuit&)>{"to_qasm2", qasm2},
          {"to_qasm3", [](const QuantumCircuit& c) { return c.to_qasm3(); }}}) {
        try {
            ADD_FAILURE() << name << " wrote " << write(qc);
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("did not reproduce the operand"), std::string::npos)
                << e.what();
        }
    }
}

}  // namespace

// The KAK core and each of its two callers check the rebuilt matrix, so this fails only
// when both checks are gone.
TEST(V11331Existing, AMatrixFarFromUnitaryIsNotRewritten) {
    const Quiet quiet;
    std::mt19937_64 rng(kSeed);
    const std::vector<Complex128> gate = to_operator(haar(4, rng)).data;
    const auto with = [&](int entry, Complex128 value) {
        std::vector<Complex128> m = gate;
        m[entry] = value;
        return m;
    };
    std::vector<Complex128> repeated = gate;  // two equal columns
    for (int row = 0; row < 4; ++row) repeated[row * 4 + 2] = repeated[row * 4 + 1];

    const std::vector<std::pair<const char*, std::vector<Complex128>>> cases = {
        {"1.5 times a gate", times(1.5, gate)},
        {"1e200 times a gate", times(1e200, gate)},
        {"1e-200 times a gate", times(1e-200, gate)},
        {"1e-80 times a gate", times(1e-80, gate)},
        {"one entry replaced", with(6, {1.0, -0.5})},
        {"two equal columns", repeated},
        {"zero", std::vector<Complex128>(16)},
        {"a NaN", with(9, {kNaN, 0.0})},
        {"an infinity", with(9, {0.0, -kInf})},
        {"the largest double", with(0, {std::numeric_limits<double>::max(), 0.0})},
    };
    for (const Validation policy : {Validation::Warn, Validation::Ignore}) {
        for (const auto& entry : cases) {
            SCOPED_TRACE(entry.first);
            const QuantumCircuit run =
                run_of(std::vector<std::vector<Complex128>>(kBlock, entry.second), {policy});
            EXPECT_TRUE(same_instructions(consolidated(run), run));
            expect_no_export(holding(entry.second, {policy}));
        }
    }
}

// Two gates with factors that cancel make a run whose product is a gate.
TEST(V11331Existing, ARunWhoseProductIsUnitaryMayBeRewritten) {
    std::mt19937_64 rng(kSeed + 1);
    std::vector<std::vector<Complex128>> gates;
    for (int i = 0; i < kBlock; ++i)
        gates.push_back(times(i % 2 ? 0.25 : 4.0, to_operator(haar(4, rng)).data));
    const QuantumCircuit in = run_of(gates, {Validation::Ignore});
    const QuantumCircuit out = consolidated(in);
    EXPECT_LT(count_2q(out), count_2q(in));
    EXPECT_LE(difference_up_to_phase(operator_of(in), operator_of(out)), rounding(in));
    expect_no_export(holding(gates[0], {Validation::Ignore}));
}

// Between a gate and a matrix far from one: what is written differs from the operand by
// no more than both callers of the KAK core allow, 1e-6 for the matrix and as much for
// the size of the phase.
TEST(V11331Existing, AMatrixNearAUnitaryIsRewrittenWithinTheTolerance) {
    constexpr double kAllowed = 2e-6;
    std::mt19937_64 rng(kSeed + 2);
    int written = 0, refused = 0;
    for (int power = -12; power <= -1; ++power) {
        for (const int entry : {0, 6, 15}) {
            SCOPED_TRACE("entry " + std::to_string(entry) + " off by 1e" + std::to_string(power));
            std::vector<Complex128> m = to_operator(haar(4, rng)).data;
            m[entry].real += std::pow(10.0, power);
            const QuantumCircuit in = holding(m, {Validation::Ignore});
            try {
                const QuantumCircuit back = QuantumCircuit::from_qasm3(in.to_qasm3());
                EXPECT_LE(difference_up_to_phase(operator_of(in), operator_of(back)), kAllowed);
                ++written;
            } catch (const std::runtime_error&) {
                ++refused;
            }
            const QuantumCircuit run =
                run_of(std::vector<std::vector<Complex128>>(kBlock, m), {Validation::Ignore});
            const QuantumCircuit out = consolidated(run);
            EXPECT_LE(difference_up_to_phase(operator_of(run), operator_of(out)), kAllowed);
        }
    }
    EXPECT_GT(written, 0);
    EXPECT_GT(refused, 0);
}

// =============================================================================
// The three users of the checked SVD
// =============================================================================

namespace {

constexpr const char* kLayers[] = {"the qubit MPS", "the qudit MPS", "linalg::svd"};

// Factorises with `method` in one of kLayers.
void factorise_in(int layer, SVDMethod method) {
    if (layer == 0) {
        QuantumCircuit qc(3);
        qc.h(0).cx(0, 1).cx(1, 2);
        MPSSimulator sim;
        sim.options.svd_method = method;
        (void)sim.run(qc, 8, 0, 1);
    } else if (layer == 1) {
        QuditMPS mps(3, 3);
        mps.svd_method = method;
        mps.apply_1qudit(0, qudit_gates::qft_matrix(3));
        mps.apply_2qudit_adjacent(0, qudit_gates::cadd_matrix(3, 1));
    } else {
        (void)linalg::svd(std::vector<double>{1, 2, 3, 4}, 2, 2, method);
    }
}

// Exits with 0 when each layer noted each kind of kernel exactly once: one note for
// whichever Jacobi came first, and one for EigenBDC. A repeated message arrives as a
// tally that starts the same, and counts as well.
[[noreturn]] void exit_after_layers_in(const std::array<int, 3>& order, bool eigen_first) {
    std::vector<std::string> notes;
    set_warning_handler([&notes](const std::string& m) {
        if (m.rfind("note: SVDMethod::", 0) == 0) notes.push_back(m);
    });
    std::array<SVDMethod, 4> methods = {SVDMethod::Jacobi, SVDMethod::EigenJacobi,
                                        SVDMethod::EigenBDC, SVDMethod::BDC};
    if (eigen_first) std::swap(methods[0], methods[1]);
    for (const SVDMethod method : methods)
        for (int repeat = 0; repeat < 2; ++repeat)
            for (const int layer : order) factorise_in(layer, method);
    flush_warnings();
    set_warning_handler(nullptr);

    bool right = notes.size() == 6;
    for (const char* layer : kLayers) {
        for (const SVDMethod method : {methods[0], SVDMethod::EigenBDC}) {
            const std::string start =
                std::string("note: SVDMethod::") + to_string(method) + " selected for " + layer;
            right = right && std::count_if(notes.begin(), notes.end(), [&](const std::string& m) {
                                 return m.rfind(start, 0) == 0;
                             }) == 1;
        }
    }
    if (!right)
        for (const std::string& m : notes) std::cerr << m << '\n';
    std::exit(right ? 0 : 1);
}

}  // namespace

// The latches last as long as the process, so each order has one of its own.
TEST(V11331Existing, EachLayerNotesItsMethodOnce) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    std::array<int, 3> order = {0, 1, 2};
    bool eigen_first = false;
    do {
        EXPECT_EXIT(exit_after_layers_in(order, eigen_first), ::testing::ExitedWithCode(0), "")
            << order[0] << order[1] << order[2];
        eigen_first = !eigen_first;
    } while (std::next_permutation(order.begin(), order.end()));
}

namespace {

// Factorises once in linalg with a setting that is not the default, and exits with 0 when
// the one note says `expected` and nothing of `foreign`.
[[noreturn]] void exit_after_linalg_note(const linalg::SvdOptions& options,
                                         const std::string& expected,
                                         const std::string& foreign) {
    std::vector<std::string> notes;
    set_warning_handler([&notes](const std::string& m) { notes.push_back(m); });
    (void)linalg::svd(std::vector<double>{1, 2, 3, 4}, 2, 2, SVDMethod::BDC, options);
    flush_warnings();
    set_warning_handler(nullptr);
    const bool right = notes.size() == 1 && notes[0].find(expected) != std::string::npos &&
                       notes[0].find(foreign) == std::string::npos;
    if (!right)
        for (const std::string& m : notes) std::cerr << m << '\n';
    std::exit(right ? 0 : 1);
}

}  // namespace

// linalg::svd has no run to end, no state and no counters, so its notes must not name them.
TEST(V11331Existing, TheNotesOfLinalgSpeakOfItsOwnResult) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(exit_after_linalg_note({SvdRejection::Throw}, "throws", "the run"),
                ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(exit_after_linalg_note({SvdRejection::Ignore}, "`verified`", "state"),
                ::testing::ExitedWithCode(0), "");
    EXPECT_EXIT(
        exit_after_linalg_note({SvdRejection::Fix, SvdReport::Silent}, "`method`", "counter"),
        ::testing::ExitedWithCode(0), "");
}

// Every bond fits, so a split leaves out no more than the cutoff, a fraction of the
// squared norm.
TEST(V11331Existing, BothMpsLayersKeepTheirStates) {
    const Quiet quiet;
    constexpr int kGates = 40, kQubits = 6, kQutrits = 4, kLevels = 3, kBond = 64;
    const auto allowed = [](std::size_t splits, std::size_t amplitudes) {
        return std::sqrt(static_cast<double>(splits) * MPS_DEFAULT_CUTOFF) +
               v11301::amplitude_tol(kGates, amplitudes, 1.0);
    };
    for (int seed = 0; seed < sweep_seeds(3); ++seed) {
        std::mt19937_64 rng(kSeed + 100 + seed);
        QuantumCircuit qc(kQubits);
        for (int i = 0; i < kGates; ++i) {
            const int a = below(kQubits, rng), b = (a + 1 + below(kQubits - 1, rng)) % kQubits;
            append_1q(qc, a, rng);
            append_2q(qc, a, b, rng);
        }
        const auto exact = v11301::dense(StatevectorSimulator().run(qc, 0, 1).final_state);

        struct Step {
            int a, b;
            std::vector<Complex128> local, joint;
        };
        std::vector<Step> steps;
        QuditStatevector reference(kQutrits, kLevels);
        for (int i = 0; i < kGates; ++i) {
            const int a = below(kQutrits, rng), b = (a + 1 + below(kQutrits - 1, rng)) % kQutrits;
            Step step{a, b, {}, {}};
            for (const Cx& z : haar(kLevels, rng))
                step.local.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
            for (const Cx& z : haar(kLevels * kLevels, rng))
                step.joint.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
            reference.apply_1qudit(a, step.local);
            reference.apply_2qudit(a, b, step.joint);
            steps.push_back(std::move(step));
        }

        for (const SVDMethod method : kMethods) {
            SCOPED_TRACE("seed " + std::to_string(seed) + ", " + to_string(method));
            MPSSimulator sim;
            sim.options.svd_method = method;
            const MPSState chain = sim.run(qc, kBond, 0, 1).final_state;
            EXPECT_GT(chain.svd_call_count(), 0u);
            EXPECT_LE(v11301::max_abs_diff(v11301::dense(chain), exact),
                      allowed(chain.svd_call_count(), exact.size()));

            QuditMPS qutrits(kQutrits, kLevels, kBond);
            qutrits.svd_method = method;
            for (const Step& s : steps) {
                qutrits.apply_1qudit(s.a, s.local);
                qutrits.apply_2qudit(s.a, s.b, s.joint);
            }
            const auto want = v11301::dense(reference);
            EXPECT_GT(qutrits.svd_call_count(), 0u);
            EXPECT_LE(v11301::max_abs_diff(v11301::dense(qutrits), want),
                      allowed(qutrits.svd_call_count(), want.size()));
        }
    }
}

// =============================================================================
// Sizes at the limits of the width
// =============================================================================

// The matrix of the widest operator has 2^62 entries, which no vector can hold. A call
// that tried to allocate one before it checked would end in another exception.
TEST(V11331Existing, OperandSizesAtTheWidthLimits) {
    using Mat = std::vector<Complex128>;
    const std::vector<std::pair<std::string, std::function<void(const Mat&, int)>>> calls = {
        {"Operator::compose", [](const Mat& m, int n) { Operator(m, n).compose(Operator(m, n)); }},
        {"Operator::tensor", [](const Mat& m, int n) { Operator(m, n).tensor(Operator({{1, 0}}, 0)); }},
        {"Operator::tensor", [](const Mat& m, int n) { Operator({{1, 0}}, 0).tensor(Operator(m, n)); }},
        {"Operator::adjoint", [](const Mat& m, int n) { Operator(m, n).adjoint(); }},
        {"Operator::power", [](const Mat& m, int n) { Operator(m, n).power(0); }},
        {"Operator::power", [](const Mat& m, int n) { Operator(m, n).power(2); }},
        {"Operator::is_unitary", [](const Mat& m, int n) { Operator(m, n).is_unitary(); }},
        {"Operator::is_hermitian", [](const Mat& m, int n) { Operator(m, n).is_hermitian(); }},
        {"Operator::trace", [](const Mat& m, int n) { Operator(m, n).trace(); }},
        {"QuantumInfo::process_fidelity",
         [](const Mat& m, int n) { QuantumInfo::process_fidelity(Operator(m, n), Operator(m, n)); }},
        {"QuantumInfo::average_gate_fidelity",
         [](const Mat& m, int n) { QuantumInfo::average_gate_fidelity(Operator(m, n), Operator(m, n)); }},
        {"KrausChannel::is_valid",
         [](const Mat& m, int n) {
             KrausChannel channel;
             channel.n_qubits = n;
             channel.operators = {m};
             channel.is_valid();
         }},
        {"KrausChannel::trace_preserving_error",
         [](const Mat& m, int n) {
             KrausChannel channel;
             channel.n_qubits = n;
             channel.operators = {m};
             channel.trace_preserving_error();
         }},
    };
    constexpr int kWidest = detail::MAX_MATRIX_QUBITS;
    for (const int n : {-1, 0, kWidest, kWidest + 1}) {
        const bool has_a_size = n >= 0 && n <= kWidest;
        const std::string reason =
            has_a_size ? "must have " + std::to_string(std::size_t{1} << 2 * n) + " entries, got "
                       : "n_qubits must be in [0, " + std::to_string(kWidest) + "], got " + std::to_string(n);
        for (const std::size_t entries : {0, 1, 4}) {
            if (n == 0 && entries == 1) continue;  // the right size
            for (const auto& entry : calls) {
                SCOPED_TRACE(entry.first + ", " + std::to_string(n) + " qubits, " +
                             std::to_string(entries) + " entries");
                try {
                    entry.second(Mat(entries), n);
                    ADD_FAILURE() << "accepted";
                } catch (const InvalidArgument& e) {
                    const std::string what = e.what();
                    EXPECT_EQ(what.rfind(entry.first + ":", 0), 0u) << what;
                    EXPECT_NE(what.find(reason), std::string::npos) << what;
                }
            }
        }
    }
}

namespace {

// Exits with 0 when a density matrix of `dim` rows and no entries is refused.
[[noreturn]] void exit_after_judging(std::size_t dim) {
    DensityMatrix rho(1);
    rho.dim = dim;
    rho.data.clear();
    try {
        (void)rho.is_valid();
    } catch (const InvalidArgument&) {
        std::exit(0);
    }
    std::exit(1);
}

}  // namespace

// DensityMatrix::is_valid reads `dim`, not the width. dim² wraps to 0, the size of no
// entries, at 2^32 rows. In a process of its own, since reading past the end can end it.
TEST(V11331Existing, ADensityMatrixWhoseSizeWrapsIsRefused) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (const int n : {1, detail::MAX_MATRIX_QUBITS, detail::MAX_MATRIX_QUBITS + 1})
        EXPECT_EXIT(exit_after_judging(std::size_t{1} << n), ::testing::ExitedWithCode(0), "") << n;
}
