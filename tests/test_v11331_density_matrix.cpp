// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - a DensityMatrix whose members do not describe one matrix is refused by
// everything that reads it (#175).

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;

namespace {

using Mat = std::vector<Complex128>;

const Mat kIdentity = {{1, 0}, {0, 0}, {0, 0}, {1, 0}};

struct Shape {
    std::string name;
    int n_qubits;
    std::size_t dim;
    std::size_t entries;
};

// Each breaks one member, or two that still agree with each other.
std::vector<Shape> wrong_shapes() {
    return {
        {"too few entries", 2, 4, 4},
        {"too many entries", 2, 4, 64},
        {"one entry too few", 2, 4, 15},
        {"no entries", 2, 4, 0},
        {"a dim that fits the data and not the width", 2, 2, 4},
        {"a width that fits neither", 1, 4, 16},
        {"a negative width", -1, 4, 16},
        {"a width past the limit", 32, 4, 16},
    };
}

DensityMatrix make(const Shape& s) {
    DensityMatrix rho(2);
    rho.n_qubits = s.n_qubits;
    rho.dim = s.dim;
    rho.data.assign(s.entries, Complex128(0.25, 0.0));
    return rho;
}

// `call` throws InvalidArgument, and the message starts with `entry_point`.
void expect_refused(const std::string& entry_point, const std::function<void()>& call) {
    SCOPED_TRACE(entry_point);
    try {
        call();
        ADD_FAILURE() << "accepted";
    } catch (const InvalidArgument& e) {
        EXPECT_EQ(std::string(e.what()).rfind(entry_point + ":", 0), 0u) << e.what();
    }
}

}  // namespace

// =============================================================================
// The members of a DensityMatrix
// =============================================================================

// 4^32 entries wrap to 0, the size of no data. No qubits is one entry, which is what
// tracing out every qubit leaves.
TEST(V11331DensityMatrix, TheConstructorRefusesAWidthWithoutASize) {
    for (const int n : {-1, 32, 64, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
        SCOPED_TRACE(n);
        expect_refused("DensityMatrix", [&] { DensityMatrix rho(n); });
    }
    const DensityMatrix scalar(0);
    EXPECT_EQ(scalar.dim, 1u);
    ASSERT_EQ(scalar.data.size(), 1u);
    EXPECT_EQ(scalar.data[0].real, 1.0);
}

// Ignore waives the check of the values, not of the size.
TEST(V11331DensityMatrix, EveryMethodRefusesAWrongShape) {
    const ValidationOptions ignore{Validation::Ignore};
    Mat identity4(16), identity_channel(16);
    for (int i = 0; i < 4; ++i) identity4[5 * i] = identity_channel[5 * i] = Complex128(1, 0);
    const SparsePauliOp zz({PauliString("ZZ")});
    using Call = std::function<void(DensityMatrix&)>;
    const std::vector<std::pair<std::string, Call>> calls = {
        {"DensityMatrix::initialize", [](DensityMatrix& r) { r.initialize(); }},
        {"DensityMatrix::trace", [](DensityMatrix& r) { r.trace(); }},
        {"DensityMatrix::purity", [](DensityMatrix& r) { r.purity(); }},
        {"DensityMatrix::normalize", [](DensityMatrix& r) { r.normalize(); }},
        {"DensityMatrix::is_normalized", [](DensityMatrix& r) { r.is_normalized(); }},
        {"DensityMatrix::check_normalized", [](DensityMatrix& r) { r.check_normalized(); }},
        {"DensityMatrix::check_normalized", [&](DensityMatrix& r) { r.check_normalized(ignore); }},
        {"DensityMatrix::is_valid", [](DensityMatrix& r) { r.is_valid(); }},
        {"DensityMatrix::apply_gate", [&](DensityMatrix& r) { r.apply_gate(kIdentity, {0}, ignore); }},
        {"DensityMatrix::apply_kraus", [&](DensityMatrix& r) { r.apply_kraus({kIdentity}, {0}, ignore); }},
        {"DensityMatrix::apply_channel_superop",
         [&](DensityMatrix& r) { r.apply_channel_superop(identity_channel, {0}, ignore); }},
        {"DensityMatrix::apply_permutation", [](DensityMatrix& r) { r.apply_permutation({1, 0, 2, 3}); }},
        {"DensityMatrix::apply_mcp_phase", [](DensityMatrix& r) { r.apply_mcp_phase(1, 0.5); }},
        {"DensityMatrix::probabilities", [](DensityMatrix& r) { r.probabilities(); }},
        {"DensityMatrix::expectation_value", [&](DensityMatrix& r) { r.expectation_value(identity4); }},
        {"DensityMatrix::expectation_value_sparse",
         [&](DensityMatrix& r) { r.expectation_value_sparse(zz); }},
    };
    for (const Shape& s : wrong_shapes()) {
        SCOPED_TRACE(s.name);
        for (const auto& entry : calls) {
            DensityMatrix rho = make(s);
            const auto& call = entry.second;
            expect_refused(entry.first, [&] { call(rho); });
        }
    }
    DensityMatrix good(2);
    for (const auto& entry : calls) {
        SCOPED_TRACE(entry.first);
        EXPECT_NO_THROW(entry.second(good));
    }
}

TEST(V11331DensityMatrix, EveryMetricRefusesAWrongShape) {
    const DensityMatrix good(2);
    for (const Shape& s : wrong_shapes()) {
        SCOPED_TRACE(s.name);
        const DensityMatrix bad = make(s);
        expect_refused("QuantumInfo::state_fidelity", [&] { QuantumInfo::state_fidelity(bad, good); });
        expect_refused("QuantumInfo::state_fidelity", [&] { QuantumInfo::state_fidelity(good, bad); });
        expect_refused("QuantumInfo::state_fidelity", [&] { QuantumInfo::state_fidelity(bad, bad); });
        expect_refused("QuantumInfo::entropy", [&] { QuantumInfo::entropy(bad); });
        expect_refused("QuantumInfo::concurrence", [&] { QuantumInfo::concurrence(bad); });
        expect_refused("QuantumInfo::partial_trace", [&] { QuantumInfo::partial_trace(bad, {0}); });
    }
    expect_refused("QuantumInfo::state_fidelity",
                   [&] { QuantumInfo::state_fidelity(good, DensityMatrix(1)); });
    expect_refused("QuantumInfo::concurrence", [] { QuantumInfo::concurrence(DensityMatrix(1)); });
}

TEST(V11331DensityMatrix, ARunDoesNotStartFromAWrongShape) {
    QuantumCircuit qc(2);
    qc.x(1);
    const auto run_from = [&](const DensityMatrix& rho) {
        RunPlan plan;
        plan.initial = InitialState::from(std::make_shared<const DensityMatrix>(rho));
        return DensityMatrixSimulator().run(qc, NoiseModel(), 0, 0, plan).final_state;
    };
    for (const Shape& s : wrong_shapes()) {
        SCOPED_TRACE(s.name);
        expect_refused("DensityMatrixSimulator::run", [&] { run_from(make(s)); });
    }
    DensityMatrix one(2);
    one.data.assign(16, Complex128(0, 0));
    one(1, 1) = Complex128(1, 0);
    EXPECT_EQ(run_from(one)(3, 3).real, 1.0);
}

// The qubits differ from each other in the state, so tracing out the wrong one shows.
TEST(V11331DensityMatrix, PartialTraceRefusesBadQubits) {
    QuantumCircuit qc(3);
    qc.x(1);
    const Statevector sv = StatevectorSimulator().run(qc, 0, 0).final_state;
    const DensityMatrix rho = DensityMatrix::from_statevector(sv);
    const std::vector<std::pair<std::string, std::function<void(const std::vector<int>&)>>> calls = {
        {"QuantumInfo::partial_trace", [&](const std::vector<int>& q) { QuantumInfo::partial_trace(rho, q); }},
        {"QuantumInfo::partial_trace", [&](const std::vector<int>& q) { QuantumInfo::partial_trace(sv, q); }},
        {"QuantumInfo::entanglement_entropy",
         [&](const std::vector<int>& q) { QuantumInfo::entanglement_entropy(sv, q); }},
    };
    for (const auto& entry : calls) {
        const auto& call = entry.second;
        for (const std::vector<int>& twice : {std::vector<int>{0, 0}, {1, 2, 1}, {0, 1, 2, 0}})
            expect_refused(entry.first, [&] { call(twice); });
        for (const int q : {-1, 3, 5, 64}) {
            SCOPED_TRACE(entry.first + ", qubit " + std::to_string(q));
            try {
                call({0, q});
                ADD_FAILURE() << "accepted";
            } catch (const OutOfRange& e) {
                EXPECT_EQ(std::string(e.what()).rfind(entry.first + ":", 0), 0u) << e.what();
            }
        }
        EXPECT_NO_THROW(call({}));
        EXPECT_NO_THROW(call({2, 0, 1}));
    }
    // Qubits 0 and 2 left: both 0. Qubit 1 left: 1.
    EXPECT_EQ(QuantumInfo::partial_trace(rho, {1})(0, 0).real, 1.0);
    EXPECT_EQ(QuantumInfo::partial_trace(sv, {2, 0})(1, 1).real, 1.0);
}

// A guard: bad values in a matrix of the right size are an answer, not an error.
TEST(V11331DensityMatrix, IsNormalizedAnswersFalseForBadValues) {
    DensityMatrix rho(2);
    EXPECT_TRUE(rho.is_normalized());
    rho(3, 3) = Complex128(0.5, 0.0);
    EXPECT_FALSE(rho.is_normalized());
    rho(3, 3) = Complex128(std::numeric_limits<double>::quiet_NaN(), 0.0);
    EXPECT_FALSE(rho.is_normalized());
}
