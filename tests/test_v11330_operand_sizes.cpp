// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - an Operator, a KrausChannel or a DensityMatrix whose data does not
// hold 4^n_qubits entries is refused with InvalidArgument by every call that
// reads it, before an entry is read (#173).

#include <gtest/gtest.h>

#include "lindblad/detail/validate.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/types.hpp"

#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;

namespace {

using Mat = std::vector<Complex128>;

const Mat kIdentity1 = {{1, 0}, {0, 0}, {0, 0}, {1, 0}};

struct Case {
    std::string name;
    Mat data;
    int n_qubits;
};

// The widths are part of the size: a negative one has no matrix, and at 32
// qubits 4^n no longer fits in 64 bits and wraps to 0, the size of no data.
std::vector<Case> wrong_sizes() {
    return {
        {"one entry for a qubit", {{1, 0}}, 1},
        {"one entry too few", {{1, 0}, {0, 0}, {0, 0}}, 1},
        {"one entry too many", {{1, 0}, {0, 0}, {0, 0}, {1, 0}, {0, 0}}, 1},
        {"no entries for no qubits", {}, 0},
        {"a two-qubit width over a one-qubit matrix", kIdentity1, 2},
        {"a negative width", kIdentity1, -1},
        {"a width whose size wraps to 0", {}, 32},
    };
}

// `call` throws InvalidArgument, and the message starts with `entry_point`.
void expect_refused(const std::string& entry_point, const std::function<void()>& call) {
    try {
        call();
        ADD_FAILURE() << entry_point << " accepted the operand";
    } catch (const InvalidArgument& e) {
        EXPECT_EQ(std::string(e.what()).rfind(entry_point + ":", 0), 0u) << e.what();
    }
}

}  // namespace

TEST(V11330OperandSizes, EveryOperatorMethodRefusesAWrongSize) {
    const std::vector<std::pair<std::string, std::function<void(const Operator&)>>> calls = {
        {"Operator::tensor", [](const Operator& op) { op.tensor(Operator(kIdentity1, 1)); }},
        {"Operator::tensor", [](const Operator& op) { Operator(kIdentity1, 1).tensor(op); }},
        {"Operator::adjoint", [](const Operator& op) { op.adjoint(); }},
        {"Operator::power", [](const Operator& op) { op.power(3); }},
        {"Operator::power", [](const Operator& op) { op.power(0); }},
        {"Operator::is_unitary", [](const Operator& op) { op.is_unitary(); }},
        {"Operator::is_hermitian", [](const Operator& op) { op.is_hermitian(); }},
        {"Operator::trace", [](const Operator& op) { op.trace(); }},
    };
    for (const Case& c : wrong_sizes()) {
        SCOPED_TRACE(c.name);
        for (const auto& entry : calls) {
            // Named references, not a structured binding: clang 18 refuses a lambda
            // capture of a structured binding in any file compiled with -fopenmp.
            const auto& call = entry.second;
            expect_refused(entry.first, [&] { call(Operator(c.data, c.n_qubits)); });
        }
    }
}

// Widths whose sum no int holds. A guard in an ordinary build, where the sum is only
// undefined; UBSan reports it when it is taken before the operands are checked. A sum
// past MAX_MATRIX_QUBITS of two right operands has no test: the smallest pair, 16 and
// 16 qubits, takes 137 GB.
TEST(V11330OperandSizes, TensorChecksItsOperandsBeforeAddingTheirWidths) {
    const int most = std::numeric_limits<int>::max(), least = std::numeric_limits<int>::min();
    const Operator good(kIdentity1, 1);
    for (const int n : {most, least}) {
        SCOPED_TRACE(n);
        const Operator bad(kIdentity1, n);
        expect_refused("Operator::tensor", [&] { bad.tensor(bad); });
        expect_refused("Operator::tensor", [&] { bad.tensor(good); });
        expect_refused("Operator::tensor", [&] { good.tensor(bad); });
    }
}

// compose compares the widths first, so each operand here is given the same one.
TEST(V11330OperandSizes, ComposeRefusesAWrongSizeOnEitherSide) {
    const Operator good(kIdentity1, 1);
    const Operator short_data({{1, 0}}, 1);
    expect_refused("Operator::compose", [&] { short_data.compose(good); });
    expect_refused("Operator::compose", [&] { good.compose(short_data); });

    const Operator two_qubits(Mat(16, Complex128(0, 0)), 2);
    expect_refused("Operator::compose", [&] { good.compose(two_qubits); });
}

TEST(V11330OperandSizes, ProcessFidelityRefusesAWrongSizeAndUnequalWidths) {
    const Operator good(kIdentity1, 1);
    const Operator two_qubits(Mat(16, Complex128(0, 0)), 2);
    for (const Case& c : wrong_sizes()) {
        SCOPED_TRACE(c.name);
        const Operator bad(c.data, c.n_qubits);
        expect_refused("QuantumInfo::process_fidelity", [&] { QuantumInfo::process_fidelity(bad, bad); });
        expect_refused("QuantumInfo::process_fidelity", [&] { QuantumInfo::process_fidelity(good, bad); });
        expect_refused("QuantumInfo::average_gate_fidelity",
                       [&] { QuantumInfo::average_gate_fidelity(bad, bad); });
    }
    expect_refused("QuantumInfo::process_fidelity",
                   [&] { QuantumInfo::process_fidelity(good, two_qubits); });
    expect_refused("QuantumInfo::average_gate_fidelity",
                   [&] { QuantumInfo::average_gate_fidelity(two_qubits, good); });
}

// The wrong operator comes after a right one. A channel with no operators is no
// channel at any width.
TEST(V11330OperandSizes, KrausChannelRefusesAWrongSize) {
    for (const Case& c : wrong_sizes()) {
        SCOPED_TRACE(c.name);
        KrausChannel channel;
        channel.n_qubits = c.n_qubits;
        channel.operators = {c.data};
        if (c.n_qubits == 1) channel.operators.insert(channel.operators.begin(), kIdentity1);
        expect_refused("KrausChannel::is_valid", [&] { channel.is_valid(); });
        expect_refused("KrausChannel::trace_preserving_error",
                       [&] { channel.trace_preserving_error(); });
    }
    KrausChannel no_operators;
    for (const int n : {-1, 0, 1, 2, detail::MAX_MATRIX_QUBITS}) {
        SCOPED_TRACE(n);
        no_operators.n_qubits = n;
        expect_refused("KrausChannel::is_valid", [&] { no_operators.is_valid(); });
        expect_refused("KrausChannel::trace_preserving_error",
                       [&] { no_operators.trace_preserving_error(); });
    }
}

TEST(V11330OperandSizes, DensityMatrixIsValidRefusesAWrongSize) {
    DensityMatrix rho(1);
    ASSERT_TRUE(rho.is_valid());
    rho.data.pop_back();
    expect_refused("DensityMatrix::is_valid", [&] { rho.is_valid(); });
    rho.data.resize(5);
    expect_refused("DensityMatrix::is_valid", [&] { rho.is_valid(); });
}

// A guard: the smallest operand there is, no qubits and one entry, is not refused.
TEST(V11330OperandSizes, AScalarIsAnOperator) {
    const Operator scalar({{0, 1}}, 0);
    EXPECT_TRUE(scalar.is_unitary());
    EXPECT_FALSE(scalar.is_hermitian());
    EXPECT_EQ(scalar.tensor(Operator(kIdentity1, 1)).data.size(), kIdentity1.size());
    EXPECT_EQ(scalar.trace().imag, 1.0);
}
