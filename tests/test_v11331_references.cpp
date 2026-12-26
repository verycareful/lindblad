// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - gate analysis, fidelities and matrix decompositions against Qiskit and
// LAPACK, on the inputs and answers that tools/gen_reference_values.py wrote.

#include <gtest/gtest.h>

#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/linalg.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11331_helpers.hpp"
#include "v11331_reference_data.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace v11331;

namespace {

// Each bound is what Lindblad's headers state plus the error of the reference.
constexpr double kCoordinateBound = 1024.0 * kEps + 64.0 * kEps;
constexpr double kInvariantBound = 1024.0 * kEps;
constexpr double kTransferBound = 64.0 * kEps + 64.0 * kEps;
constexpr double kRebuildBound = 256.0 * kEps;

std::vector<Complex128> complex_entries(const std::vector<double>& parts) {
    std::vector<Complex128> out;
    for (std::size_t i = 0; i + 1 < parts.size(); i += 2)
        out.emplace_back(parts[i], parts[i + 1]);
    return out;
}

Operator gate(const std::vector<double>& parts, int n_qubits) {
    return Operator(complex_entries(parts), n_qubits);
}

// Lets a decomposition report a retry without printing it.
struct Quiet {
    Quiet() { set_warning_handler([](const std::string&) {}); }
    ~Quiet() { set_warning_handler({}); }
};

std::string describe(const reference::Matrix& m) {
    return std::string(m.is_complex ? "complex " : "real ") + m.name + " " +
           std::to_string(m.rows) + "x" + std::to_string(m.cols);
}

// `call` with the entries as the scalar type the matrix has.
template <typename Call>
auto on_entries(const reference::Matrix& m, Call call) {
    return m.is_complex ? call(complex_entries(m.entries)) : call(m.entries);
}

void expect_values(const std::vector<double>& got, const std::vector<double>& want,
                   double bound) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t i = 0; i < want.size(); ++i)
        EXPECT_NEAR(got[i], want[i], bound) << "value " << i;
}

}  // namespace

// =============================================================================
// Two-qubit gates
// =============================================================================

// The coordinates are the same with the qubits exchanged and the factors are not
// unique, so the factors are checked by rebuilding the gate, phase included.
TEST(V11331References, WeylCoordinatesMatchQiskit) {
    ASSERT_FALSE(reference::kGates.empty());
    for (const reference::Gate& g : reference::kGates) {
        SCOPED_TRACE(g.name);
        const Operator op = gate(g.unitary, 2);
        const KakDecomposition d = QuantumInfo::kak_decomposition(op);
        EXPECT_NEAR(d.k.kx, g.weyl[0], kCoordinateBound);
        EXPECT_NEAR(d.k.ky, g.weyl[1], kCoordinateBound);
        EXPECT_NEAR(d.k.kz, g.weyl[2], kCoordinateBound);
        EXPECT_LE(worst_difference(rebuild(d), to_matrix(op.data)), kRebuildBound);
    }
}

TEST(V11331References, MakhlinInvariantsMatchQiskit) {
    ASSERT_FALSE(reference::kGates.empty());
    for (const reference::Gate& g : reference::kGates) {
        SCOPED_TRACE(g.name);
        const MakhlinInvariants m = QuantumInfo::makhlin_invariants(gate(g.unitary, 2));
        EXPECT_NEAR(m.g1.real, g.invariants[0], kInvariantBound);
        EXPECT_NEAR(m.g1.imag, g.invariants[1], kInvariantBound);
        EXPECT_NEAR(m.g2, g.invariants[2], 8.0 * kInvariantBound);
    }
}

// =============================================================================
// Transfer matrices and fidelities
// =============================================================================

TEST(V11331References, TransferMatricesMatchQiskit) {
    ASSERT_FALSE(reference::kTransfers.empty());
    for (const reference::Transfer& t : reference::kTransfers) {
        const PauliTransferMatrix r =
            QuantumInfo::pauli_transfer_matrix(gate(t.unitary, t.n_qubits));
        ASSERT_EQ(r.data.size(), t.ptm.size()) << t.name;
        double worst = 0.0;
        for (std::size_t i = 0; i < t.ptm.size(); ++i)
            worst = std::max(worst, std::abs(r.data[i] - t.ptm[i]));
        EXPECT_LE(worst, kTransferBound) << t.name;
    }
}

TEST(V11331References, FidelitiesMatchQiskit) {
    ASSERT_FALSE(reference::kFidelities.empty());
    for (const reference::Fidelity& f : reference::kFidelities) {
        SCOPED_TRACE(std::to_string(f.n_qubits) + " qubits");
        const double bound = 64.0 * static_cast<double>(1 << f.n_qubits) * kEps;
        const Operator a = gate(f.a, f.n_qubits), b = gate(f.b, f.n_qubits);
        EXPECT_NEAR(QuantumInfo::process_fidelity(a, b), f.process, bound);
        EXPECT_NEAR(QuantumInfo::average_gate_fidelity(a, b), f.average, bound);
    }
}

// =============================================================================
// Matrix decompositions
// =============================================================================

TEST(V11331References, SingularValuesMatchLapack) {
    const Quiet quiet;
    ASSERT_FALSE(reference::kSingular.empty());
    for (const reference::Matrix& m : reference::kSingular) {
        const double bound =
            2.0 * 64.0 * std::max(m.rows, m.cols) * kEps * m.values.front();
        for (const SVDMethod method : {SVDMethod::Jacobi, SVDMethod::BDC,
                                       SVDMethod::EigenJacobi, SVDMethod::EigenBDC}) {
            SCOPED_TRACE(describe(m) + ", " + to_string(method));
            expect_values(on_entries(m, [&](const auto& a) {
                return linalg::svd(a, m.rows, m.cols, method).S;
            }), m.values, bound);
        }
    }
}

TEST(V11331References, EigenvaluesMatchLapack) {
    ASSERT_FALSE(reference::kHermitian.empty());
    for (const reference::Matrix& m : reference::kHermitian) {
        SCOPED_TRACE(describe(m));
        double norm_sq = 0.0;
        for (const double x : m.entries) norm_sq += x * x;
        expect_values(on_entries(m, [&](const auto& a) {
            return linalg::eigh(a, m.rows).values;
        }), m.values, 2.0 * 64.0 * m.rows * kEps * std::sqrt(norm_sq));
    }
}

// =============================================================================
// The number of seeds a sweep runs
// =============================================================================

TEST(V11331Helpers, SweepSeedsAreReadFromTheEnvironment) {
    const auto with = [](const std::optional<std::string>& value) {
        const v11311::ScopedEnv env(kSweepSeeds, value);
        return sweep_seeds(3);
    };
    EXPECT_EQ(with(std::nullopt), 3);
    EXPECT_EQ(with("200"), 200);
    for (const char* bad : {"0", "-1", "x", "5x", " 5", "1.5", "99999999999"})
        EXPECT_THROW((void)with(bad), std::invalid_argument) << bad;
}
