// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.3 - the validity predicates: is_unitary, is_hermitian and both
// is_valid refuse an operand that is not finite, is_unitary gives the verdict
// of the entry points that enforce unitarity, and a density matrix with an
// imaginary diagonal is not Hermitian (#170).

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace lindblad;

namespace {

using Mat = std::vector<Complex128>;
using Predicate = std::function<bool(const Mat&, double atol)>;

constexpr int kQubits = 2;
constexpr std::size_t kDim = std::size_t{1} << kQubits;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

// A unitary with no zero entry and no symmetry between its rows and columns.
Mat dense_unitary() {
    QuantumCircuit qc(kQubits);
    qc.u(0.7, 1.1, -0.3, 0);
    qc.u(1.9, -0.4, 0.8, 1);
    qc.cx(0, 1);
    qc.u(1.2, 0.5, 2.1, 0);
    qc.u(0.9, -1.3, 0.2, 1);
    return Operator::from_circuit(qc).data;
}

// Hermitian with trace 1, and every off-diagonal entry complex.
Mat density_matrix() {
    Mat rho(kDim * kDim);
    for (std::size_t i = 0; i < kDim; ++i) {
        rho[i * kDim + i] = Complex128(1.0 / kDim, 0.0);
        for (std::size_t j = i + 1; j < kDim; ++j) {
            const Complex128 entry(0.01 * static_cast<double>(i + 1),
                                   0.02 * static_cast<double>(j));
            rho[i * kDim + j] = entry;
            rho[j * kDim + i] = entry.conj();
        }
    }
    return rho;
}

bool is_unitary(const Mat& m, double atol) {
    return Operator(m, kQubits).is_unitary(atol);
}

bool is_hermitian(const Mat& m, double atol) {
    return Operator(m, kQubits).is_hermitian(atol);
}

// `m` is the second of two equally weighted Kraus operators.
bool channel_is_valid(const Mat& m, double atol) {
    KrausChannel channel;
    channel.n_qubits = kQubits;
    channel.operators = {dense_unitary(), m};
    for (Mat& K : channel.operators)
        for (Complex128& entry : K) entry = entry * INV_SQRT2;
    return channel.is_valid(atol);
}

bool density_matrix_is_valid(const Mat& m, double atol) {
    DensityMatrix rho(kQubits);
    rho.data = m;
    return rho.is_valid(atol);
}

// `valid` is accepted, and refused once any one component of any one entry is
// a NaN or an infinity, whatever the tolerance.
void expect_refuses_non_finite(const Predicate& accepts, const Mat& valid) {
    ASSERT_TRUE(accepts(valid, DEFAULT_PHYSICAL_ATOL));
    for (const double bad : {std::numeric_limits<double>::quiet_NaN(), kInfinity}) {
        for (std::size_t i = 0; i < valid.size(); ++i) {
            for (const bool imaginary : {false, true}) {
                Mat m = valid;
                (imaginary ? m[i].imag : m[i].real) = bad;
                SCOPED_TRACE((imaginary ? "imag" : "real") + std::string(" of entry ") +
                             std::to_string(i) + " = " + std::to_string(bad));
                EXPECT_FALSE(accepts(m, DEFAULT_PHYSICAL_ATOL));
                EXPECT_FALSE(accepts(m, kInfinity));
            }
        }
    }
}

// Whether the circuit builder, which enforces unitarity, takes the matrix.
bool circuit_accepts(const Mat& m, int n_qubits) {
    std::vector<int> qubits(static_cast<std::size_t>(n_qubits));
    std::iota(qubits.begin(), qubits.end(), 0);
    QuantumCircuit qc(n_qubits);
    try {
        qc.unitary(m, qubits);
    } catch (const InvalidArgument&) {
        return false;
    }
    return true;
}

}  // namespace

TEST(V11323ValidityPredicates, IsUnitaryRefusesNonFiniteEntries) {
    expect_refuses_non_finite(is_unitary, dense_unitary());
}

TEST(V11323ValidityPredicates, IsHermitianRefusesNonFiniteEntries) {
    expect_refuses_non_finite(is_hermitian, density_matrix());
}

TEST(V11323ValidityPredicates, KrausChannelRefusesNonFiniteEntries) {
    expect_refuses_non_finite(channel_is_valid, dense_unitary());
}

TEST(V11323ValidityPredicates, DensityMatrixRefusesNonFiniteEntries) {
    expect_refuses_non_finite(density_matrix_is_valid, density_matrix());
}

// U†U and UU† differ for a matrix that is only nearly unitary: scaling a
// column moves a whole diagonal entry of U†U, and spreads over UU†.
TEST(V11323ValidityPredicates, IsUnitaryAgreesWithThePrimitive) {
    const double h = INV_SQRT2;
    const double g = h * (1.0 + 0.75 * DEFAULT_PHYSICAL_ATOL);

    // U†U is off by 1.5 atol.
    const Mat column_scaled = {{g, 0}, {h, 0}, {g, 0}, {-h, 0}};
    EXPECT_FALSE(circuit_accepts(column_scaled, 1));
    EXPECT_FALSE(Operator(column_scaled, 1).is_unitary());

    // U†U is off by 0.75 atol, UU† by 1.5 atol.
    const Mat row_scaled = {{g, 0}, {g, 0}, {h, 0}, {-h, 0}};
    EXPECT_TRUE(circuit_accepts(row_scaled, 1));
    EXPECT_TRUE(Operator(row_scaled, 1).is_unitary());

    // Scaling by 1 + k atol/10 puts U†U off by k atol/5, so the verdict turns
    // near k = 5 and both ends of the range are far from it.
    const Mat unitary = dense_unitary();
    constexpr int kSteps = 20;
    for (std::size_t column = 0; column < kDim; ++column) {
        for (int k = 1; k <= kSteps; ++k) {
            Mat m = unitary;
            for (std::size_t row = 0; row < kDim; ++row)
                m[row * kDim + column] =
                    m[row * kDim + column] * (1.0 + k * DEFAULT_PHYSICAL_ATOL / 10);
            SCOPED_TRACE("column " + std::to_string(column) + ", k = " +
                         std::to_string(k));
            const bool accepted = circuit_accepts(m, kQubits);
            EXPECT_EQ(Operator(m, kQubits).is_unitary(), accepted);
            if (k == 1) {
                EXPECT_TRUE(accepted);
            }
            if (k == kSteps) {
                EXPECT_FALSE(accepted);
            }
        }
    }
}

TEST(V11323ValidityPredicates, AnImaginaryDiagonalIsNotADensityMatrix) {
    DensityMatrix rho(1);
    rho.data = {{0.5, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {0.5, 0.0}};
    EXPECT_TRUE(rho.is_valid());
    // The trace is still exactly 1.
    rho.data = {{0.5, 0.1}, {0.0, 0.0}, {0.0, 0.0}, {0.5, -0.1}};
    EXPECT_FALSE(rho.is_valid());
}
