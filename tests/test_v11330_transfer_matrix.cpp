// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - the Pauli transfer matrix of a gate.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace lindblad;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr std::uint64_t kSeed = 0x5EED1338ULL;
// What the header states for one entry.
constexpr double kEntryBound = 64.0 * kEps;

// The reference is computed in long double, so that what is measured is the
// rounding of the library and not that of the test.
using Real = long double;
struct Cx {
    Real re = 0, im = 0;
};
Cx operator+(Cx a, Cx b) { return {a.re + b.re, a.im + b.im}; }
Cx operator-(Cx a, Cx b) { return {a.re - b.re, a.im - b.im}; }
Cx operator*(Cx a, Cx b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
Cx conj(Cx a) { return {a.re, -a.im}; }

double next_unit(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * (kEps / 2.0);
}

Operator gaussian(int n, std::mt19937_64& rng) {
    const std::size_t rows = std::size_t{1} << n;
    std::vector<Complex128> data;
    for (std::size_t i = 0; i < rows * rows; ++i) {
        const double r = std::sqrt(-2.0 * std::log(1.0 - next_unit(rng)));
        const double t = TWO_PI * next_unit(rng);
        data.emplace_back(r * std::cos(t), r * std::sin(t));
    }
    return Operator(std::move(data), n);
}

// Haar, by Gram-Schmidt run twice on the rows of a Gaussian matrix.
Operator haar(int n, std::mt19937_64& rng) {
    const std::size_t rows = std::size_t{1} << n;
    std::vector<Cx> m;
    for (const Complex128& z : gaussian(n, rng).data) m.push_back({z.real, z.imag});
    for (std::size_t j = 0; j < rows; ++j) {
        Cx* row = m.data() + j * rows;
        for (int pass = 0; pass < 2; ++pass) {
            for (std::size_t p = 0; p < j; ++p) {
                const Cx* other = m.data() + p * rows;
                Cx dot;
                for (std::size_t i = 0; i < rows; ++i) dot = dot + conj(other[i]) * row[i];
                for (std::size_t i = 0; i < rows; ++i) row[i] = row[i] - dot * other[i];
            }
        }
        Real norm = 0;
        for (std::size_t i = 0; i < rows; ++i)
            norm += row[i].re * row[i].re + row[i].im * row[i].im;
        norm = std::sqrt(norm);
        for (std::size_t i = 0; i < rows; ++i) row[i] = {row[i].re / norm, row[i].im / norm};
    }
    std::vector<Complex128> data;
    for (const Cx& z : m)
        data.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
    return Operator(std::move(data), n);
}

// A Pauli string as its one nonzero entry per row, built from the 2 x 2 matrices.
struct Pauli {
    std::vector<std::size_t> column;
    std::vector<Cx> value;
};
Pauli pauli(std::size_t string, int n) {
    static const Cx one_qubit[4][2][2] = {{{{1}, {0}}, {{0}, {1}}},
                                          {{{0}, {1}}, {{1}, {0}}},
                                          {{{0}, {0, -1}}, {{0, 1}, {0}}},
                                          {{{1}, {0}}, {{0}, {-1}}}};
    Pauli out;
    for (std::size_t row = 0; row < std::size_t{1} << n; ++row) {
        std::size_t column = 0;
        Cx value{1};
        for (int q = 0; q < n; ++q) {
            const std::size_t digit = string >> (2 * q) & 3, bit = row >> q & 1;
            const std::size_t to = digit == 1 || digit == 2 ? 1 - bit : bit;
            value = value * one_qubit[digit][bit][to];
            column |= to << q;
        }
        out.column.push_back(column);
        out.value.push_back(value);
    }
    return out;
}

// Tr(P·U·Q·U†) / 2^n as it is written, one string Q at a time.
std::vector<Real> by_definition(const Operator& op) {
    const std::size_t rows = std::size_t{1} << op.n_qubits, strings = rows * rows;
    std::vector<Cx> u;
    for (const Complex128& z : op.data) u.push_back({z.real, z.imag});
    std::vector<Pauli> paulis;
    for (std::size_t s = 0; s < strings; ++s) paulis.push_back(pauli(s, op.n_qubits));

    std::vector<Real> out(strings * strings);
    for (std::size_t q = 0; q < strings; ++q) {
        std::vector<Cx> uq(strings), image(strings);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t k = 0; k < rows; ++k)
                uq[i * rows + paulis[q].column[k]] = u[i * rows + k] * paulis[q].value[k];
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < rows; ++j)
                for (std::size_t k = 0; k < rows; ++k)
                    image[i * rows + j] =
                        image[i * rows + j] + uq[i * rows + k] * conj(u[j * rows + k]);
        for (std::size_t p = 0; p < strings; ++p) {
            Cx trace;
            for (std::size_t i = 0; i < rows; ++i)
                trace = trace + paulis[p].value[i] * image[paulis[p].column[i] * rows + i];
            out[p * strings + q] = trace.re / static_cast<Real>(rows);
        }
    }
    return out;
}

double worst_difference(const PauliTransferMatrix& got, const std::vector<Real>& want) {
    if (got.data.size() != want.size()) return std::numeric_limits<double>::max();
    Real worst = 0;
    for (std::size_t i = 0; i < want.size(); ++i)
        worst = std::max(worst, std::fabs(static_cast<Real>(got.data[i]) - want[i]));
    return static_cast<double>(worst);
}

template <typename Build>
PauliTransferMatrix of_gates(int n_qubits, Build build) {
    QuantumCircuit qc(n_qubits);
    build(qc);
    return QuantumInfo::pauli_transfer_matrix(Operator::from_circuit(qc));
}

// Column `from` holds `sign` in row `to` and nothing else.
void expect_maps(const PauliTransferMatrix& r, std::size_t from, std::size_t to, double sign) {
    const std::size_t strings = std::size_t{1} << (2 * r.n_qubits);
    ASSERT_EQ(r.data.size(), strings * strings);
    for (std::size_t p = 0; p < strings; ++p)
        EXPECT_NEAR(r.data[p * strings + from], p == to ? sign : 0.0, kEntryBound)
            << "string " << from << " in row " << p;
}

std::string refusal(const Operator& op, const TransferMatrixOptions& options = {}) {
    try {
        (void)QuantumInfo::pauli_transfer_matrix(op, options);
    } catch (const InvalidArgument& e) {
        return e.what();
    }
    return "accepted";
}

::testing::AssertionResult says(const std::string& message, const std::string& part) {
    if (message.find(part) != std::string::npos) return ::testing::AssertionSuccess();
    return ::testing::AssertionFailure() << "'" << message << "' lacks '" << part << "'";
}

Operator zeros(int n) {
    return Operator(std::vector<Complex128>(std::size_t{1} << (2 * n)), n);
}

}  // namespace

// I, X, Y, Z = 0, 1, 2, 3; the digit of qubit 1 counts four times.
TEST(V11330TransferMatrix, KnownGates) {
    const auto h = of_gates(1, [](QuantumCircuit& qc) { qc.h(0); });
    expect_maps(h, 0, 0, 1.0);
    expect_maps(h, 1, 3, 1.0);
    expect_maps(h, 2, 2, -1.0);
    expect_maps(h, 3, 1, 1.0);
    const auto s = of_gates(1, [](QuantumCircuit& qc) { qc.s(0); });
    expect_maps(s, 1, 2, 1.0);
    expect_maps(s, 2, 1, -1.0);
    expect_maps(s, 3, 3, 1.0);
    const auto cx = of_gates(2, [](QuantumCircuit& qc) { qc.cx(0, 1); });
    expect_maps(cx, 1, 5, 1.0);     // X on the control spreads to the target
    expect_maps(cx, 4, 4, 1.0);     // X on the target stays
    expect_maps(cx, 3, 3, 1.0);     // Z on the control stays
    expect_maps(cx, 12, 15, 1.0);   // Z on the target spreads to the control
    expect_maps(cx, 10, 13, -1.0);  // YY becomes -XZ, with the X on the control
}

// Any matrix, not only a unitary one: the definition holds for both.
TEST(V11330TransferMatrix, EveryEntryIsTheDefinition) {
    std::mt19937_64 rng(kSeed);
    for (int n = 0; n <= 5; ++n) {
        for (int draw = 0; draw < (n < 4 ? 20 : 1); ++draw) {
            const Operator op = haar(n, rng);
            const auto r = QuantumInfo::pauli_transfer_matrix(op);
            EXPECT_EQ(r.n_qubits, n);
            EXPECT_LE(worst_difference(r, by_definition(op)), kEntryBound) << n;
        }
    }
    TransferMatrixOptions ignore;
    ignore.validation.policy = Validation::Ignore;
    for (int n = 1; n <= 3; ++n) {
        const Operator op = gaussian(n, rng);
        const auto want = by_definition(op);
        Real largest = 0;
        for (const Real x : want) largest = std::max(largest, std::fabs(x));
        EXPECT_LE(worst_difference(QuantumInfo::pauli_transfer_matrix(op, ignore), want),
                  kEntryBound * static_cast<double>(largest))
            << n;
    }
}

TEST(V11330TransferMatrix, IsOrthogonalAndComposes) {
    std::mt19937_64 rng(kSeed + 1);
    for (int n = 1; n <= 3; ++n) {
        const std::size_t s = std::size_t{1} << (2 * n);
        const Operator a = haar(n, rng), b = haar(n, rng);
        const auto ra = QuantumInfo::pauli_transfer_matrix(a);
        const auto rb = QuantumInfo::pauli_transfer_matrix(b);
        // a.compose(b) is the matrix product a·b.
        const auto rab = QuantumInfo::pauli_transfer_matrix(a.compose(b));
        // A sum of s products of entries of size at most 1.
        const double bound = 4.0 * static_cast<double>(s) * kEntryBound;
        for (std::size_t i = 0; i < s; ++i) {
            for (std::size_t j = 0; j < s; ++j) {
                Real inner = i == j ? -1 : 0, product = -rab.data[i * s + j];
                for (std::size_t k = 0; k < s; ++k) {
                    inner += static_cast<Real>(ra.data[k * s + i]) * ra.data[k * s + j];
                    product += static_cast<Real>(ra.data[i * s + k]) * rb.data[k * s + j];
                }
                EXPECT_LE(std::fabs(inner), bound) << n;
                EXPECT_LE(std::fabs(product), bound) << n;
            }
        }
    }
}

TEST(V11330TransferMatrix, TheBitsDoNotDependOnTheThreads) {
    std::mt19937_64 rng(kSeed + 2);
    for (int n = 1; n <= 4; ++n) {
        const Operator op = haar(n, rng);
        TransferMatrixOptions options;
        options.max_parallel_threads = 1;
        const auto serial = QuantumInfo::pauli_transfer_matrix(op, options);
        options.min_entries_per_thread = 1;
        for (const int threads : {2, 3, 7, 0}) {
            options.max_parallel_threads = threads;
            for (int again = 0; again < 20; ++again) {
                const auto r = QuantumInfo::pauli_transfer_matrix(op, options);
                ASSERT_EQ(std::memcmp(r.data.data(), serial.data.data(),
                                      serial.data.size() * sizeof(double)),
                          0)
                    << n << " qubits, " << threads << " threads";
            }
        }
    }
}

TEST(V11330TransferMatrix, AMatrixThatIsNotUnitaryGoesByTheOptions) {
    std::mt19937_64 rng(kSeed + 3);
    const Operator unitary = haar(2, rng);
    Operator scaled = unitary;
    for (Complex128& z : scaled.data) z = Complex128(1.001 * z.real, 1.001 * z.imag);
    EXPECT_THROW((void)QuantumInfo::pauli_transfer_matrix(scaled), std::invalid_argument);
    TransferMatrixOptions options;
    options.validation.repair = Repair::Attempt;
    // The nearest unitary is the gate itself, to the rounding of the projection.
    EXPECT_LE(worst_difference(QuantumInfo::pauli_transfer_matrix(scaled, options),
                               by_definition(unitary)),
              4.0 * kEntryBound);
}

TEST(V11330TransferMatrix, RefusesAnOperandThatIsNotAGate) {
    EXPECT_TRUE(says(refusal(Operator(std::vector<Complex128>(15), 2)), "16"));
    EXPECT_TRUE(says(refusal(Operator(std::vector<Complex128>(16), -1)), "n_qubits"));
    std::mt19937_64 rng(kSeed + 4);
    const Operator gate = haar(2, rng);
    TransferMatrixOptions ignore;
    ignore.validation.policy = Validation::Ignore;
    for (std::size_t i = 0; i < gate.data.size(); ++i) {
        for (const double bad : {std::numeric_limits<double>::quiet_NaN(),
                                 std::numeric_limits<double>::infinity()}) {
            Operator broken = gate;
            (i % 2 ? broken.data[i].real : broken.data[i].imag) = bad;
            EXPECT_TRUE(says(refusal(broken, ignore), "not finite")) << i;
        }
    }
    // Finite, but its products are not.
    Operator huge = gate;
    for (Complex128& z : huge.data) z = Complex128(1e200 * z.real, 1e200 * z.imag);
    EXPECT_THROW((void)QuantumInfo::pauli_transfer_matrix(huge, ignore), RuntimeFailure);
}

TEST(V11330TransferMatrix, RefusesWhatIsTooWideOrTooLarge) {
    EXPECT_TRUE(says(refusal(zeros(7)), "limit of 6"));
    TransferMatrixOptions options;
    options.qubit_limit = QubitLimit::Lift;
    EXPECT_TRUE(says(refusal(zeros(9), options), "limit of 8"));
    // Lifting reaches 8 qubits and leaves the memory cap in force.
    options.max_memory_mb = 1;
    EXPECT_TRUE(says(refusal(zeros(8), options), "over the cap"));

    // 8 MiB at five qubits, half a MiB at four.
    std::mt19937_64 rng(kSeed + 5);
    const Operator five = haar(5, rng);
    EXPECT_TRUE(says(refusal(five, options), "max_memory_mb = 1"));
    EXPECT_EQ(refusal(haar(4, rng), options), "accepted");
    // Each thread adds 16 KiB of scratch to the 8 MiB: 9 MiB hold one, not 100.
    options.max_memory_mb = 9;
    options.min_entries_per_thread = 1;
    options.max_parallel_threads = 1;
    EXPECT_EQ(refusal(five, options), "accepted");
    options.max_parallel_threads = 100;
    EXPECT_TRUE(says(refusal(five, options), "over the cap"));
    options.max_parallel_threads = 0;
    options.min_entries_per_thread = 0;
    options.max_memory_mb = NO_MEMORY_CAP;
    EXPECT_EQ(refusal(five, options), "accepted");

    options.max_parallel_threads = -1;
    EXPECT_TRUE(says(refusal(haar(1, rng), options), "max_parallel_threads"));
}
