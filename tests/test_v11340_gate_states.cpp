// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the Choi state of a gate, its operator Schmidt decomposition and its
// entangling power.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "v11331_helpers.hpp"
#include "v11340_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace lindblad;
using namespace v11331;
using namespace v11340;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1340ULL;

// high ⊗ low for square matrices of any size
Matrix tensor(const Matrix& high, const Matrix& low) {
    const int h = side(high), l = side(low), n = h * l;
    Matrix out(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            out[i * n + j] = high[(i / l) * h + j / l] * low[(i % l) * l + j % l];
    return out;
}

Matrix gaussian(int n, std::mt19937_64& rng) {
    Matrix m(static_cast<std::size_t>(n) * n);
    for (Cx& z : m) z = {2.0 * next_unit(rng) - 1.0, 2.0 * next_unit(rng) - 1.0};
    return m;
}

Real frobenius(const Matrix& m) {
    Real sum = 0;
    for (const Cx& z : m) sum += z.re * z.re + z.im * z.im;
    return std::sqrt(sum);
}

// Σ_k s[k]·A[k] ⊗ B[k] with every factor on its own qubits
Matrix rebuild(const OperatorSchmidt& d, const std::vector<int>& subsystem, int n_qubits) {
    const std::size_t rows = std::size_t{1} << n_qubits;
    Matrix out(rows * rows);
    for (std::size_t k = 0; k < d.s.size(); ++k) {
        const std::size_t a_rows = d.A[k].dim(), b_rows = d.B[k].dim();
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < rows; ++j) {
                const Complex128& a =
                    d.A[k].data[gathered(i, subsystem) * a_rows + gathered(j, subsystem)];
                const Complex128& b =
                    d.B[k].data[gathered(i, d.rest) * b_rows + gathered(j, d.rest)];
                out[i * rows + j] =
                    out[i * rows + j] +
                    Cx{d.s[k], 0} * (Cx{a.real, a.imag} * Cx{b.real, b.imag});
            }
        }
    }
    return out;
}

Real distance(const Matrix& x, const Matrix& y) {
    Matrix d(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) d[i] = x[i] - y[i];
    return frobenius(d);
}

double side_bound(int n_qubits, std::size_t a_qubits) {
    const std::size_t wider = std::max(a_qubits, n_qubits - a_qubits);
    return 64.0 * std::ldexp(1.0, static_cast<int>(2 * wider)) * kEps;
}

// Tr(x†·y)
Cx overlap(const Operator& x, const Operator& y) {
    Cx sum;
    for (std::size_t i = 0; i < x.data.size(); ++i)
        sum = sum + conj({x.data[i].real, x.data[i].imag}) * Cx{y.data[i].real, y.data[i].imag};
    return sum;
}

void expect_orthogonal(const std::vector<Operator>& factors, double bound,
                       const std::string& what) {
    const Real scale = static_cast<Real>(factors.front().dim());
    for (std::size_t j = 0; j < factors.size(); ++j)
        for (std::size_t k = 0; k < factors.size(); ++k)
            EXPECT_LE(size(overlap(factors[j], factors[k]) - Cx{j == k ? scale : 0, 0}),
                      bound * scale)
                << what << ", factors " << j << " and " << k;
}

Operator swap_gate() {
    QuantumCircuit qc(2);
    qc.swap(0, 1);
    return Operator::from_circuit(qc);
}
Operator cx_gate() {
    QuantumCircuit qc(2);
    qc.cx(0, 1);
    return Operator::from_circuit(qc);
}

double power_bound(int n_qubits) { return 64.0 * std::ldexp(1.0, n_qubits) * kEps; }

// The definition, in long double: the mean of 2(1 - Tr ρ²) over the products of the
// six eigenstates of X, Y and Z, which average as all product states do.
double reference_power(const Operator& op, const std::vector<int>& subsystem) {
    const Real h = std::sqrt(Real(0.5));
    const Cx states[6][2] = {{{1}, {0}},    {{0}, {1}},     {{h}, {h}},
                             {{h}, {-h}},   {{h}, {0, h}},  {{h}, {0, -h}}};
    const std::size_t rows = op.dim();
    std::vector<int> rest;
    for (int q = 0; q < op.n_qubits; ++q)
        if (std::find(subsystem.begin(), subsystem.end(), q) == subsystem.end())
            rest.push_back(q);
    int inputs = 1;
    for (int q = 0; q < op.n_qubits; ++q) inputs *= 6;
    Real sum = 0;
    for (int input = 0; input < inputs; ++input) {
        Vector in(rows, Cx{1, 0}), out(rows);
        int digits = input;
        for (int q = 0; q < op.n_qubits; ++q, digits /= 6)
            for (std::size_t i = 0; i < rows; ++i)
                in[i] = in[i] * states[digits % 6][i >> q & 1U];
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < rows; ++j)
                out[i] = out[i] +
                         Cx{op.data[i * rows + j].real, op.data[i * rows + j].imag} * in[j];
        const std::size_t a = std::size_t{1} << subsystem.size();
        Matrix rho(a * a);
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < rows; ++j)
                if (gathered(i, rest) == gathered(j, rest)) {
                    Cx& entry = rho[gathered(i, subsystem) * a + gathered(j, subsystem)];
                    entry = entry + out[i] * conj(out[j]);
                }
        const Real norm = frobenius(rho);
        sum += 2 * (1 - norm * norm);
    }
    return static_cast<double>(sum / inputs);
}

}  // namespace

// =============================================================================
// choi_state
// =============================================================================

TEST(V11340ChoiState, AmplitudesAreOutThenIn) {
    std::mt19937_64 rng(kSeed);
    for (int n = 1; n <= 3; ++n) {
        const Operator u = to_operator(haar(1 << n, rng));
        const std::size_t rows = u.dim();
        const Statevector state = QuantumInfo::choi_state(u);
        ASSERT_EQ(state.n_qubits, 2 * n);
        const Real root = std::sqrt(static_cast<Real>(rows));
        for (std::size_t out = 0; out < rows; ++out) {
            for (std::size_t in = 0; in < rows; ++in) {
                const Complex128 got = state.amplitude(out + in * rows);
                const Complex128& entry = u.data[out * rows + in];
                EXPECT_NEAR(got.real, static_cast<double>(entry.real / root), 2.0 * kEps);
                EXPECT_NEAR(got.imag, static_cast<double>(entry.imag / root), 2.0 * kEps);
            }
        }
    }
}

// V on the output qubits of the state of U gives that of V·U, and on the input
// qubits that of U·Vᵀ.
TEST(V11340ChoiState, AGateOnEitherHalfComposes) {
    std::mt19937_64 rng(kSeed + 1);
    const Matrix u = haar(4, rng), v = haar(4, rng);
    Matrix v_transposed(16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) v_transposed[i * 4 + j] = v[j * 4 + i];

    const auto after = [&](const std::vector<int>& qubits) {
        QuantumCircuit qc(4);
        qc.unitary(to_operator(v).data, qubits);
        const Statevector start = QuantumInfo::choi_state(to_operator(u));
        const Operator gate = Operator::from_circuit(qc);
        Vector out(start.dim);
        for (std::size_t i = 0; i < start.dim; ++i)
            for (std::size_t j = 0; j < start.dim; ++j)
                out[i] = out[i] + Cx{gate.data[i * start.dim + j].real,
                                     gate.data[i * start.dim + j].imag} *
                                      Cx{start.real_parts[j], start.imag_parts[j]};
        return out;
    };
    constexpr double kBound = 64.0 * kEps;
    EXPECT_LE(distance_of(after({0, 1}),
                          to_vector(QuantumInfo::choi_state(to_operator(mul(v, u))))),
              kBound);
    EXPECT_LE(distance_of(after({2, 3}), to_vector(QuantumInfo::choi_state(
                                             to_operator(mul(u, v_transposed))))),
              kBound);
}

TEST(V11340ChoiState, RefusesWhatHasNoState) {
    const Operator good = cx_gate();
    Operator bad = good;
    bad.data.pop_back();
    EXPECT_THROW(QuantumInfo::choi_state(bad), InvalidArgument);
    bad = good;
    bad.data[7].imag = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(QuantumInfo::choi_state(bad, {Validation::Ignore}), InvalidArgument);
    EXPECT_EQ(refused_by([] {
                  (void)QuantumInfo::choi_state(Operator({Complex128(1.0, 0.0)}, 0));
              }),
              "QuantumInfo::choi_state");
    // Refused by its width, before its data is looked at.
    EXPECT_THROW(QuantumInfo::choi_state(Operator({}, MAX_CHOI_QUBITS + 1)), InvalidArgument);
}

TEST(V11340ChoiState, AMatrixThatIsNotUnitaryGoesByThePolicy) {
    Operator doubled = cx_gate();
    for (Complex128& z : doubled.data) z.real *= 2.0;
    EXPECT_THROW(QuantumInfo::choi_state(doubled), InvalidArgument);
    // norm² = Tr(U†U)/2^n = 4
    EXPECT_NEAR(QuantumInfo::choi_state(doubled, {Validation::Ignore}).norm_sq(), 4.0,
                64.0 * kEps);
    const Quiet quiet;
    const Statevector repaired = QuantumInfo::choi_state(
        doubled, {Validation::Throw, DEFAULT_PHYSICAL_ATOL, Repair::Attempt});
    EXPECT_LE(distance_of(to_vector(repaired), to_vector(QuantumInfo::choi_state(cx_gate()))),
              64.0 * kEps);
}

// =============================================================================
// operator_schmidt
// =============================================================================

// Every split of 2 to 4 qubits, with the subsystem ascending and descending.
TEST(V11340OperatorSchmidt, TheTermsRebuildTheMatrix) {
    std::mt19937_64 rng(kSeed + 2);
    for (int n = 2; n <= 4; ++n) {
        for (const bool unitary : {true, false}) {
            const Matrix u = unitary ? haar(1 << n, rng) : gaussian(1 << n, rng);
            const Operator op = to_operator(u);
            const Matrix rounded = to_matrix(op.data);
            for (const std::vector<int>& subsystem : every_subsystem(n)) {
                const std::string what = "n = " + std::to_string(n) + ", subsystem " +
                                         ::testing::PrintToString(subsystem) +
                                         (unitary ? ", unitary" : ", not unitary");
                const OperatorSchmidt d = QuantumInfo::operator_schmidt(op, subsystem);
                const double bound = side_bound(n, subsystem.size());
                const std::size_t fewer = std::min<std::size_t>(
                    subsystem.size(), n - subsystem.size());
                ASSERT_EQ(d.s.size(), std::size_t{1} << 2 * fewer) << what;
                ASSERT_EQ(d.A.size(), d.s.size()) << what;
                ASSERT_EQ(d.B.size(), d.s.size()) << what;
                EXPECT_TRUE(d.verified) << what;
                EXPECT_TRUE(std::is_sorted(d.s.rbegin(), d.s.rend())) << what;
                EXPECT_TRUE(std::is_sorted(d.rest.begin(), d.rest.end())) << what;
                EXPECT_LE(distance(rebuild(d, subsystem, n), rounded),
                          bound * frobenius(rounded))
                    << what;
                expect_orthogonal(d.A, bound, what);
                expect_orthogonal(d.B, bound, what);

                Real sum = 0;
                for (const double s : d.s) sum += static_cast<Real>(s) * s;
                const Real norm = frobenius(rounded);
                const Real want = norm * norm / static_cast<Real>(op.dim());
                EXPECT_NEAR(static_cast<double>(sum), static_cast<double>(want),
                            bound * static_cast<double>(want))
                    << what;
            }
        }
    }
}

// R on qubit 0, Q on 1, P on 2. For {2, 0}, bit 0 of A's index is qubit 2, so A is
// R ⊗ P up to a phase.
TEST(V11340OperatorSchmidt, TheOrderOfTheSubsystemIsThatOfTheMatrix) {
    std::mt19937_64 rng(kSeed + 3);
    const Matrix r = haar(2, rng), q = haar(2, rng), p = haar(2, rng);
    const Operator op = to_operator(tensor(p, tensor(q, r)));
    const std::vector<int> subsystem = {2, 0};
    const OperatorSchmidt d = QuantumInfo::operator_schmidt(op, subsystem);
    const double bound = side_bound(3, 2);
    EXPECT_EQ(d.rest, std::vector<int>{1});
    EXPECT_NEAR(d.s[0], 1.0, bound);
    for (std::size_t k = 1; k < d.s.size(); ++k) EXPECT_LE(d.s[k], bound);
    // |Tr(X†A)| = 4 for unitaries on two qubits that agree up to a phase.
    EXPECT_NEAR(static_cast<double>(size(overlap(to_operator(tensor(r, p)), d.A[0]))), 4.0,
                4.0 * bound);
    EXPECT_LT(static_cast<double>(size(overlap(to_operator(tensor(p, r)), d.A[0]))), 3.9);

    // The circuit puts both factors back where they came from.
    QuantumCircuit qc(3);
    const ValidationOptions rounded{Validation::Throw, 4.0 * bound};
    qc.unitary(d.A[0].data, subsystem, "A", rounded);
    qc.unitary(d.B[0].data, d.rest, "B", rounded);
    EXPECT_LE(distance(to_matrix(Operator::from_circuit(qc).data), to_matrix(op.data)),
              8.0 * bound);
}

TEST(V11340OperatorSchmidt, KnownGates) {
    const double bound = side_bound(2, 1);
    for (const std::vector<int>& subsystem : {std::vector<int>{0}, std::vector<int>{1}}) {
        const OperatorSchmidt cx = QuantumInfo::operator_schmidt(cx_gate(), subsystem);
        const double cx_want[] = {INV_SQRT2, INV_SQRT2, 0.0, 0.0};
        const OperatorSchmidt swap = QuantumInfo::operator_schmidt(swap_gate(), subsystem);
        for (int k = 0; k < 4; ++k) {
            EXPECT_NEAR(cx.s[k], cx_want[k], bound) << k;
            EXPECT_NEAR(swap.s[k], 0.5, bound) << k;
        }
    }
    const OperatorSchmidt zero = QuantumInfo::operator_schmidt(
        Operator(std::vector<Complex128>(16, Complex128(0.0, 0.0)), 2), {1});
    EXPECT_EQ(zero.s, std::vector<double>(4, 0.0));
    expect_orthogonal(zero.A, bound, "zero");
    expect_orthogonal(zero.B, bound, "zero");
}

// The split S of a gate is the split S and S + n of its Choi state.
TEST(V11340OperatorSchmidt, AgreesWithTheStateOfTheGate) {
    std::mt19937_64 rng(kSeed + 4);
    const Operator op = to_operator(haar(8, rng));
    for (const std::vector<int>& subsystem : every_subsystem(3)) {
        std::vector<int> both = subsystem;
        for (const int q : subsystem) both.push_back(q + 3);
        const std::vector<double> gate = QuantumInfo::operator_schmidt(op, subsystem).s;
        const std::vector<double> state =
            QuantumInfo::schmidt_decomposition(QuantumInfo::choi_state(op), both).s;
        ASSERT_EQ(gate.size(), state.size());
        for (std::size_t k = 0; k < gate.size(); ++k)
            EXPECT_NEAR(gate[k], state[k], 2.0 * side_bound(3, subsystem.size()));
    }
}

TEST(V11340OperatorSchmidt, RefusesWhatIsNoSplit) {
    const Operator op = cx_gate();
    const auto call = [](const Operator& u, std::vector<int> subsystem) {
        return [u, subsystem] { (void)QuantumInfo::operator_schmidt(u, subsystem); };
    };
    EXPECT_THROW(call(op, {})(), InvalidArgument);
    EXPECT_THROW(call(op, {0, 1})(), InvalidArgument);
    EXPECT_THROW(call(op, {1, 1})(), InvalidArgument);
    EXPECT_THROW(call(op, {2})(), OutOfRange);
    EXPECT_THROW(call(op, {-1})(), OutOfRange);
    EXPECT_THROW(call(Operator(to_operator(kX).data, 1), {0})(), InvalidArgument);
    Operator bad = op;
    bad.data.pop_back();
    EXPECT_THROW(call(bad, {0})(), InvalidArgument);
    bad = op;
    bad.data[3].real = std::numeric_limits<double>::infinity();
    EXPECT_EQ(refused_by(call(bad, {0})), "QuantumInfo::operator_schmidt");
}

// The settings reach linalg::svd: the kernel comes back in the result, and what is
// not the default is noted. Ignore has no note.
TEST(V11340OperatorSchmidt, TheSvdSettingsArePassedOn) {
    const auto call = [](const SchmidtOptions& options) {
        const OperatorSchmidt d = QuantumInfo::operator_schmidt(cx_gate(), {0}, options);
        return d.method == options.svd_method && d.verified;
    };
    expect_settings_passed_on(call);
}

// =============================================================================
// entangling_power
// =============================================================================

TEST(V11340EntanglingPower, KnownGates) {
    QuantumCircuit ccz(3);
    ccz.h(2).ccx(0, 1, 2).h(2);
    EXPECT_NEAR(QuantumInfo::entangling_power(cx_gate()), 4.0 / 9.0, power_bound(2));
    EXPECT_NEAR(QuantumInfo::entangling_power(swap_gate()), 0.0, power_bound(2));
    EXPECT_NEAR(QuantumInfo::entangling_power(Operator::from_circuit(ccz)), 10.0 / 27.0,
                power_bound(3));
    for (int n = 2; n <= ENFORCED_MAX_ENTANGLING_QUBITS; ++n)
        EXPECT_NEAR(QuantumInfo::entangling_power(QuantumInfo::random_local_unitary(n, kSeed)),
                    0.0, power_bound(n))
            << n;
}

TEST(V11340EntanglingPower, AgreesWithItsDefinition) {
    std::mt19937_64 rng(kSeed + 5);
    for (int n = 2; n <= 3; ++n) {
        const Operator op = to_operator(haar(1 << n, rng));
        double sum = 0.0;
        int splits = 0;
        for (const std::vector<int>& subsystem : every_subsystem(n)) {
            const double want = reference_power(op, subsystem);
            EXPECT_NEAR(QuantumInfo::entangling_power(op, subsystem), want, power_bound(n))
                << ::testing::PrintToString(subsystem);
            if (!std::is_sorted(subsystem.begin(), subsystem.end())) continue;
            sum += want;
            ++splits;
        }
        EXPECT_NEAR(QuantumInfo::entangling_power(op), sum / splits, power_bound(n)) << n;
    }
}

// Theorem 8 of Linowski et al.: 2(1 - (2/3)^n Σ_x Tr ρ²) over the subsets x of the
// inputs, where ρ is the Choi state on the subsystem's outputs and x.
TEST(V11340EntanglingPower, AgreesWithThePuritiesOfTheChoiState) {
    constexpr int kQubits = 4;
    std::mt19937_64 rng(kSeed + 6);
    const Operator op = to_operator(haar(1 << kQubits, rng));
    const Statevector state = QuantumInfo::choi_state(op);
    for (const std::vector<int>& subsystem :
         {std::vector<int>{2}, std::vector<int>{0, 3}, std::vector<int>{3, 1, 0}}) {
        double sum = 0.0;
        for (unsigned x = 0; x < 1U << kQubits; ++x) {
            std::vector<int> qubits = subsystem;
            for (int q = 0; q < kQubits; ++q)
                if (x >> q & 1U) qubits.push_back(kQubits + q);
            for (const double s : QuantumInfo::schmidt_decomposition(state, qubits).s)
                sum += s * s * s * s;
        }
        const double want = 2.0 * (1.0 - std::pow(2.0 / 3.0, kQubits) * sum);
        EXPECT_NEAR(QuantumInfo::entangling_power(op, subsystem), want,
                    16.0 * power_bound(kQubits))
            << ::testing::PrintToString(subsystem);
    }
}

TEST(V11340EntanglingPower, OneSplitTellsWhereTheGateActs) {
    QuantumCircuit qc(3);
    qc.cx(0, 1);
    const Operator op = Operator::from_circuit(qc);
    EXPECT_NEAR(QuantumInfo::entangling_power(op, {2}), 0.0, power_bound(3));
    EXPECT_NEAR(QuantumInfo::entangling_power(op, {1, 0}), 0.0, power_bound(3));
    for (const std::vector<int>& side : {std::vector<int>{0}, std::vector<int>{1}})
        EXPECT_NEAR(QuantumInfo::entangling_power(op, side), 4.0 / 9.0, power_bound(3));
}

TEST(V11340EntanglingPower, LocalGatesAndAPhaseChangeNothing) {
    std::mt19937_64 rng(kSeed + 7);
    const Matrix u = haar(8, rng);
    const Matrix before = tensor(haar(2, rng), tensor(haar(2, rng), haar(2, rng)));
    const Matrix after = tensor(haar(2, rng), tensor(haar(2, rng), haar(2, rng)));
    Matrix turned = mul(after, mul(u, before));
    for (Cx& z : turned) z = unit(Real(0.7)) * z;
    for (const std::vector<int>& subsystem : every_subsystem(3))
        EXPECT_NEAR(QuantumInfo::entangling_power(to_operator(turned), subsystem),
                    QuantumInfo::entangling_power(to_operator(u), subsystem),
                    2.0 * power_bound(3));
}

// The output of a Haar gate is a uniformly random state, whose mean purity is
// (d_A + d_B) / (d_A·d_B + 1).
TEST(V11340EntanglingPower, TheMeanOverHaarGatesIsThatOfRandomStates) {
    constexpr int kGates = 400;
    double sum = 0.0, squares = 0.0;
    for (int i = 0; i < kGates; ++i) {
        const double e = QuantumInfo::entangling_power(
            QuantumInfo::random_unitary(3, kSeed + static_cast<std::uint64_t>(i)));
        sum += e;
        squares += e * e;
    }
    const double mean = sum / kGates;
    const double error = std::sqrt((squares / kGates - mean * mean) / kGates);
    // Every split of three qubits is 2 by 4.
    EXPECT_NEAR(mean, 2.0 * (1.0 - 6.0 / 9.0), 5.0 * error);
}

TEST(V11340EntanglingPower, RefusesWhatItCannotMeasure) {
    constexpr const char* kName = "QuantumInfo::entangling_power";
    const auto call = [](const Operator& op, const EntanglingPowerOptions& options = {}) {
        return [=] { (void)QuantumInfo::entangling_power(op, options); };
    };
    const auto split = [](const Operator& op, std::vector<int> subsystem) {
        return [=] { (void)QuantumInfo::entangling_power(op, subsystem); };
    };
    EXPECT_EQ(refused_by(call(to_operator(kX))), kName);
    const Operator wide = QuantumInfo::random_local_unitary(7, kSeed);
    EXPECT_EQ(refused_by(call(wide)), kName);
    EXPECT_EQ(refused_by(split(wide, {0})), kName);
    EXPECT_NEAR(QuantumInfo::entangling_power(wide, {0, 5}, {{}, QubitLimit::Lift}), 0.0,
                power_bound(7));
    EXPECT_EQ(refused_by(call(Operator({}, 9), {{}, QubitLimit::Lift})), kName);
    EXPECT_EQ(refused_by(split(cx_gate(), {})), kName);
    EXPECT_EQ(refused_by(split(cx_gate(), {0, 1})), kName);
    EXPECT_THROW(split(cx_gate(), {2})(), OutOfRange);

    Operator bad = cx_gate();
    bad.data[2].real = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(refused_by(call(bad, {{Validation::Ignore}})), kName);
    Operator huge = cx_gate();
    for (Complex128& z : huge.data) z.real *= 1e200;
    EXPECT_EQ(refused_by(call(huge)), kName);
    EXPECT_THROW(call(huge, {{Validation::Ignore}})(), RuntimeFailure);
    Operator doubled = cx_gate();
    for (Complex128& z : doubled.data) z.real *= 2.0;
    const Quiet quiet;
    EXPECT_NEAR(QuantumInfo::entangling_power(
                    doubled, {{Validation::Throw, DEFAULT_PHYSICAL_ATOL, Repair::Attempt}}),
                4.0 / 9.0, power_bound(2));
}
