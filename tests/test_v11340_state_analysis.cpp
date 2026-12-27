// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the Schmidt decomposition of a pure state.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/state_analysis.hpp"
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

constexpr std::uint64_t kSeed = 0x57A71340ULL;

// The first column of a Haar unitary.
Vector random_state(int n_qubits, std::mt19937_64& rng) {
    const int dim = 1 << n_qubits;
    const Matrix u = haar(dim, rng);
    Vector out;
    for (int i = 0; i < dim; ++i) out.push_back(u[i * dim]);
    return out;
}

Vector ghz(int n_qubits) {
    Vector out(std::size_t{1} << n_qubits);
    out.front() = out.back() = {std::sqrt(Real(0.5)), 0};
    return out;
}

Vector w_state() {
    Vector out(8);
    out[1] = out[2] = out[4] = {std::sqrt(Real(1) / 3), 0};
    return out;
}

Vector rebuild(const StateSchmidt& d, const std::vector<int>& subsystem, std::size_t dim) {
    Vector out(dim);
    for (std::size_t k = 0; k < d.s.size(); ++k)
        for (std::size_t i = 0; i < dim; ++i) {
            const Complex128 a = d.a[k].amplitude(gathered(i, subsystem));
            const Complex128 b = d.b[k].amplitude(gathered(i, d.rest));
            out[i] = out[i] + Cx{d.s[k], 0} * (Cx{a.real, a.imag} * Cx{b.real, b.imag});
        }
    return out;
}

double side_bound(int n_qubits, std::size_t a_qubits) {
    const std::size_t wider = std::max(a_qubits, n_qubits - a_qubits);
    return 64.0 * std::ldexp(1.0, static_cast<int>(wider)) * kEps;
}

void expect_orthonormal(const std::vector<Statevector>& states, double bound,
                        const std::string& what) {
    for (std::size_t j = 0; j < states.size(); ++j) {
        const Vector x = to_vector(states[j]);
        for (std::size_t k = 0; k < states.size(); ++k) {
            const Vector y = to_vector(states[k]);
            Cx sum{j == k ? Real(-1) : Real(0), 0};
            for (std::size_t i = 0; i < x.size(); ++i) sum = sum + conj(x[i]) * y[i];
            EXPECT_LE(size(sum), bound) << what << ", states " << j << " and " << k;
        }
    }
}

void expect_coefficients(const std::vector<double>& got, const std::vector<double>& want,
                         double bound) {
    ASSERT_EQ(got.size(), want.size());
    for (std::size_t k = 0; k < got.size(); ++k) EXPECT_NEAR(got[k], want[k], bound) << k;
}

}  // namespace

// Every split of 2 to 5 qubits, with the subsystem ascending and descending.
TEST(V11340StateSchmidt, TheTermsRebuildTheState) {
    std::mt19937_64 rng(kSeed);
    for (int n = 2; n <= 5; ++n) {
        const Statevector sv = to_state(random_state(n, rng));
        const Vector rounded = to_vector(sv);
        for (const std::vector<int>& subsystem : every_subsystem(n)) {
            const std::string what = "n = " + std::to_string(n) + ", subsystem " +
                                     ::testing::PrintToString(subsystem);
            const StateSchmidt d = QuantumInfo::schmidt_decomposition(sv, subsystem);
            const double bound = side_bound(n, subsystem.size());
            const std::size_t fewer =
                std::min<std::size_t>(subsystem.size(), n - subsystem.size());
            ASSERT_EQ(d.s.size(), std::size_t{1} << fewer) << what;
            ASSERT_EQ(d.a.size(), d.s.size()) << what;
            ASSERT_EQ(d.b.size(), d.s.size()) << what;
            EXPECT_TRUE(d.verified) << what;
            EXPECT_TRUE(std::is_sorted(d.s.rbegin(), d.s.rend())) << what;
            EXPECT_TRUE(std::is_sorted(d.rest.begin(), d.rest.end())) << what;
            EXPECT_LE(distance_of(rebuild(d, subsystem, sv.dim), rounded), bound) << what;
            expect_orthonormal(d.a, bound, what);
            expect_orthonormal(d.b, bound, what);

            double entropy = 0.0;
            for (const double s : d.s)
                if (s > 0.0) entropy -= s * s * std::log2(s * s);
            EXPECT_NEAR(entropy, QuantumInfo::entanglement_entropy(sv, subsystem), 1e-9) << what;
        }
    }
}

// Coefficients from 1 down to 1e-14 of the largest, planted between random bases of
// qubits {3, 0} and {1, 2, 4}.
TEST(V11340StateSchmidt, PlantedCoefficientsComeBack) {
    std::mt19937_64 rng(kSeed + 1);
    const std::vector<int> subsystem = {3, 0}, rest = {1, 2, 4};
    const Matrix a = haar(4, rng), b = haar(8, rng);
    const Real planted[] = {1, 1e-3L, 1e-8L, 1e-14L};
    Vector v(32);
    for (std::size_t i = 0; i < v.size(); ++i)
        for (int k = 0; k < 4; ++k)
            v[i] = v[i] + Cx{planted[k], 0} * (a[gathered(i, subsystem) * 4 + k] *
                                               b[gathered(i, rest) * 8 + k]);
    const Real norm = norm_of(v);
    for (Cx& z : v) z = Cx{1 / norm, 0} * z;

    const StateSchmidt d = QuantumInfo::schmidt_decomposition(to_state(v), subsystem);
    EXPECT_EQ(d.rest, rest);
    const double bound = side_bound(5, 2);
    ASSERT_EQ(d.s.size(), 4U);
    for (int k = 0; k < 4; ++k)
        EXPECT_NEAR(d.s[k], static_cast<double>(planted[k] / norm), bound) << k;
    // Column 0 of each basis, in the order the subsystem was given.
    Cx on_a, on_b;
    for (int i = 0; i < 4; ++i) on_a = on_a + conj(a[i * 4]) * to_vector(d.a[0])[i];
    for (int i = 0; i < 8; ++i) on_b = on_b + conj(b[i * 8]) * to_vector(d.b[0])[i];
    EXPECT_NEAR(static_cast<double>(size(on_a)), 1.0, bound);
    EXPECT_NEAR(static_cast<double>(size(on_b)), 1.0, bound);
}

TEST(V11340StateSchmidt, KnownStates) {
    const double bound = side_bound(3, 1);
    for (int q = 0; q < 3; ++q) {
        expect_coefficients(QuantumInfo::schmidt_decomposition(to_state(ghz(3)), {q}).s,
                            {INV_SQRT2, INV_SQRT2}, bound);
        expect_coefficients(QuantumInfo::schmidt_decomposition(to_state(w_state()), {q}).s,
                            {std::sqrt(2.0 / 3.0), std::sqrt(1.0 / 3.0)}, bound);
    }
    Vector basis(8);
    basis[6] = {1, 0};
    // |110⟩: qubit 0 is 0, qubits 1 and 2 are 1.
    const StateSchmidt d = QuantumInfo::schmidt_decomposition(to_state(basis), {2, 0});
    expect_coefficients(d.s, {1.0, 0.0}, bound);
    EXPECT_NEAR(d.a[0].probability(1), 1.0, bound);
    EXPECT_NEAR(d.b[0].probability(1), 1.0, bound);
}

TEST(V11340StateSchmidt, AStateThatIsNotNormalisedGoesByThePolicy) {
    Vector doubled = w_state();
    for (Cx& z : doubled) z = Cx{2, 0} * z;
    const Statevector sv = to_state(doubled);
    EXPECT_THROW(QuantumInfo::schmidt_decomposition(sv, {0}), InvalidArgument);
    const double bound = side_bound(3, 1);
    const double high = std::sqrt(2.0 / 3.0), low = std::sqrt(1.0 / 3.0);
    expect_coefficients(
        QuantumInfo::schmidt_decomposition(sv, {0}, {}, {Validation::Ignore}).s,
        {2.0 * high, 2.0 * low}, 2.0 * bound);
    const Quiet quiet;
    expect_coefficients(
        QuantumInfo::schmidt_decomposition(
            sv, {0}, {}, {Validation::Throw, DEFAULT_PHYSICAL_ATOL, Repair::Attempt})
            .s,
        {high, low}, bound);
    // The caller's state is left alone.
    EXPECT_LE(distance_of(to_vector(sv), doubled), 4.0 * kEps);
    // A zero state has no norm to divide out.
    EXPECT_THROW(QuantumInfo::schmidt_decomposition(
                     to_state(Vector(8)), {0}, {},
                     {Validation::Throw, DEFAULT_PHYSICAL_ATOL, Repair::Attempt}),
                 InvalidArgument);
}

TEST(V11340StateSchmidt, RefusesWhatIsNoSplit) {
    const auto call = [](const Vector& v, std::vector<int> subsystem) {
        return [v, subsystem] {
            (void)QuantumInfo::schmidt_decomposition(to_state(v), subsystem, {},
                                                     {Validation::Ignore});
        };
    };
    EXPECT_THROW(call(ghz(3), {})(), InvalidArgument);
    EXPECT_THROW(call(ghz(3), {0, 1, 2})(), InvalidArgument);
    EXPECT_THROW(call(ghz(3), {0, 0})(), InvalidArgument);
    EXPECT_THROW(call(ghz(3), {3})(), OutOfRange);
    EXPECT_THROW(call(ghz(3), {-1})(), OutOfRange);
    EXPECT_THROW(call(Vector{{1}, {0}}, {0})(), InvalidArgument);
    Vector bad = ghz(3);
    bad[5].im = std::numeric_limits<Real>::quiet_NaN();
    EXPECT_THROW(call(bad, {0})(), InvalidArgument);
}

TEST(V11340StateSchmidt, TheSvdSettingsArePassedOn) {
    const auto call = [](const SchmidtOptions& options) {
        const StateSchmidt d =
            QuantumInfo::schmidt_decomposition(to_state(ghz(3)), {1}, options);
        return d.method == options.svd_method && d.verified;
    };
    expect_settings_passed_on(call);
}
