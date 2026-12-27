// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - whether two states, or two gates, differ only by one-qubit gates.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/state_analysis.hpp"
#include "v11331_helpers.hpp"
#include "v11340_helpers.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace v11331;
using namespace v11340;

namespace {

constexpr std::uint64_t kSeed = 0x57A71344ULL;
constexpr const char* kName = "QuantumInfo::local_unitary_equivalence";

LuResult compare(const Vector& psi, const Vector& phi, const LuOptions& options = {}) {
    return QuantumInfo::local_unitary_equivalence(to_state(psi), to_state(phi), options);
}

std::string text(const LuResult& r) {
    return std::string(to_string(r.verdict)) + ", " + to_string(r.reason) + ": " + r.detail;
}

// Equivalent, by gates that are checked here.
void expect_equivalent(const LuResult& r, const Vector& psi, const Vector& phi, double atol,
                       const std::string& what) {
    EXPECT_EQ(r.verdict, LuVerdict::Equivalent) << what << ": " << text(r);
    if (r.verdict != LuVerdict::Equivalent) return;
    EXPECT_EQ(r.reason, LuReason::Rebuilt) << what;
    ASSERT_EQ(std::size_t{1} << r.locals.size(), psi.size()) << what;
    for (const auto& U : r.locals) {
        const Matrix m = to_matrix(U);
        EXPECT_LE(deviation(m), 16 * kEps) << what;
        const Cx det = m[0] * m[3] - m[1] * m[2];
        EXPECT_LE(size(det - Cx{1, 0}), 16 * kEps) << what;
    }
    const double distance = distance_of(psi, with_locals(phi, r.locals, r.phase));
    EXPECT_LE(r.error, atol) << what;
    EXPECT_NEAR(distance, r.error, 1e-14) << what;
}

void expect_no_gates(const LuResult& r, const std::string& what) {
    EXPECT_NE(r.verdict, LuVerdict::Equivalent) << what;
    EXPECT_TRUE(r.locals.empty()) << what;
}

Vector w_state(int n) {
    Vector out(std::size_t{1} << n);
    for (int q = 0; q < n; ++q) out[std::size_t{1} << q] = {1, 0};
    return normalised(out);
}

// Π CZ|+...+⟩ over the edges.
Vector graph_state(int n, const std::vector<std::pair<int, int>>& edges) {
    Vector out(std::size_t{1} << n);
    for (std::size_t x = 0; x < out.size(); ++x) {
        int sign = 0;
        for (const auto& [a, b] : edges) sign ^= static_cast<int>(x >> a & x >> b & 1U);
        out[x] = {sign ? Real(-1) : Real(1), 0};
    }
    return normalised(out);
}

Vector line_state(int n) {
    std::vector<std::pair<int, int>> edges;
    for (int q = 0; q + 1 < n; ++q) edges.emplace_back(q, q + 1);
    return graph_state(n, edges);
}

Vector product_state(int n, std::mt19937_64& rng) {
    Vector out(std::size_t{1} << n);
    out[0] = {1, 0};
    return rotated(out, rng);
}

Vector plus_noise(Vector v, double size, std::mt19937_64& rng) {
    const Vector noise = random_state(std::countr_zero(v.size()), rng);
    for (std::size_t i = 0; i < v.size(); ++i) v[i] = v[i] + Cx{size, 0} * noise[i];
    return normalised(v);
}

Vector conjugated(Vector v) {
    for (Cx& z : v) z = conj(z);
    return v;
}

Vector choi(const Operator& op) { return to_vector(QuantumInfo::choi_state(op)); }

// The logical state of the five-qubit code whose Bloch vector is (1, 1, 1)/√3. Every
// one-qubit gate that keeps the code turns the three logical axes into each other with an
// even number of signs, and the conjugate state has one.
Vector encoded_state() {
    const auto pauli = [](const Vector& v, const char* string) {
        Vector out = v;
        for (int q = 0; q < 5; ++q) {
            if (string[q] == 'X') out = on_qubit(out, kX, q);
            if (string[q] == 'Z') out = on_qubit(out, kZ, q);
        }
        return out;
    };
    Vector zero(32);
    zero[0] = {1, 0};
    for (const char* g : {"XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"}) {
        const Vector turned = pauli(zero, g);
        for (std::size_t i = 0; i < zero.size(); ++i) zero[i] = zero[i] + turned[i];
    }
    zero = normalised(zero);
    const Vector one = pauli(zero, "XXXXX");
    const Real cosine = 1 / std::sqrt(Real(3));
    const Cx a{std::sqrt((1 + cosine) / 2), 0};
    const Cx b = Cx{std::sqrt((1 - cosine) / 2), 0} * unit(PI_4);
    Vector out(32);
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = a * zero[i] + b * one[i];
    return out;
}

}  // namespace

TEST(V11340LuEquivalence, RotatedCopiesAreEquivalent) {
    std::mt19937_64 rng(kSeed);
    for (int n = 1; n <= 6; ++n) {
        const std::vector<std::pair<std::string, Vector>> states = {
            {"random", random_state(n, rng)}, {"GHZ", ghz(n)},
            {"W", w_state(n)},                {"cluster", line_state(n)},
            {"product", product_state(n, rng)}};
        for (const auto& [name, v] : states) {
            const std::string what = name + " on " + std::to_string(n);
            for (int k = 0; k < 3; ++k) {
                const Vector copy = rotated(v, rng);
                expect_equivalent(compare(v, copy), v, copy, DEFAULT_PHYSICAL_ATOL, what);
                expect_equivalent(compare(copy, v), copy, v, DEFAULT_PHYSICAL_ATOL, what);
            }
        }
    }
}

// Without the search, on states whose qubits all have axes.
TEST(V11340LuEquivalence, TheAxesDecideAlone) {
    std::mt19937_64 rng(kSeed + 1);
    LuOptions options;
    options.starts = 0;
    for (int n = 3; n <= 6; ++n)
        for (const Vector& v : {random_state(n, rng), ghz(n), w_state(n), line_state(n)}) {
            const Vector copy = rotated(v, rng);
            expect_equivalent(compare(v, copy, options), v, copy, options.atol,
                              "n = " + std::to_string(n));
        }
}

// No qubit of these has an axis, so only the search can find the gates.
TEST(V11340LuEquivalence, TheSearchFindsWhatHasNoAxis) {
    std::mt19937_64 rng(kSeed + 2);
    const std::vector<std::pair<std::string, Vector>> states = {
        {"Bell pair", ghz(2)},
        {"two Bell pairs", graph_state(4, {{0, 2}, {1, 3}})},
        {"every split maximally entangled",
         graph_state(6, {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}})},
        {"five-qubit code", encoded_state()},
    };
    for (const auto& [name, v] : states) {
        const Vector copy = rotated(v, rng);
        LuOptions options;
        expect_equivalent(compare(v, copy), v, copy, options.atol, name);
        options.starts = 0;
        const LuResult r = compare(v, copy, options);
        EXPECT_EQ(r.verdict, LuVerdict::Undecided) << name;
        EXPECT_EQ(r.reason, LuReason::FreeRotation) << name << ": " << text(r);
        EXPECT_TRUE(std::isinf(r.error)) << name;
        expect_no_gates(r, name);
    }
}

// Equal invariants and no axis, and yet not equivalent.
TEST(V11340LuEquivalence, AnInequivalentPairWithoutAxesIsUndecided) {
    std::mt19937_64 rng(kSeed + 3);
    const Vector v = encoded_state();
    const LuResult r = compare(v, rotated(conjugated(v), rng));
    EXPECT_EQ(r.verdict, LuVerdict::Undecided) << text(r);
    EXPECT_EQ(r.reason, LuReason::FreeRotation);
    EXPECT_GT(r.error, 0.1);
    EXPECT_LT(r.error, 2.0);
    expect_no_gates(r, "conjugate");
}

TEST(V11340LuEquivalence, DifferentInvariantsNameTheQubitAndTheNumbers) {
    std::mt19937_64 rng(kSeed + 4);
    // Qubit 1 is |0⟩, and qubits 0 and 2 are c|00⟩ + s|11⟩.
    const auto state = [](Real c, Real s) {
        Vector out(8);
        out[0] = {c, 0};
        out[5] = {s, 0};
        return out;
    };
    // Reduced states of qubits 0 and 2 with Bloch vectors of length 0.28 and 0.
    const LuResult r = compare(state(0.8L, 0.6L), rotated(normalised(state(1, 1)), rng));
    EXPECT_EQ(r.verdict, LuVerdict::Inequivalent) << text(r);
    EXPECT_EQ(r.reason, LuReason::InvariantDiffers);
    EXPECT_NE(r.detail.find("qubit 0 "), std::string::npos) << r.detail;
    EXPECT_NE(r.detail.find("0.078"), std::string::npos) << r.detail;  // 0.28²
    expect_no_gates(r, "different");

    for (int n = 2; n <= 6; ++n) {
        const LuResult other = compare(random_state(n, rng), random_state(n, rng));
        EXPECT_EQ(other.verdict, LuVerdict::Inequivalent) << text(other);
        EXPECT_EQ(other.reason, LuReason::InvariantDiffers);
    }
    // The same pairs of qubits entangled, or others: only the supports differ.
    const LuResult pairs = compare(graph_state(4, {{0, 1}, {2, 3}}),
                                   graph_state(4, {{0, 2}, {1, 3}}));
    EXPECT_EQ(pairs.verdict, LuVerdict::Inequivalent) << text(pairs);
}

// Every squared correlation of a state equals that of its conjugate.
TEST(V11340LuEquivalence, AGenericGateIsNotItsConjugate) {
    std::mt19937_64 rng(kSeed + 5);
    for (int k = 1; k <= 10; ++k) {
        const Vector v = choi(QuantumInfo::random_unitary(3, k));
        const LuResult r = compare(v, rotated(conjugated(v), rng));
        EXPECT_EQ(r.verdict, LuVerdict::Inequivalent) << k << ": " << text(r);
        EXPECT_EQ(r.reason, LuReason::CandidatesExhausted) << k;
        expect_no_gates(r, "conjugate");
        const Vector copy = rotated(v, rng);
        expect_equivalent(compare(v, copy), v, copy, DEFAULT_PHYSICAL_ATOL, "copy");
    }
    // A random state too, whose axes come from its reduced states.
    const Vector v = random_state(4, rng);
    EXPECT_EQ(compare(v, conjugated(v)).reason, LuReason::CandidatesExhausted);
}

// Gates with one axis on each qubit, whose phases are what differs.
TEST(V11340LuEquivalence, ControlledPhases) {
    std::mt19937_64 rng(kSeed + 6);
    const auto gate = [](double angle) {
        Matrix m(64);
        for (int i = 0; i < 8; ++i) m[i * 9] = {1, 0};
        m[63] = unit(angle);
        return choi(to_operator(m));
    };
    const std::vector<double> angles = {0.3, 1.0, 2.5, PI};
    for (const double x : angles)
        for (const double y : angles) {
            const std::string what = std::to_string(x) + " and " + std::to_string(y);
            const Vector psi = gate(x), phi = rotated(gate(y), rng);
            const LuResult r = compare(psi, phi);
            if (x == y)
                expect_equivalent(r, psi, phi, DEFAULT_PHYSICAL_ATOL, what);
            else
                EXPECT_EQ(r.verdict, LuVerdict::Inequivalent) << what << ": " << text(r);
        }
}

// cos t|0...0⟩ + sin t|1...1⟩ at two values of t are |t - t'| apart, to first order, and no
// closer under one-qubit gates. Many correlations change at once, the more the wider.
TEST(V11340LuEquivalence, AtolIsTheDistanceThatCounts) {
    std::mt19937_64 rng(kSeed + 7);
    const auto state = [](int n, Real t) {
        Vector out(std::size_t{1} << n);
        out.front() = {std::cos(t), 0};
        out.back() = {std::sin(t), 0};
        return out;
    };
    for (const int n : {2, 4, 6}) {
        for (const double d : {1e-3, 1e-6, 1e-9}) {
            const Vector psi = state(n, 0.2L), phi = rotated(state(n, 0.2L + d), rng);
            const std::string what =
                "n = " + std::to_string(n) + ", d = " + std::to_string(d * 1e9) + "e-9";
            LuOptions options;
            options.atol = 1.01 * d;
            expect_equivalent(compare(psi, phi, options), psi, phi, options.atol, what);
            options.atol = 0.99 * d;
            expect_no_gates(compare(psi, phi, options), what);
            options.atol = 0.01 * d;
            const LuResult far = compare(psi, phi, options);
            EXPECT_EQ(far.verdict, LuVerdict::Inequivalent) << what << ": " << text(far);
        }
    }
    for (int n = 3; n <= 6; ++n) {
        const Vector v = random_state(n, rng);
        const LuResult r = compare(v, rotated(plus_noise(v, 1e-6, rng), rng));
        EXPECT_EQ(r.verdict, LuVerdict::Inequivalent) << text(r);
    }
}

// Nearly symmetric states: an axis known only by a gap from 10⁻¹⁵ to 10⁻². A copy within
// atol may be Undecided. It is never Inequivalent.
TEST(V11340LuEquivalence, ASmallGapNeverMakesACopyInequivalent) {
    std::mt19937_64 rng(kSeed + 8);
    LuOptions options;
    options.starts = 2;
    const std::vector<Vector> symmetric = {ghz(4), w_state(4), line_state(5), ghz(2),
                                           encoded_state()};
    int decided = 0, total = 0;
    for (int exponent = -15; exponent <= -2; ++exponent)
        for (const Vector& v : symmetric)
            for (const double noise : {0.0, 5e-13}) {
                const std::string what = "gap 1e" + std::to_string(exponent) + ", noise " +
                                         std::to_string(noise > 0.0);
                const Vector psi = plus_noise(v, std::pow(10.0, exponent), rng);
                Vector phi = rotated(psi, rng);
                if (noise > 0.0) phi = plus_noise(phi, noise, rng);
                const LuResult r = compare(psi, phi, options);
                EXPECT_NE(r.verdict, LuVerdict::Inequivalent) << what << ": " << text(r);
                ++total;
                if (r.verdict != LuVerdict::Equivalent) continue;
                ++decided;
                expect_equivalent(r, psi, phi, options.atol, what);
            }
    EXPECT_GT(2 * decided, total);
}

// The error of an axis, 10⁻¹² over a gap of 10⁻⁶, keeps the gates read off the axes from
// reaching atol until they are polished.
TEST(V11340LuEquivalence, GatesFromPoorAxesArePolished) {
    std::mt19937_64 rng(kSeed + 10);
    LuOptions options;
    options.starts = 0;
    for (int k = 0; k < 5; ++k) {
        const Vector psi = plus_noise(ghz(4), 1e-6, rng);
        const Vector phi = plus_noise(rotated(psi, rng), 5e-13, rng);
        expect_equivalent(compare(psi, phi, options), psi, phi, options.atol, std::to_string(k));
    }
}

TEST(V11340LuEquivalence, TheSeedFixesTheResult) {
    std::mt19937_64 rng(kSeed + 9);
    const Vector v = encoded_state(), copy = rotated(v, rng);
    const LuResult first = compare(v, copy), again = compare(v, copy);
    ASSERT_EQ(first.locals.size(), 5U);
    LuOptions options;
    options.seed = 2;
    const LuResult other = compare(v, copy, options);
    ASSERT_EQ(other.locals.size(), 5U);
    bool same = true;
    for (std::size_t q = 0; q < 5; ++q)
        for (int k = 0; k < 4; ++k) {
            EXPECT_EQ(first.locals[q][k].real, again.locals[q][k].real);
            EXPECT_EQ(first.locals[q][k].imag, again.locals[q][k].imag);
            same = same && first.locals[q][k].real == other.locals[q][k].real;
        }
    EXPECT_FALSE(same);
}

TEST(V11340LuEquivalence, Refusals) {
    const auto refused = [](const Statevector& psi, const Statevector& phi,
                            const LuOptions& options = {}) {
        return refused_by([&] { QuantumInfo::local_unitary_equivalence(psi, phi, options); });
    };
    const Statevector sv = to_state(ghz(3));
    EXPECT_EQ(refused(sv, to_state(ghz(4))), kName);
    EXPECT_EQ(refused(to_state(ghz(9)), to_state(ghz(9))), kName);
    LuOptions lift;
    lift.qubit_limit = QubitLimit::Lift;
    EXPECT_EQ(refused(to_state(ghz(11)), to_state(ghz(11)), lift), kName);
    EXPECT_EQ(QuantumInfo::local_unitary_equivalence(to_state(ghz(9)), to_state(ghz(9)), lift)
                  .verdict,
              LuVerdict::Equivalent);
    for (const double atol : {-1e-9, std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity()}) {
        LuOptions options;
        options.atol = atol;
        EXPECT_EQ(refused(sv, sv, options), kName) << atol;
    }
    LuOptions negative;
    negative.starts = -1;
    EXPECT_EQ(refused(sv, sv, negative), kName);

    Statevector bad = to_state(ghz(3));
    bad.real_parts[3] = std::numeric_limits<double>::infinity();
    EXPECT_EQ(refused(bad, sv), kName);
    EXPECT_EQ(refused(sv, bad), kName);
    Vector twice = ghz(3);
    for (Cx& z : twice) z = Cx{2, 0} * z;
    EXPECT_EQ(refused(to_state(twice), sv), kName);
    EXPECT_EQ(refused(sv, to_state(twice)), kName);

    const Quiet quiet;
    LuOptions through;
    through.validation.policy = Validation::Ignore;
    const LuResult r =
        QuantumInfo::local_unitary_equivalence(to_state(twice), sv, through);
    EXPECT_EQ(r.verdict, LuVerdict::Inequivalent);
    EXPECT_NE(r.detail.find("norms"), std::string::npos) << r.detail;
    EXPECT_EQ(QuantumInfo::local_unitary_equivalence(to_state(twice), to_state(twice), through)
                  .verdict,
              LuVerdict::Equivalent);
    Vector huge = ghz(3);
    for (Cx& z : huge) z = Cx{1e100L, 0} * z;
    EXPECT_THROW(QuantumInfo::local_unitary_equivalence(to_state(huge), to_state(huge), through),
                 RuntimeFailure);
}

// =============================================================================
// Gates
// =============================================================================

namespace {

// high ⊗ low for factors of any size.
Matrix tensor_product(const Matrix& high, const Matrix& low) {
    const int a = side(high), b = side(low), n = a * b;
    Matrix out(high.size() * low.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            out[i * n + j] = high[i / b * a + j / b] * low[i % b * b + j % b];
    return out;
}

// The gate on every qubit, with that on qubit 0 in the lowest bit.
Matrix on_all(const std::vector<Matrix>& gates) {
    Matrix out = gates[0];
    for (std::size_t q = 1; q < gates.size(); ++q) out = tensor_product(gates[q], out);
    return out;
}

Matrix random_locals(int n, std::mt19937_64& rng) {
    std::vector<Matrix> gates;
    for (int q = 0; q < n; ++q) gates.push_back(haar(2, rng));
    return on_all(gates);
}

Matrix phase_times(double angle, Matrix m) {
    for (Cx& z : m) z = unit(angle) * z;
    return m;
}

// Equivalent, by gates that turn u2 into u1 here.
void expect_rebuilt(const GateLuResult& r, const Matrix& u1, const Matrix& u2,
                    const std::string& what) {
    ASSERT_EQ(r.verdict, LuVerdict::Equivalent) << what << ": " << r.detail;
    std::vector<Matrix> before, after;
    for (const auto& U : r.before) before.push_back(to_matrix(U));
    for (const auto& U : r.after) after.push_back(to_matrix(U));
    ASSERT_EQ(before.size(), after.size()) << what;
    const Matrix rebuilt = phase_times(r.phase, mul(on_all(after), mul(u2, on_all(before))));
    EXPECT_LE(worst_difference(rebuilt, u1), 1e-12) << what;
    Real squares = 0;
    for (std::size_t i = 0; i < u1.size(); ++i) {
        const Real d = size(rebuilt[i] - u1[i]);
        squares += d * d;
    }
    EXPECT_NEAR(static_cast<double>(std::sqrt(squares / side(u1))), r.error, 1e-14) << what;
}

GateLuResult compare_gates(const Matrix& u1, const Matrix& u2, const LuOptions& options = {}) {
    return QuantumInfo::locally_equivalent(to_operator(u1), to_operator(u2), options);
}

const Matrix kCx = {{1}, {0}, {0}, {0}, {0}, {0}, {0}, {1},
                    {0}, {0}, {1}, {0}, {0}, {1}, {0}, {0}};  // control qubit 0
const Matrix kCz = {{1}, {0}, {0}, {0}, {0}, {1}, {0}, {0},
                    {0}, {0}, {1}, {0}, {0}, {0}, {0}, {-1}};
const Matrix kSwap = {{1}, {0}, {0}, {0}, {0}, {0}, {1}, {0},
                      {0}, {1}, {0}, {0}, {0}, {0}, {0}, {1}};

}  // namespace

TEST(V11340LocallyEquivalent, TheGatesBeforeAndAfterRebuildTheFirst) {
    std::mt19937_64 rng(kSeed + 20);
    for (int n = 1; n <= 4; ++n) {
        for (int k = 0; k < 3; ++k) {
            const Matrix u2 = haar(1 << n, rng);
            const Matrix u1 =
                phase_times(1.3, mul(random_locals(n, rng), mul(u2, random_locals(n, rng))));
            expect_rebuilt(compare_gates(u1, u2), u1, u2, "n = " + std::to_string(n));
        }
    }
}

TEST(V11340LocallyEquivalent, NamedGates) {
    expect_rebuilt(compare_gates(kCx, kCz), kCx, kCz, "CX and CZ");
    expect_rebuilt(compare_gates(kSwap, kSwap), kSwap, kSwap, "SWAP");
    const GateLuResult r = compare_gates(kCx, kSwap);
    EXPECT_EQ(r.verdict, LuVerdict::Inequivalent) << r.detail;
    EXPECT_TRUE(r.before.empty());
    EXPECT_TRUE(r.after.empty());
    // CX on qubits 0 and 1 of three, and on 1 and 2: the qubits are not permuted.
    EXPECT_EQ(compare_gates(tensor_product(kI, kCx), tensor_product(kCx, kI)).verdict, LuVerdict::Inequivalent);
}

// The Weyl coordinates name the class of a two-qubit gate.
TEST(V11340LocallyEquivalent, AgreesWithTheWeylCoordinates) {
    std::mt19937_64 rng(kSeed + 21);
    const auto chamber = [&rng](int k) -> std::array<double, 3> {
        const double x = PI_4 * next_unit(rng);
        const double y = x * next_unit(rng), z = y * (2 * next_unit(rng) - 1);
        if (k % 4 == 1) return {x, x, z};
        if (k % 4 == 2) return {x, 0.0, 0.0};
        if (k % 4 == 3) return {x, y, -y};
        return {x, y, z};
    };
    for (int k = 0; k < 24; ++k) {
        const std::array<double, 3> a = chamber(k), b = chamber(k);
        const std::array<double, 3> mirrored = {a[0], a[1], -a[2]};
        const Matrix u = interaction(a);
        for (const auto& other : {a, b, mirrored}) {
            const Matrix v = mul(random_local(rng), mul(interaction(other), random_local(rng)));
            const WeylCoordinates p = QuantumInfo::weyl_coordinates(to_operator(u));
            const WeylCoordinates q = QuantumInfo::weyl_coordinates(to_operator(v));
            const bool same = std::abs(p.kx - q.kx) < 1e-12 && std::abs(p.ky - q.ky) < 1e-12 &&
                              std::abs(p.kz - q.kz) < 1e-12;
            const GateLuResult r = compare_gates(u, v);
            const std::string what = "pair " + std::to_string(k);
            if (same)
                expect_rebuilt(r, u, v, what);
            else
                EXPECT_EQ(r.verdict, LuVerdict::Inequivalent)
                    << what << ": " << to_string(r.reason) << ", " << r.detail;
        }
    }
}

TEST(V11340LocallyEquivalent, Refusals) {
    constexpr const char* kGateName = "QuantumInfo::locally_equivalent";
    const auto refused = [](const Operator& a, const Operator& b, const LuOptions& options = {}) {
        return refused_by([&] { QuantumInfo::locally_equivalent(a, b, options); });
    };
    const Operator cx = to_operator(kCx);
    EXPECT_EQ(refused(cx, to_operator(tensor_product(kI, kCx))), kGateName);
    EXPECT_EQ(refused(QuantumInfo::random_unitary(5, 1), QuantumInfo::random_unitary(5, 1)),
              kGateName);
    LuOptions options;
    options.starts = -1;
    EXPECT_EQ(refused(cx, cx, options), kGateName);
    options = {};
    options.atol = -1.0;
    EXPECT_EQ(refused(cx, cx, options), kGateName);
    Operator bad = cx;
    bad.data[1] = Complex128(std::numeric_limits<double>::quiet_NaN(), 0.0);
    EXPECT_EQ(refused(bad, cx), kGateName);
    EXPECT_EQ(refused(cx, bad), kGateName);
    Operator scaled = cx;
    for (Complex128& z : scaled.data) z = Complex128(2.0 * z.real, 0.0);
    EXPECT_EQ(refused(scaled, cx), kGateName);
    EXPECT_EQ(refused(cx, scaled), kGateName);
    const Quiet quiet;
    options = {};
    options.validation.repair = Repair::Attempt;
    EXPECT_EQ(QuantumInfo::locally_equivalent(cx, scaled, options).verdict,
              LuVerdict::Equivalent);
}
