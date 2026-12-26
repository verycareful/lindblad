// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.0 - the KAK decomposition, the Weyl coordinates and the Makhlin
// invariants of a two-qubit gate.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace lindblad;

namespace {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::uint64_t kSeed = 0x5EED1330ULL;
// What the header states: for a coordinate, and for a rebuilt entry.
constexpr double kCoordinateBound = 1024.0 * kEps;
constexpr double kRebuildBound = 256.0 * kEps;

// The gates are built and the results checked in long double, so that what is
// measured is the rounding of the library and not that of the test.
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
Real size(Cx a) { return std::sqrt(a.re * a.re + a.im * a.im); }
Cx unit(Real t) { return {std::cos(t), std::sin(t)}; }

using Matrix = std::vector<Cx>;  // n x n, row-major

int side(const Matrix& m) { return m.size() == 4 ? 2 : 4; }

Matrix mul(const Matrix& x, const Matrix& y) {
    const int n = side(x);
    Matrix out(x.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k)
                out[i * n + j] = out[i * n + j] + x[i * n + k] * y[k * n + j];
    return out;
}

// high on qubit 1, low on qubit 0
Matrix kron(const Matrix& high, const Matrix& low) {
    Matrix out(16);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            out[i * 4 + j] = high[(i / 2) * 2 + j / 2] * low[(i % 2) * 2 + j % 2];
    return out;
}

const Matrix kI = {{1}, {0}, {0}, {1}};
const Matrix kX = {{0}, {1}, {1}, {0}};
const Matrix kY = {{0}, {0, -1}, {0, 1}, {0}};
const Matrix kZ = {{1}, {0}, {0}, {-1}};

// exp(-i(kx·XX + ky·YY + kz·ZZ)), as the product of its three commuting factors.
Matrix interaction(const std::array<double, 3>& k) {
    const Matrix paulis[] = {kX, kY, kZ};
    Matrix out = kron(kI, kI);
    for (int p = 0; p < 3; ++p) {
        Matrix factor = kron(paulis[p], paulis[p]);
        const Real c = std::cos(static_cast<Real>(k[p]));
        const Real s = std::sin(static_cast<Real>(k[p]));
        for (Cx& z : factor) z = Cx{0, -s} * z;
        for (int i = 0; i < 4; ++i) factor[i * 5] = factor[i * 5] + Cx{c, 0};
        out = mul(out, factor);
    }
    return out;
}

double next_unit(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * (kEps / 2.0);
}

// Haar, by Gram-Schmidt run twice on Gaussian columns.
Matrix haar(int n, std::mt19937_64& rng) {
    Matrix m(static_cast<std::size_t>(n) * n);
    for (Cx& z : m) {
        const Real r = std::sqrt(-2.0 * std::log(1.0 - next_unit(rng)));
        const Cx direction = unit(TWO_PI * next_unit(rng));
        z = {r * direction.re, r * direction.im};
    }
    for (int j = 0; j < n; ++j) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int p = 0; p < j; ++p) {
                Cx dot;
                for (int i = 0; i < n; ++i) dot = dot + conj(m[i * n + p]) * m[i * n + j];
                for (int i = 0; i < n; ++i)
                    m[i * n + j] = m[i * n + j] - dot * m[i * n + p];
            }
        }
        Real norm = 0;
        for (int i = 0; i < n; ++i) {
            const Real s = size(m[i * n + j]);
            norm += s * s;
        }
        for (int i = 0; i < n; ++i) {
            m[i * n + j].re /= std::sqrt(norm);
            m[i * n + j].im /= std::sqrt(norm);
        }
    }
    return m;
}

Matrix random_local(std::mt19937_64& rng) {
    const Matrix high = haar(2, rng);
    return kron(high, haar(2, rng));
}

Operator to_operator(const Matrix& m) {
    std::vector<Complex128> data;
    for (const Cx& z : m)
        data.emplace_back(static_cast<double>(z.re), static_cast<double>(z.im));
    return Operator(std::move(data), side(m) == 2 ? 1 : 2);
}

template <typename Entries>
Matrix to_matrix(const Entries& data) {
    Matrix m;
    for (const Complex128& z : data) m.push_back({z.real, z.imag});
    return m;
}

Matrix rebuild(const KakDecomposition& d) {
    Matrix out = mul(kron(to_matrix(d.V1), to_matrix(d.V0)),
                     mul(interaction({d.k.kx, d.k.ky, d.k.kz}),
                         kron(to_matrix(d.W1), to_matrix(d.W0))));
    for (Cx& z : out) z = unit(d.phase) * z;
    return out;
}

double worst_difference(const Matrix& x, const Matrix& y) {
    Real worst = 0;
    for (std::size_t i = 0; i < x.size(); ++i) worst = std::max(worst, size(x[i] - y[i]));
    return static_cast<double>(worst);
}

// max |M†M - I|
double deviation(const Matrix& m) {
    const int n = side(m);
    Real worst = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            Cx sum{i == j ? Real(-1) : Real(0), 0};
            for (int k = 0; k < n; ++k) sum = sum + conj(m[k * n + i]) * m[k * n + j];
            worst = std::max(worst, size(sum));
        }
    }
    return static_cast<double>(worst);
}

std::string show(const std::array<double, 3>& k) {
    return ::testing::PrintToString(k);
}

// The promises that hold for every result, whatever the gate.
void expect_sound(const Operator& op, const KakDecomposition& d, double boundary_atol,
                  double bound, const std::string& what) {
    EXPECT_LE(worst_difference(rebuild(d), to_matrix(op.data)), bound) << what;
    for (const auto* factor : {&d.W0, &d.W1, &d.V0, &d.V1})
        EXPECT_LE(deviation(to_matrix(*factor)), 64.0 * kEps) << what;
    EXPECT_LE(d.k.kx, PI_4 + boundary_atol) << what;
    EXPECT_GE(d.k.kx, d.k.ky) << what;
    EXPECT_GE(d.k.ky, std::abs(d.k.kz)) << what;
    EXPECT_LE(std::abs(d.phase), PI) << what;
    if (d.k.kx >= PI_4 - boundary_atol) {
        EXPECT_GE(d.k.kz, 0.0) << what;
    }
}

void expect_coordinates(const WeylCoordinates& got, const std::array<double, 3>& want,
                        double bound, const std::string& what) {
    EXPECT_NEAR(got.kx, want[0], bound) << what;
    EXPECT_NEAR(got.ky, want[1], bound) << what;
    EXPECT_NEAR(got.kz, want[2], bound) << what;
}

template <typename Build>
Operator from_gates(Build build, int n_qubits = 2) {
    QuantumCircuit qc(n_qubits);
    build(qc);
    return Operator::from_circuit(qc);
}

// √SWAP, or its inverse.
Operator sqrt_swap(bool inverse) {
    const double s = inverse ? -0.5 : 0.5;
    std::vector<Complex128> m(16);
    m[0] = m[15] = Complex128(1.0, 0.0);
    m[5] = m[10] = Complex128(0.5, s);
    m[6] = m[9] = Complex128(0.5, -s);
    return Operator(m, 2);
}

struct Named {
    std::string name;
    Operator op;
    std::array<double, 3> k;
    Complex128 g1;
    double g2;
};

std::vector<Named> known_gates() {
    return {
        {"identity", from_gates([](auto&) {}), {0.0, 0.0, 0.0}, {1.0, 0.0}, 3.0},
        {"CX(0, 1)", from_gates([](auto& q) { q.cx(0, 1); }), {PI_4, 0.0, 0.0}, {0.0, 0.0}, 1.0},
        {"CX(1, 0)", from_gates([](auto& q) { q.cx(1, 0); }), {PI_4, 0.0, 0.0}, {0.0, 0.0}, 1.0},
        {"CZ", from_gates([](auto& q) { q.cz(0, 1); }), {PI_4, 0.0, 0.0}, {0.0, 0.0}, 1.0},
        {"iSWAP", from_gates([](auto& q) { q.iswap(0, 1); }), {PI_4, PI_4, 0.0}, {0.0, 0.0}, -1.0},
        {"SWAP", from_gates([](auto& q) { q.swap(0, 1); }), {PI_4, PI_4, PI_4}, {-1.0, 0.0}, -3.0},
        {"sqrt(SWAP)", sqrt_swap(false), {PI_4 / 2, PI_4 / 2, PI_4 / 2}, {0.0, -0.25}, 0.0},
        {"sqrt(SWAP) inverse", sqrt_swap(true), {PI_4 / 2, PI_4 / 2, -PI_4 / 2}, {0.0, 0.25}, 0.0},
    };
}

// The chamber is the tetrahedron on these four points. A point of the face,
// edge or vertex spanned by a subset is their mean by unequal weights.
constexpr std::array<std::array<double, 3>, 4> kVertices = {{
    {0.0, 0.0, 0.0}, {PI_4, 0.0, 0.0}, {PI_4, PI_4, PI_4}, {PI_4, PI_4, -PI_4}}};
constexpr std::array<double, 4> kWeights = {5.0, 4.0, 3.0, 2.0};

std::array<double, 3> chamber_point(int subset) {
    std::array<double, 3> sum{};
    double total = 0.0;
    for (int v = 0; v < 4; ++v) {
        if (!((subset >> v) & 1)) continue;
        total += kWeights[v];
        for (int i = 0; i < 3; ++i) sum[i] += kWeights[v] * kVertices[v][i];
    }
    for (double& x : sum) x /= total;
    return sum;
}
constexpr int kInterior = 0b1111;

// `delta` = the size of the change to each entry, relative to 1
Matrix perturbed(Matrix m, double delta, std::mt19937_64& rng) {
    for (Cx& z : m) {
        z.re += delta * (2.0 * next_unit(rng) - 1.0);
        z.im += delta * (2.0 * next_unit(rng) - 1.0);
    }
    return m;
}

// Drops every warning while it lives.
struct Quiet {
    Quiet() { set_warning_handler([](const std::string&) {}); }
    ~Quiet() { set_warning_handler({}); }
};

template <typename Call>
std::string refusal(Call call) {
    try {
        call();
    } catch (const InvalidArgument& e) {
        return e.what();
    } catch (const std::exception& e) {
        return std::string("another type: ") + e.what();
    }
    return "accepted";
}

}  // namespace

// =============================================================================
// KAK decomposition and Weyl coordinates
// =============================================================================

TEST(V11330WeylCoordinates, KnownGates) {
    for (const Named& g : known_gates()) {
        const KakDecomposition d = QuantumInfo::kak_decomposition(g.op);
        expect_sound(g.op, d, DEFAULT_PHYSICAL_ATOL, kRebuildBound, g.name);
        expect_coordinates(d.k, g.k, kCoordinateBound, g.name);
    }
}

// RXX(2a)·RYY(2b)·RZZ(2c) is the point (a, b, c), its sign included.
TEST(V11330WeylCoordinates, RotationGatesTakeTwiceTheCoordinate) {
    constexpr double a = 0.5, b = 0.3, c = 0.1;
    const Operator op = from_gates([](auto& q) {
        q.rxx(2 * a, 0, 1);
        q.ryy(2 * b, 0, 1);
        q.rzz(2 * c, 0, 1);
    });
    expect_coordinates(QuantumInfo::weyl_coordinates(op), {a, b, c}, kCoordinateBound, "");
}

TEST(V11330Kak, RandomGatesAreRebuiltWithTheirPhase) {
    std::mt19937_64 rng(kSeed);
    for (int trial = 0; trial < 2000; ++trial) {
        const Operator op = to_operator(haar(4, rng));
        expect_sound(op, QuantumInfo::kak_decomposition(op), DEFAULT_PHYSICAL_ATOL,
                     kRebuildBound, "trial " + std::to_string(trial));
        if (HasFailure()) return;
    }
}

// Each vertex, edge and face of the chamber, and points at 1e-13 to 1e-8 from
// it towards the interior, with random local gates on both sides.
TEST(V11330Kak, EveryPartOfTheChamberAndItsSurroundings) {
    std::mt19937_64 rng(kSeed);
    const auto interior = chamber_point(kInterior);
    for (int subset = 1; subset <= kInterior; ++subset) {
        for (const double step : {0.0, 1e-13, 1e-12, 1e-11, 1e-10, 1e-9, 1e-8}) {
            auto k = chamber_point(subset);
            for (int i = 0; i < 3; ++i) k[i] += step * (interior[i] - k[i]);
            auto want = k;
            if (k[0] >= PI_4 - DEFAULT_PHYSICAL_ATOL && k[2] < 0.0)
                want = {PI_2 - k[0], k[1], -k[2]};
            for (int trial = 0; trial < 10; ++trial) {
                const std::string what = "point " + show(k) + ", step " +
                                         ::testing::PrintToString(step) + ", trial " +
                                         std::to_string(trial);
                const Matrix before = random_local(rng), after = random_local(rng);
                const Operator op = to_operator(mul(after, mul(interaction(k), before)));
                const KakDecomposition d = QuantumInfo::kak_decomposition(op);
                expect_sound(op, d, DEFAULT_PHYSICAL_ATOL, kRebuildBound, what);
                expect_coordinates(d.k, want, kCoordinateBound, what);
                if (HasFailure()) return;
            }
        }
    }
}

TEST(V11330WeylCoordinates, BoundaryHasOneRepresentative) {
    std::mt19937_64 rng(kSeed);
    const auto kz_of = [&rng](double distance, double kz, const KakOptions& options) {
        const Matrix before = random_local(rng), after = random_local(rng);
        const Matrix gate = mul(after, mul(interaction({PI_4 - distance, 0.3, kz}), before));
        return QuantumInfo::weyl_coordinates(to_operator(gate), options).kz;
    };
    KakOptions wide;
    wide.boundary_atol = 1e-5;
    for (int trial = 0; trial < 50; ++trial) {
        for (const double distance : {0.0, 1e-13}) {
            EXPECT_NEAR(kz_of(distance, 0.1, {}), 0.1, kCoordinateBound) << distance;
            EXPECT_NEAR(kz_of(distance, -0.1, {}), 0.1, kCoordinateBound) << distance;
        }
        EXPECT_NEAR(kz_of(1e-6, 0.1, {}), 0.1, kCoordinateBound);
        EXPECT_NEAR(kz_of(1e-6, -0.1, {}), -0.1, kCoordinateBound);
        EXPECT_NEAR(kz_of(1e-6, 0.1, wide), 0.1, kCoordinateBound);
        EXPECT_NEAR(kz_of(1e-6, -0.1, wide), 0.1, kCoordinateBound);
        // kz = 0 comes back with either sign of its rounding, and kx on either side
        // of π/4, as far from it as it started.
        const double distance = 6e-6;
        const Matrix before = random_local(rng), after = random_local(rng);
        const Matrix gate = mul(after, mul(interaction({PI_4 - distance, 0.3, 0.0}), before));
        const auto k = QuantumInfo::weyl_coordinates(to_operator(gate), wide);
        EXPECT_GE(k.kz, 0.0);
        EXPECT_NEAR(k.kz, 0.0, kCoordinateBound);
        EXPECT_NEAR(std::abs(k.kx - PI_4), distance, kCoordinateBound);
        if (HasFailure()) return;
    }
}

// The conversion to exp((i/2)(c1·XX + c2·YY + c3·ZZ)) with π - c2 >= c1 >= c2 >= c3
// >= 0, the chamber of Zhang et al., as the documentation gives it.
TEST(V11330WeylCoordinates, ConvertToTheChamberOfZhangEtAl) {
    std::mt19937_64 rng(kSeed + 90);
    for (int i = 0; i < 2000; ++i) {
        std::array<double, 3> u = {next_unit(rng), next_unit(rng), next_unit(rng)};
        std::sort(u.begin(), u.end(), std::greater<>());
        const double sign = i % 2 ? 1.0 : -1.0;
        const std::array<double, 3> k = {PI_4 * u[0], PI_4 * u[1], sign * PI_4 * u[2]};
        const std::array<double, 3> c =
            k[2] <= 0.0 ? std::array<double, 3>{2 * k[0], 2 * k[1], -2 * k[2]}
                        : std::array<double, 3>{PI - 2 * k[0], 2 * k[1], 2 * k[2]};
        EXPECT_GE(PI - c[1], c[0]);
        EXPECT_GE(c[0], c[1]);
        EXPECT_GE(c[1], c[2]);
        EXPECT_GE(c[2], 0.0);
        const Operator theirs = to_operator(interaction({-c[0] / 2, -c[1] / 2, -c[2] / 2}));
        expect_coordinates(QuantumInfo::weyl_coordinates(theirs), k, kCoordinateBound, show(k));
    }
}

TEST(V11330WeylCoordinates, LocalGatesAndAGlobalPhaseChangeNothing) {
    std::mt19937_64 rng(kSeed);
    for (int trial = 0; trial < 1000; ++trial) {
        const Matrix gate = haar(4, rng);
        const WeylCoordinates k = QuantumInfo::weyl_coordinates(to_operator(gate));
        // A gate this close to the boundary may cross it by rounding.
        if (k.kx > PI_4 - 1e-9) continue;
        const Matrix before = random_local(rng), after = random_local(rng);
        Matrix moved = mul(after, mul(gate, before));
        const Cx phase = unit(TWO_PI * next_unit(rng));
        for (Cx& z : moved) z = phase * z;
        expect_coordinates(QuantumInfo::weyl_coordinates(to_operator(moved)),
                           {k.kx, k.ky, k.kz}, kCoordinateBound,
                           "trial " + std::to_string(trial));
        if (HasFailure()) return;
    }
}

// The gate comes from a circuit, so the order is the library's and not this
// file's.
TEST(V11330Kak, FactorsNameTheirQubits) {
    const auto on = [](int qubit, double theta, double phi, double lambda) {
        return [=](auto& q) { q.u(theta, phi, lambda, qubit); };
    };
    const Operator both = from_gates([&](auto& q) {
        on(0, 0.4, 1.1, -0.7)(q);
        on(1, 2.0, 0.2, 0.9)(q);
    });
    const Matrix first = to_matrix(from_gates(on(0, 0.4, 1.1, -0.7), 1).data);
    const Matrix second = to_matrix(from_gates(on(0, 2.0, 0.2, 0.9), 1).data);

    const KakDecomposition d = QuantumInfo::kak_decomposition(both);
    expect_coordinates(d.k, {0.0, 0.0, 0.0}, kCoordinateBound, "");
    // |tr(A†B)| = 2 exactly when A and B are the same gate up to a phase.
    const auto overlap = [](const Matrix& a, const Matrix& b) {
        Cx sum;
        for (int i = 0; i < 4; ++i) sum = sum + conj(a[i]) * b[i];
        return static_cast<double>(size(sum));
    };
    const Matrix on_0 = mul(to_matrix(d.V0), to_matrix(d.W0));
    const Matrix on_1 = mul(to_matrix(d.V1), to_matrix(d.W1));
    EXPECT_NEAR(overlap(first, on_0), 2.0, kRebuildBound);
    EXPECT_NEAR(overlap(second, on_1), 2.0, kRebuildBound);
    EXPECT_LT(overlap(first, second), 1.9) << "the two gates must differ";
}

// Entries off by almost the tolerance: accepted, and rebuilt to within what the
// header allows. The points include ones where two phases nearly coincide.
TEST(V11330Kak, AGateOffByTheToleranceIsDecomposed) {
    std::mt19937_64 rng(kSeed);
    for (const double atol : {DEFAULT_PHYSICAL_ATOL, 1e-8}) {
        KakOptions options;
        options.validation.atol = atol;
        options.boundary_atol = 10.0 * atol;
        double largest = 0.0;
        for (int subset = 1; subset <= kInterior; ++subset) {
            for (int trial = 0; trial < 50; ++trial) {
                const Matrix before = random_local(rng), after = random_local(rng);
                const Matrix gate = perturbed(
                    mul(after, mul(interaction(chamber_point(subset)), before)),
                    0.3 * atol, rng);
                const Operator op = to_operator(gate);
                const double off = deviation(to_matrix(op.data));
                if (off > 0.99 * atol) continue;
                largest = std::max(largest, off);
                const std::string what = "atol " + ::testing::PrintToString(atol) +
                                         ", subset " + std::to_string(subset) +
                                         ", trial " + std::to_string(trial);
                expect_sound(op, QuantumInfo::kak_decomposition(op, options),
                             options.boundary_atol, kRebuildBound + 8.0 * off, what);
                if (HasFailure()) return;
            }
        }
        EXPECT_GT(largest, 0.5 * atol) << "the sweep must reach the tolerance";
    }
}

TEST(V11330Kak, RepairAnalysesTheNearestUnitary) {
    const Quiet quiet;
    std::mt19937_64 rng(kSeed);
    const Matrix gate = haar(4, rng);
    Matrix scaled = gate;
    for (Cx& z : scaled) z = Cx{1.01L, 0} * z;
    const ValidationOptions repair{Validation::Throw, DEFAULT_PHYSICAL_ATOL, Repair::Attempt};
    const WeylCoordinates want = QuantumInfo::weyl_coordinates(to_operator(gate));
    expect_coordinates(QuantumInfo::weyl_coordinates(to_operator(scaled), {.validation = repair}),
                       {want.kx, want.ky, want.kz}, kCoordinateBound, "");
    const MakhlinInvariants a = QuantumInfo::makhlin_invariants(to_operator(gate));
    const MakhlinInvariants b = QuantumInfo::makhlin_invariants(to_operator(scaled), repair);
    EXPECT_NEAR(a.g1.real, b.g1.real, kRebuildBound);
    EXPECT_NEAR(a.g2, b.g2, 4.0 * kRebuildBound);
}

// =============================================================================
// Makhlin invariants
// =============================================================================

TEST(V11330Makhlin, KnownGates) {
    for (const Named& g : known_gates()) {
        const MakhlinInvariants m = QuantumInfo::makhlin_invariants(g.op);
        EXPECT_NEAR(m.g1.real, g.g1.real, kRebuildBound) << g.name;
        EXPECT_NEAR(m.g1.imag, g.g1.imag, kRebuildBound) << g.name;
        EXPECT_NEAR(m.g2, g.g2, kRebuildBound) << g.name;
    }
}

// The closed form in the coordinates. The two sides share no algorithm: one
// reads the matrix and the other its decomposition.
TEST(V11330Makhlin, AgreeWithTheCoordinates) {
    std::mt19937_64 rng(kSeed);
    const auto check = [](const Operator& op, const std::string& what) {
        const WeylCoordinates k = QuantumInfo::weyl_coordinates(op);
        const MakhlinInvariants m = QuantumInfo::makhlin_invariants(op);
        double cos_sq = 1.0, sin_sq = 1.0, cos_double = 1.0, sin_double = 1.0;
        for (const double x : {k.kx, k.ky, k.kz}) {
            cos_sq *= std::cos(2 * x) * std::cos(2 * x);
            sin_sq *= std::sin(2 * x) * std::sin(2 * x);
            cos_double *= std::cos(4 * x);
            sin_double *= std::sin(4 * x);
        }
        EXPECT_NEAR(m.g1.real, cos_sq - sin_sq, kCoordinateBound) << what;
        EXPECT_NEAR(m.g1.imag, -sin_double / 4, kCoordinateBound) << what;
        EXPECT_NEAR(m.g2, 4 * cos_sq - 4 * sin_sq - cos_double, 8 * kCoordinateBound) << what;
    };
    for (int trial = 0; trial < 1000; ++trial) {
        check(to_operator(haar(4, rng)), "Haar trial " + std::to_string(trial));
        if (HasFailure()) return;
    }
    for (int subset = 1; subset <= kInterior; ++subset) {
        const Matrix before = random_local(rng), after = random_local(rng);
        check(to_operator(mul(after, mul(interaction(chamber_point(subset)), before))),
              "subset " + std::to_string(subset));
    }
}

// =============================================================================
// Refusals
// =============================================================================

TEST(V11330GateAnalysis, RefusesWhatIsNotATwoQubitUnitary) {
    const Quiet quiet;
    const Operator good = from_gates([](auto& q) { q.cx(0, 1); });
    const auto expect_refused = [](const Operator& op, const ValidationOptions& v,
                                   const std::string& why) {
        const std::string messages[] = {
            refusal([&] { (void)QuantumInfo::kak_decomposition(op, {.validation = v}); }),
            refusal([&] { (void)QuantumInfo::weyl_coordinates(op, {.validation = v}); }),
            refusal([&] { (void)QuantumInfo::makhlin_invariants(op, v); })};
        const char* names[] = {"QuantumInfo::kak_decomposition", "QuantumInfo::weyl_coordinates",
                               "QuantumInfo::makhlin_invariants"};
        for (int i = 0; i < 3; ++i) {
            EXPECT_NE(messages[i].find(why), std::string::npos) << messages[i];
            EXPECT_EQ(messages[i].find(names[i]), 0u) << messages[i];
        }
    };

    const ValidationOptions ignore{Validation::Ignore};
    expect_refused(from_gates([](auto& q) { q.h(0); }, 1), ignore, "2 qubits, got 1");
    expect_refused(Operator(std::vector<Complex128>(64), 3), ignore, "2 qubits, got 3");
    expect_refused(Operator(std::vector<Complex128>(15), 2), ignore, "operator");
    expect_refused(Operator(), ignore, "2 qubits, got 0");
    for (const double bad : {kNaN, kInf}) {
        for (std::size_t at = 0; at < 16; ++at) {
            Operator real = good, imag = good;
            real.data[at].real = bad;
            imag.data[at].imag = bad;
            expect_refused(real, ignore, "is not finite");
            expect_refused(imag, ignore, "is not finite");
        }
    }

    Operator off = good;
    off.data[0].real += 1e-9;
    expect_refused(off, {}, "not unitary");
    EXPECT_NO_THROW((void)QuantumInfo::kak_decomposition(off, {.validation = ignore}));
}

// What a policy lets through can still have no answer. That is a throw, never
// a result.
TEST(V11330GateAnalysis, AMatrixWithoutAnAnswerThrowsUnderIgnore) {
    const ValidationOptions ignore{Validation::Ignore};
    const Operator zero(std::vector<Complex128>(16), 2);
    EXPECT_THROW((void)QuantumInfo::kak_decomposition(zero, {.validation = ignore}), RuntimeFailure);
    EXPECT_THROW((void)QuantumInfo::makhlin_invariants(zero, ignore), RuntimeFailure);

    Operator far = from_gates([](auto& q) { q.cx(0, 1); });
    far.data[0].real = 1.5;
    EXPECT_THROW((void)QuantumInfo::kak_decomposition(far, {.validation = ignore}), RuntimeFailure);

    Operator huge = from_gates([](auto& q) { q.cx(0, 1); });
    for (Complex128& z : huge.data) z = z * 1e200;
    EXPECT_THROW((void)QuantumInfo::kak_decomposition(huge, {.validation = ignore}), RuntimeFailure);
    EXPECT_THROW((void)QuantumInfo::makhlin_invariants(huge, ignore), RuntimeFailure);

    // Large enough that |det U|² overflows, and nothing else does.
    Operator large = from_gates([](auto& q) { q.cx(0, 1); });
    for (Complex128& z : large.data) z = z * 1e45;
    EXPECT_THROW((void)QuantumInfo::makhlin_invariants(large, ignore), RuntimeFailure);
}

TEST(V11330GateAnalysis, RefusesABoundaryToleranceThatIsNotOne) {
    const Operator op = from_gates([](auto& q) { q.cx(0, 1); });
    for (const double bad : {-1e-15, kNaN, kInf, -kInf}) {
        const std::string message =
            refusal([&] { (void)QuantumInfo::weyl_coordinates(op, {.boundary_atol = bad}); });
        EXPECT_NE(message.find("boundary_atol"), std::string::npos) << message;
    }
    EXPECT_NO_THROW((void)QuantumInfo::weyl_coordinates(op, {.boundary_atol = 0.0}));
}
