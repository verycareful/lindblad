// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - every statevector gate function against a product taken from the
// gate's definition, on every qubit and every ordered pair and triple, and the
// same bits on every team.
//
// The matrices are built here with std::complex. Bit j of a row or column index
// is the state of the j-th qubit handed to the gate, as in apply_unitary.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/sv_dense.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/gates.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/validation.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::ScopedParallelGrain;
using detail::ScopedThreadCap;
using v11321::same_bits;
using v11321::teams;

namespace {

using C = std::complex<double>;
constexpr C kI{0.0, 1.0};
constexpr const char* kContext = "V11321SvKernels";

// The widest register every operand order is tried on. Eight qubits hold every
// path of a one- or two-qubit gate: a run shorter than a cache line, runs of
// whole lines, and the long runs a diagonal gate sweeps as one loop.
constexpr int kWidest = 8;

// =============================================================================
// Matrix - a gate on k qubits, 2^k by 2^k, row-major
// =============================================================================
struct Matrix {
    std::size_t n;
    std::vector<C> m;

    explicit Matrix(std::size_t size) : n(size), m(size * size) {}
    Matrix(std::size_t size, std::vector<C> entries) : n(size), m(std::move(entries)) {}

    C& operator()(std::size_t r, std::size_t c) { return m[r * n + c]; }
    C operator()(std::size_t r, std::size_t c) const { return m[r * n + c]; }
};

Matrix identity(std::size_t n) {
    Matrix out(n);
    for (std::size_t i = 0; i < n; ++i) out(i, i) = 1.0;
    return out;
}

const Matrix kX(2, {0.0, 1.0, 1.0, 0.0});
const Matrix kY(2, {0.0, -kI, kI, 0.0});
const Matrix kZ(2, {1.0, 0.0, 0.0, -1.0});

// The operator doing `first` on the first qubit and `second` on the second.
Matrix both(const Matrix& first, const Matrix& second) {
    Matrix out(4);
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 4; ++c) out(r, c) = first(r & 1, c & 1) * second(r >> 1, c >> 1);
    return out;
}

// exp(-i θ/2 P) for a P that squares to the identity.
Matrix rotation(const Matrix& p, double theta) {
    Matrix out = identity(p.n);
    for (std::size_t r = 0; r < p.n; ++r)
        for (std::size_t c = 0; c < p.n; ++c)
            out(r, c) = std::cos(theta / 2) * out(r, c) - kI * std::sin(theta / 2) * p(r, c);
    return out;
}

Matrix phase(double lambda) { return Matrix(2, {1.0, 0.0, 0.0, std::polar(1.0, lambda)}); }

Matrix u(double theta, double phi, double lambda, double gamma = 0.0) {
    const C global = std::polar(1.0, gamma);
    return Matrix(2, {global * std::cos(theta / 2), -global * std::polar(std::sin(theta / 2), lambda),
                      global * std::polar(std::sin(theta / 2), phi),
                      global * std::polar(std::cos(theta / 2), phi + lambda)});
}

// `g` on the last qubits where the first `controls` all read 1.
Matrix controlled(int controls, const Matrix& g) {
    const std::size_t on = (std::size_t{1} << controls) - 1;
    Matrix out = identity(g.n << controls);
    for (std::size_t r = 0; r < g.n; ++r)
        for (std::size_t c = 0; c < g.n; ++c) out(r << controls | on, c << controls | on) = g(r, c);
    return out;
}

// |x⟩ -> |to[x]⟩.
Matrix permutation(const std::vector<int>& to) {
    Matrix out(to.size());
    for (std::size_t x = 0; x < to.size(); ++x) out(static_cast<std::size_t>(to[x]), x) = 1.0;
    return out;
}

const Matrix kSwap = permutation({0, 2, 1, 3});

Matrix iswap() {
    Matrix out = kSwap;
    out(1, 2) = kI;
    out(2, 1) = kI;
    return out;
}

// The documented matrix is written for |q1 q2⟩, the first argument its high bit.
Matrix ecr() {
    const Matrix documented(4, {0.0, 0.0, 1.0, kI, 0.0, 0.0, kI, 1.0,
                                1.0, -kI, 0.0, 0.0, -kI, 1.0, 0.0, 0.0});
    const auto flip = [](std::size_t x) { return (x & 1) << 1 | x >> 1; };
    Matrix out(4);
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 4; ++c) out(r, c) = INV_SQRT2 * documented(flip(r), flip(c));
    return out;
}

// |c1 c2 t⟩: |101⟩ -> -|101⟩, |110⟩ -> i|111⟩, |111⟩ -> -i|110⟩.
Matrix rccx() {
    constexpr std::size_t c1 = 1, c2 = 2, t = 4;
    Matrix out = identity(8);
    out(c1 | t, c1 | t) = -1.0;
    out(c1 | c2, c1 | c2) = 0.0;
    out(c1 | c2 | t, c1 | c2 | t) = 0.0;
    out(c1 | c2 | t, c1 | c2) = kI;
    out(c1 | c2, c1 | c2 | t) = -kI;
    return out;
}

// =============================================================================
// The gates
// =============================================================================

struct Gate {
    std::string name;
    int qubits;
    Matrix matrix;
    std::function<void(Statevector&, const std::vector<int>&)> apply;
};

const std::vector<Gate>& named_gates() {
    using Q = const std::vector<int>&;
    using S = Statevector&;
    // In no quadrant boundary and unlike each other, so a sign or a swapped
    // argument shows.
    constexpr double a = 0.7, b = -1.9, c = 2.6, g = 0.4;
    static const std::vector<Gate> gates{
        {"x", 1, kX, [](S s, Q q) { gates::apply_x(s, q[0]); }},
        {"y", 1, kY, [](S s, Q q) { gates::apply_y(s, q[0]); }},
        {"z", 1, kZ, [](S s, Q q) { gates::apply_z(s, q[0]); }},
        {"h", 1, Matrix(2, {INV_SQRT2, INV_SQRT2, INV_SQRT2, -INV_SQRT2}),
         [](S s, Q q) { gates::apply_h(s, q[0]); }},
        {"s", 1, phase(PI / 2), [](S s, Q q) { gates::apply_s(s, q[0]); }},
        {"sdg", 1, phase(-PI / 2), [](S s, Q q) { gates::apply_sdg(s, q[0]); }},
        {"t", 1, phase(PI / 4), [](S s, Q q) { gates::apply_t(s, q[0]); }},
        {"tdg", 1, phase(-PI / 4), [](S s, Q q) { gates::apply_tdg(s, q[0]); }},
        {"sx", 1, Matrix(2, {C(0.5, 0.5), C(0.5, -0.5), C(0.5, -0.5), C(0.5, 0.5)}),
         [](S s, Q q) { gates::apply_sx(s, q[0]); }},
        {"sxdg", 1, Matrix(2, {C(0.5, -0.5), C(0.5, 0.5), C(0.5, 0.5), C(0.5, -0.5)}),
         [](S s, Q q) { gates::apply_sxdg(s, q[0]); }},
        {"rx", 1, rotation(kX, a), [](S s, Q q) { gates::apply_rx(s, q[0], a); }},
        {"ry", 1, rotation(kY, a), [](S s, Q q) { gates::apply_ry(s, q[0], a); }},
        {"rz", 1, rotation(kZ, a), [](S s, Q q) { gates::apply_rz(s, q[0], a); }},
        {"p", 1, phase(b), [](S s, Q q) { gates::apply_p(s, q[0], b); }},
        {"u", 1, u(a, b, c), [](S s, Q q) { gates::apply_u(s, q[0], a, b, c); }},
        {"u1", 1, phase(c), [](S s, Q q) { gates::apply_u1(s, q[0], c); }},
        {"u2", 1, u(PI / 2, b, c), [](S s, Q q) { gates::apply_u2(s, q[0], b, c); }},
        {"u3", 1, u(c, a, b), [](S s, Q q) { gates::apply_u3(s, q[0], c, a, b); }},

        {"cx", 2, controlled(1, kX), [](S s, Q q) { gates::apply_cx(s, q[0], q[1]); }},
        {"cy", 2, controlled(1, kY), [](S s, Q q) { gates::apply_cy(s, q[0], q[1]); }},
        {"cz", 2, controlled(1, kZ), [](S s, Q q) { gates::apply_cz(s, q[0], q[1]); }},
        {"ch", 2, controlled(1, Matrix(2, {INV_SQRT2, INV_SQRT2, INV_SQRT2, -INV_SQRT2})),
         [](S s, Q q) { gates::apply_ch(s, q[0], q[1]); }},
        {"swap", 2, kSwap, [](S s, Q q) { gates::apply_swap(s, q[0], q[1]); }},
        {"iswap", 2, iswap(), [](S s, Q q) { gates::apply_iswap(s, q[0], q[1]); }},
        {"crx", 2, controlled(1, rotation(kX, a)),
         [](S s, Q q) { gates::apply_crx(s, q[0], q[1], a); }},
        {"cry", 2, controlled(1, rotation(kY, a)),
         [](S s, Q q) { gates::apply_cry(s, q[0], q[1], a); }},
        {"crz", 2, controlled(1, rotation(kZ, a)),
         [](S s, Q q) { gates::apply_crz(s, q[0], q[1], a); }},
        {"cp", 2, controlled(1, phase(b)), [](S s, Q q) { gates::apply_cp(s, q[0], q[1], b); }},
        {"cu", 2, controlled(1, u(a, b, c, g)),
         [](S s, Q q) { gates::apply_cu(s, q[0], q[1], a, b, c, g); }},
        {"ecr", 2, ecr(), [](S s, Q q) { gates::apply_ecr(s, q[0], q[1]); }},
        {"rzx", 2, rotation(both(kZ, kX), a), [](S s, Q q) { gates::apply_rzx(s, q[0], q[1], a); }},
        {"rxx", 2, rotation(both(kX, kX), a), [](S s, Q q) { gates::apply_rxx(s, q[0], q[1], a); }},
        {"ryy", 2, rotation(both(kY, kY), a), [](S s, Q q) { gates::apply_ryy(s, q[0], q[1], a); }},
        {"rzz", 2, rotation(both(kZ, kZ), a), [](S s, Q q) { gates::apply_rzz(s, q[0], q[1], a); }},

        {"ccx", 3, controlled(2, kX), [](S s, Q q) { gates::apply_ccx(s, q[0], q[1], q[2]); }},
        {"ccz", 3, controlled(2, kZ), [](S s, Q q) { gates::apply_ccz(s, q[0], q[1], q[2]); }},
        {"cswap", 3, controlled(1, kSwap), [](S s, Q q) { gates::apply_cswap(s, q[0], q[1], q[2]); }},
        {"rccx", 3, rccx(), [](S s, Q q) { gates::apply_rccx(s, q[0], q[1], q[2]); }},
    };
    return gates;
}

// =============================================================================
// States and the product
// =============================================================================

// Every amplitude its own value; no gate's formula needs the norm to be one.
Statevector random_state(int n, std::mt19937_64& rng) {
    std::normal_distribution<double> part;
    Statevector s(n);
    for (std::size_t i = 0; i < s.dim; ++i) {
        s.real_parts[i] = part(rng);
        s.imag_parts[i] = part(rng);
    }
    return s;
}

// `got` is `g` on `qubits` of `before`. Each new amplitude is a sum of g.n
// products, so its rounding error is at most about g.n + 2 units in the last
// place of the sum of their magnitudes; the matrix entries, computed once by
// each side, add a few more.
void expect_product(const Statevector& got, const Statevector& before, const Matrix& g,
                    const std::vector<int>& qubits) {
    constexpr double kEntries = 4.0;
    const double unit = kEntries * static_cast<double>(g.n + 2) * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < before.dim; ++i) {
        std::size_t row = 0;
        std::size_t base = i;
        for (std::size_t j = 0; j < qubits.size(); ++j) {
            row |= ((i >> qubits[j]) & 1) << j;
            base &= ~(std::size_t{1} << qubits[j]);
        }
        C want = 0.0;
        double magnitude = 0.0;
        for (std::size_t column = 0; column < g.n; ++column) {
            std::size_t from = base;
            for (std::size_t j = 0; j < qubits.size(); ++j)
                from |= ((column >> j) & 1) << qubits[j];
            const C term = g(row, column) * C(before.real_parts[from], before.imag_parts[from]);
            want += term;
            magnitude += std::abs(term);
        }
        const double error = std::abs(C(got.real_parts[i], got.imag_parts[i]) - want);
        ASSERT_LE(error, unit * magnitude) << "amplitude " << i;
    }
}

std::string list(const std::vector<int>& qubits) {
    std::string out;
    for (const int q : qubits) out += " " + std::to_string(q);
    return out;
}

// Calls f with every ordered choice of k of n qubits.
void for_each_operand(int n, int k, const std::function<void(const std::vector<int>&)>& f) {
    std::vector<int> chosen;
    const std::function<void()> extend = [&] {
        if (static_cast<int>(chosen.size()) == k) {
            f(chosen);
            return;
        }
        for (int q = 0; q < n; ++q) {
            if (std::find(chosen.begin(), chosen.end(), q) != chosen.end()) continue;
            chosen.push_back(q);
            extend();
            chosen.pop_back();
        }
    };
    extend();
}

std::vector<int> scattered(int n, int k, std::mt19937_64& rng) {
    std::vector<int> qubits(static_cast<std::size_t>(n));
    std::iota(qubits.begin(), qubits.end(), 0);
    std::shuffle(qubits.begin(), qubits.end(), rng);
    qubits.resize(static_cast<std::size_t>(k));
    return qubits;
}

// Any matrix will do for the product, so the unitarity check is waived.
Matrix random_matrix(int k, bool diagonal, std::mt19937_64& rng) {
    std::normal_distribution<double> part;
    Matrix out(std::size_t{1} << k);
    for (std::size_t r = 0; r < out.n; ++r)
        for (std::size_t c = 0; c < out.n; ++c)
            if (!diagonal || r == c) out(r, c) = C(part(rng), part(rng));
    return out;
}

void apply_matrix(Statevector& s, const std::vector<int>& targets, const Matrix& g) {
    std::vector<Complex128> entries;
    for (const C& e : g.m) entries.push_back(Complex128(e.real(), e.imag()));
    ValidationOptions waived;
    waived.policy = Validation::Ignore;
    gates::apply_unitary(s, targets, entries, waived);
}

// The gate on one thread, then on every team with a grain of one amplitude.
void expect_same_on_every_team(const Statevector& before,
                               const std::function<void(Statevector&)>& apply) {
    const ScopedParallelGrain grain(1);
    Statevector serial = before.clone();
    {
        const ScopedThreadCap one(1, kContext);
        apply(serial);
    }
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        Statevector got = before.clone();
        apply(got);
        ASSERT_TRUE(same_bits(got, serial)) << team << " threads";
    }
}

}  // namespace

// =============================================================================
// Named gates
// =============================================================================

TEST(V11321SvKernels, EveryGateIsItsMatrixOnEveryOperandOrder) {
    std::mt19937_64 rng(0x5EED);
    for (int n = 1; n <= kWidest; ++n) {
        const Statevector before = random_state(n, rng);
        for (const Gate& gate : named_gates()) {
            if (gate.qubits > n) continue;
            for_each_operand(n, gate.qubits, [&](const std::vector<int>& q) {
                if (HasFatalFailure()) return;
                SCOPED_TRACE(gate.name + " on" + list(q) + " of " + std::to_string(n));
                Statevector got = before.clone();
                gate.apply(got, q);
                expect_product(got, before, gate.matrix, q);
            });
            if (HasFatalFailure()) return;
        }
    }
}

TEST(V11321SvKernels, EveryGateHasTheSameBitsOnEveryTeam) {
    std::mt19937_64 rng(0x7EA3);
    const Statevector before = random_state(kWidest, rng);
    for (const Gate& gate : named_gates()) {
        for_each_operand(kWidest, gate.qubits, [&](const std::vector<int>& q) {
            // Every third qubit is enough for three operands: a lane bit and
            // line bits either side of each other, in every order.
            if (gate.qubits == 3 && std::any_of(q.begin(), q.end(), [](int x) { return x % 3 != 1; }))
                return;
            if (HasFatalFailure()) return;
            SCOPED_TRACE(gate.name + " on" + list(q));
            expect_same_on_every_team(before, [&](Statevector& s) { gate.apply(s, q); });
        });
        if (HasFatalFailure()) return;
    }
}

// A register of fewer than eight groups takes a path of its own, a loop over
// the groups that the compiler is free to vectorise in part.
TEST(V11321SvKernels, ARegisterOfAFewGroupsHasTheSameBitsOnEveryTeam) {
    constexpr int kFewGroupsUpTo = 4;
    std::mt19937_64 rng(0x142);
    for (int n = 1; n <= kFewGroupsUpTo; ++n)
        for (int repeat = 0; repeat < 8; ++repeat) {
            const Statevector before = random_state(n, rng);
            for (const Gate& gate : named_gates()) {
                if (gate.qubits > n) continue;
                for_each_operand(n, gate.qubits, [&](const std::vector<int>& q) {
                    if (HasFatalFailure()) return;
                    SCOPED_TRACE(gate.name + " on" + list(q) + " of " + std::to_string(n));
                    expect_same_on_every_team(before, [&](Statevector& s) { gate.apply(s, q); });
                });
                if (HasFatalFailure()) return;
            }
        }
}

// =============================================================================
// Structured gates of any width
// =============================================================================

TEST(V11321SvKernels, ManyControlsAndPermutationsAreTheirMatrix) {
    std::mt19937_64 rng(0xC0);
    constexpr double kAngle = 1.3;
    for (int n = 1; n <= kWidest; ++n) {
        const Statevector before = random_state(n, rng);
        for (int k = 1; k <= std::min(n, 6); ++k) {
            for (int repeat = 0; repeat < 8; ++repeat) {
                const std::vector<int> q = scattered(n, k, rng);
                SCOPED_TRACE("operands" + list(q) + " of " + std::to_string(n));

                const std::vector<int> controls(q.begin(), q.end() - 1);
                const auto mcx = [&](Statevector& s) { gates::apply_mcx(s, controls, q.back()); };
                Statevector got = before.clone();
                mcx(got);
                expect_product(got, before, controlled(k - 1, kX), q);
                expect_same_on_every_team(before, mcx);

                const auto mcp = [&](Statevector& s) { gates::apply_mcp(s, q, kAngle); };
                got = before.clone();
                mcp(got);
                expect_product(got, before, controlled(k - 1, phase(kAngle)), q);
                expect_same_on_every_team(before, mcp);

                std::vector<int> to(std::size_t{1} << k);
                std::iota(to.begin(), to.end(), 0);
                std::shuffle(to.begin(), to.end(), rng);
                const auto permute = [&](Statevector& s) { gates::apply_permutation(s, q, to); };
                got = before.clone();
                permute(got);
                expect_product(got, before, permutation(to), q);
                expect_same_on_every_team(before, permute);
                if (HasFatalFailure()) return;
            }
        }
    }
}

// The amplitudes a multi-controlled phase does not select hold values that a
// product by one or a sum with zero would not hand back as they were.
TEST(V11321SvKernels, AManyControlledPhaseLeavesTheOtherAmplitudesTheirBits) {
    using Limits = std::numeric_limits<double>;
    const std::vector<double> odd{-0.0, Limits::denorm_min(), Limits::quiet_NaN(),
                                  -Limits::infinity(), -Limits::denorm_min()};
    constexpr double kAngle = 1.3;
    std::mt19937_64 rng(0x0DD);
    const ScopedParallelGrain grain(1);
    for (int n = 1; n <= kWidest; ++n)
        for (int k = 1; k <= std::min(n, 6); ++k)
            for (int repeat = 0; repeat < 8; ++repeat) {
                const std::vector<int> q = scattered(n, k, rng);
                SCOPED_TRACE("operands" + list(q) + " of " + std::to_string(n));
                std::size_t mask = 0;
                for (const int x : q) mask |= std::size_t{1} << x;
                Statevector before = random_state(n, rng);
                for (std::size_t i = 0; i < before.dim; ++i) {
                    if ((i & mask) == mask) continue;
                    before.real_parts[i] = odd[i % odd.size()];
                    before.imag_parts[i] = odd[(i / odd.size() + i) % odd.size()];
                }
                for (const int team : teams()) {
                    const ScopedThreadCap cap(team, kContext);
                    Statevector got = before.clone();
                    gates::apply_mcp(got, q, kAngle);
                    for (std::size_t i = 0; i < got.dim; ++i) {
                        const bool kept =
                            std::memcmp(&got.real_parts[i], &before.real_parts[i], sizeof(double)) == 0 &&
                            std::memcmp(&got.imag_parts[i], &before.imag_parts[i], sizeof(double)) == 0;
                        ASSERT_EQ(kept, (i & mask) != mask) << "amplitude " << i << ", " << team << " threads";
                    }
                }
            }
}

// =============================================================================
// Matrices
// =============================================================================

// The widths reach from a state that is one group to one whose highest qubits
// lie more than 4 KiB apart, which a diagonal matrix sweeps in passes of its own.
TEST(V11321SvKernels, AnyMatrixIsAppliedToTargetsInAnyOrder) {
    std::mt19937_64 rng(0xD15C);
    for (int k = 1; k <= detail::kDenseMaxQubits + 1; ++k) {
        for (const int n : {k, k + 2, k + 3, k + 4, 11, 12}) {
            const Statevector before = random_state(n, rng);
            for (const bool diagonal : {false, true}) {
                for (int repeat = 0; repeat < 12; ++repeat) {
                    const std::vector<int> q = scattered(n, k, rng);
                    SCOPED_TRACE((diagonal ? "diagonal on" : "dense on") + list(q) + " of " +
                                 std::to_string(n));
                    const Matrix g = random_matrix(k, diagonal, rng);
                    Statevector got = before.clone();
                    apply_matrix(got, q, g);
                    expect_product(got, before, g, q);
                    if (repeat < 4)
                        expect_same_on_every_team(before,
                                                  [&](Statevector& s) { apply_matrix(s, q, g); });
                    if (HasFatalFailure()) return;
                }
            }
        }
    }
}

// One more target than the vectorised product takes, under the default
// unitarity check.
TEST(V11321SvKernels, ASevenTargetUnitaryIsItsGatesOneByOne) {
    const std::vector<int> targets{9, 0, 4, 11, 2, 7, 5};
    ASSERT_GT(static_cast<int>(targets.size()), detail::kDenseMaxQubits);
    constexpr int kQubits = 12;
    std::mt19937_64 rng(0x7);
    Statevector by_matrix = random_state(kQubits, rng);
    by_matrix.normalize();
    Statevector by_gates = by_matrix.clone();

    const std::size_t d = std::size_t{1} << targets.size();
    std::vector<Complex128> hadamards;
    for (std::size_t r = 0; r < d; ++r)
        for (std::size_t c = 0; c < d; ++c)
            hadamards.push_back(Complex128(
                (std::popcount(r & c) % 2 != 0 ? -1.0 : 1.0) / std::sqrt(static_cast<double>(d)), 0.0));
    gates::apply_unitary(by_matrix, targets, hadamards);
    for (const int q : targets) gates::apply_h(by_gates, q);

    // d + 2 roundings in the product and three in each of the gates, on
    // amplitudes that no partial sum takes above √d.
    const double tolerance = static_cast<double>(d + 2 + 3 * targets.size()) *
                             std::sqrt(static_cast<double>(d)) * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < by_gates.dim; ++i) {
        ASSERT_NEAR(by_matrix.real_parts[i], by_gates.real_parts[i], tolerance) << i;
        ASSERT_NEAR(by_matrix.imag_parts[i], by_gates.imag_parts[i], tolerance) << i;
    }
}
