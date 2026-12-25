// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - Pauli expectation values against a dense matrix, and the sums
// over a state with the same bits on every team.

#include <gtest/gtest.h>

#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/statevector.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::ScopedParallelGrain;
using detail::ScopedThreadCap;
using v11321::teams;

namespace {

using C = std::complex<double>;
constexpr const char* kContext = "V11321Expectation";

using Terms = std::vector<std::pair<std::string, Complex128>>;

Statevector random_state(int n, std::mt19937_64& rng) {
    std::normal_distribution<double> part;
    Statevector s(n);
    for (std::size_t i = 0; i < s.dim; ++i) {
        s.real_parts[i] = part(rng);
        s.imag_parts[i] = part(rng);
    }
    s.normalize();
    return s;
}

// ⟨r|P|c⟩ for one qubit.
C pauli_entry(char p, bool r, bool c) {
    switch (p) {
        case 'X': return r != c ? 1.0 : 0.0;
        case 'Y': return r == c ? C(0.0) : (r ? C(0.0, 1.0) : C(0.0, -1.0));
        case 'Z': return r != c ? 0.0 : (r ? -1.0 : 1.0);
        default: return r == c ? 1.0 : 0.0;
    }
}

// ⟨ψ|H|ψ⟩ with H written out entry by entry; character q of a string acts on
// qubit q.
C dense_expectation(const Terms& terms, const Statevector& s) {
    std::vector<C> h(s.dim * s.dim);
    for (const auto& [label, coeff] : terms) {
        for (std::size_t r = 0; r < s.dim; ++r) {
            for (std::size_t c = 0; c < s.dim; ++c) {
                C entry(coeff.real, coeff.imag);
                for (std::size_t q = 0; q < label.size() && entry != 0.0; ++q)
                    entry *= pauli_entry(label[q], ((r >> q) & 1) != 0, ((c >> q) & 1) != 0);
                h[r * s.dim + c] += entry;
            }
        }
    }
    C sum = 0.0;
    for (std::size_t r = 0; r < s.dim; ++r)
        for (std::size_t c = 0; c < s.dim; ++c)
            sum += std::conj(C(s.real_parts[r], s.imag_parts[r])) * h[r * s.dim + c] *
                   C(s.real_parts[c], s.imag_parts[c]);
    return sum;
}

double magnitude(const Terms& terms) {
    double sum = 0.0;
    for (const auto& [label, coeff] : terms) sum += std::hypot(coeff.real, coeff.imag);
    return sum;
}

// On a state of norm one a term is at most its coefficient, summed over the
// amplitudes on each side.
double tolerance(const Terms& terms, std::size_t dim) {
    return 4.0 * static_cast<double>(dim + terms.size()) * std::numeric_limits<double>::epsilon() *
           magnitude(terms);
}

// Strings of any letters. About half repeat the X mask of an earlier one with
// their other letters redrawn, so they are summed in one sweep with it. Every
// third term is written as two of complex coefficients that add up to a real one.
Terms random_terms(int n, int count, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> coefficient(-1.0, 1.0);
    Terms out;
    for (int t = 0; t < count; ++t) {
        std::string label(static_cast<std::size_t>(n), 'I');
        if (!out.empty() && rng() % 2 == 0) {
            label = out[rng() % out.size()].first;
            for (char& p : label) p = (p == 'X' || p == 'Y') ? "XY"[rng() % 2] : "IZ"[rng() % 2];
        } else {
            for (char& p : label) p = "IXYZ"[rng() % 4];
        }
        const double real = coefficient(rng);
        if (t % 3 == 0) {
            const double imag = coefficient(rng);
            const double share = coefficient(rng);
            out.push_back({label, Complex128(share, imag)});
            out.push_back({label, Complex128(real - share, -imag)});
        } else {
            out.push_back({label, Complex128(real, 0.0)});
        }
    }
    return out;
}

std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

std::vector<std::uint64_t> bits(const std::vector<double>& values) {
    std::vector<std::uint64_t> out;
    for (const double v : values) out.push_back(bits(v));
    return out;
}

}  // namespace

// =============================================================================
// Values
// =============================================================================

TEST(V11321Expectation, APauliSumIsItsDenseMatrix) {
    std::mt19937_64 rng(0xE1);
    for (int n = 1; n <= 6; ++n) {
        for (const int count : {1, 2, 7, 40}) {
            SCOPED_TRACE(testing::Message() << n << " qubits, " << count << " terms");
            const Terms terms = random_terms(n, count, rng);
            const SparsePauliOp op = SparsePauliOp::from_list(terms);
            std::vector<Statevector> states;
            for (int k = 0; k < 3; ++k) states.push_back(random_state(n, rng));
            const std::vector<double> batch =
                op.expectation_value_batch({&states[0], &states[1], &states[2]});
            ASSERT_EQ(batch.size(), states.size());
            for (std::size_t k = 0; k < states.size(); ++k) {
                const C want = dense_expectation(terms, states[k]);
                EXPECT_NEAR(op.expectation_value(states[k]), want.real(), tolerance(terms, states[k].dim));
                EXPECT_NEAR(batch[k], want.real(), tolerance(terms, states[k].dim));
            }
        }
    }
}

// The factor i of each Y, one string at a time so that no other term covers
// for a wrong one, alone in its sweep and sharing it.
TEST(V11321Expectation, EveryCountOfYHasItsPhase) {
    std::mt19937_64 rng(0xE2);
    const Statevector s = random_state(5, rng);
    for (int ys = 0; ys <= 4; ++ys) {
        for (const char rest : {'I', 'X', 'Z'}) {
            std::string label(5, rest);
            for (int q = 0; q < ys; ++q) label[static_cast<std::size_t>(4 - q)] = 'Y';
            SCOPED_TRACE(label);
            const Terms alone{{label, Complex128(0.75, 0.0)}};
            const double want = dense_expectation(alone, s).real();
            ASSERT_GT(std::abs(want), tolerance(alone, s.dim)) << "zero has no sign to check";
            EXPECT_NEAR(SparsePauliOp::from_list(alone).expectation_value(s), want, tolerance(alone, s.dim));

            std::string partner = label;
            for (char& p : partner) p = p == 'Y' ? 'X' : (p == 'X' ? 'Y' : (p == 'I' ? 'Z' : 'I'));
            const Terms sharing{{label, Complex128(0.75, 0.0)}, {partner, Complex128(-0.3, 0.0)}};
            EXPECT_NEAR(SparsePauliOp::from_list(sharing).expectation_value(s),
                        dense_expectation(sharing, s).real(), tolerance(sharing, s.dim));
        }
    }
}

// =============================================================================
// Teams
// =============================================================================

// 12 qubits make several segments of the fold and several tiles of a sweep.
TEST(V11321Expectation, SumsHaveTheSameBitsOnEveryTeam) {
    std::mt19937_64 rng(0xE3);
    constexpr int kQubits = 12;
    const SparsePauliOp shared = SparsePauliOp::from_list(random_terms(kQubits, 30, rng));
    const SparsePauliOp single = SparsePauliOp::from_list({{"XYZIXYZIXYZZ", Complex128(0.6, 0.0)}});

    // Batches below, at and above the threads any team below has.
    const std::size_t available = hw::available_threads();
    std::vector<Statevector> states;
    std::vector<const Statevector*> all;
    for (std::size_t k = 0; k < available + 3; ++k) states.push_back(random_state(kQubits, rng));
    for (const Statevector& s : states) all.push_back(&s);

    struct Sums {
        std::uint64_t norm_sq, inner_re, inner_im;
        std::vector<std::uint64_t> values;
        bool operator==(const Sums&) const = default;
    };
    const auto sums = [&] {
        const Complex128 inner = states[0].inner_product(states[1]);
        Sums out{bits(states[0].norm_sq()), bits(inner.real), bits(inner.imag), {}};
        for (const Statevector& s : states) {
            out.values.push_back(bits(shared.expectation_value(s)));
            out.values.push_back(bits(single.expectation_value(s)));
        }
        return out;
    };

    const ScopedParallelGrain grain(1);
    Sums serial;
    {
        const ScopedThreadCap one(1, kContext);
        serial = sums();
    }
    for (const int team : teams()) {
        SCOPED_TRACE(testing::Message() << team << " threads");
        const ScopedThreadCap cap(team, kContext);
        EXPECT_TRUE(sums() == serial);
        const std::size_t threads = static_cast<std::size_t>(team);
        for (const std::size_t size : {std::size_t{1}, threads - 1, threads, threads + 3}) {
            SCOPED_TRACE(testing::Message() << "a batch of " << size);
            const std::vector<const Statevector*> batch(all.begin(),
                                                        all.begin() + static_cast<std::ptrdiff_t>(size));
            const auto got_shared = bits(shared.expectation_value_batch(batch));
            const auto got_single = bits(single.expectation_value_batch(batch));
            ASSERT_EQ(got_shared.size(), size);
            for (std::size_t k = 0; k < size; ++k) {
                EXPECT_EQ(got_shared[k], serial.values[2 * k]) << "state " << k;
                EXPECT_EQ(got_single[k], serial.values[2 * k + 1]) << "state " << k;
            }
        }
    }
}

TEST(V11321Expectation, TheSumsAreTheirDefinition) {
    std::mt19937_64 rng(0xE4);
    for (const int n : {1, 4, 11}) {
        const Statevector a = random_state(n, rng);
        const Statevector b = random_state(n, rng);
        long double norm_sq = 0.0L, re = 0.0L, im = 0.0L;
        for (std::size_t i = 0; i < a.dim; ++i) {
            const long double ar = a.real_parts[i], ai = a.imag_parts[i];
            const long double br = b.real_parts[i], bi = b.imag_parts[i];
            norm_sq += ar * ar + ai * ai;
            re += ar * br + ai * bi;
            im += ar * bi - ai * br;
        }
        const double tolerance = 2.0 * static_cast<double>(a.dim + 2) * std::numeric_limits<double>::epsilon();
        EXPECT_NEAR(a.norm_sq(), static_cast<double>(norm_sq), tolerance);
        EXPECT_NEAR(a.inner_product(b).real, static_cast<double>(re), tolerance);
        EXPECT_NEAR(a.inner_product(b).imag, static_cast<double>(im), tolerance);
    }
}
