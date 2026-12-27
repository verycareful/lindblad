// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the standard form of a state up to one-qubit gates.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/state_analysis.hpp"
#include "v11331_helpers.hpp"
#include "v11340_helpers.hpp"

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

constexpr std::uint64_t kSeed = 0x57A71343ULL;
constexpr const char* kName = "QuantumInfo::standard_form";

// A state with these amplitudes at these indices, and 0 elsewhere.
Vector sparse(int n_qubits, const std::vector<std::pair<std::size_t, Cx>>& entries) {
    Vector out(std::size_t{1} << n_qubits);
    for (const auto& [index, z] : entries) out[index] = z;
    return normalised(out);
}

double rebuild_bound(int n_qubits) { return 64.0 * n_qubits * kEps; }

// The reduced state of qubit q: its two diagonal entries and the size of the other two.
struct Reduced {
    Real zero = 0, one = 0, off = 0;
};
Reduced reduced(const Vector& v, int q) {
    const std::size_t bit = std::size_t{1} << q;
    Reduced out;
    Cx off;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i & bit) continue;
        out.zero += v[i].re * v[i].re + v[i].im * v[i].im;
        out.one += v[i | bit].re * v[i | bit].re + v[i | bit].im * v[i | bit].im;
        off = off + v[i] * conj(v[i | bit]);
    }
    out.off = size(off);
    return out;
}

// The form of v has diagonal reduced states and is what its locals make of v.
Vector checked_form(const Vector& v, const std::string& what) {
    const Statevector sv = to_state(v);
    const StandardForm form = QuantumInfo::standard_form(sv);
    const Vector out = to_vector(form.state);
    const int n = sv.n_qubits;
    EXPECT_EQ(form.locals.size(), static_cast<std::size_t>(n)) << what;
    EXPECT_LE(distance_of(with_locals(to_vector(sv), form.locals, form.phase), out),
              rebuild_bound(n))
        << what;
    for (int q = 0; q < n; ++q) {
        EXPECT_LE(deviation(to_matrix(form.locals[q])), 8 * kEps) << what << ", qubit " << q;
        const Reduced r = reduced(out, q);
        EXPECT_GT(r.zero, r.one) << what << ", qubit " << q;
        EXPECT_LE(r.off, 64 * kEps) << what << ", qubit " << q;
    }
    return out;
}

}  // namespace

TEST(V11340StandardForm, RotatedCopiesHaveOneForm) {
    std::mt19937_64 rng(kSeed);
    for (int n = 1; n <= 5; ++n) {
        for (int k = 0; k < 20; ++k) {
            const std::string what = "n = " + std::to_string(n) + ", state " + std::to_string(k);
            const Vector v = random_state(n, rng);
            const Vector form = checked_form(v, what);
            EXPECT_LE(distance_of(checked_form(rotated(v, rng), what), form), 1e-11) << what;
            // The amplitude at 0 comes first in the order.
            EXPECT_GT(form[0].re, 0) << what;
            EXPECT_LE(std::abs(form[0].im), 8 * kEps) << what;
            if (n == 1) continue;  // every state on one qubit has the same form
            EXPECT_GT(distance_of(form, checked_form(random_state(n, rng), what)), 1e-3) << what;
        }
    }
}

// States most of whose amplitudes are 0.
TEST(V11340StandardForm, SparseStates) {
    std::mt19937_64 rng(kSeed + 1);
    const std::vector<std::pair<std::string, Vector>> states = {
        {"W, unequal", sparse(3, {{1, {0.3, 0.1}}, {2, {-0.7, 0}}, {4, {0, 0.4}}})},
        {"W on 4, unequal",
         sparse(4, {{1, {0.3, 0.1}}, {2, {-0.7, 0}}, {4, {0, 0.4}}, {8, {0.5, 0.5}}})},
        {"GHZ, unequal", sparse(4, {{0, {0.8, 0}}, {15, {0, -0.6}}})},
        {"a basis state", sparse(3, {{5, {0, 1}}})},
    };
    for (const auto& [name, v] : states) {
        const Vector form = checked_form(v, name);
        for (int k = 0; k < 10; ++k)
            EXPECT_LE(distance_of(checked_form(rotated(v, rng), name), form), 1e-12) << name;
        // Every phase in these can be turned to 0.
        for (const Cx& z : form) {
            EXPECT_LE(std::abs(z.im), 16 * kEps) << name;
            EXPECT_GE(z.re, -16 * kEps) << name;
        }
    }
}

// The first five amplitudes fix five phases, but Z on qubits 0, 1 and 2 changes the sign of
// the last one alone. At ±π/2 the two signs are the two ends of its range.
TEST(V11340StandardForm, ASignTheFirstPhasesLeaveOpenIsFixed) {
    std::mt19937_64 rng(kSeed + 2);
    const auto state = [](Cx last) {
        return sparse(5, {{0b00000, {0.7L, 0}},
                          {0b00011, {0.4L, 0}},
                          {0b00101, {0.35L, 0}},
                          {0b00110, {0.3L, 0}},
                          {0b11000, {0.25L, 0}},
                          {0b11111, last}});
    };
    for (const double angle : {0.0, 0.4, 1.5, PI / 2, -PI / 2, 2.0, PI}) {
        const Cx z = Cx{0.2L, 0} * unit(angle);
        const std::string what = "angle " + std::to_string(angle);
        const Vector form = checked_form(state(z), what);
        EXPECT_LE(distance_of(checked_form(state({-z.re, -z.im}), what), form), 1e-14) << what;
        for (int k = 0; k < 10; ++k)
            EXPECT_LE(distance_of(checked_form(rotated(state(z), rng), what), form), 1e-13)
                << what;
        EXPECT_GE(form[0b11111].re, -64 * kEps) << what;
    }
}

// Few amplitudes on many qubits leave each other hundreds to thousands of values, 2π/d apart.
TEST(V11340StandardForm, WideSparseStatesHaveOneForm) {
    std::mt19937_64 rng(kSeed + 3);
    for (const int n : {12, 16, 18}) {
        for (int k = 0; k < 4; ++k) {
            const std::string what = "n = " + std::to_string(n) + ", state " + std::to_string(k);
            std::vector<std::pair<std::size_t, Cx>> entries;
            for (int i = 0; i < n + 4; ++i)
                entries.push_back({rng() >> (64 - n), Cx{0.5L + next_unit(rng) / 2, 0} *
                                                          unit(TWO_PI * next_unit(rng))});
            const Vector v = sparse(n, entries);
            EXPECT_LE(distance_of(checked_form(rotated(v, rng), what), checked_form(v, what)),
                      1e-11)
                << what;
        }
    }
}

TEST(V11340StandardForm, AMaximallyMixedQubitIsRefusedByName) {
    const auto message = [](const Statevector& sv) -> std::string {
        try {
            QuantumInfo::standard_form(sv);
        } catch (const InvalidArgument& e) {
            return e.what();
        }
        return "no refusal";
    };
    EXPECT_NE(message(to_state(ghz(3))).find("qubit 0 "), std::string::npos);
    EXPECT_NE(message(QuantumInfo::choi_state(QuantumInfo::random_unitary(2, 7))).find("qubit 0 "),
              std::string::npos);
    // Qubit 0 is |0⟩, and qubits 1 and 2 share a Bell pair.
    const std::string text = message(to_state(sparse(3, {{0, {1, 0}}, {6, {1, 0}}})));
    EXPECT_NE(text.find("qubit 1 "), std::string::npos) << text;
    EXPECT_NE(text.find(kName), std::string::npos) << text;
}

TEST(V11340StandardForm, AtolDecidesWhatIsMixed) {
    // cos t|00⟩ + sin t|11⟩, whose reduced states have eigenvalues cos(2t) apart.
    const auto state = [](double gap) {
        const Real t = std::acos(Real(gap)) / 2;
        return to_state(sparse(2, {{0, {std::cos(t), 0}}, {3, {std::sin(t), 0}}}));
    };
    StandardFormOptions options;
    options.atol = 1e-4;
    EXPECT_NO_THROW(QuantumInfo::standard_form(state(1.01e-4), options));
    EXPECT_THROW(QuantumInfo::standard_form(state(0.99e-4), options), InvalidArgument);
    EXPECT_NO_THROW(QuantumInfo::standard_form(state(2 * DEFAULT_STANDARD_FORM_ATOL)));
    EXPECT_THROW(QuantumInfo::standard_form(state(0.5 * DEFAULT_STANDARD_FORM_ATOL)),
                 InvalidArgument);
}

TEST(V11340StandardForm, Refusals) {
    const Vector schmidt = sparse(2, {{0, {0.8L, 0}}, {3, {0.6L, 0}}});
    const Statevector sv = to_state(schmidt);
    for (const double atol : {-1e-9, std::numeric_limits<double>::quiet_NaN(),
                              std::numeric_limits<double>::infinity()}) {
        StandardFormOptions options;
        options.atol = atol;
        EXPECT_EQ(refused_by([&] { QuantumInfo::standard_form(sv, options); }), kName) << atol;
    }
    Statevector bad = to_state(schmidt);
    bad.imag_parts[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(refused_by([&] { QuantumInfo::standard_form(bad); }), kName);

    const Statevector longer = to_state({{1.6L, 0}, {}, {}, {1.2L, 0}});
    EXPECT_EQ(refused_by([&] { QuantumInfo::standard_form(longer); }), kName);
    const Quiet quiet;
    StandardFormOptions repair;
    repair.validation.repair = Repair::Attempt;
    const StandardForm form = QuantumInfo::standard_form(longer, repair);
    EXPECT_LE(distance_of(to_vector(form.state), to_vector(sv)), 1e-15);
}
