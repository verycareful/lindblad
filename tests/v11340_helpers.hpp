// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - what the V11340 suites share: subsystems, state vectors in long double,
// and the check that the SVD settings are passed on.

#pragma once

#include <gtest/gtest.h>

#include "lindblad/errors.hpp"
#include "lindblad/state_analysis.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"
#include "v11331_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>
#include <vector>

namespace v11340 {

using v11331::Cx;
using v11331::Real;

// Drops every warning while it lives.
struct Quiet {
    Quiet() { lindblad::set_warning_handler([](const std::string&) {}); }
    ~Quiet() { lindblad::set_warning_handler({}); }
};

// The function an InvalidArgument from `call` names, or a note when it threw none.
template <typename Call>
std::string refused_by(Call call) {
    try {
        call();
    } catch (const lindblad::InvalidArgument& e) {
        return e.entry_point();
    } catch (const std::exception& e) {
        return std::string("another type: ") + e.what();
    }
    return "no refusal";
}

// Every proper non-empty subset of n qubits, ascending and, from two qubits on,
// descending as well.
inline std::vector<std::vector<int>> every_subsystem(int n) {
    std::vector<std::vector<int>> out;
    for (unsigned mask = 1; mask + 1 < (1U << n); ++mask) {
        std::vector<int> qubits;
        for (int q = 0; q < n; ++q)
            if (mask >> q & 1U) qubits.push_back(q);
        out.push_back(qubits);
        if (qubits.size() > 1) out.emplace_back(qubits.rbegin(), qubits.rend());
    }
    return out;
}

// Bit j of the result is bit qubits[j] of index.
inline std::size_t gathered(std::size_t index, const std::vector<int>& qubits) {
    std::size_t out = 0;
    for (std::size_t j = 0; j < qubits.size(); ++j) out |= (index >> qubits[j] & 1U) << j;
    return out;
}

using Vector = std::vector<Cx>;

inline Vector to_vector(const lindblad::Statevector& sv) {
    Vector out;
    for (std::size_t i = 0; i < sv.dim; ++i)
        out.push_back({sv.real_parts[i], sv.imag_parts[i]});
    return out;
}

// A state with exactly these amplitudes, whatever their norm.
inline lindblad::Statevector to_state(const Vector& v) {
    int n = 0;
    while ((std::size_t{1} << n) < v.size()) ++n;
    lindblad::Statevector out(n);
    for (std::size_t i = 0; i < v.size(); ++i) {
        out.real_parts[i] = static_cast<double>(v[i].re);
        out.imag_parts[i] = static_cast<double>(v[i].im);
    }
    return out;
}

inline Real norm_of(const Vector& v) {
    Real sum = 0;
    for (const Cx& z : v) sum += z.re * z.re + z.im * z.im;
    return std::sqrt(sum);
}

// The first column of a Haar unitary.
inline Vector random_state(int n_qubits, std::mt19937_64& rng) {
    const int dim = 1 << n_qubits;
    const v11331::Matrix u = v11331::haar(dim, rng);
    Vector out;
    for (int i = 0; i < dim; ++i) out.push_back(u[i * dim]);
    return out;
}

inline Vector ghz(int n_qubits) {
    Vector out(std::size_t{1} << n_qubits);
    out.front() = out.back() = {std::sqrt(Real(0.5)), 0};
    return out;
}

inline Vector normalised(Vector v) {
    const Real norm = norm_of(v);
    for (Cx& z : v) z = {z.re / norm, z.im / norm};
    return v;
}

// The 2 x 2 matrix U on qubit q.
inline Vector on_qubit(Vector v, const v11331::Matrix& U, int q) {
    const std::size_t bit = std::size_t{1} << q;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i & bit) continue;
        const Cx a = v[i], b = v[i | bit];
        v[i] = U[0] * a + U[1] * b;
        v[i | bit] = U[2] * a + U[3] * b;
    }
    return v;
}

// A Haar gate on every qubit and a global phase.
inline Vector rotated(Vector v, std::mt19937_64& rng) {
    for (int q = 0; (std::size_t{1} << q) < v.size(); ++q)
        v = on_qubit(v, v11331::haar(2, rng), q);
    const Cx turn = v11331::unit(6 * v11331::next_unit(rng));
    for (Cx& z : v) z = turn * z;
    return v;
}

// e^(i·phase)·(⊗ locals)|v⟩
inline Vector with_locals(Vector v,
                          const std::vector<std::array<lindblad::Complex128, 4>>& locals,
                          double phase) {
    for (std::size_t q = 0; q < locals.size(); ++q)
        v = on_qubit(v, v11331::to_matrix(locals[q]), static_cast<int>(q));
    for (Cx& z : v) z = v11331::unit(phase) * z;
    return v;
}

inline double distance_of(const Vector& x, const Vector& y) {
    Vector d(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) d[i] = x[i] - y[i];
    return static_cast<double>(norm_of(d));
}

// Runs `call` with `options` and exits with 10 plus the number of one-time notes of
// linalg::svd, or with 1 when the call says the options did not arrive.
template <typename Call>
[[noreturn]] void exit_with_svd_notes(Call call, const lindblad::SchmidtOptions& options) {
    int notes = 0;
    lindblad::set_warning_handler([&notes](const std::string& m) {
        if (m.rfind("note: ", 0) == 0 && m.find("linalg::svd") != std::string::npos) ++notes;
    });
    if (!call(options)) std::exit(1);
    std::exit(10 + notes);
}

// In a process of its own each time, since a note comes once per process.
template <typename Call>
void expect_settings_passed_on(Call call) {
    using lindblad::SVDMethod;
    using lindblad::SvdRejection;
    using lindblad::SvdReport;
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const auto notes = [&](const lindblad::SchmidtOptions& options, int want) {
        EXPECT_EXIT(exit_with_svd_notes(call, options), ::testing::ExitedWithCode(10 + want), "")
            << to_string(options.svd_method) << ", " << to_string(options.svd_rejection) << ", "
            << to_string(options.svd_report);
    };
    notes({}, 0);
    notes({SVDMethod::Jacobi}, 1);
    notes({SVDMethod::EigenJacobi}, 1);
    notes({SVDMethod::BDC, SvdRejection::Throw}, 1);
    notes({SVDMethod::BDC, SvdRejection::Ignore}, 0);
    notes({SVDMethod::BDC, SvdRejection::Fix, SvdReport::Silent}, 1);
}

}  // namespace v11340
