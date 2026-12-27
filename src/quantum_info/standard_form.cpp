// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// standard_form.cpp - one representative of a state up to local unitaries
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/state_analysis.hpp"

#include "analysis_checks.hpp"
#include "local_unitaries.hpp"
#include "phase_system.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::PhaseSystem;
using detail::strict::Amplitudes;
using detail::strict::Cx;
using detail::strict::Mat2;

// The unitary that makes the reduced state of qubit q diagonal, larger eigenvalue first.
//   gap = written: the difference of the two eigenvalues
Mat2 diagonaliser(const Amplitudes& v, int q, double& gap) {
    const std::size_t bit = std::size_t{1} << q;
    double difference = 0.0;
    Cx off;
    for (std::size_t block = 0; block < v.size(); block += 2 * bit) {
        for (std::size_t i = block; i < block + bit; ++i) {
            difference += detail::strict::norm_sq(v[i]) - detail::strict::norm_sq(v[i | bit]);
            off = off + v[i | bit] * detail::strict::conj(v[i]);
        }
    }
    // The Bloch vector: its length is the gap and its direction the first eigenvector.
    const double across = 2.0 * std::hypot(off.re, off.im);
    gap = std::hypot(across, difference);
    const double half = 0.5 * std::atan2(across, difference);
    const Cx turn = detail::strict::unit(std::atan2(off.im, off.re));
    Mat2 out;
    out.a[0][0] = {std::cos(half), 0.0};
    out.a[0][1] = std::sin(half) * detail::strict::conj(turn);
    out.a[1][0] = -std::sin(half) * turn;
    out.a[1][1] = {std::cos(half), 0.0};
    return out;
}

// The phases y for which e^(i·y[n])·e^(i·Σ_q x_q·y[q])·v[x] is fixed by the rule in the
// header.
std::vector<double> fixing_phases(const Amplitudes& v, int n_qubits, double atol) {
    PhaseSystem system(n_qubits + 1);
    PhaseSystem::Row row(static_cast<std::size_t>(n_qubits) + 1);
    row.back() = 1;
    for (std::size_t x = 0; x < v.size() && !system.complete(); ++x) {
        if (std::hypot(v[x].re, v[x].im) <= atol) continue;
        for (int q = 0; q < n_qubits; ++q) row[q] = static_cast<std::int64_t>(x >> q & 1U);
        const std::int64_t d = system.divisor(row);
        if (d == 1) continue;
        const double angle = std::atan2(v[x].im, v[x].re);
        double target = 0.0;
        if (d > 1) {
            // The phase can only turn by steps of 2π/d.
            const std::vector<double> y = system.solve();
            double reached = angle;
            for (std::size_t j = 0; j < y.size(); ++j)
                reached += static_cast<double>(row[j]) * y[j];
            const double step = TWO_PI / static_cast<double>(d);
            target = std::remainder(reached, step);
            if (target <= -0.5 * step + atol) target += step;
        }
        system.add(row, target - angle, 0.0);
    }
    return system.solve();
}

}  // namespace

StandardForm standard_form(const Statevector& sv, const StandardFormOptions& options) {
    constexpr const char* ctx = "QuantumInfo::standard_form";
    if (!is_finite_strict(options.atol) || options.atol < 0.0)
        detail::throw_structure(ctx, "atol must be finite and not negative, got " +
                                         detail::format_residual(options.atol));
    const double scale = detail::checked_scale(sv, options.validation, ctx);
    // The amplitudes twice, here and in the result.
    detail::check_memory(2 * static_cast<std::uint64_t>(sv.dim) * sizeof(Cx), 0, ctx);
    Amplitudes v = detail::strict::to_amplitudes(sv, scale);

    std::vector<Mat2> locals;
    for (int q = 0; q < sv.n_qubits; ++q) {
        double gap = 0.0;
        locals.push_back(diagonaliser(v, q, gap));
        // Written so that a NaN is refused.
        if (!(gap > options.atol))
            detail::raise<InvalidArgument>(
                ctx, "the reduced state of qubit " + std::to_string(q) +
                         " has eigenvalues " + detail::format_residual(gap) +
                         " apart, within atol = " + detail::format_residual(options.atol) +
                         " of the maximally mixed state, so the form is not unique "
                         "(local_unitary_equivalence compares such states)");
        detail::strict::apply_local(v, locals.back(), q);
    }

    const std::vector<double> phases = fixing_phases(v, sv.n_qubits, options.atol);
    StandardForm out{Statevector(sv.n_qubits, QubitLimit::Lift), {}, phases.back()};
    for (int q = 0; q < sv.n_qubits; ++q) {
        Mat2 turn;
        turn.a[0][0] = {1.0, 0.0};
        turn.a[1][1] = detail::strict::unit(phases[q]);
        detail::strict::apply_local(v, turn, q);
        out.locals.push_back(
            detail::strict::store(detail::strict::phased(locals[q], phases[q])));
    }
    const Cx global = detail::strict::unit(out.phase);
    for (std::size_t i = 0; i < v.size(); ++i) {
        const Cx z = global * v[i];
        out.state.real_parts[i] = z.re;
        out.state.imag_parts[i] = z.im;
    }
    return out;
}

}  // namespace QuantumInfo
}  // namespace lindblad
