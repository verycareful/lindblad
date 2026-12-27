// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// lu_search.cpp - one-qubit gates that bring one state as close as possible to another
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lu_search.hpp"

#include "lindblad/constants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

using strict::Amplitudes;
using strict::Cx;
using strict::Mat2;

// Σ conj(x)·y
Cx inner(const Amplitudes& x, const Amplitudes& y) {
    Cx sum;
    for (std::size_t i = 0; i < x.size(); ++i) sum = sum + strict::conj(x[i]) * y[i];
    return sum;
}

// Haar, with determinant 1: a uniform point on the unit sphere in four dimensions.
Mat2 random_gate(std::mt19937_64& rng) {
    const auto unit_interval = [&rng] { return std::ldexp(static_cast<double>(rng() >> 11), -53); };
    const double split = unit_interval();
    const Cx a = std::sqrt(1.0 - split) * strict::unit(TWO_PI * unit_interval());
    const Cx b = std::sqrt(split) * strict::unit(TWO_PI * unit_interval());
    Mat2 out;
    out.a[0][0] = a;
    out.a[0][1] = -1.0 * strict::conj(b);
    out.a[1][0] = b;
    out.a[1][1] = strict::conj(a);
    return out;
}

// The gate on qubit q that brings v closest to psi: the unitary factor of the 2 x 2 matrix
// E = Σ psi·v† over the other qubits.
//   overlap = written: |⟨psi|v⟩| with that gate applied, the sum of the singular values of E
Mat2 best_gate(const Amplitudes& psi, const Amplitudes& v, int q, double& overlap) {
    const std::size_t bit = std::size_t{1} << q;
    Mat2 E;
    for (std::size_t block = 0; block < v.size(); block += 2 * bit)
        for (std::size_t i = block; i < block + bit; ++i)
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    E.a[r][c] = E.a[r][c] + psi[r ? i | bit : i] * strict::conj(v[c ? i | bit : i]);
    return unitary_factor(E, overlap);
}

// e^(i·(v·σ))·U
Mat2 turned(const double* v, const Mat2& U) {
    const double angle = std::hypot(v[0], v[1], v[2]);
    const double c = std::cos(angle), s = angle > 0.0 ? std::sin(angle) / angle : 1.0;
    Mat2 step;
    step.a[0][0] = {c, s * v[2]};
    step.a[0][1] = {s * v[1], s * v[0]};
    step.a[1][0] = {-s * v[1], s * v[0]};
    step.a[1][1] = {c, -s * v[2]};
    return step * U;
}

// The x with the least ‖J·x - r‖² + damping·‖x‖², by Gram-Schmidt on the columns of J with
// √damping·I below them. The normal equations JᵀJ·x = Jᵀr would square the ratio of the
// largest to the smallest singular value, and lose a direction along which J is small.
//   columns = the columns of J, each followed by as many zeros as there are columns, and then
//             r followed by the same. Overwritten
std::vector<double> damped_least_squares(std::vector<std::vector<double>>& columns,
                                         double damping) {
    const std::size_t m = columns.size() - 1, rows = columns[0].size();
    for (std::size_t j = 0; j < m; ++j) columns[j][rows - m + j] = std::sqrt(damping);
    std::vector<double> R(m * m), x(m);
    for (std::size_t j = 0; j < m; ++j) {
        std::vector<double>& q = columns[j];
        double squares = 0.0;
        for (const double c : q) squares += c * c;
        R[j * m + j] = std::sqrt(squares);
        for (double& c : q) c /= R[j * m + j];
        for (std::size_t k = j + 1; k <= m; ++k) {
            double along = 0.0;
            for (std::size_t i = 0; i < rows; ++i) along += q[i] * columns[k][i];
            for (std::size_t i = 0; i < rows; ++i) columns[k][i] -= along * q[i];
            (k < m ? R[j * m + k] : x[j]) = along;
        }
    }
    for (std::size_t j = m; j-- > 0;) {
        for (std::size_t k = j + 1; k < m; ++k) x[j] -= R[j * m + k] * x[k];
        x[j] /= R[j * m + j];
    }
    return x;
}

}  // namespace

Mat2 unitary_factor(const Mat2& E, double& singular_sum) {
    // For E = W·diag(s, t)·V†, E + e^(i·arg det E)·(cofactors of E)* is (s + t)·W·V†.
    const Cx det = E.a[0][0] * E.a[1][1] - E.a[0][1] * E.a[1][0];
    const double size = std::hypot(det.re, det.im);
    const Cx turn = size > 0.0 ? (1.0 / size) * det : Cx{1.0, 0.0};
    double squares = 0.0;
    for (const auto& row : E.a)
        for (const Cx& z : row) squares += strict::norm_sq(z);
    singular_sum = std::sqrt(squares + 2.0 * size);
    if (!(singular_sum > 0.0)) {
        Mat2 identity;
        identity.a[0][0] = identity.a[1][1] = {1.0, 0.0};
        return identity;
    }
    const double inverse = 1.0 / singular_sum;
    Mat2 out;
    out.a[0][0] = inverse * (E.a[0][0] + turn * strict::conj(E.a[1][1]));
    out.a[0][1] = inverse * (E.a[0][1] - turn * strict::conj(E.a[1][0]));
    out.a[1][0] = inverse * (E.a[1][0] - turn * strict::conj(E.a[0][1]));
    out.a[1][1] = inverse * (E.a[1][1] + turn * strict::conj(E.a[0][0]));
    return out;
}

LocalMatch measured_match(const Amplitudes& psi, const Amplitudes& phi,
                          std::vector<Mat2> locals) {
    Amplitudes v = phi;
    strict::apply_locals(v, locals);
    const Cx overlap = inner(v, psi);
    LocalMatch out{std::move(locals), std::atan2(overlap.im, overlap.re), 0.0};
    const Cx turn = strict::unit(out.phase);
    double sum = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) sum += strict::norm_sq(psi[i] - turn * v[i]);
    out.distance = std::sqrt(sum);
    return out;
}

LocalMatch polished_match(const Amplitudes& psi, const Amplitudes& phi, LocalMatch start,
                          double enough) {
    // Convergence is quadratic, except at a state with a direction in which the distance grows
    // only with the square of the angle: there each step halves what is left.
    constexpr int kMaxSteps = 100;
    // Relative to ‖phi‖². The least damping only keeps a direction that changes nothing from
    // being divided by zero.
    constexpr double kFirstDamping = 1e-3, kLeastDamping = 1e-24, kMostDamping = 1e4;
    constexpr double kLess = 1e-2, kMore = 1e2;
    const std::size_t n = start.locals.size(), m = 3 * n + 1, dim = psi.size();
    const double size_sq = std::max(strict::norm_of(phi) * strict::norm_of(phi),
                                    std::numeric_limits<double>::min());
    LocalMatch best = std::move(start);
    double damping = kFirstDamping;
    // The derivatives of e^(iα)·Π_q e^(i·v_q·σ)·U|phi⟩ and then psi minus that state, each as
    // its real parts, its imaginary parts and m zeros.
    std::vector<std::vector<double>> J(m + 1, std::vector<double>(2 * dim + m)), work;
    bool moved = true;
    for (int step = 0; step < kMaxSteps && damping <= kMostDamping; ++step) {
        if (moved) {
            Amplitudes now = phi;
            strict::apply_locals(now, best.locals);
            const Cx turn = strict::unit(best.phase);
            const auto put = [&J, dim](std::size_t column, std::size_t i, Cx z) {
                J[column][i] = z.re;
                J[column][dim + i] = z.im;
            };
            for (std::size_t i = 0; i < dim; ++i) {
                now[i] = turn * now[i];
                put(m, i, psi[i] - now[i]);
                now[i] = {-now[i].im, now[i].re};
                put(m - 1, i, now[i]);
            }
            for (std::size_t q = 0; q < n; ++q) {
                const std::size_t bit = std::size_t{1} << q;
                for (std::size_t i = 0; i < dim; ++i) {
                    const Cx other = now[i ^ bit];
                    const double sign = i & bit ? -1.0 : 1.0;
                    put(3 * q, i, other);
                    // Y|v⟩ at x is -i·v[x̄] for x = 0 and i·v[x̄] for x = 1.
                    put(3 * q + 1, i, {sign * other.im, -sign * other.re});
                    put(3 * q + 2, i, sign * now[i]);
                }
            }
        }
        work = J;
        const std::vector<double> x = damped_least_squares(work, damping * size_sq);
        std::vector<Mat2> locals = best.locals;
        for (std::size_t q = 0; q < n; ++q) locals[q] = turned(x.data() + 3 * q, locals[q]);
        LocalMatch next = measured_match(psi, phi, std::move(locals));
        moved = next.distance < best.distance;
        if (moved) {
            const bool halved = next.distance <= 0.5 * best.distance;
            best = std::move(next);
            damping = std::max(kLess * damping, kLeastDamping);
            if (best.distance <= enough && !halved) break;
        } else {
            if (best.distance <= enough) break;
            damping *= kMore;
        }
    }
    return best;
}

LocalMatch searched_match(const Amplitudes& psi, const Amplitudes& phi, int n_qubits,
                          std::mt19937_64& rng, double enough) {
    constexpr int kMaxSweeps = 500;
    // As parts of the largest overlap there can be: within the first the polish takes over, and
    // a sweep that gains less than the second, relative to what is missing, has stopped at
    // another maximum.
    constexpr double kNear = 1e-3, kLeastGain = 1e-4;
    std::vector<Mat2> locals;
    for (int q = 0; q < n_qubits; ++q) locals.push_back(random_gate(rng));
    Amplitudes v = phi;
    strict::apply_locals(v, locals);
    const double largest = strict::norm_of(psi) * strict::norm_of(phi);
    double missing = largest;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        double overlap = 0.0;
        for (int q = 0; q < n_qubits; ++q) {
            const Mat2 U = best_gate(psi, v, q, overlap);
            strict::apply_local(v, U, q);
            locals[q] = U * locals[q];
        }
        const double left = largest - overlap;
        if (!(left > kNear * largest) || !(missing - left > kLeastGain * left)) {
            missing = left;
            break;
        }
        missing = left;
    }
    LocalMatch out = measured_match(psi, phi, std::move(locals));
    if (missing > kNear * largest) return out;
    return polished_match(psi, phi, std::move(out), enough);
}

}  // namespace detail
}  // namespace lindblad
