// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// concurrence_canonical.cpp - the concurrence canonical decomposition of a gate
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"

#include "analysis_checks.hpp"
#include "joint_diagonalise.hpp"
#include "strict_matrix.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::strict::Cx;

// n x n, row-major.
struct Square {
    explicit Square(std::size_t side) : n(side), data(side * side) {}
    Cx* operator[](std::size_t row) { return data.data() + row * n; }
    const Cx* operator[](std::size_t row) const { return data.data() + row * n; }

    std::size_t n;
    std::vector<Cx> data;
};

Square operator*(const Square& x, const Square& y) {
    Square out(x.n);
    for (std::size_t i = 0; i < x.n; ++i)
        for (std::size_t k = 0; k < x.n; ++k)
            for (std::size_t j = 0; j < x.n; ++j)
                out[i][j] = out[i][j] + x[i][k] * y[k][j];
    return out;
}

Square transpose(const Square& x) {
    Square out(x.n);
    for (std::size_t i = 0; i < x.n; ++i)
        for (std::size_t j = 0; j < x.n; ++j) out[i][j] = x[j][i];
    return out;
}

Square adjoint(const Square& x) {
    Square out = transpose(x);
    for (Cx& z : out.data) z = detail::strict::conj(z);
    return out;
}

Square to_square(const Complex128* data, std::size_t n) {
    Square out(n);
    for (std::size_t i = 0; i < out.data.size(); ++i) out.data[i] = {data[i].real, data[i].imag};
    return out;
}

std::vector<Complex128> to_data(const Square& x) {
    std::vector<Complex128> out(x.data.size());
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i].real = x.data[i].re;
        out[i].imag = x.data[i].im;
    }
    return out;
}

Operator to_operator(const Square& x, int n_qubits) { return Operator(to_data(x), n_qubits); }

// The sign s in S|x⟩ = s|x̄⟩, from -iY|0⟩ = |1⟩ and -iY|1⟩ = -|0⟩.
double flip_sign(std::size_t x) { return std::popcount(x) % 2 == 0 ? 1.0 : -1.0; }

// The basis of ConcurrenceCanonical::E, in which EᵀSE is the identity for even n and
// blocks [[0, -1], [1, 0]] along the diagonal for odd n.
Square entangler_basis(std::size_t rows, bool even) {
    Square E(rows);
    for (std::size_t x = 0; x < rows / 2; ++x) {
        const std::size_t flipped = rows - 1 - x;
        const double s = flip_sign(x);
        if (even) {
            E[x][2 * x] = {INV_SQRT2, 0.0};
            E[flipped][2 * x] = {s * INV_SQRT2, 0.0};
            E[x][2 * x + 1] = {0.0, INV_SQRT2};
            E[flipped][2 * x + 1] = {0.0, -s * INV_SQRT2};
        } else {
            E[x][2 * x] = {1.0, 0.0};
            E[flipped][2 * x + 1] = {s, 0.0};
        }
    }
    return E;
}

// e^(i·arg(det x)), by elimination with partial pivoting. The size of each pivot is
// divided out, so the product neither overflows nor vanishes. 1 for a zero matrix.
Cx determinant_phase(Square x) {
    Cx phase{1.0, 0.0};
    for (std::size_t c = 0; c < x.n; ++c) {
        std::size_t pivot = c;
        for (std::size_t r = c + 1; r < x.n; ++r)
            if (detail::strict::norm_sq(x[r][c]) > detail::strict::norm_sq(x[pivot][c])) pivot = r;
        if (pivot != c) {
            std::swap_ranges(x[c], x[c] + x.n, x[pivot]);
            phase = -1.0 * phase;
        }
        const double size_sq = detail::strict::norm_sq(x[c][c]);
        // Only a singular matrix has a zero here, and its determinant has no phase.
        if (size_sq == 0.0) continue;
        phase = phase * ((1.0 / std::sqrt(size_sq)) * x[c][c]);
        const Cx inverse = (1.0 / size_sq) * detail::strict::conj(x[c][c]);
        for (std::size_t r = c + 1; r < x.n; ++r) {
            const Cx factor = x[r][c] * inverse;
            for (std::size_t j = c + 1; j < x.n; ++j) x[r][j] = x[r][j] - factor * x[c][j];
        }
    }
    return phase;
}

// The angle of z in (-π + atol, π + atol].
double angle_of(Cx z, double atol) {
    const double angle = std::atan2(z.im, z.re);
    return angle <= -PI + atol ? angle + TWO_PI : angle;
}

// M·J, with J the blocks [[0, -1], [1, 0]] along the diagonal.
Square times_flip(const Square& M) {
    Square out(M.n);
    for (std::size_t i = 0; i < M.n; ++i) {
        for (std::size_t j = 0; j < M.n; j += 2) {
            out[i][j] = M[i][j + 1];
            out[i][j + 1] = -1.0 * M[i][j];
        }
    }
    return out;
}

// The unitary Q, of determinant 1 and of the group K, that diagonalises M, and the
// diagonal of Q†MQ. For even n M is symmetric and Q real; for odd n M is self-dual under
// J and Q symplectic, with equal entries at 2k and 2k + 1. The columns are in the order
// of the angles of the diagonal, which are ascending.
struct Diagonal {
    Square Q;
    std::vector<double> angles;
};

Diagonal diagonalise(const Square& M, bool even, double boundary_atol) {
    const std::size_t rows = M.n;
    // Index k of the joint diagonalisation as an index of M. For odd n its J has the
    // partner of k at k + rows/2, and this one next to it.
    const auto here = [rows, even](std::size_t k) {
        return even ? k : 2 * (k % (rows / 2)) + k / (rows / 2);
    };
    Square Q(rows);
    if (even) {
        std::vector<double> re(M.data.size()), im(M.data.size()), O(M.data.size());
        for (std::size_t i = 0; i < M.data.size(); ++i) {
            re[i] = M.data[i].re;
            im[i] = M.data[i].im;
        }
        detail::joint_diagonalise(re.data(), im.data(), static_cast<int>(rows), O.data());
        for (std::size_t i = 0; i < O.size(); ++i) Q.data[i].re = O[i];
    } else {
        // The Hermitian parts of M = A + iB.
        std::vector<Complex128> A(M.data.size()), B(M.data.size()), P(M.data.size());
        for (std::size_t i = 0; i < rows; ++i) {
            for (std::size_t j = 0; j < rows; ++j) {
                const Cx z = M[here(i)][here(j)];
                const Cx w = detail::strict::conj(M[here(j)][here(i)]);
                const Cx a = 0.5 * (z + w), d = 0.5 * (z - w);
                A[i * rows + j].real = a.re;
                A[i * rows + j].imag = a.im;
                B[i * rows + j].real = d.im;
                B[i * rows + j].imag = -d.re;
            }
        }
        detail::joint_diagonalise_selfdual(A.data(), B.data(), static_cast<int>(rows / 2),
                                           P.data());
        for (std::size_t i = 0; i < rows; ++i)
            for (std::size_t j = 0; j < rows; ++j)
                Q[here(i)][here(j)] = {P[i * rows + j].real, P[i * rows + j].imag};
    }

    // For odd n the two columns of a pair move together, with one angle.
    const std::size_t step = even ? 1 : 2;
    const Square MQ = M * Q;
    std::vector<double> found(rows / step);
    for (std::size_t k = 0; k < found.size(); ++k) {
        Cx entry;
        for (std::size_t i = 0; i < rows; ++i)
            entry = entry + detail::strict::conj(Q[i][k * step]) * MQ[i][k * step];
        found[k] = angle_of(entry, boundary_atol);
    }
    std::vector<std::size_t> order(found.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&found](std::size_t a, std::size_t b) { return found[a] < found[b]; });

    Diagonal out{Square(rows), std::vector<double>(rows)};
    for (std::size_t j = 0; j < rows; ++j) {
        const std::size_t from = order[j / step];
        out.angles[j] = found[from];
        for (std::size_t i = 0; i < rows; ++i) out.Q[i][j] = Q[i][from * step + j % step];
    }
    // A symplectic matrix has determinant 1 already. Negating a column of an orthogonal
    // one leaves Q·D·Qᵀ as it is.
    if (even && determinant_phase(out.Q).re < 0.0)
        for (std::size_t i = 0; i < rows; ++i) out.Q[i][0] = -1.0 * out.Q[i][0];
    return out;
}

double worst_difference(const Square& x, const Square& y) {
    double worst = 0.0;
    for (std::size_t i = 0; i < x.data.size(); ++i) {
        const double d = detail::strict::norm_sq(x.data[i] - y.data[i]);
        // Written so that a NaN is kept, whatever follows it.
        if (!(d <= worst)) worst = d;
        if (std::isnan(worst)) return worst;
    }
    return std::sqrt(worst);
}

// max |KᵀSK - S|
double form_error(const Square& K) {
    Square S(K.n), SK(K.n);
    for (std::size_t x = 0; x < K.n; ++x) {
        const std::size_t flipped = K.n - 1 - x;
        const double s = flip_sign(x);
        S[flipped][x].re = s;
        for (std::size_t j = 0; j < K.n; ++j) SK[flipped][j] = s * K[x][j];
    }
    return worst_difference(transpose(K) * SK, S);
}

// Replaces M by the nearest real matrix for even n, and for odd n by the nearest one with
// M·J = J·conj(M), whose 2 x 2 blocks are [[u, w], [-conj(w), conj(u)]]. A unitary that is
// orthogonal or symplectic is of that kind already, to rounding. A matrix that is
// orthogonal or symplectic and not unitary is not, and then the rebuilt gate is off.
void keep_structure(Square& M, bool even) {
    if (even) {
        for (Cx& z : M.data) z.im = 0.0;
        return;
    }
    for (std::size_t i = 0; i < M.n; i += 2) {
        for (std::size_t j = 0; j < M.n; j += 2) {
            const Cx u = 0.5 * (M[i][j] + detail::strict::conj(M[i + 1][j + 1]));
            const Cx w = 0.5 * (M[i][j + 1] - detail::strict::conj(M[i + 1][j]));
            M[i][j] = u;
            M[i][j + 1] = w;
            M[i + 1][j] = {-w.re, w.im};
            M[i + 1][j + 1] = detail::strict::conj(u);
        }
    }
}

struct Decomposition {
    ConcurrenceCanonical result;
    std::vector<double> spectrum;
};

Decomposition decompose(const Operator& op, const CanonicalOptions& options, const char* ctx) {
    const int widest = max_canonical_qubits(options.qubit_limit);
    if (op.n_qubits < 2 || op.n_qubits > widest)
        detail::throw_structure(
            ctx, "the operator must be on 2 to " + std::to_string(widest) + " qubits, got " +
                     std::to_string(op.n_qubits) +
                     (options.qubit_limit == QubitLimit::Enforce
                          ? " (QubitLimit::Lift allows " +
                                std::to_string(LIFTED_MAX_CANONICAL_QUBITS) + ")"
                          : ""));
    if (!is_finite_strict(options.boundary_atol) || options.boundary_atol < 0.0)
        detail::throw_structure(ctx, "boundary_atol must be finite and not negative, got " +
                                         detail::format_residual(options.boundary_atol));
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    std::vector<Complex128> storage;
    const Complex128* data =
        detail::check_unitary_fixing(op.data, rows, options.validation, ctx, storage).data();
    const Square U = to_square(data, rows);
    const bool even = op.n_qubits % 2 == 0;

    const double phase =
        angle_of(determinant_phase(U), options.boundary_atol) / static_cast<double>(rows);
    const Square E = entangler_basis(rows, even);
    const Square E_adj = adjoint(E);
    Square V = E_adj * U * E;
    for (Cx& z : V.data) z = detail::strict::unit(-phase) * z;

    // V = Q1·D·Q2, where Q2·Q2ᵀ = I for even n and Q2·J·Q2ᵀ = J for odd n, and D
    // commutes with J. So V·Vᵀ, or V·J·Vᵀ·Jᵀ = -(V·J·Vᵀ)·J, is Q1·D²·Q1†.
    Square M = (even ? V : times_flip(V)) * transpose(V);
    if (!even) {
        M = times_flip(M);
        for (Cx& z : M.data) z = -1.0 * z;
    }
    Diagonal squared = diagonalise(M, even, options.boundary_atol);

    // D is a square root of D². Its determinant is det V = 1 up to a sign, and for odd n
    // each entry occurs twice, so there it is 1.
    std::vector<double> angles(rows);
    double sum = 0.0;
    for (std::size_t j = 0; j < rows; ++j) sum += angles[j] = 0.5 * squared.angles[j];
    if (even && std::abs(std::remainder(sum, TWO_PI)) > PI_2) angles[rows - 1] -= PI;

    Square Q2 = adjoint(squared.Q) * V;
    for (std::size_t i = 0; i < rows; ++i) {
        const Cx inverse = detail::strict::unit(-angles[i]);
        for (std::size_t j = 0; j < rows; ++j) Q2[i][j] = inverse * Q2[i][j];
    }
    keep_structure(Q2, even);
    const Square K1 = E * squared.Q * E_adj;
    const Square K2 = E * Q2 * E_adj;

    // A matrix that misses unitarity by d misses the form by a small multiple of d. The
    // cap refuses one for which that says nothing.
    constexpr double kRounding = 256.0 * std::numeric_limits<double>::epsilon();
    constexpr double kPerDeviation = 8.0;
    constexpr double kCap = 1e-6;
    const double deviation = detail::unitarity_deviation(data, rows);
    const double allowed =
        std::min(kRounding * static_cast<double>(rows) + kPerDeviation * deviation, kCap);
    Square A = E;
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < rows; ++j) A[i][j] = detail::strict::unit(angles[j]) * E[i][j];
    Square rebuilt = K1 * (A * E_adj) * K2;
    for (Cx& z : rebuilt.data) z = detail::strict::unit(phase) * z;
    // Written so that a NaN is refused.
    if (!(worst_difference(rebuilt, U) <= allowed) || !(form_error(K1) <= allowed) ||
        !(form_error(K2) <= allowed))
        detail::raise<RuntimeFailure>(
            ctx, "no decomposition rebuilds the matrix to within " +
                     detail::format_residual(allowed) + " (" + detail::UNITARITY.residual +
                     " = " + detail::format_residual(deviation) + ")");

    Decomposition out;
    out.result.phase = phase;
    out.result.K1 = to_operator(K1, op.n_qubits);
    out.result.K2 = to_operator(K2, op.n_qubits);
    out.result.E = to_operator(E, op.n_qubits);
    out.result.angles = std::move(angles);
    out.spectrum = std::move(squared.angles);
    return out;
}

}  // namespace

ConcurrenceCanonical concurrence_canonical_decomposition(const Operator& op,
                                                         const CanonicalOptions& options) {
    return decompose(op, options, "QuantumInfo::concurrence_canonical_decomposition").result;
}

std::vector<double> concurrence_spectrum(const Operator& op, const CanonicalOptions& options) {
    return decompose(op, options, "QuantumInfo::concurrence_spectrum").spectrum;
}

}  // namespace QuantumInfo
}  // namespace lindblad
