// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// kak.cpp - the KAK decomposition of a two-qubit gate
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level
// CMakeLists.txt): the coordinates are compared with each other and with π/4,
// and callers compare them with a tolerance near rounding.

#include "kak.hpp"

#include "joint_diagonalise.hpp"
#include "strict_matrix.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/eigen_backend.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

using strict::Cx;
using strict::Mat2;
using strict::Mat4;

// The unitary nearest to a 2 x 2, U·V† of its SVD. Returns false when the
// factorisation fails, which a non-finite entry makes it do.
bool nearest_unitary(const Mat2& m, Mat2& out) {
    std::complex<double> in[4], U[4], V[4];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) in[i * 2 + j] = {m.a[i][j].re, m.a[i][j].im};
    double S[2];
    if (!svd_thin(in, 2, 2, MatrixOrder::RowMajor, SVDMethod::EigenJacobi, U, S, V))
        return false;
    // Both factors are column-major.
    Mat2 u, v;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            u.a[i][j] = {U[j * 2 + i].real(), U[j * 2 + i].imag()};
            v.a[i][j] = {V[j * 2 + i].real(), V[j * 2 + i].imag()};
        }
    }
    out = u * strict::adjoint(v);
    return true;
}

Mat2 block(const Mat4& m, int row, int col) {
    Mat2 out;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) out.a[i][j] = m.a[2 * row + i][2 * col + j];
    return out;
}

double norm_sq(const Mat2& m) {
    double sum = 0.0;
    for (const auto& row : m.a)
        for (const Cx& z : row) sum += strict::norm_sq(z);
    return sum;
}

// Splits m = high ⊗ low, with `high` on qubit 1. The product is promised, up to
// numerical error. Returns false when a factor could not be computed.
bool tensor_factor(const Mat4& m, Mat2& low, Mat2& high) {
    // The largest block determines `low` best.
    int row = 0, col = 0;
    double best = -1.0;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const double size = norm_sq(block(m, i, j));
            if (size > best) {
                best = size;
                row = i;
                col = j;
            }
        }
    }
    if (!nearest_unitary(block(m, row, col), low)) return false;

    // Block (i, j) is high_ij·low, and tr(low†·low) = 2. A phase that `low`
    // took from its block returns here.
    const Mat2 low_adj = strict::adjoint(low);
    Mat2 scaled;
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            const Mat2 p = low_adj * block(m, i, j);
            scaled.a[i][j] = 0.5 * (p.a[0][0] + p.a[1][1]);
        }
    }
    return nearest_unitary(scaled, high);
}

double determinant(const double (&m)[4][4]) {
    Mat4 c;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) c.a[i][j] = {m[i][j], 0.0};
    return strict::determinant(c).re;
}

// The decomposition while it is being reduced: every step below changes the
// parts and leaves the product as it was.
struct Parts {
    double phase;
    std::array<double, 3> k;
    Mat2 W0, W1, V0, V1;
};

// Weyl chamber reduction. Many (k₀, k₁, k₂) describe the same operator up to
// local gates, and they do not all cost the same: a point with a zero
// coordinate needs one fewer interaction rotation, so reducing into the
// canonical chamber saves a two-qubit gate rather than merely tidying numbers.
// iSWAP is the case that shows it, canonical at (π/4, π/4, 0) for two rotations
// while the square-root search reaches it at (π/2, 3π/4, 3π/4), needing three.
//
// Three generators, each absorbed into the local factors:
//   SHIFT   exp(-i(π/2)·P⊗P) = -i(P⊗P), so moving one coordinate by π/2 costs a
//           local P on each wire and a global phase of -π/2.
//   NEGATE  conjugating by P⊗I flips the two coordinates whose Pauli
//           anticommutes with P and leaves the third alone.
//   SWAP    conjugating by a local Clifford transposes two coordinates.
void canonicalise_weyl(Parts& d, double order_atol) {
    // X, Y and Z, paired with k₀, k₁ and k₂.
    const std::array<Mat2, 3> P = {{
        {{{{0.0, 0.0}, {1.0, 0.0}}, {{1.0, 0.0}, {0.0, 0.0}}}},
        {{{{0.0, 0.0}, {0.0, -1.0}}, {{0.0, 1.0}, {0.0, 0.0}}}},
        {{{{1.0, 0.0}, {0.0, 0.0}}, {{0.0, 0.0}, {-1.0, 0.0}}}},
    }};
    constexpr double h = INV_SQRT2;
    const Mat2 S = {{{{1.0, 0.0}, {0.0, 0.0}}, {{0.0, 0.0}, {0.0, 1.0}}}};
    const Mat2 H = {{{{h, 0.0}, {h, 0.0}}, {{h, 0.0}, {-h, 0.0}}}};

    auto& k = d.k;
    const auto shift = [&](int i) {
        k[i] -= PI_2;
        d.phase -= PI_2;
        d.V0 = d.V0 * P[i];
        d.V1 = d.V1 * P[i];
    };
    const auto negate_other_two = [&](int i) {
        for (int j = 0; j < 3; ++j)
            if (j != i) k[j] = -k[j];
        d.V1 = d.V1 * P[i];
        d.W1 = P[i] * d.W1;
    };
    const auto swap_with_next = [&](int i) {
        const Mat2 C = (i == 0) ? S : S * H * S;
        const Mat2 C_adj = strict::adjoint(C);
        std::swap(k[i], k[i + 1]);
        d.V0 = d.V0 * C_adj;
        d.V1 = d.V1 * C_adj;
        d.W0 = C * d.W0;
        d.W1 = C * d.W1;
    };

    // Fold each coordinate into [-π/4, π/4). Four shifts return the local
    // factors and the phase to where they started while subtracting 2π, and a
    // 2π change in a coordinate is physically nothing (P⊗P has eigenvalues ±1,
    // so exp(-2πi·P⊗P) = I). Only n mod 4 shifts need applying; the rest comes
    // off the number without touching a matrix. The clamp removes the rounding
    // that can leave a coordinate one step past the end.
    for (int i = 0; i < 3; ++i) {
        const int n = static_cast<int>(std::floor((k[i] + PI_4) / PI_2));
        const int reps = ((n % 4) + 4) % 4;
        for (int r = 0; r < reps; ++r) shift(i);
        k[i] -= static_cast<double>(n - reps) * PI_2;
        k[i] = std::clamp(k[i], -PI_4, PI_4);
    }

    // Order by descending magnitude, then drive the two leading coordinates
    // non-negative. Negations arrive in pairs, so the trailing coordinate is
    // the one allowed to stay negative.
    for (int pass = 0; pass < 3; ++pass)
        for (int i = 0; i < 2; ++i)
            if (std::abs(k[i]) < std::abs(k[i + 1]) - order_atol) swap_with_next(i);

    if (k[0] < 0.0 && k[1] < 0.0)       negate_other_two(2);
    else if (k[0] < 0.0 && k[2] < 0.0)  negate_other_two(1);
    else if (k[1] < 0.0 && k[2] < 0.0)  negate_other_two(0);
    else if (k[0] < 0.0)                negate_other_two(1);
    else if (k[1] < 0.0)                negate_other_two(0);
}

// exp(-i(k₀·XX + k₁·YY + k₂·ZZ)). XX and YY both couple |00⟩ with |11⟩, where
// they have opposite signs, and |01⟩ with |10⟩, where they agree.
Mat4 interaction(const std::array<double, 3>& k) {
    const Cx even = strict::unit(-k[2]), odd = strict::unit(k[2]);
    const double minus = k[0] - k[1], plus = k[0] + k[1];
    Mat4 m;
    m.a[0][0] = m.a[3][3] = std::cos(minus) * even;
    m.a[0][3] = m.a[3][0] = Cx{0.0, -std::sin(minus)} * even;
    m.a[1][1] = m.a[2][2] = std::cos(plus) * odd;
    m.a[1][2] = m.a[2][1] = Cx{0.0, -std::sin(plus)} * odd;
    return m;
}

double worst_difference(const Mat4& x, const Mat4& y) {
    double worst = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            const double d = strict::norm_sq(x.a[i][j] - y.a[i][j]);
            // Written so that a NaN is kept, whatever follows it.
            if (!(d <= worst)) worst = d;
            if (std::isnan(worst)) return worst;
        }
    }
    return std::sqrt(worst);
}

}  // namespace

std::optional<KakCore> kak_core(const Complex128* U, double allowed,
                                double order_atol) {
    const Mat4 u = strict::load<4>(U);
    const Mat4 M = strict::magic_basis();
    const Mat4 M_adj = strict::adjoint(M);

    // SU(2)⊗SU(2) corresponds to SO(4) in the magic basis only for a gate of
    // determinant 1. The fourth root of the determinant is divided out, its
    // phase kept for the result.
    const Cx det = strict::determinant(u);
    const double root_phase = 0.25 * std::atan2(det.im, det.re);
    const double root_size = std::sqrt(std::sqrt(std::hypot(det.re, det.im)));
    const Cx scale = (1.0 / root_size) * strict::unit(-root_phase);
    Mat4 usu;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) usu.a[i][j] = scale * u.a[i][j];

    // Ud is real orthogonal exactly when U is local, so the decomposition is a
    // hunt for two real orthogonal factors, Ud = O_V·D·O_W with D diagonal
    // unitary. Squaring isolates O_W:
    //     S := UdᵀUd = O_Wᵀ·D²·O_W
    // so a Takagi factorisation S = O·Λ·Oᵀ with O real orthogonal delivers
    // O_W = Oᵀ and D² = Λ.
    //
    // Write S = A + iB with A, B real symmetric. S is unitary, and expanding
    // S*S = I gives AB = BA. Commuting real symmetric matrices share a real
    // orthonormal eigenbasis, so one real orthogonal O diagonalises both, with
    // no condition that the eigenvalues be distinct: CZ, iSWAP, SWAP and the
    // identity all repeat one.
    const Mat4 ud = M_adj * usu * M;
    const Mat4 s = strict::transpose(ud) * ud;
    double A[16], B[16], O[16];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            A[i * 4 + j] = s.a[i][j].re;
            B[i * 4 + j] = s.a[i][j].im;
        }
    }
    joint_diagonalise_4x4(A, B, O);

    // Half the phase of each diagonal entry of OᵀSO.
    std::array<double, 4> base;
    for (int c = 0; c < 4; ++c) {
        Cx lambda;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                lambda = lambda + (O[i * 4 + c] * O[j * 4 + c]) * s.a[i][j];
        base[c] = 0.5 * std::atan2(lambda.im, lambda.re);
    }

    // D is a SQUARE ROOT of Λ, so each diagonal entry carries an independent
    // sign, and O's columns carry an arbitrary order. Only one family of
    // (order, sign) choices puts D in the canonical magic-basis positions,
    //     d0 = -k₀ + k₁ - k₂        d2 =  k₀ + k₁ + k₂
    //     d1 = -k₀ - k₁ + k₂        d3 =  k₀ - k₁ - k₂
    // which invert to k₀ = (d2+d3)/2, k₁ = (d0+d2)/2, k₂ = (d1+d2)/2. Only in
    // that arrangement is M·D·M† the interaction.
    //
    // Substituting the inverse back into the forward map leaves a residual of
    // ±(Σd)/2 on every entry, so the whole consistency requirement collapses to
    // one scalar condition: Σd = 0 (mod 4π). A permutation cannot change a sum,
    // so it constrains only HOW MANY entries are sign-flipped, never which
    // ones. This is strictly stronger than det(D) = +1 (Σd = 0 mod 2π);
    // requiring only the weaker condition strands every operand whose phase sum
    // is π, iSWAP among them.
    constexpr double kFourPi = 2.0 * TWO_PI;
    // Slack on a whole-turn count, not on a physical quantity: the sum is a few
    // additions of values already accurate to a handful of ulps.
    constexpr double kTurnTol = 1e-9;
    const double sum_base = base[0] + base[1] + base[2] + base[3];

    std::array<int, 16> valid_masks{};
    int n_masks = 0;
    for (int mask = 0; mask < 16; ++mask) {
        int flips = 0;
        for (int b = 0; b < 4; ++b) flips += (mask >> b) & 1;
        const double turns = (sum_base + PI * flips) / kFourPi;
        if (std::abs(turns - std::round(turns)) < kTurnTol) valid_masks[n_masks++] = mask;
    }

    // Every surviving candidate is a CORRECT decomposition. They are ranked by
    // how many interaction rotations they cost, then by size: the reduction
    // below then has the least to move into the local factors.
    constexpr double kRankTol = 1e-10;
    std::array<int, 4> perm = {0, 1, 2, 3};
    std::array<int, 4> best_perm = perm;
    std::array<double, 4> best_d{};
    std::array<double, 3> best_k{};
    int best_nonzero = 4;
    double best_magnitude = 0.0;
    bool found = false;

    do {
        for (int mi = 0; mi < n_masks; ++mi) {
            std::array<double, 4> d;
            for (int j = 0; j < 4; ++j)
                d[j] = base[perm[j]] + (((valid_masks[mi] >> j) & 1) ? PI : 0.0);
            const std::array<double, 3> k = {(d[2] + d[3]) / 2.0, (d[0] + d[2]) / 2.0,
                                             (d[1] + d[2]) / 2.0};
            int nonzero = 0;
            double magnitude = 0.0;
            for (const double v : k) {
                if (std::abs(v) > kRankTol) ++nonzero;
                magnitude += std::abs(v);
            }
            if (!found || nonzero < best_nonzero ||
                (nonzero == best_nonzero && magnitude < best_magnitude - kRankTol)) {
                found = true;
                best_nonzero = nonzero;
                best_magnitude = magnitude;
                best_perm = perm;
                best_d = d;
                best_k = k;
            }
        }
    } while (std::next_permutation(perm.begin(), perm.end()));

    if (!found) return std::nullopt;

    double ow[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) ow[i][j] = O[i * 4 + best_perm[j]];

    // Both local factors must be SPECIAL orthogonal, since SU(2)⊗SU(2)
    // corresponds to SO(4) rather than O(4). det(O_V)·det(O_W) is pinned at
    // det(Ud)/det(D) = 1, so the two determinants always share a sign and one
    // column flip corrects both at once. The flip is free: it leaves
    // S = O·Λ·Oᵀ intact.
    if (determinant(ow) < 0.0)
        for (auto& row : ow) row[0] = -row[0];

    // O_W = Oᵀ and O_V = Ud·O·D⁻¹. O_V needs no realness check: G := Ud·O
    // satisfies GᵀG = Λ = D², so O_VᵀO_V = I, and O_V is unitary too, being a
    // product of unitaries. Complex-orthogonal AND unitary forces it real.
    Mat4 o_w, o_and_d;
    for (int j = 0; j < 4; ++j) {
        const Cx inverse = strict::unit(-best_d[j]);
        for (int i = 0; i < 4; ++i) {
            o_w.a[j][i] = {ow[i][j], 0.0};
            o_and_d.a[i][j] = ow[i][j] * inverse;
        }
    }
    const Mat4 W = M * o_w * M_adj;
    const Mat4 V = M * (ud * o_and_d) * M_adj;

    Parts parts;
    parts.phase = root_phase;
    parts.k = best_k;
    if (!tensor_factor(W, parts.W0, parts.W1) || !tensor_factor(V, parts.V0, parts.V1))
        return std::nullopt;
    canonicalise_weyl(parts, order_atol);

    const Mat4 product = strict::kron(parts.V1, parts.V0) * interaction(parts.k) *
                         strict::kron(parts.W1, parts.W0);
    const Cx phase = strict::unit(parts.phase);
    Mat4 rebuilt;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) rebuilt.a[i][j] = phase * product.a[i][j];
    const double error = worst_difference(rebuilt, u);
    if (!(error <= allowed)) return std::nullopt;  // a NaN is refused too

    KakCore out;
    out.phase = parts.phase;
    out.k = parts.k;
    out.W0 = strict::store(parts.W0);
    out.W1 = strict::store(parts.W1);
    out.V0 = strict::store(parts.V0);
    out.V1 = strict::store(parts.V1);
    out.rebuild_error = error;
    return out;
}

}  // namespace detail
}  // namespace lindblad
