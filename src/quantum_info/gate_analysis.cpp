// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// gate_analysis.cpp - the public analysis of a gate
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"

#include "kak.hpp"
#include "strict_matrix.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/optimizer.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/linalg.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::strict::Cx;
using detail::strict::Mat2;
using detail::strict::Mat4;

constexpr std::size_t kRows = 4;

// Refuses an operator whose data is not rows x rows finite entries.
//   ctx = the public function, named in a refusal
void check_entries(const Operator& op, std::size_t rows, const char* ctx) {
    detail::check_matrix_dim(op.data.size(), rows, ctx, "operator");
    for (std::size_t i = 0; i < op.data.size(); ++i) {
        if (!is_finite_strict(op.data[i].real) || !is_finite_strict(op.data[i].imag))
            detail::throw_structure(ctx, "entry (" + std::to_string(i / rows) + ", " +
                                             std::to_string(i % rows) +
                                             ") is not finite");
    }
}

// The entries of a two-qubit operator that has passed every check, repaired
// into `storage` when the options ask for that.
const Complex128* checked_gate(const Operator& op, const ValidationOptions& validation,
                               const char* ctx, std::vector<Complex128>& storage) {
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    if (rows != kRows)
        detail::throw_structure(ctx, "the operator must be on 2 qubits, got " +
                                         std::to_string(op.n_qubits));
    check_entries(op, rows, ctx);
    return detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();
}

// m·P for the Paulis, on a 2 x 2 row-major factor.
Mat2 times_x(const Mat2& m) {
    return {{{m.a[0][1], m.a[0][0]}, {m.a[1][1], m.a[1][0]}}};
}
Mat2 times_z(const Mat2& m) {
    return {{{m.a[0][0], -1.0 * m.a[0][1]}, {m.a[1][0], -1.0 * m.a[1][1]}}};
}
Mat2 y_times(const Mat2& m) {
    constexpr Cx minus_i{0.0, -1.0}, i{0.0, 1.0};
    return {{{minus_i * m.a[1][0], minus_i * m.a[1][1]}, {i * m.a[0][0], i * m.a[0][1]}}};
}

KakDecomposition decompose(const Operator& op, const KakOptions& options,
                           const char* ctx) {
    if (!is_finite_strict(options.boundary_atol) || options.boundary_atol < 0.0)
        detail::throw_structure(ctx, "boundary_atol must be finite and not negative, got " +
                                         detail::format_residual(options.boundary_atol));
    std::vector<Complex128> storage;
    const Complex128* U = checked_gate(op, options.validation, ctx, storage);

    // A matrix that misses unitarity by d is rebuilt from unitary factors to
    // within a small multiple of d. The cap refuses one for which that says
    // nothing.
    constexpr double kRounding = 256.0 * std::numeric_limits<double>::epsilon();
    constexpr double kPerDeviation = 8.0;
    constexpr double kCap = 1e-6;
    const double deviation = detail::unitarity_deviation(U, kRows);
    const double allowed = std::min(kRounding + kPerDeviation * deviation, kCap);
    const auto core = detail::kak_core(U, allowed, 0.0);
    if (!core)
        detail::raise<RuntimeFailure>(
            ctx, "no decomposition rebuilds the matrix to within " +
                     detail::format_residual(allowed) + " (" +
                     detail::UNITARITY.residual + " = " +
                     detail::format_residual(deviation) + ")");

    Mat2 W0 = detail::strict::load<2>(core->W0.data());
    Mat2 W1 = detail::strict::load<2>(core->W1.data());
    Mat2 V0 = detail::strict::load<2>(core->V0.data());
    Mat2 V1 = detail::strict::load<2>(core->V1.data());

    // Adding 0 makes a negative zero positive.
    WeylCoordinates k{core->k[0], core->k[1], core->k[2] + 0.0};

    // exp(-i·kx·XX) = -i·XX·exp(-i(kx - π/2)·XX), and conjugating by Y on qubit
    // 1 negates the coefficients of XX and ZZ. XY = iZ on qubit 1, which cancels
    // the -i, so the phase stays.
    if (k.kz < 0.0 && k.kx >= PI_4 - options.boundary_atol) {
        k = {PI_2 - k.kx, k.ky, -k.kz};
        V0 = times_x(V0);
        V1 = times_z(V1);
        W1 = y_times(W1);
    }

    KakDecomposition out;
    out.phase = std::remainder(core->phase, TWO_PI);
    out.k = k;
    out.W0 = detail::strict::store(W0);
    out.W1 = detail::strict::store(W1);
    out.V0 = detail::strict::store(V0);
    out.V1 = detail::strict::store(V1);
    return out;
}

// The index of the Pauli string that has an X on the qubits of `x`, a Z on those
// of `z` and a Y on those of both.
std::size_t pauli_index(std::size_t x, std::size_t z, int n_qubits) {
    std::size_t index = 0;
    for (int q = n_qubits - 1; q >= 0; --q) {
        const std::size_t has_x = x >> q & 1, has_z = z >> q & 1;
        index = index * 4 + (has_x ? 1 + has_z : 3 * has_z);
    }
    return index;
}

// Re(i^power · v)
double real_after_phase(Cx v, int power) {
    switch (power & 3) {
        case 0: return v.re;
        case 1: return -v.im;
        case 2: return -v.re;
        default: return v.im;
    }
}

// Replaces v[r] by Σ_s (-1)^popcount(r & s)·v[s], where v[s] is the s-th of
// `count` blocks of `block` entries and count is a power of two.
void sign_transform(Cx* v, std::size_t count, std::size_t block) {
    for (std::size_t half = 1; half < count; half *= 2) {
        for (std::size_t start = 0; start < count; start += 2 * half) {
            Cx* low = v + start * block;
            Cx* high = low + half * block;
            for (std::size_t i = 0; i < half * block; ++i) {
                const Cx a = low[i], b = high[i];
                low[i] = a + b;
                high[i] = a - b;
            }
        }
    }
}

// The entries R[P,Q] for every P that flips the qubits of xp and every Q that
// flips those of xq. With P|k> = i^|xp & zp|·(-1)^|zp & k|·|k ^ xp>, and Q alike,
//
//   R[P,Q] = i^(|xp & zp| + |xq & zq|) / 2^n
//            · Σ_bd (-1)^(|zp & b| + |zq & d|)·U[b, d ^ xq]·conj(U[b ^ xp, d])
//
// so one sign transform over b and one over d give all zp and zq together.
//   index   = pauli_index(x, z), at x·rows + z
//   scratch = rows x rows entries
void transfer_block(const Complex128* U, std::size_t rows, std::size_t xp, std::size_t xq,
                    const std::vector<std::size_t>& index, Cx* scratch, double* out) {
    for (std::size_t b = 0; b < rows; ++b) {
        const Complex128* left = U + b * rows;
        const Complex128* right = U + (b ^ xp) * rows;
        for (std::size_t d = 0; d < rows; ++d) {
            const Complex128 l = left[d ^ xq], r = right[d];
            scratch[b * rows + d] = Cx{l.real, l.imag} * Cx{r.real, -r.imag};
        }
    }
    sign_transform(scratch, rows, rows);
    for (std::size_t zp = 0; zp < rows; ++zp) sign_transform(scratch + zp * rows, rows, 1);

    const double scale = 1.0 / static_cast<double>(rows);
    for (std::size_t zp = 0; zp < rows; ++zp) {
        double* row = out + index[xp * rows + zp] * rows * rows;
        const int p_phase = std::popcount(xp & zp);
        for (std::size_t zq = 0; zq < rows; ++zq)
            row[index[xq * rows + zq]] =
                scale * real_after_phase(scratch[zp * rows + zq],
                                         p_phase + std::popcount(xq & zq));
    }
}

// Refuses a call that needs `need` bytes when that is over the cap.
void check_memory(std::uint64_t need, std::uint64_t max_memory_mb, const char* ctx) {
    const detail::MemoryCap cap = detail::resolve_memory_cap(max_memory_mb);
    if (need > cap.bytes)
        detail::raise<InvalidArgument>(
            ctx, "the call needs " + detail::bytes_text(need) + ", over the cap of " +
                     detail::bytes_text(cap.bytes) + " from " +
                     detail::memory_cap_source(cap, max_memory_mb));
}

// The rows of a random gate that takes `copies` matrices of its size to make.
std::size_t random_gate_rows(int n_qubits, std::uint64_t copies, const char* ctx) {
    if (n_qubits < 1)
        detail::throw_structure(ctx, "n_qubits must be at least 1, got " +
                                         std::to_string(n_qubits));
    const std::size_t rows = detail::matrix_rows(n_qubits, ctx);
    const std::uint64_t entries = std::uint64_t{rows} * rows;
    check_memory(detail::saturating_mul(copies, detail::complex_bytes(entries)), 0, ctx);
    return rows;
}

// Uniform in [0, 1), a multiple of 2^-53.
double next_unit(std::mt19937_64& rng) {
    return static_cast<double>(rng() >> 11) * 0x1p-53;
}

// Standard normal, by Box-Muller. The logarithm's argument is in (0, 1].
double next_gaussian(std::mt19937_64& rng) {
    const double u1 = 1.0 - next_unit(rng);
    const double u2 = next_unit(rng);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(TWO_PI * u2);
}

// A Haar unitary: the Q of a Gaussian matrix, with column i multiplied by the
// phase of R_ii. Q alone is not Haar: its phases follow the QR's own convention
// for the diagonal of R.
std::vector<Complex128> haar_unitary(std::size_t rows, std::mt19937_64& rng) {
    std::vector<Complex128> gaussian(rows * rows);
    for (Complex128& z : gaussian) {
        z.real = next_gaussian(rng);
        z.imag = next_gaussian(rng);
    }
    linalg::Qr qr = linalg::qr(gaussian, static_cast<int>(rows), static_cast<int>(rows));
    for (std::size_t j = 0; j < rows; ++j) {
        const Cx diagonal{qr.R[j * rows + j].real, qr.R[j * rows + j].imag};
        const double size = std::sqrt(detail::strict::norm_sq(diagonal));
        // A zero has no phase, and probability zero.
        if (size == 0.0) continue;
        const Cx phase{diagonal.re / size, diagonal.im / size};
        for (std::size_t i = 0; i < rows; ++i) {
            Complex128& z = qr.Q[i * rows + j];
            const Cx turned = Cx{z.real, z.imag} * phase;
            z.real = turned.re;
            z.imag = turned.im;
        }
    }
    return std::move(qr.Q);
}

}  // namespace

KakDecomposition kak_decomposition(const Operator& op, const KakOptions& options) {
    return decompose(op, options, "QuantumInfo::kak_decomposition");
}

WeylCoordinates weyl_coordinates(const Operator& op, const KakOptions& options) {
    return decompose(op, options, "QuantumInfo::weyl_coordinates").k;
}

MakhlinInvariants makhlin_invariants(const Operator& op,
                                     const ValidationOptions& validation) {
    constexpr const char* ctx = "QuantumInfo::makhlin_invariants";
    std::vector<Complex128> storage;
    const Mat4 u = detail::strict::load<4>(checked_gate(op, validation, ctx, storage));

    const Mat4 basis = detail::strict::magic_basis();
    const Mat4 b = detail::strict::adjoint(basis) * u * basis;
    const Mat4 m = detail::strict::transpose(b) * b;
    Cx trace, trace_of_square;
    for (int i = 0; i < 4; ++i) {
        trace = trace + m.a[i][i];
        for (int j = 0; j < 4; ++j)
            trace_of_square = trace_of_square + m.a[i][j] * m.a[j][i];
    }

    const Cx det = detail::strict::determinant(u);
    const double det_sq = detail::strict::norm_sq(det);
    const Cx trace_sq = trace * trace;
    const Cx inverse = (1.0 / det_sq) * detail::strict::conj(det);
    const Cx g1 = (1.0 / 16.0) * (trace_sq * inverse);
    const Cx g2 = 0.25 * ((trace_sq - trace_of_square) * inverse);
    // Below the smallest normal number the division has lost its digits, and an
    // infinite divisor would make both invariants 0.
    if (!(det_sq >= std::numeric_limits<double>::min()) || !is_finite_strict(det_sq) ||
        !is_finite_strict(g1.re) || !is_finite_strict(g1.im) || !is_finite_strict(g2.re))
        detail::raise<RuntimeFailure>(ctx, "the matrix has no invariants: |det U|² = " +
                                               detail::format_residual(det_sq));

    MakhlinInvariants out;
    out.g1 = Complex128(g1.re, g1.im);
    out.g2 = g2.re;
    return out;
}

PauliTransferMatrix pauli_transfer_matrix(const Operator& op,
                                          const TransferMatrixOptions& options) {
    constexpr const char* ctx = "QuantumInfo::pauli_transfer_matrix";
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    const int widest = max_transfer_qubits(options.qubit_limit);
    if (op.n_qubits > widest)
        detail::throw_structure(
            ctx, "the operator is on " + std::to_string(op.n_qubits) +
                     " qubits, over the limit of " + std::to_string(widest) +
                     (options.qubit_limit == QubitLimit::Enforce
                          ? " (QubitLimit::Lift allows " +
                                std::to_string(LIFTED_MAX_TRANSFER_QUBITS) + ")"
                          : ""));
    const detail::ScopedThreadCap thread_cap(options.max_parallel_threads, ctx);
    check_entries(op, rows, ctx);

    // One Pauli string per pair of masks, so as many strings as entries of U.
    const std::size_t strings = rows * rows;
    const std::size_t entries = strings * strings;
    const std::size_t grain = options.min_entries_per_thread == 0
                                  ? DEFAULT_MIN_TRANSFER_ENTRIES_PER_THREAD
                                  : options.min_entries_per_thread;
    const int team = static_cast<int>(
        std::clamp(entries / grain, std::size_t{1},
                   std::max(std::min(hw::available_threads(), strings), std::size_t{1})));

    // The result, one scratch block per thread, the index table and the copy a
    // repair makes.
    check_memory(entries * sizeof(double) +
                     strings * (static_cast<std::size_t>(team) * sizeof(Cx) +
                                sizeof(std::size_t) + sizeof(Complex128)),
                 options.max_memory_mb, ctx);

    std::vector<Complex128> storage;
    const Complex128* U =
        detail::check_unitary_fixing(op.data, rows, options.validation, ctx, storage).data();

    // An entry is a sum of 4^n products, each at most 2·largest² in either part.
    double largest = 0.0;
    for (std::size_t i = 0; i < strings; ++i)
        largest = std::max({largest, std::abs(U[i].real), std::abs(U[i].imag)});
    if (!is_finite_strict(2.0 * largest * largest * static_cast<double>(strings)))
        detail::raise<RuntimeFailure>(ctx, "the products of the entries could overflow: "
                                           "the largest is " +
                                               detail::format_residual(largest));

    std::vector<std::size_t> index(strings);
    for (std::size_t x = 0; x < rows; ++x)
        for (std::size_t z = 0; z < rows; ++z)
            index[x * rows + z] = pauli_index(x, z, op.n_qubits);

    PauliTransferMatrix out;
    out.n_qubits = op.n_qubits;
    out.data.resize(entries);
    std::vector<Cx> scratch(static_cast<std::size_t>(team) * strings);

    const detail::RegionPlacement placement =
        detail::region_placement(detail::TeamLayout::Unplaced, team > 1);
    #pragma omp parallel num_threads(team) if (team > 1)
    {
        detail::enter_region(placement);
        std::size_t thread = 0;
#ifdef _OPENMP
        thread = static_cast<std::size_t>(omp_get_thread_num());
#endif
        // Each pair of masks writes entries no other pair writes.
        #pragma omp for schedule(static)
        for (std::int64_t pair = 0; pair < static_cast<std::int64_t>(strings); ++pair) {
            const std::size_t at = static_cast<std::size_t>(pair);
            transfer_block(U, rows, at / rows, at % rows, index,
                           scratch.data() + thread * strings, out.data.data());
        }
    }
    return out;
}

Operator random_unitary(int n_qubits, std::uint64_t seed) {
    // The Gaussian matrix, Q and R in both storage orders, and the copy the QR
    // works on.
    constexpr std::uint64_t kCopies = 6;
    const std::size_t rows =
        random_gate_rows(n_qubits, kCopies, "QuantumInfo::random_unitary");
    std::mt19937_64 rng = detail::seeded_rng(seed);
    return Operator(haar_unitary(rows, rng), n_qubits);
}

Operator random_local_unitary(int n_qubits, std::uint64_t seed) {
    // The product so far and the next one, a quarter and all of the result.
    constexpr std::uint64_t kCopies = 2;
    random_gate_rows(n_qubits, kCopies, "QuantumInfo::random_local_unitary");
    std::mt19937_64 rng = detail::seeded_rng(seed);

    std::vector<Complex128> gate{Complex128(1.0, 0.0)};
    std::size_t rows = 1;
    for (int q = 0; q < n_qubits; ++q) {
        const std::vector<Complex128> factor = haar_unitary(2, rng);
        std::vector<Complex128> wider(4 * rows * rows);
        for (std::size_t i = 0; i < 2 * rows; ++i) {
            for (std::size_t j = 0; j < 2 * rows; ++j) {
                const Complex128& high = factor[(i / rows) * 2 + j / rows];
                const Complex128& low = gate[(i % rows) * rows + j % rows];
                const Cx product = Cx{high.real, high.imag} * Cx{low.real, low.imag};
                wider[i * 2 * rows + j].real = product.re;
                wider[i * 2 * rows + j].imag = product.im;
            }
        }
        gate = std::move(wider);
        rows *= 2;
    }
    return Operator(std::move(gate), n_qubits);
}

}  // namespace QuantumInfo
}  // namespace lindblad
