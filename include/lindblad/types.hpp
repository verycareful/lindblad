// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/constants.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <new>
#include <vector>

#if defined(_MSC_VER)
#  include <intrin.h>
#endif

namespace lindblad {

// =============================================================================
// Cross-platform macros for compiler intrinsics
// =============================================================================

// Population count for 64-bit integers — used in Pauli expectation values
#if defined(_MSC_VER)
#  define LINDBLAD_POPCOUNT64(x) static_cast<int>(__popcnt64(x))
#else
#  define LINDBLAD_POPCOUNT64(x) __builtin_popcountll(x)
#endif

// Note on OpenMP pragmas:
// MSVC uses OpenMP 2.0 (legacy) and silently ignores unrecognised pragma clauses
// like the aligned() clause on #pragma omp simd (OpenMP 4.0+).
// We use conditional compilation to remove the pragma on MSVC; GCC/Clang use it.

// =============================================================================
// is_finite_strict / quiet_nan_strict - non-finite detection by bit pattern
// =============================================================================
// Finiteness read straight off the IEEE-754 exponent field (finite iff those
// eleven bits are not all ones), and a quiet NaN built from the matching
// pattern. One integer compare each, no <cmath> call, and no dependence on how
// the standard library spells the classification.
//
// Both are correct only while the build omits -ffinite-math-only. Under that
// flag clang attaches nofpclass(nan inf) to floating-point parameters and
// return values, so a NaN crossing ANY function boundary is poison, and poison
// reads back as whatever occupies the register, inconsistently between uses.
// The caller forms that poison before the call, so the body below cannot
// recover it however it is written. The CMake flag list therefore pairs
// -ffast-math with -fno-finite-math-only.
//
// Use is_finite_strict for every guard whose job is to DETECT a non-finite
// value, and quiet_nan_strict for every marker whose job is to BE detectably
// non-finite. Do not use +/-infinity as a comparison seed (best-so-far, lower
// bound); an explicit bool flag is correct there, since a seed exists precisely
// to lose its first comparison.
inline bool is_finite_strict(double x) noexcept {
    std::uint64_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return (bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

// Built from the bit pattern rather than from
// std::numeric_limits<double>::quiet_NaN(), so the marker does not depend on
// the library constant being materialised.
inline double quiet_nan_strict() noexcept {
    constexpr std::uint64_t kQuietNaNBits = 0x7FF8000000000000ULL;
    double x;
    std::memcpy(&x, &kQuietNaNBits, sizeof x);
    return x;
}

// =============================================================================
// is_normalizable - is there a norm here that can be divided out?
// =============================================================================
// Normalising a state divides every amplitude by its norm (a density matrix, by
// its trace). That is meaningful only while the norm is a real positive number
// carrying information, and two states have no repair at all:
//
//   - the zero state: there is no direction to normalize toward, and the
//     division is by zero;
//   - a non-finite state: the norm is NaN, and dividing by it spreads the NaN
//     across every amplitude rather than removing it.
//
// The floor is machine epsilon rather than a chosen decimal. Epsilon is the
// spacing of doubles at 1.0, so a norm at or below it is not distinguishable
// from zero at the scale a normalized state occupies; scaling such a state up
// to unit norm would manufacture a direction out of rounding error rather than
// recover one. Callers pass the norm, not its square.
inline bool is_normalizable(double norm) noexcept {
    return is_finite_strict(norm) &&
           norm > std::numeric_limits<double>::epsilon();
}

// =============================================================================
// Complex128 — SIMD-friendly complex number with explicit memory layout
// =============================================================================
// Do NOT use std::complex<double> for the hot path.
// It generates suboptimal SIMD code due to strict aliasing rules.

struct alignas(16) Complex128 {
    double real = 0.0;
    double imag = 0.0;

    constexpr Complex128() noexcept = default;
    constexpr Complex128(double r, double i) noexcept : real(r), imag(i) {}
    constexpr explicit Complex128(double r) noexcept : real(r), imag(0.0) {}

    // Arithmetic
    inline constexpr Complex128 operator+(const Complex128& other) const noexcept {
        return {real + other.real, imag + other.imag};
    }

    inline constexpr Complex128 operator-(const Complex128& other) const noexcept {
        return {real - other.real, imag - other.imag};
    }

    inline constexpr Complex128 operator*(const Complex128& other) const noexcept {
        return {
            real * other.real - imag * other.imag,
            real * other.imag + imag * other.real
        };
    }

    inline constexpr Complex128 operator*(double scalar) const noexcept {
        return {real * scalar, imag * scalar};
    }

    inline constexpr Complex128 operator/(double scalar) const noexcept {
        return {real / scalar, imag / scalar};
    }

    inline constexpr Complex128& operator+=(const Complex128& other) noexcept {
        real += other.real;
        imag += other.imag;
        return *this;
    }

    inline constexpr Complex128& operator-=(const Complex128& other) noexcept {
        real -= other.real;
        imag -= other.imag;
        return *this;
    }

    inline constexpr Complex128& operator*=(const Complex128& other) noexcept {
        double r = real * other.real - imag * other.imag;
        double i = real * other.imag + imag * other.real;
        real = r;
        imag = i;
        return *this;
    }

    inline constexpr Complex128& operator*=(double scalar) noexcept {
        real *= scalar;
        imag *= scalar;
        return *this;
    }

    inline constexpr Complex128 operator-() const noexcept {
        return {-real, -imag};
    }

    inline constexpr bool operator==(const Complex128& other) const noexcept {
        return real == other.real && imag == other.imag;
    }

    inline constexpr bool operator!=(const Complex128& other) const noexcept {
        return !(*this == other);
    }

    // Conjugate
    inline constexpr Complex128 conj() const noexcept {
        return {real, -imag};
    }

    // Magnitude squared
    inline constexpr double norm_sq() const noexcept {
        return real * real + imag * imag;
    }

    // Magnitude
    inline double norm() const noexcept {
        return std::sqrt(norm_sq());
    }

    // Phase angle
    inline double arg() const noexcept {
        return std::atan2(imag, real);
    }

    // Polar form: r * exp(i*theta)
    static inline Complex128 polar(double r, double theta) noexcept {
        return {r * std::cos(theta), r * std::sin(theta)};
    }

    // exp(i*theta)
    static inline Complex128 exp_i(double theta) noexcept {
        return {std::cos(theta), std::sin(theta)};
    }
};

// Free function scalar * Complex128
inline constexpr Complex128 operator*(double scalar, const Complex128& c) noexcept {
    return {scalar * c.real, scalar * c.imag};
}

// =============================================================================
// Aligned memory allocation — cross-platform wrappers
// =============================================================================
// 64-byte alignment required for AVX-512

constexpr size_t CACHE_LINE_SIZE = 64;

// alignment = a power of two, at least CACHE_LINE_SIZE
inline double* aligned_alloc_doubles(size_t count, size_t alignment = CACHE_LINE_SIZE) {
    void* ptr = nullptr;
    size_t bytes = count * sizeof(double);
    // Ensure allocation is a multiple of alignment
    if (bytes % alignment != 0) {
        bytes = ((bytes / alignment) + 1) * alignment;
    }
#if defined(_MSC_VER)
    ptr = _aligned_malloc(bytes, alignment);
#else
    ptr = std::aligned_alloc(alignment, bytes);
#endif
    if (!ptr) throw std::bad_alloc();
    return static_cast<double*>(ptr);
}

inline void aligned_free(void* ptr) noexcept {
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// =============================================================================
// SVDMethod - which factorisation a bond split asks for
// =============================================================================
// The values name ALGORITHMS, prefixed by provider only where two providers
// offer the same algorithm. Unprefixed names are autonne's kernels
// (shek014/autonne, fetched by the build); the Eigen-prefixed names are
// Eigen's, kept selectable so a caller can hold the two providers against
// each other on their own workload.
//
// BDC is the DEFAULT on both the qubit and qudit MPS. autonne's
// divide-and-conquer runs Householder bidiagonalisation and Gu-Eisenstat's
// secular-equation merge with deflation, is O(n^3) with a constant the spectrum
// barely moves, and returns orthonormal factors by construction. Its accuracy
// promise is absolute, |s_i - s_i(true)| <= 64 * max(rows, cols) * eps * s_max,
// which is what a bond split truncating on weight needs; measured on a 128x128
// decaying spectrum it is 2.7x faster than Jacobi and no faster on a flat one.
//
// Jacobi is autonne's one-sided cyclic Jacobi. Slower as the block grows and
// the spectrum decays, but RELATIVELY accurate on every singular value down to
// a column floor of 2^-500, so it resolves the tail of a graded spectrum that
// an absolute bound treats as noise. It is also the ladder's first rescue when
// the primary factorisation fails verification (see detail/svd_truncate.hpp),
// because it reaches the same answer by an independent road.
//
// EigenJacobi and EigenBDC are Eigen's JacobiSVD and BDCSVD, run through the
// strict-FP translation unit in src/eigen_backend.cpp. Every kernel is
// available in every build, so the public API does not change shape with the
// build configuration. Selecting either Jacobi emits a one-time note per MPS
// layer that it is the slower algorithm, and selecting EigenBDC emits one
// saying it is in force, since it is not the default either.
enum class SVDMethod { Jacobi, BDC, EigenJacobi, EigenBDC };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(SVDMethod m) noexcept {
    switch (m) {
        case SVDMethod::Jacobi:      return "Jacobi";
        case SVDMethod::BDC:         return "BDC";
        case SVDMethod::EigenJacobi: return "EigenJacobi";
        case SVDMethod::EigenBDC:    return "EigenBDC";
    }
    return "SVDMethod(?)";
}

// =============================================================================
// SvdRejection - what a bond split does with a factorisation it rejects
// =============================================================================
// Every factorisation a bond split receives is verified before it is used (see
// detail/svd_truncate.hpp): its kept factors must be finite and must rebuild
// the block to within the truncation it reports plus the backward error a
// stable SVD is allowed. A kernel can also decline a block and return nothing.
//
// Fix, the DEFAULT, repairs a rejection by descending the ladder: autonne's
// Jacobi (skipped when Jacobi was the kernel that failed), then the Gram route
// when svd_accept_gram allows it, each candidate verified the same way. A
// split that no permitted rung repairs throws. A repaired split is as
// trustworthy as one the kernel got right, so the answer is intact.
//
// Throw ends the run with RuntimeFailure at the first rejection, for a caller
// who would rather stop than take a tensor from a kernel they did not name.
//
// Ignore uses a rejected factorisation as it is. WARNING: it reports nothing,
// neither a note that it is in force nor a warning when it uses one, whatever
// SvdReport says. The state built from such a factorisation is UNVERIFIED, so
// amplitudes, counts and expectation values can all be wrong. The only trace is
// on the chain: ignored_rejection_count() is above zero, and the fidelity
// figures are withdrawn, since they would describe a factorisation that did
// not happen. For linalg::svd it is the result's `verified` field. A kernel that returned nothing still leaves nothing to use, so
// that case descends the ladder as under Fix, and whatever the first rung to
// produce a factorisation gives is used, verified or not. A non-finite entry
// carried into the chain is still refused where every state's is: at a
// collapse or a sample, and in the final state.
//
// Throw is not the default and emits a one-time note per MPS layer saying so.
enum class SvdRejection { Fix, Throw, Ignore };

constexpr const char* to_string(SvdRejection r) noexcept {
    switch (r) {
        case SvdRejection::Fix:    return "Fix";
        case SvdRejection::Throw:  return "Throw";
        case SvdRejection::Ignore: return "Ignore";
    }
    return "SvdRejection(?)";
}

// =============================================================================
// SvdReport - how a repaired rejection is reported
// =============================================================================
// Read only when SvdRejection::Fix descends the ladder: Throw ends the run
// before there is anything to report, and Ignore reports nothing. Warn, the
// DEFAULT, emits one warning per rung taken, naming the layer, the block shape,
// the kernel and what verification found.
// Silent emits none. Either way every repair and every unverified use is
// counted on the chain (jacobi_rescue_count(), gram_fallback_count(),
// ignored_rejection_count()). Silent is not the default and emits a one-time
// note per MPS layer saying so.
enum class SvdReport { Warn, Silent };

constexpr const char* to_string(SvdReport r) noexcept {
    switch (r) {
        case SvdReport::Warn:   return "Warn";
        case SvdReport::Silent: return "Silent";
    }
    return "SvdReport(?)";
}

// Default weight cutoff of both MPS layers: a bond split may discard at most
// this fraction of its block's weight (Σ sigma²). It sits at the relative
// accuracy to which a double-precision sum of weights is known, so at the
// default a split removes exact rank deficiency and weight its block's own
// total cannot distinguish from rounding, and does not compress. A caller who
// wants compression raises the cutoff, and CanonicalForm::Auto reads any value
// above this one as that request.
inline constexpr double MPS_DEFAULT_CUTOFF = 1e-16;

// The bond cap a QuditMPS and the qudit algorithms that build one start from.
inline constexpr int QUDIT_MPS_DEFAULT_BOND_DIM = 64;

// =============================================================================
// LossResponse - what an MPS run does once truncation has discarded too much
// =============================================================================
// A chain that needs more bonds than its cap allows is truncated, and its
// answers move away from the exact ones. The loss of a chain is the estimated
// share of the state its splits have discarded so far
// (MPSState::discarded_share), from 0, nothing, to 1. A run compares it with
// the simulator's max_loss, and this decides what follows when it is larger.
// A QuditMPS is driven operation by operation and has no end of a run, so it
// compares after every operation that can truncate: Throw stops at that
// operation, and Warn reports there, once per chain.
//
//   Throw  = stop at the instruction that passed the limit, with
//            RuntimeFailure. For a caller who would rather have no answer than
//            an approximate one.
//   Warn   = finish, then emit one warning naming the loss. The default:
//            truncation is often what an MPS run is asked for, and a run that
//            went past what was accepted still has to say so.
//   Ignore = say nothing, however much was discarded. WARNING: the answers can
//            be far from the exact ones and nothing is thrown or emitted. The
//            only trace is the loss in the result, which the caller has to read.
//
// The limit is compared with the estimate and not with the guaranteed bound
// (MPSState::fidelity_lower_bound), which reaches 0 on circuits whose counts
// are still nearly all right.
enum class LossResponse { Throw, Warn, Ignore };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(LossResponse r) noexcept {
    switch (r) {
        case LossResponse::Throw:  return "Throw";
        case LossResponse::Warn:   return "Warn";
        case LossResponse::Ignore: return "Ignore";
    }
    return "LossResponse(?)";
}

// Named values for max_loss; any other value in [0, 1] is accepted too.
inline constexpr double MPS_LOSS_STRICT = 1e-6;
inline constexpr double MPS_LOSS_DEFAULT = 0.01;
inline constexpr double MPS_LOSS_LENIENT = 0.1;

// =============================================================================
// CanonicalForm - when an MPS restores canonical gauge before a bond split
// =============================================================================
// A bond split truncates on the singular values of a two-site block. Those are
// the state's Schmidt coefficients only in mixed canonical form centred on the
// block: every site to its left left-orthonormal, every site to its right
// right-orthonormal. In any other gauge the block's spectrum is weighted by the
// environments on either side, so a cap or a cutoff applied to it keeps and
// drops the wrong directions, and the weight it reports discarding is not a
// fraction of the state.
//
// Both MPS layers track which sites are orthonormal (MPSState::open_span) and
// move the orthogonality centre with QR and LQ steps, which never truncate.
// The policy decides which splits pay for that move.
//
//   Always = every split. The default.
//   Auto   = only the splits that can discard real weight: those where the
//            bond cap can bind, because the block's rank bound
//            min(d chi_L, d chi_R) exceeds max_bond_dim, and every split once
//            the cutoff is above MPS_DEFAULT_CUTOFF. Any other split runs where
//            the chain stands and skips the QR steps. Its truncation is still
//            sound, since it drops only exact rank deficiency (the same in
//            every gauge) and weight below the resolution of its block's
//            total, but it keeps too much: a direction that is rounding noise
//            in the state can carry real weight in a block weighted by an
//            uncentred environment, and survives the cutoff there.
//
// That surplus is why Always is the default. The bonds Auto keeps grow wider
// than the state needs, and the extra rank costs more in every later split
// than the QR steps it saved. On a 16-qubit brickwork at an exact cap, Auto
// ends with a middle bond of 256 where Always ends with 143 at the same
// fidelity, and runs 1.9x slower; where the cap binds, the two agree to within
// a few percent. Auto stays selectable for a workload that measures otherwise.
//
// Measurement, reset and sampling move the centre under both policies: each
// reads one site's marginals, which is a local read only at the centre.
enum class CanonicalForm { Auto, Always };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(CanonicalForm f) noexcept {
    switch (f) {
        case CanonicalForm::Auto:   return "Auto";
        case CanonicalForm::Always: return "Always";
    }
    return "CanonicalForm(?)";
}

// =============================================================================
// UncheckedGates - what an MPS does with a gate no policy measured
// =============================================================================
// Both MPS layers keep two records that let them answer cheaply, and both rest
// on every gate being unitary:
//
//   - which sites are orthonormal (MPSState::open_span). A read of the norm, a
//     marginal, a measurement or a sample touches only the centre because every
//     other site is known orthonormal; a non-unitary matrix on such a site
//     breaks that, and every later read returns a number that is not the
//     chain's.
//   - the fidelity ledger (detail::FidelityLedger). Its bound is derived for
//     unitary gates between splits; after a non-unitary one its figures no
//     longer mean anything.
//
// So after every gate the chain needs to know whether the matrix it applied is
// unitary to DEFAULT_PHYSICAL_ATOL. When it is not, a single-site gate on a site
// outside the open span widens the span over that site, so the next move of
// the centre sweeps it, and any gate invalidates the ledger, as a collapse
// does. The matrix is still applied exactly as given and nothing is reported:
// this is the chain keeping its own records, not a judgement of the operand.
//
// Under Throw, Warn or Repair::Attempt the policy measures the matrix anyway,
// so the answer is there whatever this setting says. The one policy that
// measures nothing, Ignore with Repair::None, leaves it to this setting:
//
//   Track         = measure the matrix for the records. The default: the
//                   caller asked for the operand not to be judged, not for the
//                   chain's later reads to be wrong.
//   AssumeUnitary = take the matrix to be unitary and measure nothing. The
//                   cheapest route, for a caller who knows their matrices are
//                   unitary; if one is not, the chain's reads and fidelity
//                   figures come out wrong and the caller has accepted that.
//
// A collapse is not a gate and this setting does not reach it: the projection
// onto an outcome is the library's own non-unitary step, and it invalidates the
// ledger under both. Gates the library builds itself are unitary by
// construction and are never measured.
enum class UncheckedGates { Track, AssumeUnitary };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(UncheckedGates g) noexcept {
    switch (g) {
        case UncheckedGates::Track:         return "Track";
        case UncheckedGates::AssumeUnitary: return "AssumeUnitary";
    }
    return "UncheckedGates(?)";
}

// =============================================================================
// PrefixReuse - whether a dense per-shot run keeps a copy of its shared start
// =============================================================================
// A run that samples shot by shot (a mid-circuit measurement, feedforward, or
// a RESET that can change the state) repeats, in every shot, everything before
// its first MEASURE, RESET or conditioned instruction. That stretch draws
// nothing, so it can run once into a snapshot every shot copies, with the
// random stream, and so the seeded counts, exactly those of a rerun. What the
// snapshot costs is one more full state held for the run: 16 * 2^n bytes for
// the statevector simulator, 16 * 4^n for the density-matrix simulator. The
// MPS and Clifford backends take their snapshot under Hardware and Manual
// alike, since a chain or a tableau is small beside the gates it saves.
//
//   Hardware = take it when the memory the operating system reports available
//              at that moment (hw::available_memory_bytes) is at least twice
//              the snapshot, so the machine keeps as much free as the copy
//              takes, and the run still fits its memory cap (max_memory_mb,
//              or the automatic cap when that is 0). No reading means no
//              snapshot. The default.
//   Manual   = take it when the run, snapshot included, fits its memory cap.
//   Off      = never; every shot reruns its prefix.
//
// An observed run never takes one, whatever this says: anchors inside the
// prefix fire once per shot with that shot's index.
enum class PrefixReuse { Hardware, Manual, Off };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(PrefixReuse r) noexcept {
    switch (r) {
        case PrefixReuse::Hardware: return "Hardware";
        case PrefixReuse::Manual:   return "Manual";
        case PrefixReuse::Off:      return "Off";
    }
    return "PrefixReuse(?)";
}

// =============================================================================
// ShotMemory - how a run's shot threads share its memory cap
// =============================================================================
// A run that walks its shots one by one runs them across a team of threads,
// each holding its own working state (and its own scratch) beside what the run
// already holds. max_parallel_shots chooses the team (0 = automatic, 1 =
// serial, k >= 2 = at most k); this chooses how the team meets the run's memory
// cap (max_memory_mb, or the automatic cap when that is 0).
//
//   Shrink        = the team shrinks to as many working states as fit beside
//                   what the run holds, never below one. A run that fits
//                   serially is never refused because of its threads. The
//                   default.
//   FixedShare    = the team is the one asked for, and the cap left after what
//                   the run holds is split evenly across it: every thread is
//                   held to its own share, and a thread whose state outgrows
//                   its share fails the run. For a backend whose state has a
//                   fixed size, a share smaller than one state is refused
//                   before the first shot.
//   SerialIfShort = the whole team asked for fits, or the run is serial.
//   Exact         = exactly the team asked for (max_parallel_shots must then
//                   be set), refused before the first shot when its states do
//                   not fit.
//
// The counts a seeded run produces do not depend on the team, so this changes
// only how fast a run goes and how much memory it holds.
enum class ShotMemory { Shrink, FixedShare, SerialIfShort, Exact };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(ShotMemory m) noexcept {
    switch (m) {
        case ShotMemory::Shrink:        return "Shrink";
        case ShotMemory::FixedShare:    return "FixedShare";
        case ShotMemory::SerialIfShort: return "SerialIfShort";
        case ShotMemory::Exact:         return "Exact";
    }
    return "ShotMemory(?)";
}

// =============================================================================
// ShotCounting - how a run sampled shot by shot keeps its counts
// =============================================================================
// Every mode gives the same counts; only the bookkeeping, and so the speed,
// differs. Shots are counted per chunk (the chunks below) and the chunks'
// counts are merged in chunk order under one lock, so on a team the merge is
// serial work as long as the outcomes are many. Two costs trade off:
//
//   - an integer key (the register packed into 64 bits) is cheap to count
//     and to merge, but its string is built when the run hands its counts
//     back, on one thread, once per distinct outcome;
//   - a string key costs a string per shot, built on the shot's own thread,
//     and merges by moving the string's entry, so the serial merge builds
//     nothing.
//
// Integer keys win when outcomes repeat (few strings to build at the end);
// string keys win when nearly every outcome is distinct (the end would build
// one per shot, serially).
//
//   Auto           = chosen per chunk by each shot thread from its last chunk:
//                    when more than shot_counting_distinct_fraction of that
//                    chunk's shots were distinct outcomes, its counts go under
//                    their strings at once (on that thread) and the next chunk
//                    is counted under strings; otherwise under integers. A
//                    thread's first chunk is counted under integers. The
//                    default.
//   Packed         = integer keys throughout; the strings are built at the
//                    end.
//   PackedPerChunk = integer keys within a chunk; each shot thread puts its
//                    chunk under strings when the chunk ends, so the merge
//                    builds none. A run on one thread builds them at the end.
//   Strings        = a string key for every shot.
//
// A register wider than 64 clbits is counted under strings in every mode.
enum class ShotCounting { Auto, Packed, PackedPerChunk, Strings };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(ShotCounting m) noexcept {
    switch (m) {
        case ShotCounting::Auto:           return "Auto";
        case ShotCounting::Packed:         return "Packed";
        case ShotCounting::PackedPerChunk: return "PackedPerChunk";
        case ShotCounting::Strings:        return "Strings";
    }
    return "ShotCounting(?)";
}

// ShotCounting::Auto counts a thread's next chunk under strings when more than
// this fraction of its last chunk's shots were distinct outcomes. Options::
// shot_counting_distinct_fraction = 0 selects it; a caller's value lies in
// (0, 1]. At 1 a chunk can never exceed it, so Auto counts as Packed.
//
// The value is measured, on a Ryzen 9 7900X (24 threads, pinned, teams of 1, 6,
// 12 and 24) over 14 runs: statevector and density-matrix rounds, density-matrix
// terminal sampling, and Clifford Slab, PerShot and mid-circuit runs, with 16 to
// 10^6 distinct outcomes. Auto is within 5% of the fastest of the four modes on
// 54 of the 56 run and team pairs.
//
// Two limits are known. On a team, a chunk of SHOT_CHUNK_TARGET shots is judged
// by its own distinct outcomes, which overstates how distinct the whole run is:
// a statevector run of 10^5 shots with 2413 distinct outcomes looks about 90%
// distinct to each chunk, so it is counted under strings, which costs 20% on a
// 24-thread team of a 10 ms run (9.9 ms against 11.8 ms) and 1% or less on
// teams of 6 and 12. Setting ShotCounting::Packed removes it. And on a
// 24-thread Clifford Slab run of 10^5 shots at 50 qubits, PackedPerChunk is 13%
// faster than Auto (12.7 ms against 14.4 ms), both well ahead of the Packed
// merge.
inline constexpr double SHOT_COUNTING_DISTINCT_FRACTION = 0.5;

// =============================================================================
// Shot chunks - the unit a shot thread takes, and its random stream
// =============================================================================
// The shots of a run are cut into chunks of
//
//   chunk = ceil(shots / SHOT_CHUNK_TARGET)
//
// consecutive shots, so a run has at most SHOT_CHUNK_TARGET chunks. Each chunk
// draws from its own random stream (ShotRng in shot_rng.hpp), started from the
// run's seed and the chunk's index, and a thread always runs a whole chunk, so
// a seeded run gives the same counts on any number of threads: the chunks and
// their streams depend on the shot count only.
//
// The value is measured. When a run's shots run on more than one thread, every
// chunk's counts are merged in chunk order under one lock, which cost 0.5 to
// 0.7 us of wall time per chunk on a 24-thread machine whatever the chunk's
// size, so the chunk count is a fixed cost of a parallel run: about 0.35 ms at
// 512. 512 chunks still balance a team well: 21 or 22 chunks per thread at 24
// threads, and whole numbers of chunks per thread up to 128 threads. A run on
// one thread keeps one counts map across its chunks and pays nothing per
// chunk.
inline constexpr int SHOT_CHUNK_TARGET = 512;

// =============================================================================
// Automatic shot teams - when a run's shots go across threads
// =============================================================================
// With max_parallel_shots = 0, a run's shots run across threads only when at
// least SHOT_TEAM_MIN_CACHED_STATES of its per-thread working states fit in one
// last-level-cache instance (hw::llc_bytes); the team is then the one that
// costs the least on the machine (shot_model.hpp: the cost of starting a team,
// the time per amplitude at its size, the chunks it cannot divide evenly and
// the in-order merge). Below that, each shot thread would stream its
// own state from memory with its gates on one thread, and the run is faster
// with its shots one after another and every gate threaded, or with a few
// shots side by side, each on a kernel team inside one L3 domain
// (shot_split.hpp), whichever is timed faster. A run moves the margin
// with Options::shot_team_min_cached_states (0 keeps this value).
//
// The value is measured: on a 32 MiB-L3 part with 24 threads, statevector runs
// sampled shot by shot (a mid-circuit measurement, and three rounds of
// measuring every qubit) ran 10 to 18 times faster across shot threads up to
// 16 qubits and 1.3 to 1.7 times faster at 18 qubits (8 states per cache), but
// 0.4 to 0.9 times as fast at 19 (4 states) and 0.2 to 0.4 at 20 (2), whatever
// the team. Whether the shots go across threads is decided by one cache
// instance (above); how many threads they take is decided by the caches
// together (SHOT_TEAM_CACHE_SHARE_PERCENT, below).
inline constexpr std::size_t SHOT_TEAM_MIN_CACHED_STATES = 8;

// An automatic team also holds no more per-thread states than this share of
// the machine's last-level cache holds, instance by instance (hw::llc_bytes
// each, hw::llc_domains), as a percentage, and no instance holds more states
// than it has processors. Threads spread over every cache
// instance keep their states resident only while the states fit the caches
// together; past that each thread streams its own state from memory and the
// team runs slower than fewer threads. Applies to the automatic rule only: a
// team the caller names is never cut.
//
// The value is measured: statevector runs sampled shot by shot with no shared
// prefix, 200 shots of 17 and 18 qubits on a 24-thread part with two 32 MiB
// caches, left to the operating system's placement. At 18 qubits (4 MiB a
// state) the speedup over one thread with every gate threaded rose to 9.0 at
// 12 threads (48 MiB, 75 percent of the 64 MiB) and fell to 6.7 at 16 (all of
// it), 2.4 at 20 and 1.0 at 24. At 17 qubits it rose to 15 at 24 threads
// (48 MiB). With the cap, 18 qubits runs 8.7 times faster than one thread with
// shots of 20 layers (it was 1.0) and 7.8 times with shots that replay a shared
// prefix (it was 2.0); the 17-qubit and narrower rows are unchanged.
//
// The cap assumes the operating system spreads the threads over the cache
// instances, as it does by default. Threads the caller has pinned into one
// instance keep all their states in that one cache, which the cap does not
// see.
inline constexpr std::size_t SHOT_TEAM_CACHE_SHARE_PERCENT = 75;

// =============================================================================
// QubitLimit - how wide a register a dense representation may be
// =============================================================================
// Enforce keeps the default ceilings, sized so a dense state fits a
// workstation. Lift raises the statevector ceilings to LIFTED_MAX_QUBITS, the
// widest statevector whose byte count (16 * 2^n) fits 64 bits, and the MPS
// dense fallback to LIFTED_MPS_DENSE_MAX_QUBITS; nothing lifts either.
// Lifting never bypasses the memory check.
//
// The MPS ceiling is lower because the fallback rebuilds the chain by
// factorising a 2 x 2^(n-1) block, and the factorisation takes its dimensions
// as int: 2^30 columns (n = 31) is the widest block it can address.
enum class QubitLimit { Enforce, Lift };

inline constexpr int ENFORCED_MAX_QUBITS = 30;
inline constexpr int ENFORCED_MPS_DENSE_MAX_QUBITS = 25;
inline constexpr int LIFTED_MAX_QUBITS = 59;
inline constexpr int LIFTED_MPS_DENSE_MAX_QUBITS = 31;

// The widest statevector a limit allows, and the widest register the MPS
// backend may expand into a dense array (a gate over three or more qubits, a
// statevector read).
inline constexpr int max_statevector_qubits(QubitLimit limit) {
    return limit == QubitLimit::Lift ? LIFTED_MAX_QUBITS : ENFORCED_MAX_QUBITS;
}
inline constexpr int max_mps_dense_qubits(QubitLimit limit) {
    return limit == QubitLimit::Lift ? LIFTED_MPS_DENSE_MAX_QUBITS
                                     : ENFORCED_MPS_DENSE_MAX_QUBITS;
}

// max_memory_mb values. 0 means automatic (the machine's available memory,
// else FALLBACK_MEMORY_CAP_MB). NO_MEMORY_CAP is only ever passed by a
// caller, to say there is no cap.
inline constexpr std::uint64_t NO_MEMORY_CAP = std::numeric_limits<std::uint64_t>::max();
inline constexpr std::uint64_t FALLBACK_MEMORY_CAP_MB = 4096;

// =============================================================================
// Statevector parallel grain - how much work a thread needs before it helps
// =============================================================================
// A statevector gate kernel runs in parallel only when every thread it uses
// gets at least this many amplitudes of the state, and it uses
// min(available threads, 2^n / grain) threads; one thread's worth runs
// serially, without starting a parallel region. Starting a region costs a
// fixed time that grows with its thread count, so the rule spends threads
// only where each one's share of the sweep outweighs it, and uses fewer
// threads where a full team would cost more to start than it saves.
//
// The value is measured: the cheapest corpus kernel (a controlled phase,
// which touches a quarter of the amplitudes with two multiplies each) gained
// from threads from about 1365 amplitudes per thread, at both 12 and 24
// threads; 2048 is that rounded up to a power of two. Every other kernel does
// more work per amplitude and crosses earlier.
//
// StatevectorSimulator::Options::min_amplitudes_per_thread overrides it for a
// run (0 keeps this default).
inline constexpr std::size_t DEFAULT_MIN_AMPLITUDES_PER_THREAD = 2048;

// =============================================================================
// PhaseTimes - where one run() spent its wall-clock time
// =============================================================================
// Filled only when the caller asks (a backend's Options::record_phase_times);
// a run that is not asked reads no clock for it. The five phases tile the run
// from entry to the point its result is complete, with no gaps and no overlap,
// so total() is that whole span. Seconds, from std::chrono::steady_clock.
//
//   setup      = everything before the circuit's first instruction can run:
//                validation, preflight, the memory budget, a repaired copy,
//                the working state and its initial value, RNG seeding.
//   fusion     = the gate-fusion pre-pass. Exactly 0 when it does not engage.
//   evolution  = applying instructions to the state: the single forward pass,
//                every shot's trajectory (prefix snapshot, restores, collapses
//                included), or the single seeded trajectory; and the
//                observation harness that rides on them.
//   sampling   = turning states into counts: the sampler's block sums, draws,
//                bitstrings and the counts map. A run sampled shot by shot on
//                one thread charges each shot's bitstring and count here, so
//                asking costs two clock reads per shot. When its shots run on
//                several threads, the whole shot loop is charged to evolution
//                and none of it here: one clock cannot tile several threads'
//                time.
//   final_copy = the checks on the finished state and handing it to the
//                result (the working buffer is moved, not copied).
//
// A backend's own simulation_time_seconds is a different span (it starts after
// option validation and stops before final_copy), so the two are not
// interchangeable.
struct PhaseTimes {
    double setup = 0.0;
    double fusion = 0.0;
    double evolution = 0.0;
    double sampling = 0.0;
    double final_copy = 0.0;

    double total() const noexcept {
        return setup + fusion + evolution + sampling + final_copy;
    }
};

// =============================================================================
// ThreadingCosts - what a parallel region and a pass over a state cost here
// =============================================================================
// The numbers a decision about how many threads a piece of work deserves is
// made from, measured on the machine the process runs on (or set by the
// caller). Everything is sampled at a handful of team sizes, `team_sizes`,
// ascending and starting at 1: 1, 2 and 4, one L3 instance's cores and
// threads, every physical core, and every thread the process may use (sizes
// above the threads available are left out). Each vector below has one entry
// per team size; a team size between two samples is read by interpolation.
//
//   region_seconds   one parallel region of that team, from the thread that
//                    starts it to its join, when it follows another within the
//                    wait policy's block time (the team is awake). The
//                    fastest of several alternating stretches, since
//                    interference only ever slows a stretch down.
//   block_time_ms    the wait policy's block time: how long an idle thread of
//                    the team spins before it sleeps, in milliseconds, as the
//                    OpenMP runtime reports it (OMP_WAIT_POLICY and
//                    KMP_BLOCKTIME set it). The largest int means the threads
//                    never sleep; 0 means they sleep at once, so every region
//                    is a cold one and region_seconds is that cost. Unset when
//                    the runtime does not report it (only LLVM's libomp does).
//   cold_region_seconds
//                    one parallel region of that team when the team has
//                    slept (the previous region ended more than the block time
//                    ago): the median of several, not the fastest, since a
//                    thread's wake-up varies from wake to wake and the typical
//                    cost is the one a run meets. Empty when not measured:
//                    it takes the block time per sample, so it is measured
//                    when asked for or when the block time is short; and it
//                    is empty for good when the block time is unknown or
//                    infinite, where a measurement has nothing to wait for.
//   in_cache         seconds per amplitude of one pass over a state each of
//                    whose threads' share sits in its core's cache (about
//                    128 KiB of amplitudes per thread), with the region that
//                    started the team taken out (every pass figure below is
//                    the same): a pass over A amplitudes costs
//                    region_seconds + A * (the figure), not the figure alone.
//   shared           the in-cache passes with the target CHANGING from one
//                    pass to the next, the way a circuit's gates do: each
//                    thread's share is re-mapped between passes, so amplitudes
//                    move between cores, and across L3 instances once a team
//                    spans two. The same seconds per amplitude as in_cache;
//                    the streaming and diagonal classes, and the dense blocks
//                    (entry k - 1, the blocks' targets changing from block to
//                    block, measured with the dense part). A
//                    team inside one L3 instance pays little over in_cache,
//                    a team spanning two pays several times as much
//                    (measured: 5x for 12 unpinned threads on 2^18
//                    amplitudes).
//   memory_bound     the same over a state larger than every L3 instance
//                    together, so no pass finds its amplitudes in cache.
//
// A pass class: `streaming` is a one-qubit gate (every amplitude read and
// written once), `diagonal` a controlled phase (a quarter of the cache lines,
// two multiplies each), `dense` a dense k-qubit block (entry k - 1, k = 1 to
// 6). Only the arithmetic of a dense block is rated here: its memory-bound
// pass is the longer of its in-cache pass and the memory-bound streaming pass,
// as the fusion costs rate it, so `memory_bound.dense` stays empty.
//
// `memory_bound` is entirely empty when it could not be measured (no L3 size
// detected, or too little memory available for the scratch state, or the
// memory cap of the run that asked left no room for it); a reader then has no
// memory-bound figure rather than a guessed one, and `memory_bound_note` says
// which. `shared` is empty when not measured, and a reader then falls back on
// in_cache.
struct ThreadingCosts {
    struct Passes {
        std::vector<double> streaming;
        std::vector<double> diagonal;
        std::array<std::vector<double>, 6> dense;
    };

    std::vector<int> team_sizes;
    std::vector<double> region_seconds;
    std::optional<int> block_time_ms;
    std::vector<double> cold_region_seconds;
    Passes in_cache;
    Passes shared;
    Passes memory_bound;
    // Why memory_bound is empty: empty text when it is measured or was not
    // asked for yet.
    std::string memory_bound_note;

    // True when every field is empty, as in a default-constructed value:
    // nothing set, nothing measured. A value with any field set is not unset,
    // whether or not it holds together. team_sizes is looked at first, so a
    // whole set answers at once.
    bool unset() const noexcept {
        const auto empty = [](const Passes& p) noexcept {
            for (const std::vector<double>& block : p.dense)
                if (!block.empty()) return false;
            return p.streaming.empty() && p.diagonal.empty();
        };
        return team_sizes.empty() && region_seconds.empty() && !block_time_ms.has_value() &&
               cold_region_seconds.empty() && empty(in_cache) && empty(shared) &&
               empty(memory_bound) && memory_bound_note.empty();
    }
};

// =============================================================================
// ExecutionReport - what a run was given
// =============================================================================
// Filled on every run of every simulator (Result::execution) and carried
// through LocalBackend (BackendResult::execution), from values the run already
// holds, so asking costs nothing.
//
//   threads_available   the most threads a parallel region of the run could
//                       start: OpenMP's limit for the calling thread when the
//                       run began (OMP_NUM_THREADS and max_parallel_threads
//                       included).
//   parallel_grain      the amplitudes each thread must get before a gate
//                       kernel of the run goes parallel
//                       (min_amplitudes_per_thread, or its default).
//   threading_costs     set when a decision of the run was made from threading
//                       costs, with the costs it used (parts measured while the
//                       run went on included); empty when none was.
//   team_rule           how the run sized the team of each gate kernel and pass
//                       over the state: Auto when min_amplitudes_per_thread was
//                       0 (the team that costs least by the threading costs),
//                       Grain when it was set (each thread gets at least that
//                       many amplitudes), None for a backend whose gates run on
//                       one thread (Clifford, MPS).
//   kernel_teams        filled where team_rule is Auto, empty otherwise: one
//                       entry per pass class the run met, in the order
//                       Gate, Diagonal, Dense1 to Dense6 (the density matrix
//                       has classes of its own): how many parallel
//                       decisions it took, the smallest and the largest team
//                       chosen, how many of each size (index = team size),
//                       how many fell back on the grain rule because the costs
//                       held no figure for that pass (grain_fallbacks), and
//                       how many of its decisions placed the team
//                       packed into the fewest L3 domains (packed) or spread
//                       evenly over them (spread); the rest ran unplaced. The
//                       passes timed to settle the team are not counted.
//   placement           whether the run could bind its teams' threads to L3
//                       domains, and if not, why (PlacementStatus).
//   placement_failures  binds and releases the operating system refused; the
//                       threads concerned ran on as they were.
//   placement_moves     how many times the run moved its teams to another L3
//                       domain because other work held a thread's processor.
//   placement_releases  how many times it unbound them for that reason.
//   placement_per_core  true when the run placed its teams one thread to a
//                       logical processor, a domain's physical cores before
//                       their SMT siblings; false when the cores could not be
//                       read (hw::core_processors() empty or not covering a
//                       domain), and a placed thread was bound to its whole
//                       domain instead. Always false when placement is not
//                       Placed.
//   team_settling       whether the run's team and fusion plan were settled on
//                       the circuit's own passes, and if not, why
//                       (TeamSettlingStatus).
//   settling_candidates the (team, layout) pairs the settling weighs for this
//                       circuit: the measured sweep's candidates within a
//                       factor of its fastest; 0 where the run has none.
//   shot_threads        how many threads walked the shots of a run sampled
//                       shot by shot: 1 when they went one after another, 0
//                       for a run that evolved its state once.
//   threads_per_shot    the most kernel threads each of those shots could
//                       use: threads_available for shots one after another, 1
//                       on a plain shot team, above 1 beside shot_threads
//                       above 1 when the run split its threads between the
//                       two (each shot thread on its own share of the L3
//                       domains); 0 where shot_threads is.
//   sampling_threads    how many threads drew the shots of a run that evolved
//                       one state and sampled it through a shot loop (the
//                       Clifford, MPS and density-matrix simulators); 0 for
//                       any other run.
//   sampling_settling   whether that team was settled on the circuit's own
//                       runs, and if not, why (TeamSettlingStatus);
//                       Unsupported where sampling_threads is 0.
//   sampling_candidates how many teams that settling chooses among; 0 where
//                       it does not apply.
struct KernelTeamUse {
    std::string pass_class;
    std::uint64_t decisions = 0;
    int min_team = 0;
    int max_team = 0;
    std::vector<std::uint64_t> histogram;
    std::uint64_t grain_fallbacks = 0;
    std::uint64_t packed = 0;
    std::uint64_t spread = 0;
};

enum class TeamRule { Grain, Auto, None };

// =============================================================================
// ThreadPlacement / PlacementStatus - binding a team's threads to L3 domains
// =============================================================================
// ThreadPlacement is the option (StatevectorSimulator::Options::
// thread_placement and the density-matrix simulator's): Auto times each
// kind of pass with its team packed into the fewest L3 domains and spread
// evenly over them and keeps the faster, None leaves every thread where the
// operating system puts it.
//
// PlacementStatus is what a run did:
//   Placed                the teams' threads were bound as the timing chose
//                         (kernel_teams says how many decisions each way;
//                         placement_per_core says whether to one processor
//                         each or to a whole domain).
//   GaveWay               the run's threads were unbound for some of the run or
//                         all of it, because other work held the processors
//                         they had been bound to; they are bound again later.
//   Off                   thread_placement was None.
//   GrainRule             min_amplitudes_per_thread was set: the grain rule
//                         sizes the passes and chooses no layout.
//   PinnedCosts           threading_costs was set: those costs hold no figure
//                         for a layout, so nothing was placed.
//   CallerBinding         OMP_PLACES or OMP_PROC_BIND is in force: the
//                         caller's binding is kept as it is.
//   OneDomain             the calling thread may run on fewer than two L3
//                         domains: there is nothing to choose between.
//   InsideParallelRegion  the run was called from a thread of a parallel
//                         region, whose own regions run on one thread.
//   Unavailable           this platform has no way to bind threads, or the
//                         L3 domains could not be read, or the operating
//                         system does not say how long a thread has waited
//                         for its processor.
//   Unsupported           the backend threads no gates and so places no team
//                         (Clifford, MPS).
enum class ThreadPlacement { Auto, None };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(ThreadPlacement p) noexcept {
    switch (p) {
        case ThreadPlacement::Auto: return "Auto";
        case ThreadPlacement::None: return "None";
    }
    return "ThreadPlacement(?)";
}

enum class PlacementStatus {
    Placed,
    GaveWay,
    Off,
    GrainRule,
    PinnedCosts,
    CallerBinding,
    OneDomain,
    InsideParallelRegion,
    Unavailable,
    Unsupported,
};

// =============================================================================
// TeamSettling / TeamSettlingStatus - the team and fusion plan settled per
// circuit
// =============================================================================
// The automatic team of a state size comes from a sweep of mixed passes timed
// at each candidate team (TeamModel); the sweep is not the circuit, and the
// fusion plan follows the team it is timed on. Settling takes the sweep's
// candidates within a factor of its fastest, builds each one's fusion plan on
// that team, times a sample of each plan's own passes, and keeps the fastest
// (team, layout) for every later run of a circuit of the same structure in the
// process: the same gates on the same qubits in the same order, the same shot
// count and execution path, the same fusion options and thread limit; angles
// and matrix entries are not part of it, so a variational loop settles once.
// A run sampled shot by shot whose shots may share the threads between them
// settles its shape instead (how many shots at a time, with how many kernel
// threads each), on whole shots of the circuit.
// The plan itself is always built from the circuit run, on the settled team.
//
// TeamSettling is the option (team_settling, on every simulator; the density
// matrix has no fusion plan, and its results are the same bits whatever team is
// settled on; Clifford and MPS settle only the team that samples a finished
// state, described at the end):
//   Auto       the default and the fastest: a circuit runs on the sweep's
//              team until the time spent running circuits of its structure
//              in this process reaches what settling costs, then settles
//              once. The plan can change at that run, and seeded results
//              with it in the last bits (a fused block rounds differently
//              from its gates); team_settling reports the run it happened
//              on.
//   FirstCall  settles at the first run of each structure, so every run of
//              it in the process has the same team and plan and repeats the
//              same bits; each new structure pays the settling once, up front.
//   Off        every circuit keeps the sweep's team.
//   Adaptive   settles as Auto does, then weighs the circuit again between
//              runs: once its runs since have taken twenty times what the
//              last weighing cost, so that weighing stays near a twentieth
//              of the time. The wait doubles each time the same team wins,
//              and returns to its shortest when another team wins or the
//              runs become slower than they were after the last weighing. For
//              a long-lived process whose machine is shared: a team chosen
//              while the machine was busy, or before it was, is replaced.
//              Seeded statevector results can change in the last bits at
//              each change of team.
//
// TeamSettlingStatus is what a run did:
//   SettledNow            this run settled the circuit's team before its
//                         first gate and ran on the winner.
//   Settled               an earlier run settled it; this run took that team.
//   Kept                  Adaptive: this run weighed its settled circuit
//                         again before its first gate and kept the team.
//   Switched              Adaptive: this run weighed its settled circuit
//                         again and ran on another team, now the settled one.
//   Pending               Auto: the circuit's runs have not yet repaid
//                         settling; this run took the sweep's team.
//   Busy                  another thread was settling the same circuit; this
//                         run took the sweep's team.
//   OneCandidate          the sweep left one candidate within the factor (or
//                         had no figure for the state size): nothing to weigh.
//   ParallelShots         a run sampled shot by shot with no two shapes to
//                         weigh: its shots go one to a thread, or no split
//                         of the threads between shots and gates was timed
//                         close to the best, or not yet, or the memory cap
//                         leaves no room for the trial's states.
//   Off                   team_settling was Off.
//   GrainRule             min_amplitudes_per_thread was set: no automatic team.
//   PinnedCosts           threading_costs was set: the team comes from those
//                         costs and nothing is timed.
//   InsideParallelRegion  the run was called from a thread of a parallel
//                         region, whose own regions run on one thread.
//   Unsupported           the backend threads no gates and so settles no team
//                         for them (Clifford, MPS).
//   NamedTeam             sampling_settling only: max_parallel_shots named the
//                         team.
//
// The team that samples a finished state (sampling_threads, sampling_settling)
// is settled apart from the gates' team, on the circuit's own runs: they take
// the candidate teams in turn, each is timed as it is, and the fastest is kept.
// The counts are the same on every team, so no run is a trial and Auto and
// FirstCall act alike: the search begins with a structure's first runs. Off
// keeps the modelled team, and Adaptive searches again as described above. For
// this team Pending is a run of the search, SettledNow, Kept and Switched the
// run that ended it (on the search's last candidate; later runs take the
// winner), and OneCandidate a run whose work or memory leaves one thread.
enum class TeamSettling { Auto, FirstCall, Off, Adaptive };

// The enumerator's name, for diagnostics.
constexpr const char* to_string(TeamSettling s) noexcept {
    switch (s) {
        case TeamSettling::Auto:      return "Auto";
        case TeamSettling::FirstCall: return "FirstCall";
        case TeamSettling::Off:       return "Off";
        case TeamSettling::Adaptive:  return "Adaptive";
    }
    return "TeamSettling(?)";
}

enum class TeamSettlingStatus {
    SettledNow,
    Settled,
    Kept,
    Switched,
    Pending,
    Busy,
    OneCandidate,
    ParallelShots,
    Off,
    GrainRule,
    PinnedCosts,
    InsideParallelRegion,
    Unsupported,
    NamedTeam,
};

struct ExecutionReport {
    std::size_t threads_available = 0;
    std::size_t parallel_grain = 0;
    std::optional<ThreadingCosts> threading_costs;
    TeamRule team_rule = TeamRule::Grain;
    std::vector<KernelTeamUse> kernel_teams;
    PlacementStatus placement = PlacementStatus::Unavailable;
    std::uint64_t placement_failures = 0;
    std::uint64_t placement_moves = 0;
    std::uint64_t placement_releases = 0;
    bool placement_per_core = false;
    TeamSettlingStatus team_settling = TeamSettlingStatus::Unsupported;
    int settling_candidates = 0;
    int shot_threads = 0;
    int threads_per_shot = 0;
    int sampling_threads = 0;
    TeamSettlingStatus sampling_settling = TeamSettlingStatus::Unsupported;
    int sampling_candidates = 0;
};

// Mathematical constants (PI, INV_SQRT2, ...) live in constants.hpp, included
// at the top of this header, so every one of those names is visible to anything
// including types.hpp.

} // namespace lindblad
