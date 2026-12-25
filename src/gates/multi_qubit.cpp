// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/gates.hpp"

#include "lindblad/detail/sv_dense.hpp"
#include "lindblad/detail/sv_runs.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace lindblad {
namespace gates {

// =============================================================================
// Three-qubit sweep: every group of one run
// =============================================================================
// Calls f(k) for each group k < len of a run (detail::for_each_run). A run of
// compile-time length (one or two groups, when the lowest qubit is 0 or 1) is
// straight-line code: an omp simd loop around one or two iterations costs more
// to enter than its swaps take. A longer run is an omp simd loop, vectorised
// across the run.
template <class Len, class F>
static inline void for_each_in_run(Len len, F&& f) {
    if constexpr (std::is_same_v<Len, size_t>) {
        #pragma omp simd
        for (size_t k = 0; k < len; ++k) f(k);
    } else {
        for (size_t k = 0; k < Len::value; ++k) f(k);
    }
}

// =============================================================================
// CCX (Toffoli): flip target when both controls are 1
// =============================================================================
// Three-level stride pattern: visits only dim/8 pairs that need work instead
// of dim iterations with 7/8 wasted (no-op) passes.  4–8× faster for large N.
void apply_ccx(Statevector& sv, int c1, int c2, int tgt) {
    detail::check_qubit(c1, sv.n_qubits, "ccx");
    detail::check_qubit(c2, sv.n_qubits, "ccx");
    detail::check_qubit(tgt, sv.n_qubits, "ccx");
    detail::check_all_distinct({c1, c2, tgt}, "ccx");
    std::array<int,3> qs = {c1, c2, tgt};
    std::sort(qs.begin(), qs.end());
    const size_t c1b = 1ULL << c1;
    const size_t c2b = 1ULL << c2;
    const size_t tb  = 1ULL << tgt;

    double* const rp = sv.real_parts;
    double* const ip = sv.imag_parts;

    // A run's base indices have every gate bit clear, so the run's c1=1, c2=1,
    // tgt=0 amplitudes are one contiguous stretch starting at the run's base
    // with those bits set, and their tgt=1 partners the stretch tb above.
    detail::for_each_run(detail::gate_work(sv.dim), qs.data(), 3, [=](size_t run, auto len) {
        double* __restrict__ real_ptr = rp;
        double* __restrict__ imag_ptr = ip;
        const size_t first = run | c1b | c2b;
        for_each_in_run(len, [&](size_t k) {
            std::swap(real_ptr[first + k], real_ptr[first + k + tb]);
            std::swap(imag_ptr[first + k], imag_ptr[first + k + tb]);
        });
    });
}

// =============================================================================
// CCZ: negate phase when all three qubits are 1
// =============================================================================
void apply_ccz(Statevector& sv, int c1, int c2, int tgt) {
    detail::check_qubit(c1, sv.n_qubits, "ccz");
    detail::check_qubit(c2, sv.n_qubits, "ccz");
    detail::check_qubit(tgt, sv.n_qubits, "ccz");
    detail::check_all_distinct({c1, c2, tgt}, "ccz");
    std::array<int,3> qs = {c1, c2, tgt};
    std::sort(qs.begin(), qs.end());
    const size_t c1b = 1ULL << c1;
    const size_t c2b = 1ULL << c2;
    const size_t tb  = 1ULL << tgt;

    double* const rp = sv.real_parts;
    double* const ip = sv.imag_parts;

    detail::for_each_run(detail::diagonal_work(sv.dim), qs.data(), 3, [=](size_t run, auto len) {
        double* __restrict__ real_ptr = rp;
        double* __restrict__ imag_ptr = ip;
        const size_t first = run | c1b | c2b | tb;  // all three = 1
        for_each_in_run(len, [&](size_t k) {
            real_ptr[first + k] = -real_ptr[first + k];
            imag_ptr[first + k] = -imag_ptr[first + k];
        });
    });
}

// =============================================================================
// CSWAP (Fredkin): swap q1, q2 when ctrl=1
// =============================================================================
void apply_cswap(Statevector& sv, int ctrl, int q1, int q2) {
    detail::check_qubit(ctrl, sv.n_qubits, "cswap");
    detail::check_qubit(q1, sv.n_qubits, "cswap");
    detail::check_qubit(q2, sv.n_qubits, "cswap");
    detail::check_all_distinct({ctrl, q1, q2}, "cswap");
    std::array<int,3> qs = {ctrl, q1, q2};
    std::sort(qs.begin(), qs.end());
    const size_t ctrlb = 1ULL << ctrl;
    const size_t q1b   = 1ULL << q1;
    const size_t q2b   = 1ULL << q2;

    double* const rp = sv.real_parts;
    double* const ip = sv.imag_parts;

    detail::for_each_run(detail::gate_work(sv.dim), qs.data(), 3, [=](size_t run, auto len) {
        double* __restrict__ real_ptr = rp;
        double* __restrict__ imag_ptr = ip;
        const size_t first = run | ctrlb | q1b;  // ctrl=1, q1=1, q2=0
        const size_t other = run | ctrlb | q2b;  // ctrl=1, q1=0, q2=1
        for_each_in_run(len, [&](size_t k) {
            std::swap(real_ptr[first + k], real_ptr[other + k]);
            std::swap(imag_ptr[first + k], imag_ptr[other + k]);
        });
    });
}

// =============================================================================
// RCCX (Margolus / simplified Toffoli)
// Equivalent to CCX up to relative phases.
//
// Exact action in the |c1 c2 t⟩ basis (verified against the gate sequence
// below and pinned by the B4 regression tests):
//   |101⟩ → -|101⟩            (c1=1, c2=0, t=1 picks up a sign)
//   |110⟩ →  i|111⟩
//   |111⟩ → -i|110⟩           (the controlled-X swap carries the ±i pair)
//   all other basis states are unchanged.
//
// This matches the simplified Toffoli used in Qiskit:
// RCCX = H(tgt) . T(tgt) . CX(c2,tgt) . Tdg(tgt) . CX(c1,tgt) .
//        T(tgt) . CX(c2,tgt) . Tdg(tgt) . H(tgt)
//
// Applied as ONE three-level-stride pass over the dim/8
// base groups (every coefficient of the exact action above is +-1 or +-i, so
// the kernel is exact with zero floating-point rounding), replacing the
// 9-kernel ladder that swept the full statevector nine times. The ladder
// remains the reference decomposition in the transpiler and MPS paths.
// =============================================================================
void apply_rccx(Statevector& sv, int c1, int c2, int tgt) {
    detail::check_qubit(c1, sv.n_qubits, "rccx");
    detail::check_qubit(c2, sv.n_qubits, "rccx");
    detail::check_qubit(tgt, sv.n_qubits, "rccx");
    detail::check_all_distinct({c1, c2, tgt}, "rccx");
    std::array<int,3> qs = {c1, c2, tgt};
    std::sort(qs.begin(), qs.end());
    const size_t c1b = 1ULL << c1;
    const size_t c2b = 1ULL << c2;
    const size_t tb  = 1ULL << tgt;

    double* const rp = sv.real_parts;
    double* const ip = sv.imag_parts;

    detail::for_each_run(detail::gate_work(sv.dim), qs.data(), 3, [=](size_t run, auto len) {
        double* __restrict__ real_ptr = rp;
        double* __restrict__ imag_ptr = ip;
        const size_t i101 = run | c1b | tb;   // c1=1, c2=0, t=1
        const size_t i110 = run | c1b | c2b;  // c1=1, c2=1, t=0
        const size_t i111 = i110 | tb;        // c1=1, c2=1, t=1
        for_each_in_run(len, [&](size_t k) {
            // |101> picks up a -1 phase
            real_ptr[i101 + k] = -real_ptr[i101 + k];
            imag_ptr[i101 + k] = -imag_ptr[i101 + k];
            // c1=1, c2=1 pair:
            //   new|110> = -i * old|111>,  new|111> = i * old|110>
            const double r0 = real_ptr[i110 + k], im0 = imag_ptr[i110 + k];
            const double r1 = real_ptr[i111 + k], im1 = imag_ptr[i111 + k];
            real_ptr[i110 + k] = im1;   // -i*(r1 + i*im1) = im1 - i*r1
            imag_ptr[i110 + k] = -r1;
            real_ptr[i111 + k] = -im0;  //  i*(r0 + i*im0) = -im0 + i*r0
            imag_ptr[i111 + k] = r0;
        });
    });
}

// =============================================================================
// Arbitrary N-qubit unitary
// =============================================================================
// Apply an arbitrary 2^k × 2^k unitary to k target qubits.
// The matrix is given in row-major order.

void apply_unitary(
    Statevector& sv,
    const std::vector<int>& targets,
    const std::vector<Complex128>& matrix_in,
    ValidationOptions validation
) {
    detail::check_qubits(targets, sv.n_qubits, "unitary");
    detail::check_all_distinct(targets, "unitary");
    const int k = static_cast<int>(targets.size());
    const size_t block_size = 1ULL << k;

    if (matrix_in.size() != block_size * block_size) {
        throw std::invalid_argument(
            "Unitary matrix size mismatch: expected " +
            std::to_string(block_size * block_size) +
            ", got " + std::to_string(matrix_in.size())
        );
    }

    // Under Repair::Attempt the repair lands in `fixed` and `matrix` binds to
    // it; under Repair::None `matrix` is the caller's operand and nothing is
    // copied. The caller's own matrix is never modified either way.
    std::vector<Complex128> fixed;
    const std::vector<Complex128>& matrix = detail::check_unitary_fixing(
        matrix_in, block_size, validation, "unitary", fixed);

    // Up to kDenseMaxQubits targets on a state of at least one tile: the
    // vectorised products (sv_dense.hpp). One or two targets on a smaller
    // state: the one- and two-qubit sweep.
    if (k <= detail::kDenseMaxQubits && sv.dim >= (detail::kLanes << k)) {
        detail::apply_dense(sv.real_parts, sv.imag_parts, sv.dim, targets, matrix);
        return;
    }
    if (k <= 2) {
        detail::apply_small_dense(sv.real_parts, sv.imag_parts, sv.dim, targets, matrix);
        return;
    }

    // Otherwise one group at a time. Member s of a group sits offset[s] above
    // the group's base, the same offsets for every group; the base of group g
    // is g with a zero inserted at every target position.
    std::vector<size_t> offset(block_size, 0);
    for (size_t s = 0; s < block_size; ++s)
        for (int i = 0; i < k; ++i)
            if ((s >> i) & 1) offset[s] |= 1ULL << targets[i];
    std::vector<int> sorted_targets = targets;
    std::sort(sorted_targets.begin(), sorted_targets.end());

    // A group is identified by the bits NOT in the target set.
    size_t n_groups = sv.dim >> k;

    // Work-shape dispatch. Each amplitude costs block_size complex
    // multiply-adds, block_size / 2 times a one-qubit gate's two, so the pass
    // asks detail::sv_team for dim * block_size / 2 amplitudes' worth of
    // threads. Parallelising over background groups starves when k is large:
    // an n-qubit oracle has ONE group. With fewer groups than a group's own
    // multiply could keep busy, the ROW loop of the in-group multiply is
    // parallelised instead (rows are independent once the group snapshot is
    // taken), one region per group.
    const size_t pass_work =
        block_size > std::numeric_limits<size_t>::max() / sv.dim
            ? std::numeric_limits<size_t>::max()
            : sv.dim * (block_size / 2);
    // A block's work per amplitude is a one-qubit gate's times block_size / 2,
    // that is 2^(k-1).
    const detail::TeamChoice group_choice =
        detail::sv_team(detail::weighted_gate_work(sv.dim, k - 1, pass_work));
    const detail::TeamChoice row_choice = detail::sv_team(
        detail::weighted_gate_work(block_size, k - 1, block_size * (block_size / 2)));
    const int group_team = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(group_choice.threads), n_groups));
    const int row_team = static_cast<int>(
        std::min<size_t>(static_cast<size_t>(row_choice.threads), block_size));
    const bool par_rows = row_team > group_team;

    if (par_rows) {
        std::vector<size_t> indices(block_size);
        std::vector<double> old_real(block_size);
        std::vector<double> old_imag(block_size);
        const detail::RegionPlacement row_placement = detail::region_placement(row_choice.layout);

        for (size_t g = 0; g < n_groups; ++g) {
            const size_t bg_idx = detail::insert_zeros(g, sorted_targets.data(), k);

            // Subspace indices + snapshot (serial: O(block_size), small
            // relative to the O(block_size^2) multiply below).
            for (size_t s = 0; s < block_size; ++s) {
                const size_t idx = bg_idx + offset[s];
                indices[s] = idx;
                old_real[s] = sv.real_parts[idx];
                old_imag[s] = sv.imag_parts[idx];
            }

            #pragma omp parallel num_threads(row_team)
            {
                detail::enter_region(row_placement);
                #pragma omp for schedule(static)
                for (int row = 0; row < static_cast<int>(block_size); ++row) {
                    const Complex128* mrow =
                        matrix.data() + static_cast<size_t>(row) * block_size;
                    double new_r = 0.0;
                    double new_i = 0.0;
                    for (size_t col = 0; col < block_size; ++col) {
                        new_r += mrow[col].real * old_real[col] - mrow[col].imag * old_imag[col];
                        new_i += mrow[col].real * old_imag[col] + mrow[col].imag * old_real[col];
                    }
                    sv.real_parts[indices[row]] = new_r;
                    sv.imag_parts[indices[row]] = new_i;
                }
            }
        }
        return;
    }

    // Thread-local buffers eliminate 3 heap allocations per OpenMP iteration.
    // Sized on first use; resized only when block_size grows.
    thread_local std::vector<size_t> tl_indices;
    thread_local std::vector<double> tl_old_real;
    thread_local std::vector<double> tl_old_imag;

    const detail::RegionPlacement group_placement = detail::region_placement(group_choice.layout);
    #pragma omp parallel num_threads(group_team) if(group_team > 1) firstprivate(block_size)
    {
        detail::enter_region(group_placement);
        #pragma omp for schedule(static)
        for (long long gg = 0; gg < static_cast<long long>(n_groups); ++gg) {
            // Resize thread-local buffers only when needed
            if (tl_indices.size() < block_size) {
                tl_indices.resize(block_size);
                tl_old_real.resize(block_size);
                tl_old_imag.resize(block_size);
            }

            const size_t bg_idx =
                detail::insert_zeros(static_cast<size_t>(gg), sorted_targets.data(), k);
            for (size_t s = 0; s < block_size; ++s) tl_indices[s] = bg_idx + offset[s];

            // Snapshot current amplitudes
            for (size_t s = 0; s < block_size; ++s) {
                tl_old_real[s] = sv.real_parts[tl_indices[s]];
                tl_old_imag[s] = sv.imag_parts[tl_indices[s]];
            }

            // Apply matrix: new[row] = sum_col matrix[row*block_size + col] * old[col]
            for (size_t row = 0; row < block_size; ++row) {
                double new_r = 0.0;
                double new_i = 0.0;
                for (size_t col = 0; col < block_size; ++col) {
                    const Complex128& m = matrix[row * block_size + col];
                    new_r += m.real * tl_old_real[col] - m.imag * tl_old_imag[col];
                    new_i += m.real * tl_old_imag[col] + m.imag * tl_old_real[col];
                }
                sv.real_parts[tl_indices[row]] = new_r;
                sv.imag_parts[tl_indices[row]] = new_i;
            }
        }
    }
}

// =============================================================================
// MCX — multi-controlled X. Flips `target` on every amplitude
// whose control qubits are all |1>. Replaces Grover's dense 2^n x 2^n
// diffusion matrix with an O(dim) strided pass over disjoint pairs.
// =============================================================================
void apply_mcx(Statevector& sv, const std::vector<int>& controls,
               int target) {
    detail::check_qubits(controls, sv.n_qubits, "mcx");
    detail::check_qubit(target, sv.n_qubits, "mcx");
    detail::check_all_distinct(controls, "mcx");
    detail::check_require(
        std::find(controls.begin(), controls.end(), target) == controls.end(),
        "mcx", "target must not be among the controls");
    size_t ctrl_mask = 0;
    for (int c : controls) ctrl_mask |= (1ULL << c);
    const size_t tbit = 1ULL << target;
    const size_t dim = sv.dim;
    double* __restrict__ rp = sv.real_parts;
    double* __restrict__ ip = sv.imag_parts;

    // Iterate indices with target bit 0; each visited pair (i, i|tbit) is
    // disjoint, so the parallel swaps do not race.
    const detail::TeamChoice choice = detail::sv_team(detail::gate_work(dim));
    const int team = choice.threads;
    const detail::RegionPlacement placement = detail::region_placement(choice.layout);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        detail::enter_region(placement);
        #pragma omp for schedule(static)
        for (long long ii = 0; ii < static_cast<long long>(dim); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            if ((i & tbit) != 0) continue;
            if ((i & ctrl_mask) != ctrl_mask) continue;
            const size_t j = i | tbit;
            std::swap(rp[i], rp[j]);
            std::swap(ip[i], ip[j]);
        }
    }
}

// =============================================================================
// MCP — multi-controlled phase. Multiplies by exp(i*lambda) where every listed
// qubit is |1>.
// =============================================================================
// The state is swept in blocks of kLanes amplitudes, each on Lane8 values
// (sv_lanes.hpp). The qubits at or above kLaneBits pick whole blocks, and only
// the blocks where they all read 1 are visited; the qubits below pick lanes of
// a block. A block is never split between threads, so an amplitude goes
// through the same instructions on any team.

// Multiplies the picked blocks [begin, end) by c + i*s. Picked block g has the
// block index g with a one inserted at every position in high. Never inlined,
// so the calling thread alone and every thread of a team run the one compiled
// copy.
// SomeLanes = whether the gate has a qubit below kLaneBits: then only the
//             lanes `picked` names are multiplied, and the others keep their
//             bits
// high      = the gate's qubits at or above kLaneBits as bits of the block
//             index, ascending; high_mask holds the same bits
template <bool SomeLanes>
[[gnu::noinline]] static void mcp_blocks(double* __restrict__ rp, double* __restrict__ ip,
                                         size_t begin, size_t end, const std::vector<int>& high,
                                         size_t high_mask, const detail::LaneMask& picked,
                                         double c, double s) {
    using detail::Lane8;
    // A Lane8 store may alias anything reached through a reference, so the
    // loop reads its own copy.
    const detail::LaneMask lanes = picked;
    // The coefficients are spread over their lanes once, before the loop: with
    // registers narrower than a Lane8, GCC spreads a double through the stack,
    // which costs more than a block's arithmetic.
    Lane8 cc, ss;
    detail::lane_fill(cc, c);
    detail::lane_fill(ss, s);
    const auto sweep_block = [&](size_t a) {
        Lane8 r, i;
        detail::lane_load(r, rp + a);
        detail::lane_load(i, ip + a);
        Lane8 nr = r * cc - i * ss;
        Lane8 ni = r * ss + i * cc;
        if constexpr (SomeLanes) {
            detail::lane_select(lanes, nr, r, nr);
            detail::lane_select(lanes, ni, i, ni);
        }
        detail::lane_store(rp + a, nr);
        detail::lane_store(ip + a, ni);
    };

    // Qubit kLaneBits as the only high one picks every other block: one loop
    // with a step of two, since entering a loop per block costs more than the
    // block does.
    if (high_mask == 1) {
        for (size_t g = begin; g < end; ++g) sweep_block((2 * g + 1) << detail::kLaneBits);
        return;
    }
    // Otherwise a loop per run of consecutive picked blocks, as long as the
    // lowest high qubit's stride; with no high qubit the state is one run. One
    // loop over all picked blocks would be faster on one thread, but slower on
    // a team with a few dozen blocks a thread (GCC at 2^16 amplitudes, 7.3 us
    // against 3.7 on qubits 3 and 4).
    constexpr size_t kWholeState = ~(std::numeric_limits<size_t>::max() >> 1);
    const size_t run = high_mask != 0 ? size_t{1} << high[0] : kWholeState;
    size_t b = detail::insert_zeros(begin, high.data(), static_cast<int>(high.size()));
    for (size_t g = begin; g < end;) {
        const size_t len = std::min(run - (b & (run - 1)), end - g);
        const size_t first = (b | high_mask) << detail::kLaneBits;
        for (size_t k = 0; k < len; ++k) sweep_block(first + (k << detail::kLaneBits));
        g += len;
        b = detail::next_clear(b + len - 1, high_mask);
    }
}

void apply_mcp(Statevector& sv, const std::vector<int>& qubits,
               double lambda) {
    detail::check_qubits(qubits, sv.n_qubits, "mcp");
    detail::check_all_distinct(qubits, "mcp");
    size_t mask = 0;
    for (int q : qubits) mask |= (1ULL << q);
    const double c = std::cos(lambda), s = std::sin(lambda);
    const size_t dim = sv.dim;
    double* __restrict__ rp = sv.real_parts;
    double* __restrict__ ip = sv.imag_parts;

    // A state smaller than one block is one share, so one thread, which steps
    // through the indices that hold every bit of the mask.
    if (dim < detail::kLanes) {
        detail::for_each_share(1, detail::diagonal_work(dim), [=](size_t, size_t) {
            for (size_t i = mask; i < dim; i = (i + 1) | mask) {
                const double r = rp[i], im = ip[i];
                rp[i] = r * c - im * s;
                ip[i] = r * s + im * c;
            }
        });
        return;
    }

    std::vector<int> high;
    high.reserve(qubits.size());
    for (int q : qubits)
        if (q >= detail::kLaneBits) high.push_back(q - detail::kLaneBits);
    std::sort(high.begin(), high.end());
    const size_t high_mask = mask >> detail::kLaneBits;
    const size_t low_mask = mask & (detail::kLanes - 1);
    detail::LaneMask picked;
    detail::lanes_with(low_mask, picked);

    const size_t blocks = (dim >> detail::kLaneBits) >> high.size();
    detail::for_each_share(blocks, detail::diagonal_work(dim), [&](size_t begin, size_t end) {
        if (low_mask != 0) mcp_blocks<true>(rp, ip, begin, end, high, high_mask, picked, c, s);
        else               mcp_blocks<false>(rp, ip, begin, end, high, high_mask, picked, c, s);
    });
}

// =============================================================================
// PERMUTATION — apply |x> -> |perm[x]> on the target subspace.
// The reversible-classical-oracle building block: Shor's modular
// multiplication is a permutation, applied here as an O(dim) gather instead of
// a dense 2^k x 2^k matrix multiply.
// =============================================================================
void apply_permutation(Statevector& sv, const std::vector<int>& qubits,
                       const std::vector<int>& perm) {
    detail::check_qubits(qubits, sv.n_qubits, "permutation");
    detail::check_all_distinct(qubits, "permutation");
    const int k = static_cast<int>(qubits.size());
    const size_t sub_dim = size_t(1) << k;
    if (perm.size() != sub_dim)
        throw std::invalid_argument("apply_permutation: perm size != 2^k");
    // perm must be a bijection of [0, 2^k): an out-of-range image indexes
    // sub_off out of bounds (UB); a repeated image silently drops basis states.
    {
        std::vector<char> seen(sub_dim, 0);
        for (int v : perm) {
            if (v < 0 || static_cast<size_t>(v) >= sub_dim)
                detail::throw_structure("permutation",
                    "perm entry " + std::to_string(v) + " out of range [0, " +
                    std::to_string(sub_dim) + ")");
            if (seen[static_cast<size_t>(v)])
                detail::throw_structure("permutation",
                    "perm must be a bijection (repeated image " +
                    std::to_string(v) + ")");
            seen[static_cast<size_t>(v)] = 1;
        }
    }

    // Physical offset of each target sub-state (LSB = qubits[0]).
    std::vector<size_t> sub_off(sub_dim);
    for (size_t x = 0; x < sub_dim; ++x) {
        size_t o = 0;
        for (int b = 0; b < k; ++b)
            if ((x >> b) & 1) o |= (1ULL << qubits[static_cast<size_t>(b)]);
        sub_off[x] = o;
    }

    std::vector<int> is_tgt(static_cast<size_t>(sv.n_qubits), 0);
    for (int q : qubits) is_tgt[static_cast<size_t>(q)] = 1;
    const size_t n_bg = sv.dim >> k;

    double* __restrict__ rp = sv.real_parts;
    double* __restrict__ ip = sv.imag_parts;

    // A permutation does two to three times a one-qubit gate's work per
    // amplitude (each group's base is rebuilt bit by bit, then gathered and
    // scattered through sub_off), measured serially at 2^12 to 2^19
    // amplitudes, so it asks for 2 * dim amplitudes' worth of threads.
    const size_t perm_work =
        sv.dim > std::numeric_limits<size_t>::max() / 2 ? std::numeric_limits<size_t>::max()
                                                         : 2 * sv.dim;
    const detail::TeamChoice choice = detail::sv_team(detail::weighted_gate_work(sv.dim, 1, perm_work));
    const int team = static_cast<int>(std::min<size_t>(static_cast<size_t>(choice.threads), n_bg));
    const detail::RegionPlacement placement = detail::region_placement(choice.layout);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        detail::enter_region(placement);
        thread_local std::vector<double> tr, ti;
        if (tr.size() < sub_dim) { tr.resize(sub_dim); ti.resize(sub_dim); }
        #pragma omp for schedule(static)
        for (long long bgll = 0; bgll < static_cast<long long>(n_bg); ++bgll) {
            // Map compact group index -> background base (target bits zero).
            size_t base = 0, gbits = static_cast<size_t>(bgll);
            int src_bit = 0;
            for (int b = 0; b < sv.n_qubits; ++b) {
                if (!is_tgt[static_cast<size_t>(b)]) {
                    if ((gbits >> src_bit) & 1) base |= (1ULL << b);
                    ++src_bit;
                }
            }
            for (size_t x = 0; x < sub_dim; ++x) {
                tr[x] = rp[base + sub_off[x]];
                ti[x] = ip[base + sub_off[x]];
            }
            for (size_t x = 0; x < sub_dim; ++x) {
                const size_t dst = base + sub_off[static_cast<size_t>(perm[x])];
                rp[dst] = tr[x];
                ip[dst] = ti[x];
            }
        }
    }
}

} // namespace gates
} // namespace lindblad

