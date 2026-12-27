// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// density_matrix_sim.cpp — Density Matrix simulator
// Gate application uses localized tensor operations on target qubits only,
// identical in structure to the statevector approach. Gate matrices are built
// analytically (same lookup as MPS/statevector) — no per-gate statevector
// allocation. Complexity is O(4^N) for storage, O(4^N * 4^k) for k-qubit gates.

#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/circuit.hpp"
#include "lindblad/detail/pauli_rules.hpp"
#include "lindblad/detail/born_draw.hpp"
#include "lindblad/detail/failure_collector.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/preflight.hpp"
#include "lindblad/detail/chunk_observers.hpp"
#include "lindblad/detail/dm_groups.hpp"
#include "lindblad/detail/dm_kernels.hpp"
#include "lindblad/detail/dm_team.hpp"
#include "lindblad/detail/sampling_settle.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/team_settle.hpp"
#include "lindblad/detail/sv_runs.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/types.hpp"

#include <optional>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>

namespace lindblad {

// =============================================================================
// DensityMatrix
// =============================================================================

DensityMatrix::DensityMatrix()
    : n_qubits(0), dim(1) {
    data.resize(1, Complex128(1.0, 0.0));
}

DensityMatrix::DensityMatrix(int n_qubits)
    : n_qubits(n_qubits), dim(detail::matrix_rows(n_qubits, "DensityMatrix")) {
    data.resize(dim * dim, Complex128(0.0, 0.0));
    data[0] = Complex128(1.0, 0.0);  // |0⟩⟨0|
}

void DensityMatrix::initialize() {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::initialize");
    std::fill(data.begin(), data.end(), Complex128(0.0, 0.0));
    data[0] = Complex128(1.0, 0.0);  // |0...0><0...0|
}

DensityMatrix DensityMatrix::from_statevector(const Statevector& sv) {
    DensityMatrix dm(sv.n_qubits);
    // rho_{ij} = psi_i * conj(psi_j)
    for (size_t i = 0; i < dm.dim; ++i) {
        for (size_t j = 0; j < dm.dim; ++j) {
            dm(i, j) = Complex128(sv.real_parts[i], sv.imag_parts[i]) *
                       Complex128(sv.real_parts[j], -sv.imag_parts[j]);
        }
    }
    return dm;
}

double DensityMatrix::trace() const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::trace");
    double tr = 0.0;
    for (size_t i = 0; i < dim; ++i) tr += data[i * dim + i].real;
    return tr;
}

void DensityMatrix::normalize() {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::normalize");
    const double tr = trace();
    // Refuses rather than returning quietly: a caller who asked for
    // normalization and received an unnormalized matrix has been told nothing.
    // The two states rejected here, zero and non-finite, are the ones where
    // dividing by the trace yields garbage rather than a density matrix.
    if (!is_normalizable(std::abs(tr))) {
        detail::raise<RuntimeFailure>("DensityMatrix::normalize",
            "no trace to divide out; it is zero or non-finite");
    }
    const double inv = 1.0 / tr;
    for (auto& z : data) {
        z.real *= inv;
        z.imag *= inv;
    }
}

bool DensityMatrix::is_normalized(double atol) const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::is_normalized");
    return std::abs(detail::density_trace_real(data.data(), dim) - 1.0) <= atol;
}

void DensityMatrix::check_normalized(ValidationOptions validation) {
    const char* ctx = "DensityMatrix::check_normalized";
    detail::check_density_matrix(n_qubits, dim, data.size(), ctx);
    // Returns before measuring when nothing would consume the residual:
    // reading the diagonal is O(dim), and opting out of a check should cost a
    // branch rather than a pass.
    if (detail::measurement_unused(validation)) return;
    const double tr = detail::density_trace_real(data.data(), dim);
    if (detail::check_trace_normalized(tr, validation, ctx) &&
        detail::normalization_repairable(tr, validation, ctx,
                                         detail::DENSITY_NORMALIZATION)) {
        normalize();
    }
}

double DensityMatrix::purity() const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::purity");
    // Tr(rho^2)
    double pur = 0.0;
    for (size_t i = 0; i < dim; ++i)
        for (size_t k = 0; k < dim; ++k)
            pur += (data[i * dim + k] * data[k * dim + i]).real;
    return pur;
}

bool DensityMatrix::is_valid(double atol) const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::is_valid");
    const double trace_deviation =
        std::abs(detail::density_trace_real(data.data(), dim) - 1.0);
    return detail::residual_within(trace_deviation, atol) &&
           detail::residual_within(detail::hermiticity_deviation(data.data(), dim), atol);
}

// =============================================================================
// Localized sub-block application helpers
//
// rho is row-major dim×dim, so a full row is contiguous. Gates: the ket
// (left) multiply combines contiguous dim-length rows,
// parallelised over background groups; the bra (right) multiply stays
// row-local and parallelises over rows. Channels: applied as ONE fused
// superoperator pass over vectorized sub-blocks (see
// dm_superop_apply_inplace) rather than two sweeps + an accumulate per Kraus
// operator, which would cost a 16-operator two-qubit depolarizing channel
// ~48 full-rho sweeps and two dim² scratch allocations per call.
// =============================================================================

// The kernels are in detail:: so that the team model (dm_team.cpp) can time
// the code a run executes. Each asks dm_team for its threads (dm_team.hpp).
namespace detail {

// The register's width from its dimension (a power of two), and a gate's or
// channel's qubit count from its sub-block dimension.
inline int dm_qubits(size_t dim) { return static_cast<int>(std::bit_width(dim)) - 1; }
inline int dm_gate_qubits(size_t sub_dim) { return static_cast<int>(std::bit_width(sub_dim)) - 1; }

// Build the sub-block offset table (MSB-first internal addressing: sub-index
// bit qi maps to physical qubit qubits[k-1-qi]) and the background-index table
// (all target bits zero) for a k-qubit operator on `qubits`.
void dm_build_tables(int n_qubits, size_t dim, const std::vector<int>& qubits,
                     std::vector<size_t>& sub_off, std::vector<size_t>& bg) {
    const int k = static_cast<int>(qubits.size());
    const size_t sub_dim = size_t(1) << k;
    std::vector<bool> is_tgt(static_cast<size_t>(n_qubits), false);
    for (int q : qubits) is_tgt[static_cast<size_t>(q)] = true;

    sub_off.resize(sub_dim);
    for (size_t s = 0; s < sub_dim; ++s) {
        size_t off = 0;
        for (int qi = 0; qi < k; ++qi)
            if ((s >> qi) & 1) off |= (size_t(1) << qubits[static_cast<size_t>(k - 1 - qi)]);
        sub_off[s] = off;
    }

    const size_t n_bg = dim >> k;
    bg.resize(n_bg);
    for (size_t bidx = 0; bidx < n_bg; ++bidx) {
        size_t b = 0;
        int src_bit = 0;
        for (int bb = 0; bb < n_qubits; ++bb) {
            if (!is_tgt[static_cast<size_t>(bb)]) {
                if ((bidx >> src_bit) & 1) b |= (size_t(1) << bb);
                ++src_bit;
            }
        }
        bg[bidx] = b;
    }
}

// The groups of one row of ρ, by the background column they start at, in the
// blocks a team shares out. Background indices, ascending, are consecutive
// below the lowest target, whose bit is the smallest offset but the first: a
// block is such a run where it holds kEntries groups or more, else kEntries
// groups, else (a register with fewer) all there are.
struct ColumnBlocks {
    ColumnBlocks(const std::vector<size_t>& sub_off, const std::vector<size_t>& columns)
        : bg(columns) {
        size_t run = bg.size();
        for (size_t s = 1; s < sub_off.size(); ++s) run = std::min(run, sub_off[s]);
        consecutive = run >= kEntries;
        size = consecutive ? run : std::min(kEntries, bg.size());
        count = bg.size() / size;
    }
    void apply(const GroupProduct& product, Complex128* row, size_t block,
               GroupProduct::Member* scratch) const {
        const size_t* const at = bg.data() + block * size;
        if (consecutive) product.apply_run(row + *at, size, scratch);
        else product.apply_scattered(row, at, size, scratch);
    }
    const std::vector<size_t>& bg;
    bool consecutive = false;
    size_t size = 1;    // groups in a block
    size_t count = 0;   // blocks in a row
};

// Room for one group a thread, where a group does not fit the stack. Allocated
// before the region, so a failure reaches the caller as an exception.
static std::vector<GroupProduct::Member> dm_group_scratch(const GroupProduct& product, int team) {
    return std::vector<GroupProduct::Member>(product.scratch_members() *
                                             static_cast<size_t>(std::max(team, 1)));
}

static GroupProduct::Member* dm_thread_scratch(std::vector<GroupProduct::Member>& scratch,
                                               const GroupProduct& product) {
    if (scratch.empty()) return nullptr;
#ifdef _OPENMP
    return scratch.data() + product.scratch_members() * static_cast<size_t>(omp_get_thread_num());
#else
    return scratch.data();
#endif
}

// Single-pass channel application (R.1.17): for every (row-background,
// col-background) pair, vec(rho_block)' = S · vec(rho_block), where the
// block is the sub_dim × sub_dim sub-matrix addressed by sub_off on both
// indices and S is the (sub_dim² × sub_dim²) channel superoperator in the
// INTERNAL (MSB-first) sub-index convention,
//   S[(ro·sd + co)·sd² + (ri·sd + ci)] = Σ_k K[ro,ri] · conj(K[co,ci]).
// Every rho element is read and written exactly once: ONE memory sweep for
// the whole channel regardless of its Kraus-operator count.
void dm_superop_apply_inplace(Complex128* data,
                              const std::vector<Complex128>& S,
                              const std::vector<size_t>& sub_off,
                              const std::vector<size_t>& bg,
                              size_t sub_dim, size_t dim) {
    const size_t sd2 = sub_dim * sub_dim;
    std::vector<size_t> off(sd2);
    for (size_t r = 0; r < sub_dim; ++r)
        for (size_t c = 0; c < sub_dim; ++c) off[r * sub_dim + c] = sub_off[r] * dim + sub_off[c];
    const GroupProduct product(S, std::move(off), /*conjugated=*/false);
    const ColumnBlocks columns(sub_off, bg);
    const int n_rows = static_cast<int>(bg.size());
    const int n_blocks = static_cast<int>(columns.count);
    const TeamChoice choice = dm_team({bg.size() * bg.size() * sd2, dm_qubits(dim),
                              dm_superop_class(dm_gate_qubits(sub_dim)), bg.size() * bg.size()});
    const int team = choice.threads;
    std::vector<GroupProduct::Member> scratch = dm_group_scratch(product, team);
    const RegionPlacement placement = region_placement(choice.layout, team > 1);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        enter_region(placement);
        GroupProduct::Member* const mine = dm_thread_scratch(scratch, product);
        #pragma omp for schedule(static) collapse(2)
        for (int rb = 0; rb < n_rows; ++rb)
            for (int cb = 0; cb < n_blocks; ++cb)
                columns.apply(product, data + bg[static_cast<size_t>(rb)] * dim,
                              static_cast<size_t>(cb), mine);
    }
}

// Ket (left) multiply, in-place: rho = U·rho on the row index. A group is one
// column's sub_dim entries, and the groups of a row background start on the
// consecutive entries of one row.
void dm_ket_apply_inplace(Complex128* data,
                          const std::vector<Complex128>& U,
                          const std::vector<size_t>& sub_off,
                          const std::vector<size_t>& bg,
                          size_t sub_dim, size_t dim) {
    std::vector<size_t> off(sub_off);
    for (size_t& o : off) o *= dim;
    const GroupProduct product(U, std::move(off), /*conjugated=*/false);
    std::vector<size_t> starts(dim);
    std::iota(starts.begin(), starts.end(), size_t{0});
    const ColumnBlocks columns({}, starts);
    const int n_bg = static_cast<int>(bg.size());
    const TeamChoice choice = dm_team({bg.size() * dim, dm_qubits(dim), dm_ket_class(dm_gate_qubits(sub_dim)),
                              bg.size()});
    const int team = choice.threads;
    std::vector<GroupProduct::Member> scratch = dm_group_scratch(product, team);
    const RegionPlacement placement = region_placement(choice.layout, team > 1);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        enter_region(placement);
        GroupProduct::Member* const mine = dm_thread_scratch(scratch, product);
        #pragma omp for schedule(static)
        for (int bi = 0; bi < n_bg; ++bi)
            columns.apply(product, data + bg[static_cast<size_t>(bi)] * dim, 0, mine);
    }
}

// Bra (right) multiply, in-place: rho = rho·U† on the column index. Row-local
// (mixes only the sub_dim target columns within each row), parallelised over
// rows. new[c_out] = Σ_{c_in} rho[c_in] · conj(U[c_out, c_in]).
void dm_bra_apply_inplace(Complex128* data,
                          const std::vector<Complex128>& U,
                          const std::vector<size_t>& sub_off,
                          const std::vector<size_t>& bg,
                          size_t sub_dim, size_t dim) {
    const GroupProduct product(U, sub_off, /*conjugated=*/true);
    const ColumnBlocks columns(sub_off, bg);
    const int ndim = static_cast<int>(dim);
    const TeamChoice choice = dm_team({dim * bg.size(), dm_qubits(dim), dm_bra_class(dm_gate_qubits(sub_dim)), dim});
    const int team = choice.threads;
    std::vector<GroupProduct::Member> scratch = dm_group_scratch(product, team);
    const RegionPlacement placement = region_placement(choice.layout, team > 1);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        enter_region(placement);
        GroupProduct::Member* const mine = dm_thread_scratch(scratch, product);
        #pragma omp for schedule(static)
        for (int row = 0; row < ndim; ++row) {
            Complex128* const rp = data + static_cast<size_t>(row) * dim;
            for (size_t cb = 0; cb < columns.count; ++cb) columns.apply(product, rp, cb, mine);
        }
    }
}

// The trace of ρ against one Pauli string: for every row r the entry at column
// r ⊕ flip_mask, with the sign of the parity of r & sign_mask. The rows are cut
// into the fixed segments of reduce_shares_team, each summed in row order and
// the partials folded in segment order, so the bits are those of one thread
// whatever the team (an OpenMP reduction clause leaves the order to the
// runtime). A row reads one entry from a row of its own, so the pass touches a
// cache line per row: its grain work is 16 elements a row.
DmPauliTrace dm_pauli_term_trace(const Complex128* data, size_t dim, size_t flip_mask,
                                 size_t sign_mask) {
    constexpr size_t kElementsPerRowRead = 16;
    const TeamChoice team = dm_team({dim * kElementsPerRowRead, dm_qubits(dim), DmClass::Trace, dim});
    const auto segment = [=](size_t begin, size_t end) {
        DmPauliTrace part;
        for (size_t row = begin; row < end; ++row) {
            const Complex128& rho_rc = data[row * dim + (row ^ flip_mask)];
            if (LINDBLAD_POPCOUNT64(row & sign_mask) & 1) {
                part.re -= rho_rc.real;
                part.im -= rho_rc.imag;
            } else {
                part.re += rho_rc.real;
                part.im += rho_rc.imag;
            }
        }
        return part;
    };
    const auto combine = [](const DmPauliTrace& acc, const DmPauliTrace& part) {
        return DmPauliTrace{acc.re + part.re, acc.im + part.im};
    };
    return reduce_shares_team(dim, team, DmPauliTrace{}, segment, combine);
}

}  // namespace detail

using detail::dm_bra_apply_inplace;
using detail::dm_build_tables;
using detail::dm_ket_apply_inplace;
using detail::dm_superop_apply_inplace;

// =============================================================================
// apply_gate — localized tensor operation: rho -> U * rho * U†
// In-place ket multiply followed by in-place bra multiply. Background
// indices (all target bits = 0) are enumerated directly; each pass is
// OpenMP-parallel and streams contiguous rows.
// =============================================================================

void DensityMatrix::apply_gate(const std::vector<Complex128>& U_in,
                                const std::vector<int>& qubits,
                                ValidationOptions validation) {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::apply_gate");
    detail::check_qubits(qubits, n_qubits, "DensityMatrix::apply_gate");
    detail::check_all_distinct(qubits, "DensityMatrix::apply_gate");
    const int k = static_cast<int>(qubits.size());
    const size_t sub_dim = size_t(1) << k;

    if (U_in.size() != sub_dim * sub_dim) {
        throw std::invalid_argument("Gate matrix size mismatch");
    }

    std::vector<Complex128> U_fixed;
    const std::vector<Complex128>& U = detail::check_unitary_fixing(
        U_in, sub_dim, validation, "DensityMatrix::apply_gate", U_fixed);

    std::vector<size_t> sub_off, bg;
    dm_build_tables(n_qubits, dim, qubits, sub_off, bg);

    dm_ket_apply_inplace(data.data(), U, sub_off, bg, sub_dim, dim);
    dm_bra_apply_inplace(data.data(), U, sub_off, bg, sub_dim, dim);
}

// =============================================================================
// apply_kraus — rho -> sum_k K_k * rho * K_k†
// =============================================================================

// Permute a 2^k x 2^k matrix by k-bit reversal of row and column indices.
// Translates between the project-wide external convention (bit 0 of the
// matrix index = qubits[0]; see docs/Architecture.md "Conventions") and
// DensityMatrix::apply_gate's internal MSB-first sub-block addressing.
static std::vector<Complex128> dm_bit_reverse_matrix(
    const std::vector<Complex128>& M, int k
) {
    const size_t d = 1ULL << k;
    auto rev = [k](size_t idx) {
        size_t r = 0;
        for (int b = 0; b < k; ++b)
            if ((idx >> b) & 1) r |= (size_t(1) << (k - 1 - b));
        return r;
    };
    std::vector<Complex128> out(d * d, Complex128(0.0, 0.0));
    for (size_t r = 0; r < d; ++r)
        for (size_t c = 0; c < d; ++c)
            out[rev(r) * d + rev(c)] = M[r * d + c];
    return out;
}

// Build the channel superoperator from Kraus operators:
//   S[(ro·sd + co)·sd² + (ri·sd + ci)] = Σ_k K[ro,ri] · conj(K[co,ci]).
// `internal_convention` selects the index addressing of the RESULT: true
// bit-reverses each K first (external qubits[0]-is-LSB contract -> internal
// MSB-first sub-block addressing; a no-op for k <= 1), false keeps the
// external convention (used for precomputed plans that go through the
// public apply_channel_superop, which performs the bridge itself).
static std::vector<Complex128> dm_channel_superop(
    const std::vector<std::vector<Complex128>>& kraus_ops, int k,
    bool internal_convention
) {
    const size_t sd = size_t(1) << k;
    const size_t sd2 = sd * sd;
    std::vector<Complex128> S(sd2 * sd2, Complex128(0.0, 0.0));
    for (const auto& K : kraus_ops) {
        const std::vector<Complex128>* Kp = &K;
        std::vector<Complex128> Krev;
        if (internal_convention && k >= 2) {
            Krev = dm_bit_reverse_matrix(K, k);
            Kp = &Krev;
        }
        const auto& M = *Kp;
        for (size_t ro = 0; ro < sd; ++ro)
            for (size_t co = 0; co < sd; ++co)
                for (size_t ri = 0; ri < sd; ++ri) {
                    const Complex128 a = M[ro * sd + ri];
                    if (a.real == 0.0 && a.imag == 0.0) continue;
                    for (size_t ci = 0; ci < sd; ++ci)
                        S[(ro * sd + co) * sd2 + (ri * sd + ci)] +=
                            a * M[co * sd + ci].conj();
                }
    }
    return S;
}

void DensityMatrix::apply_kraus(
    const std::vector<std::vector<Complex128>>& kraus_ops,
    const std::vector<int>& qubits,
    ValidationOptions validation
) {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::apply_kraus");
    // The whole channel is fused into one superoperator and applied in a
    // SINGLE pass over rho. A ket sweep + bra sweep + accumulate per Kraus
    // operator, with two dim² scratch buffers per call, would instead cost a
    // 16-operator two-qubit depolarizing channel ~48 full-rho sweeps per
    // noisy gate. The
    // superoperator build is O(ops · sub_dim⁴) on at-most-16×16 blocks for
    // the 1q/2q channels noise models attach: negligible next to one sweep.
    detail::check_kraus_nonempty(kraus_ops.size(), "DensityMatrix::apply_kraus");
    detail::check_qubits(qubits, n_qubits, "DensityMatrix::apply_kraus");
    detail::check_all_distinct(qubits, "DensityMatrix::apply_kraus");
    const int k = static_cast<int>(qubits.size());
    const size_t sub_dim = size_t(1) << k;
    for (const auto& K : kraus_ops)
        detail::check_size(K.size(), sub_dim * sub_dim,
                           "DensityMatrix::apply_kraus", "Kraus operator");

    detail::check_kraus_tp(kraus_ops, sub_dim, validation,
                           "DensityMatrix::apply_kraus");

    std::vector<size_t> sub_off, bg;
    dm_build_tables(n_qubits, dim, qubits, sub_off, bg);

    const auto S = dm_channel_superop(kraus_ops, k, /*internal_convention=*/true);
    dm_superop_apply_inplace(data.data(), S, sub_off, bg, sub_dim, dim);
}

void DensityMatrix::apply_channel_superop(
    const std::vector<Complex128>& S_ext,
    const std::vector<int>& qubits,
    ValidationOptions validation
) {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::apply_channel_superop");
    // Public contract (external convention, matching KrausChannel and
    // apply_unitary): S is (4^k × 4^k) row-major with
    //   S[(r_out·2^k + c_out)·4^k + (r_in·2^k + c_in)],
    // bit b of every sub-index addressing qubits[b] (LSB-first), and
    //   rho'_block = S · vec(rho_block)
    // on each background-pair sub-block, identity elsewhere. For a Kraus
    // channel, S[(ro,co),(ri,ci)] = Σ_k K[ro,ri]·conj(K[co,ci]). Trace
    // preservation is checked under `validation`, in the superoperator form
    // of the condition: Σ_ro S[(ro,ro),(ri,ci)] = δ_ri,ci.
    const int k = static_cast<int>(qubits.size());
    const size_t sd = size_t(1) << k;
    const size_t sd2 = sd * sd;
    if (S_ext.size() != sd2 * sd2) {
        throw std::invalid_argument("Channel superoperator size mismatch");
    }
    detail::check_qubits(qubits, n_qubits, "DensityMatrix::apply_channel_superop");
    detail::check_all_distinct(qubits, "DensityMatrix::apply_channel_superop");

    // Checked on the external form, before the bit-reversal bridge below: the
    // trace condition is stated in the public convention the caller supplied.
    detail::check_superop_tp(S_ext, sd, validation,
                             "DensityMatrix::apply_channel_superop");

    std::vector<size_t> sub_off, bg;
    dm_build_tables(n_qubits, dim, qubits, sub_off, bg);

    // Bridge to the internal MSB-first addressing by bit-reversing all four
    // sub-indices (a no-op permutation for k <= 1). At most 256×256 entries
    // for the channels noise models attach — negligible next to the sweep.
    const std::vector<Complex128>* Sp = &S_ext;
    std::vector<Complex128> S_int;
    if (k >= 2) {
        auto rev = [k](size_t idx) {
            size_t r = 0;
            for (int b = 0; b < k; ++b)
                if ((idx >> b) & 1) r |= (size_t(1) << (k - 1 - b));
            return r;
        };
        S_int.assign(sd2 * sd2, Complex128(0.0, 0.0));
        for (size_t ro = 0; ro < sd; ++ro)
            for (size_t co = 0; co < sd; ++co)
                for (size_t ri = 0; ri < sd; ++ri)
                    for (size_t ci = 0; ci < sd; ++ci)
                        S_int[(rev(ro) * sd + rev(co)) * sd2 +
                              (rev(ri) * sd + rev(ci))] =
                            S_ext[(ro * sd + co) * sd2 + (ri * sd + ci)];
        Sp = &S_int;
    }

    dm_superop_apply_inplace(data.data(), *Sp, sub_off, bg, sd, dim);
}

void DensityMatrix::apply_permutation(const std::vector<int>& full_perm) {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::apply_permutation");
    // full_perm indexes the whole 2^n basis on both axes; a wrong length or an
    // out-of-range image would read/write out of `out` (UB), a repeat would
    // silently drop rows/cols. Require a genuine bijection of [0, dim).
    detail::check_size(full_perm.size(), dim, "DensityMatrix::apply_permutation",
                       "permutation");
    {
        std::vector<char> seen(dim, 0);
        for (int v : full_perm) {
            if (v < 0 || static_cast<size_t>(v) >= dim)
                detail::throw_structure("DensityMatrix::apply_permutation",
                    "permutation entry " + std::to_string(v) + " out of range [0, " +
                    std::to_string(dim) + ")");
            if (seen[static_cast<size_t>(v)])
                detail::throw_structure("DensityMatrix::apply_permutation",
                    "permutation must be a bijection (repeated image " +
                    std::to_string(v) + ")");
            seen[static_cast<size_t>(v)] = 1;
        }
    }
    // new_rho[full_perm[a], full_perm[b]] = rho[a, b].
    std::vector<Complex128> out(dim * dim, Complex128(0.0, 0.0));
    const detail::TeamChoice choice = detail::dm_team({dim * dim, n_qubits, detail::DmClass::Permute, dim});
    const int team = choice.threads;
    const detail::RegionPlacement placement = detail::region_placement(choice.layout, team > 1);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        detail::enter_region(placement);
        #pragma omp for schedule(static)
        for (long long a = 0; a < static_cast<long long>(dim); ++a) {
            const size_t fa = static_cast<size_t>(full_perm[static_cast<size_t>(a)]);
            const Complex128* __restrict src = data.data() + static_cast<size_t>(a) * dim;
            Complex128* __restrict drow = out.data() + fa * dim;
            for (size_t b = 0; b < dim; ++b)
                drow[static_cast<size_t>(full_perm[b])] = src[b];
        }
    }
    data = std::move(out);
}

void DensityMatrix::apply_mcp_phase(size_t mask, double lambda) {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::apply_mcp_phase");
    // phase(a) = e^{i*lambda} iff (a & mask) == mask, else 1.
    // new_rho[a,b] = phase(a) * conj(phase(b)) * rho[a,b]. Only entries where
    // exactly one of a,b satisfies the mask acquire a net +-lambda phase.
    const double c = std::cos(lambda), s = std::sin(lambda);
    const detail::TeamChoice choice = detail::dm_team({dim * dim, n_qubits, detail::DmClass::Phase, dim});
    const int team = choice.threads;
    const detail::RegionPlacement placement = detail::region_placement(choice.layout, team > 1);
    #pragma omp parallel num_threads(team) if(team > 1)
    {
        detail::enter_region(placement);
        #pragma omp for schedule(static)
        for (long long al = 0; al < static_cast<long long>(dim); ++al) {
            const size_t a = static_cast<size_t>(al);
            const bool pa = (a & mask) == mask;
            Complex128* __restrict row = data.data() + a * dim;
            for (size_t b = 0; b < dim; ++b) {
                const bool pb = (b & mask) == mask;
                if (pa == pb) continue;               // net phase 1
                const double ss = pa ? s : -s;        // pa&&!pb: +lambda; !pa&&pb: -lambda
                const double r = row[b].real, im = row[b].imag;
                row[b].real = r * c - im * ss;
                row[b].imag = r * ss + im * c;
            }
        }
    }
}

std::vector<double> DensityMatrix::probabilities() const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::probabilities");
    std::vector<double> probs(dim);
    for (size_t i = 0; i < dim; ++i)
        probs[i] = std::max(0.0, data[i * dim + i].real);
    return probs;
}

double DensityMatrix::expectation_value(const std::vector<Complex128>& hermitian_op) const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::expectation_value");
    // Tr(rho * O). The loop reads dim * dim entries of the operator, and it
    // returns only the real part, which is the whole trace exactly when O is
    // Hermitian; both are checked first, at the same O(dim^2) cost as the
    // trace itself.
    if (hermitian_op.size() != dim * dim) {
        throw std::invalid_argument(
            "DensityMatrix::expectation_value: the operator has " +
            std::to_string(hermitian_op.size()) + " entries; a " +
            std::to_string(n_qubits) + " qubit state needs " + std::to_string(dim * dim));
    }
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = i; j < dim; ++j) {
            const Complex128 diff = hermitian_op[i * dim + j] - hermitian_op[j * dim + i].conj();
            if (std::abs(diff.real) > DEFAULT_PHYSICAL_ATOL ||
                std::abs(diff.imag) > DEFAULT_PHYSICAL_ATOL) {
                throw std::invalid_argument(
                    "DensityMatrix::expectation_value: the operator is not Hermitian "
                    "(entry (" + std::to_string(i) + ", " + std::to_string(j) +
                    ") differs from the conjugate of (" + std::to_string(j) + ", " +
                    std::to_string(i) + ")). Its expectation value is complex, and "
                    "this returns a real number");
            }
        }
    }
    double result = 0.0;
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            result += (hermitian_op[i * dim + j] * data[j * dim + i]).real;
    return result;
}

double DensityMatrix::expectation_value_sparse(const SparsePauliOp& hamiltonian) const {
    detail::check_density_matrix(n_qubits, dim, data.size(), "DensityMatrix::expectation_value_sparse");
    // Every term, not only the first: the loop below reads term.pauli[q] for
    // q < n_qubits, which runs past a shorter term's string.
    detail::check_observable(hamiltonian, n_qubits,
                                   "DensityMatrix::expectation_value_sparse");
    const int nq = n_qubits;

    // Tr(ρH) = Σ_terms coeff · Tr(ρ · P_term)
    // For each Pauli string, P[k, row] ≠ 0 only when k = row ⊕ flip_mask
    // (flip_mask covers X and Y positions). The per-row phase is
    // i^{#Y} · (-1)^{popcount(row & sign_mask)} where sign_mask covers Z and Y
    // positions. The i^{#Y} factor is a per-term constant
    // folded into the coefficient (same trick as SparsePauliOp to_matrix), the
    // per-row sign is one popcount parity, and the row loop is a reduction in
    // fixed segments (dm_pauli_term_trace).
    const detail::ScopedCallersMask callers;
    double result = 0.0;
    for (const auto& term : hamiltonian.terms) {
        // Project convention (docs/Architecture.md "Conventions"): Pauli
        // strings are LSB-first, pauli[q] acts on qubit q = bit q.
        size_t flip_mask = 0, sign_mask = 0;
        int y_count = 0;
        for (int q = 0; q < nq; ++q) {
            const char p = term.pauli[q];
            if (p == 'X') {
                flip_mask |= (1ULL << q);
            } else if (p == 'Y') {
                flip_mask |= (1ULL << q);
                sign_mask |= (1ULL << q);
                ++y_count;
            } else if (p == 'Z') {
                sign_mask |= (1ULL << q);
            }
        }

        // c = coeff · i^{#Y} (constant per term).
        double ty_r = 1.0, ty_i = 0.0;
        switch (y_count & 3) {
            case 1: ty_r = 0.0; ty_i = 1.0; break;
            case 2: ty_r = -1.0; ty_i = 0.0; break;
            case 3: ty_r = 0.0; ty_i = -1.0; break;
            default: break;
        }
        const double c_re = term.coeff.real * ty_r - term.coeff.imag * ty_i;
        const double c_im = term.coeff.real * ty_i + term.coeff.imag * ty_r;

        const detail::DmPauliTrace tr = detail::dm_pauli_term_trace(data.data(), dim, flip_mask, sign_mask);
        const double tr_re = tr.re, tr_im = tr.im;

        result += c_re * tr_re - c_im * tr_im;
    }

    return result;
}

// =============================================================================
// Analytic gate matrices — avoid statevector allocation overhead
// =============================================================================

static std::vector<Complex128> gate_matrix_for_dm(const Instruction& inst) {
    using GT = Instruction::GateType;
    const auto& p = inst.params;
    constexpr double inv_sqrt2 = INV_SQRT2;

    int k = inst.num_qubits();
    size_t sub_dim = 1ULL << k;
    std::vector<Complex128> U(sub_dim * sub_dim, Complex128(0.0, 0.0));
    auto set = [&](size_t r, size_t c, Complex128 v) { U[r * sub_dim + c] = v; };

    switch (inst.type) {
        // === Single-qubit diagonal / off-diagonal ===
        case GT::H: {
            set(0,0,{inv_sqrt2,0}); set(0,1,{inv_sqrt2,0});
            set(1,0,{inv_sqrt2,0}); set(1,1,{-inv_sqrt2,0}); break;
        }
        case GT::X: set(0,1,{1,0}); set(1,0,{1,0}); break;
        case GT::Y: set(0,1,{0,-1}); set(1,0,{0,1}); break;
        case GT::Z: set(0,0,{1,0}); set(1,1,{-1,0}); break;
        case GT::S: set(0,0,{1,0}); set(1,1,{0,1}); break;
        case GT::SDG: set(0,0,{1,0}); set(1,1,{0,-1}); break;
        case GT::T: set(0,0,{1,0}); set(1,1,{inv_sqrt2, inv_sqrt2}); break;
        case GT::TDG: set(0,0,{1,0}); set(1,1,{inv_sqrt2, -inv_sqrt2}); break;
        case GT::SX: {
            set(0,0,{0.5,0.5}); set(0,1,{0.5,-0.5});
            set(1,0,{0.5,-0.5}); set(1,1,{0.5,0.5}); break;
        }
        case GT::SXDG: {
            set(0,0,{0.5,-0.5}); set(0,1,{0.5,0.5});
            set(1,0,{0.5,0.5}); set(1,1,{0.5,-0.5}); break;
        }
        case GT::RX: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,0}); set(0,1,{0,-s}); set(1,0,{0,-s}); set(1,1,{c,0}); break;
        }
        case GT::RY: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,0}); set(0,1,{-s,0}); set(1,0,{s,0}); set(1,1,{c,0}); break;
        }
        case GT::RZ: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,-s}); set(1,1,{c,s}); break;
        }
        case GT::P: {
            set(0,0,{1,0}); set(1,1,{std::cos(p[0]), std::sin(p[0])}); break;
        }
        case GT::U: case GT::U3: {
            double th=p[0], ph=p[1], la=p[2];
            double c=std::cos(th/2), s=std::sin(th/2);
            set(0,0,{c,0});
            set(0,1,{-s*std::cos(la), -s*std::sin(la)});
            set(1,0,{s*std::cos(ph), s*std::sin(ph)});
            set(1,1,{c*std::cos(ph+la), c*std::sin(ph+la)}); break;
        }
        case GT::U1: {
            set(0,0,{1,0}); set(1,1,{std::cos(p[0]), std::sin(p[0])}); break;
        }
        case GT::U2: {
            double ph=p[0], la=p[1];
            set(0,0,{inv_sqrt2,0});
            set(0,1,{-inv_sqrt2*std::cos(la), -inv_sqrt2*std::sin(la)});
            set(1,0,{inv_sqrt2*std::cos(ph), inv_sqrt2*std::sin(ph)});
            set(1,1,{inv_sqrt2*std::cos(ph+la), inv_sqrt2*std::sin(ph+la)}); break;
        }
        // === Two-qubit gates (4x4) ===
        case GT::CX:
            set(0,0,{1,0}); set(1,1,{1,0}); set(2,3,{1,0}); set(3,2,{1,0}); break;
        case GT::CY:
            set(0,0,{1,0}); set(1,1,{1,0}); set(2,3,{0,-1}); set(3,2,{0,1}); break;
        case GT::CZ:
            set(0,0,{1,0}); set(1,1,{1,0}); set(2,2,{1,0}); set(3,3,{-1,0}); break;
        case GT::CH:
            set(0,0,{1,0}); set(1,1,{1,0});
            set(2,2,{inv_sqrt2,0}); set(2,3,{inv_sqrt2,0});
            set(3,2,{inv_sqrt2,0}); set(3,3,{-inv_sqrt2,0}); break;
        case GT::SWAP:
            set(0,0,{1,0}); set(1,2,{1,0}); set(2,1,{1,0}); set(3,3,{1,0}); break;
        case GT::ISWAP:
            set(0,0,{1,0}); set(1,2,{0,1}); set(2,1,{0,1}); set(3,3,{1,0}); break;
        case GT::CRX: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{1,0}); set(1,1,{1,0});
            set(2,2,{c,0}); set(2,3,{0,-s}); set(3,2,{0,-s}); set(3,3,{c,0}); break;
        }
        case GT::CRY: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{1,0}); set(1,1,{1,0});
            set(2,2,{c,0}); set(2,3,{-s,0}); set(3,2,{s,0}); set(3,3,{c,0}); break;
        }
        case GT::CRZ: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{1,0}); set(1,1,{1,0});
            set(2,2,{c,-s}); set(3,3,{c,s}); break;
        }
        case GT::CP: {
            set(0,0,{1,0}); set(1,1,{1,0}); set(2,2,{1,0});
            set(3,3,{std::cos(p[0]), std::sin(p[0])}); break;
        }
        case GT::CU: {
            double th=p[0],ph=p[1],la=p[2],ga=p[3];
            double c=std::cos(th/2), s=std::sin(th/2);
            set(0,0,{1,0}); set(1,1,{1,0});
            set(2,2,{std::cos(ga)*c, std::sin(ga)*c});
            set(2,3,{-std::cos(ga+la)*s, -std::sin(ga+la)*s});
            set(3,2,{std::cos(ga+ph)*s, std::sin(ga+ph)*s});
            set(3,3,{std::cos(ga+ph+la)*c, std::sin(ga+ph+la)*c}); break;
        }
        case GT::ECR: {
            Complex128 s(inv_sqrt2, 0), si(0, inv_sqrt2);
            set(0,2,s); set(0,3,si); set(1,2,si); set(1,3,s);
            set(2,0,s); set(2,1,{0,-inv_sqrt2}); set(3,0,{0,-inv_sqrt2}); set(3,1,s); break;
        }
        case GT::RZX: {
            // exp(-i t/2 Z(x)X), Z on qubits[0] (MSB of this builder's index),
            // X on qubits[1] (LSB). X couples index pairs differing in the LSB;
            // the sign of the off-diagonal follows the Z eigenvalue of the MSB:
            // rows 0,1 (Z=+1) get -i*sin, rows 2,3 (Z=-1) get +i*sin.
            // Matches gates::apply_rzx (statevector reference implementation).
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,0}); set(0,1,{0,-s}); set(1,0,{0,-s}); set(1,1,{c,0});
            set(2,2,{c,0}); set(2,3,{0,s});  set(3,2,{0,s});  set(3,3,{c,0}); break;
        }
        case GT::RXX: {
            // exp(-i t/2 X(x)X): cos on the full diagonal, -i*sin on the
            // anti-diagonal. Matches gates::apply_rxx.
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,0}); set(1,1,{c,0}); set(2,2,{c,0}); set(3,3,{c,0});
            set(0,3,{0,-s}); set(1,2,{0,-s});
            set(2,1,{0,-s}); set(3,0,{0,-s}); break;
        }
        case GT::RYY: {
            // exp(-i t/2 Y(x)Y): cos on the full diagonal, +i*sin on the outer
            // anti-diagonal and -i*sin on the inner. Matches gates::apply_ryy.
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,0}); set(1,1,{c,0}); set(2,2,{c,0}); set(3,3,{c,0});
            set(0,3,{0,s}); set(1,2,{0,-s});
            set(2,1,{0,-s}); set(3,0,{0,s}); break;
        }
        case GT::RZZ: {
            double c=std::cos(p[0]/2), s=std::sin(p[0]/2);
            set(0,0,{c,-s}); set(1,1,{c,s}); set(2,2,{c,s}); set(3,3,{c,-s}); break;
        }
        // === Three-qubit gates (8x8) ===
        case GT::CCX: {
            // Toffoli: flip target if both controls are |1⟩
            for (size_t i = 0; i < 8; ++i) U[i*8+i] = Complex128(1.0, 0.0);
            // Swap positions 6 and 7
            U[6*8+6] = Complex128(0.0, 0.0); U[7*8+7] = Complex128(0.0, 0.0);
            U[6*8+7] = Complex128(1.0, 0.0); U[7*8+6] = Complex128(1.0, 0.0); break;
        }
        case GT::CCZ: {
            for (size_t i = 0; i < 8; ++i) U[i*8+i] = Complex128(1.0, 0.0);
            U[7*8+7] = Complex128(-1.0, 0.0); break;
        }
        case GT::CSWAP: {
            // Fredkin: swap qubits 1,2 when control is |1⟩
            for (size_t i = 0; i < 8; ++i) U[i*8+i] = Complex128(1.0, 0.0);
            // |110⟩=6 <-> |101⟩=5
            U[5*8+5] = Complex128(0.0, 0.0); U[6*8+6] = Complex128(0.0, 0.0);
            U[5*8+6] = Complex128(1.0, 0.0); U[6*8+5] = Complex128(1.0, 0.0); break;
        }
        case GT::RCCX: {
            // Margolus / relative-phase Toffoli: H T CX Tdg CX T CX Tdg H
            // Matches statevector apply_rccx decomposition exactly.
            // |000⟩-|011⟩ identity, |100⟩→|100⟩, |101⟩→-|101⟩,
            // |110⟩→i|111⟩, |111⟩→-i|110⟩
            for (size_t i = 0; i < 8; ++i) U[i*8+i] = Complex128(1.0, 0.0);
            U[5*8+5] = Complex128(-1.0, 0.0);   // |101⟩ → -|101⟩
            U[6*8+6] = Complex128(0.0, 0.0);     // clear diagonal
            U[6*8+7] = Complex128(0.0, -1.0);    // |111⟩ contributes -i to row 6
            U[7*8+6] = Complex128(0.0, 1.0);     // |110⟩ → i|111⟩
            U[7*8+7] = Complex128(0.0, 0.0);     // clear diagonal
            break;
        }
        case GT::UNITARY: {
            // Convention bridge. Instruction::matrix follows the project-wide
            // contract (docs/Architecture.md "Conventions"): bit 0 (LSB) of the
            // matrix index is qubits[0]. DensityMatrix::apply_gate addresses
            // the sub-block with qubits[0] as the MSB, so permute rows and
            // columns by k-bit reversal. Mirrors the bridge in mps_sim.cpp.
            if (k <= 1 || inst.matrix.empty()) return inst.matrix;
            return dm_bit_reverse_matrix(inst.matrix, k);
        }
        default:
            // Identity
            for (size_t i = 0; i < sub_dim; ++i) U[i * sub_dim + i] = Complex128(1.0, 0.0);
            break;
    }
    return U;
}

// =============================================================================
// DensityMatrixSimulator::run
// =============================================================================

// True when no instruction (other than BARRIER) acts on a qubit after that
// qubit has been measured: outcomes can then be sampled from the final
// density matrix in one pass. A second MEASURE or RESET on a measured qubit
// forces the per-shot trajectory path.
static bool dm_measures_are_terminal(const QuantumCircuit& circuit) {
    std::vector<bool> measured(static_cast<size_t>(circuit.n_qubits), false);
    for (const auto& inst : circuit.instructions) {
        if (inst.type == Instruction::GateType::BARRIER) continue;
        for (int q : inst.qubits)
            if (q >= 0 && q < circuit.n_qubits &&
                measured[static_cast<size_t>(q)])
                return false;
        if (inst.type == Instruction::GateType::MEASURE)
            measured[static_cast<size_t>(inst.qubits[0])] = true;
    }
    return true;
}

// Whether `dm` is a state a run may hand back: every entry finite and the
// real trace above zero. A zero or non-finite final state can only come from
// a matrix or channel whose physical check was waived.
static bool dm_is_finite_with_trace(const DensityMatrix& dm) noexcept {
    for (const Complex128& entry : dm.data) {
        if (!is_finite_strict(entry.real) || !is_finite_strict(entry.imag)) return false;
    }
    double trace = 0.0;
    for (size_t i = 0; i < dm.dim; ++i) trace += dm.data[i * dm.dim + i].real;
    return trace > 0.0;
}

// One mid-circuit MEASURE on a trajectory's matrix: draws the outcome from the
// diagonal, collapses and renormalises the matrix onto it, and returns the bit
// the classical register records, which readout error may flip.
//
// The diagonal's two halves, qubit bit 0 and bit 1, are summed first. Their raw
// sum is the trace, judged before the draw as normalize() judges it, so a state
// with no trace is refused with the engine untouched. Each half is then clamped
// at 0, which only raises the total, and the draw divides by that total:
// prob0 / total is exactly 1 or 0 when the other half is empty, so an outcome
// of weight zero is never drawn and p_out is positive.
//
// Readout error (issue #33) flips the RECORDED value with the qubit's confusion
// probability. The matrix stays collapsed to the true outcome; only the
// classical record (and any feedforward reading it) sees the noisy bit. The
// flip draws from the same engine, after the outcome; an ideal model draws
// nothing extra.
static int dm_measure_qubit(DensityMatrix& dm, int qubit, const NoiseModel& noise_model,
                            ShotRng& rng) {
    double prob0 = 0.0;
    double prob1 = 0.0;
    for (size_t i = 0; i < dm.dim; ++i) {
        const double w = dm.data[i * dm.dim + i].real;
        if ((i >> qubit) & 1) prob1 += w;
        else                  prob0 += w;
    }
    detail::require_norm_to_sample(prob0 + prob1, "DensityMatrixSimulator::run");
    prob0 = std::max(0.0, prob0);
    prob1 = std::max(0.0, prob1);
    const double total = prob0 + prob1;

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    const int outcome = (udist(rng) < prob0 / total) ? 0 : 1;
    const double p_out = (outcome == 0) ? prob0 : prob1;

    // Project: zero out rho_{ij} where qubit bit of i or j != outcome.
    for (size_t i = 0; i < dm.dim; ++i) {
        const int bi = (i >> qubit) & 1;
        for (size_t j = 0; j < dm.dim; ++j) {
            const int bj = (j >> qubit) & 1;
            if (bi != outcome || bj != outcome)
                dm.data[i * dm.dim + j] = Complex128(0.0, 0.0);
        }
    }
    const double inv_p = 1.0 / p_out;
    for (auto& v : dm.data) { v.real *= inv_p; v.imag *= inv_p; }

    int recorded = outcome;
    auto ro_it = noise_model.readout_errors.find(qubit);
    if (ro_it != noise_model.readout_errors.end()) {
        const double flip_p = (outcome == 0)
            ? ro_it->second.prob_meas_1_prep_0
            : ro_it->second.prob_meas_0_prep_1;
        if (flip_p > 0.0 && udist(rng) < flip_p) recorded ^= 1;
    }
    return recorded;
}

// One trajectory shot's work for detail::shot_team, in one-qubit-gate
// amplitudes: its restore and each instruction it runs, every one a pass over
// the matrix's entries.
static std::size_t dm_shot_work(std::size_t entries, std::size_t instructions) {
    return static_cast<std::size_t>(detail::saturating_mul(
        static_cast<std::uint64_t>(entries),
        detail::saturating_add(static_cast<std::uint64_t>(instructions), 1)));
}

// The shapes (shot_split.hpp) worth weighing for a run sampled shot by shot, the
// sweep's first.
//   passes = the passes over the matrix one shot runs
//   held   = the bytes the run holds with one working matrix
static std::vector<detail::SplitShape> dm_split_contenders(
    int n_qubits, int shots, std::size_t passes, const DensityMatrixSimulator::Options& options,
    std::uint64_t cap_bytes, std::uint64_t held, detail::DmTeamModel& model, bool every) {
    const std::size_t dim = std::size_t{1} << n_qubits;
    const detail::DmWork work{dim * dim, n_qubits, detail::DmClass::Ket1, dim};
    detail::SplitQuery query;
    query.kind = detail::SplitKind::DensityMatrix;
    query.sweep_qubits = model.sweep_qubits(n_qubits);
    const std::size_t sweep_dim = std::size_t{1} << query.sweep_qubits;
    query.state_bytes = detail::complex_bytes(dim * dim);
    query.scratch_bytes = detail::complex_bytes(sweep_dim * sweep_dim);
    query.room_bytes = cap_bytes > held ? cap_bytes - held : 0;
    query.named = detail::shot_threads_asked(options.max_parallel_shots);
    query.min_cached_states = options.shot_team_min_cached_states;
    query.chunks = detail::chunk_shots(shots).count;
    query.at_once = options.team_settling == TeamSettling::FirstCall;
    query.every = every;
    query.one_team_seconds = model.sweep_seconds(work);
    const int sweep_gates = std::min(2, query.sweep_qubits);
    query.run_sweeps = static_cast<double>(shots) * static_cast<double>(passes) /
                       static_cast<double>(detail::DmSweep::kPassesPerGate * sweep_gates);
    query.make_sweep = [m = query.sweep_qubits]() -> std::function<void()> {
        return [sweep = std::make_shared<detail::DmSweep>(m)] { (*sweep)(); };
    };
    return detail::split_contenders(query);
}

// One trajectory from instruction `first` on: conditions honoured, MEASURE
// outcomes drawn from rng into clreg.
//   apply   = applies instruction ii to a matrix (everything but MEASURE and
//             BARRIER)
//   watcher = null unless observers are attached; view is then the matrix's
template <class Apply>
static void dm_run_trajectory(DensityMatrix& dm, const QuantumCircuit& circuit,
                              const NoiseModel& noise_model, const Apply& apply,
                              std::size_t first, int n_clbits, std::vector<int>& clreg,
                              ShotRng& rng, detail::ShotPosition& pos,
                              detail::ObservationRunner* watcher) {
    using GT = Instruction::GateType;
    const StateView view(StateForm::DensityMatrix, &dm, dm.n_qubits);
    const std::size_t end = circuit.instructions.size();
    if (watcher) watcher->at_start(view);
    for (std::size_t ii = first; ii < end; ++ii) {
        const auto& inst = circuit.instructions[ii];
        if (watcher) watcher->before_instruction(static_cast<int>(ii), inst, view);
        pos.at_instruction(static_cast<int>(ii), &inst);
        detail::FiringGuard fire(watcher, static_cast<int>(ii), inst, view);
        if (inst.type == GT::BARRIER) continue;
        if (inst.has_condition) {
            const int cv = (inst.condition_clbit < n_clbits)
                               ? clreg[static_cast<std::size_t>(inst.condition_clbit)]
                               : 0;
            if (cv != inst.condition_value) continue;
        }
        if (inst.type == GT::MEASURE) {
            const int qubit = inst.qubits[0];
            const int clbit = inst.clbits.empty() ? qubit : inst.clbits[0];
            const int recorded = dm_measure_qubit(dm, qubit, noise_model, rng);
            if (clbit >= 0 && clbit < n_clbits) clreg[static_cast<std::size_t>(clbit)] = recorded;
            continue;
        }
        apply(dm, ii);
    }
    if (watcher) watcher->at_end(view, static_cast<int>(end) - 1);
    pos.leave_instructions();
}

// =============================================================================
// Settling - the run's team chosen on the circuit's own passes (team_settle.hpp)
// =============================================================================
// There is no fusion plan to build: every candidate runs the same passes, and
// the results do not depend on which one wins. The trial overwrites the run's
// matrix, which is written again before the first gate, and its decisions are
// noted in a view of the run's model.

// What the run does about its team.
struct DmSettling {
    TeamSettlingStatus status = TeamSettlingStatus::GrainRule;
    int candidates = 0;
    std::optional<detail::SettleKey> key;
    detail::SettleTicket ticket;
    std::vector<detail::TeamChoice> shortlist;
    std::vector<detail::SplitShape> contenders;  // a run whose shots may share the threads
    detail::SplitShape shape;                    // the run's, {1, 1} for none
};

// Pins the team that runs the passes under `shape`.
static void dm_pin_shape(const detail::SplitShape& shape, const detail::TeamChoice& one_team,
                         detail::DmTeamModel& model) {
    model.set_run_choice(shape.split()
                             ? detail::TeamChoice{shape.threads, detail::TeamLayout::Packed}
                             : one_team);
}

// The team among `candidates` that walks the circuit's unconditioned passes
// fastest. A walk of no more than SETTLE_WHOLE_SECONDS is timed whole, from the
// run's starting state, as a run spends it; a longer one is sampled.
//   passes = the instructions apply() runs unconditionally
//   held   = the candidate a circuit weighed again is settled on
template <class Apply>
static detail::TeamChoice dm_settle_team(const std::vector<detail::TeamChoice>& candidates,
                                         std::vector<std::size_t> passes, const RunPlan& plan,
                                         const Apply& apply, DensityMatrix& dm,
                                         detail::DmTeamModel& model,
                                         std::optional<std::size_t> held) {
    using Clock = std::chrono::steady_clock;
    const bool memory_bound =
        detail::settle_memory_bound(static_cast<double>(detail::complex_bytes(dm.data.size())));
    const detail::SettleSample sample = detail::settle_sample(std::move(passes), memory_bound);
    if (sample.starts.empty()) return candidates[held.value_or(0)];

    detail::DmTeamModel trial_model = model.worker_view();
    const detail::ScopedDmTrialModel in_force(trial_model);
    // Every element the same value, a state of trace 1: no pass of the stretch
    // that follows meets a denormal. A channel can shrink an element at every
    // pass, so the values are written again before each stretch.
    const auto refill = [&] {
        std::fill(dm.data.begin(), dm.data.end(),
                  Complex128(1.0 / static_cast<double>(dm.dim), 0.0));
    };
    bool whole = false;
    detail::SettleTrial trial;
    trial.call = [&] {
        if (whole) {
            detail::apply_initial_state(plan, dm, "DensityMatrixSimulator::run");
            for (const std::size_t ii : sample.passes) apply(dm, ii);
            return;
        }
        for (const std::size_t start : sample.starts)
            for (std::size_t j = 0; j < sample.length; ++j)
                apply(dm, sample.passes[start + j]);
    };
    trial.select = [&](std::size_t i) {
        trial_model.set_run_choice(candidates[i]);
        if (!whole) refill();
    };
    trial.warm = !memory_bound;

    // The way: one sampled call of the sweep's candidate, scaled to a walk.
    detail::LeftoverWorkers leftover;
    trial.select(0);
    leftover.clear_for(candidates.front());
    trial.call();
    const auto t0 = Clock::now();
    trial.call();
    whole = std::chrono::duration<double>(Clock::now() - t0).count() * sample.scale <=
            detail::SETTLE_WHOLE_SECONDS;
    leftover.ran(candidates.front());
    trial.scale.assign(candidates.size(), whole ? 1.0 : sample.scale);

    const detail::TeamChoice winner =
        candidates[detail::settle_rounds(candidates, trial, leftover, held)];
    // The runs that follow start without the other candidates' workers too.
    (void)detail::park_leftover_workers(winner);
    return winner;
}

// The shape among `contenders` that finishes the run's chunks first, whole
// trajectories timed on every worker at once, each worker with a matrix of its
// own. The outcomes drawn belong to the trial and are dropped.
//   first = where a shot starts: the end of the prefix when the run keeps a
//           snapshot of it, else 0
//   reuse = each shot starts from a snapshot
//   held  = the shape a circuit weighed again is settled on
template <class Apply>
static detail::SplitShape dm_settle_split(const std::vector<detail::SplitShape>& contenders,
                                          const detail::TeamChoice& one_team, int shots,
                                          const QuantumCircuit& circuit,
                                          const NoiseModel& noise_model, const RunPlan& plan,
                                          const Apply& apply, std::size_t first, bool reuse,
                                          int n_clbits, DensityMatrix& dm,
                                          detail::DmTeamModel& model,
                                          std::optional<std::size_t> held) {
    detail::DmTeamModel trial_model = model.worker_view();
    const detail::ScopedDmTrialModel in_force(trial_model);
    detail::LeftoverWorkers leftover;
    const int chunks = detail::chunk_shots(shots).count;
    // A state of trace 1 in which every measurement has two outcomes: what a
    // shot copies.
    std::fill(dm.data.begin(), dm.data.end(),
              Complex128(1.0 / static_cast<double>(dm.dim), 0.0));
    const auto make_shot = [&]() -> std::function<void()> {
        return [&, matrix = std::make_shared<DensityMatrix>(circuit.n_qubits),
                clreg = std::vector<int>(static_cast<std::size_t>(n_clbits)),
                rng = detail::prefix_stream(0, 0), pos = detail::ShotPosition{}]() mutable {
            if (reuse)
                *matrix = dm;
            else
                detail::apply_initial_state(plan, *matrix, "DensityMatrixSimulator::run");
            std::fill(clreg.begin(), clreg.end(), 0);
            dm_run_trajectory(*matrix, circuit, noise_model, apply, first, n_clbits, clreg, rng,
                              pos, nullptr);
        };
    };
    std::vector<detail::SettleRounds> rounds(contenders.size());
    for (const std::size_t i : detail::shapes_fewest_first(contenders, one_team)) {
        dm_pin_shape(contenders[i], one_team, trial_model);
        const detail::TeamChoice whole{detail::shape_threads(contenders[i], one_team),
                                       detail::TeamLayout::Spread};
        leftover.clear_for(whole);
        rounds[i] = detail::settle_shape_seconds(contenders[i], chunks, make_shot);
        leftover.ran(whole);
    }
    return contenders[detail::settle_pick(rounds, held)];
}

// Every field of Options, for a failed run's record.
static void record_options(detail::FailureCollector& failure,
                           const DensityMatrixSimulator::Options& o) {
    using detail::option_value;
    failure.add_option("max_parallel_threads", option_value(o.max_parallel_threads));
    failure.add_option("min_amplitudes_per_thread", option_value(o.min_amplitudes_per_thread));
    failure.add_option("threading_costs", option_value(o.threading_costs));
    failure.add_option("thread_placement", option_value(o.thread_placement));
    failure.add_option("team_settling", option_value(o.team_settling));
    failure.add_option("max_memory_mb", option_value(o.max_memory_mb));
    failure.add_option("prefix_reuse", option_value(o.prefix_reuse));
    failure.add_option("max_parallel_shots", option_value(o.max_parallel_shots));
    failure.add_option("shot_memory", option_value(o.shot_memory));
    failure.add_option("shot_team_min_cached_states",
                       option_value(o.shot_team_min_cached_states));
    failure.add_option("shot_counting", option_value(o.shot_counting));
    failure.add_option("shot_counting_distinct_fraction",
                       option_value(o.shot_counting_distinct_fraction));
}

DensityMatrixSimulator::Result DensityMatrixSimulator::run(
    const QuantumCircuit& circuit_in,
    const NoiseModel& noise_model,
    int shots,
    uint64_t seed,
    const RunPlan& plan
) {
    ScopedWarningFlush flush_on_exit;
    Result result;

    // Declared outside the try block so the failure path can still reach them:
    // the collector, the harness, the matrix being evolved, and the circuit an
    // instruction the collector names may belong to.
    detail::FailureCollector failure("DensityMatrixSimulator::run", "density_matrix",
                                     circuit_in, shots, plan);
    failure.set_noise_model(noise_model);
    std::optional<detail::ObservationRunner> runner;
    std::optional<DensityMatrix> dm_slot;
    // Declared before the try block so they outlive the run's scopes and the
    // report can read them; they end with the call, the team scope first.
    std::optional<detail::ScopedPlacement> placement;
    std::optional<detail::ScopedDmTeam> dm_team_scope;
    std::optional<QuantumCircuit> repaired_storage;
    // The failing shot's matrix when a shot loop failed; it held that matrix on
    // whichever thread ran the shot.
    std::optional<FailedRun::State> adopted_state;

    try {
        detail::check_circuit_has_qubits(circuit_in.n_qubits,
                                         "DensityMatrixSimulator::run");
        detail::check_require(options.max_parallel_shots >= 0, "DensityMatrixSimulator::run",
                              "Options::max_parallel_shots must be >= 0 (0 = automatic, "
                              "1 = serial), got " + std::to_string(options.max_parallel_shots));
        detail::check_shot_counting("DensityMatrixSimulator::run",
                                    options.shot_counting_distinct_fraction);
        // A run holds one density matrix; a prefix snapshot, when taken, is
        // judged on its own below.
        const std::uint64_t one_matrix =
            detail::complex_bytes(detail::pow2_saturating(2 * circuit_in.n_qubits));
        const std::uint64_t cap_bytes = detail::require_memory_budget(
            one_matrix, options.max_memory_mb, "DensityMatrixSimulator::run");
        // Every parallel region of the run takes Options::max_parallel_threads,
        // and every pass over the matrix the team rule of Options::
        // min_amplitudes_per_thread; the caller's own settings are back on
        // return. A set threading_costs is judged before the first gate.
        const detail::ScopedThreadCap threads(options.max_parallel_threads,
                                              "DensityMatrixSimulator::run");
        detail::check_threading_costs("DensityMatrixSimulator::run", options.threading_costs);
        // The scratch matrix a team measurement times a pass on answers to what
        // the cap leaves beside the run's own matrix. The placement comes
        // first: the team's table is the placed one when placement is in force.
        placement.emplace(options.thread_placement);
        dm_team_scope.emplace(options.min_amplitudes_per_thread, options.threading_costs,
                              cap_bytes > one_matrix ? cap_bytes - one_matrix : 0);
        auto t_start = std::chrono::high_resolution_clock::now();

        // Everything the instructions decide on their own, operand indices
        // first, before any state is touched, each refusal naming its
        // instruction.
        detail::preflight_instructions(circuit_in, "DensityMatrixSimulator::run");
        // Under Repair::Attempt a repaired copy is executed and the caller's
        // circuit is left exactly as it was handed over; Repair::None binds
        // straight to it and nothing is copied.
        repaired_storage = circuit_in.validated_physical();
        const QuantumCircuit& circuit =
            repaired_storage ? *repaired_storage : circuit_in;
        const uint64_t base_seed =
            seed == 0 ? static_cast<uint64_t>(std::random_device{}()) : seed;
        failure.set_seed(base_seed);

        // Execution strategy (see docs/api/simulators.md, Execution semantics):
        // per-shot trajectories whenever a classical condition exists OR a
        // measurement is followed by further operations on its qubit (the
        // collapse then influences later evolution and must be drawn per
        // shot). Otherwise: one pass with MEASURE deferred to sampling.
        // shots == 0 on the per-shot path runs a single seeded trajectory.
        bool has_feedforward = false;
        bool has_measure = false;
        const int n_clbits = circuit.n_clbits > 0 ? circuit.n_clbits : circuit.n_qubits;
        for (const auto& inst : circuit.instructions) {
            if (inst.has_condition) has_feedforward = true;
            if (inst.type == Instruction::GateType::MEASURE) has_measure = true;
        }
        const bool needs_per_shot =
            has_feedforward ||
            (has_measure && !dm_measures_are_terminal(circuit));

        // Reusable Kraus operators for RESET (|0><0| and |0><1| channels).
        const std::vector<Complex128> K0_reset = {
            Complex128(1,0), Complex128(0,0),
            Complex128(0,0), Complex128(0,0)
        };
        const std::vector<Complex128> K1_reset = {
            Complex128(0,0), Complex128(1,0),
            Complex128(0,0), Complex128(0,0)
        };

        // Per-instruction plan, resolved ONCE. Resolving inside apply_inst
        // instead would deep-copy every Kraus matrix and rebuild the gate
        // matrix per shot per gate. All of it is constant across shots, so
        // precompute here: gate matrices, and each attached channel FUSED
        // into its internal-convention superoperator with its stride tables,
        // so application is one dm_superop_apply_inplace sweep with zero
        // per-call setup (matters most on the per-shot trajectory path).
        struct ResolvedError {
            std::vector<Complex128> superop;   // internal-convention channel superop
            std::vector<size_t> sub_off, bg;   // stride tables for its qubit set
            size_t sub_dim;
            bool after_gate;
        };
        const size_t n_inst = circuit.instructions.size();
        std::vector<std::vector<Complex128>> gate_mats(n_inst);
        std::vector<std::vector<ResolvedError>> inst_errors(n_inst);
        // Structured ops applied without a dense matrix:
        //   op_kind 0 = matrix gate, 1 = permutation, 2 = mcp phase.
        std::vector<char> op_kind(n_inst, 0);
        std::vector<std::vector<int>> op_perm(n_inst);
        std::vector<size_t> op_mask(n_inst, 0);
        std::vector<double> op_lambda(n_inst, 0.0);
        const size_t dim = size_t(1) << circuit.n_qubits;  // full-register dim
        const bool ideal = noise_model.is_ideal();
        {
            using GT = Instruction::GateType;
            for (size_t ii = 0; ii < n_inst; ++ii) {
                const auto& inst = circuit.instructions[ii];
                if (inst.type == GT::MEASURE || inst.type == GT::BARRIER ||
                    inst.type == GT::RESET)
                    continue;
                if (inst.type == GT::PARAM_RX || inst.type == GT::PARAM_RY ||
                    inst.type == GT::PARAM_RZ || inst.type == GT::PARAM_P ||
                    inst.type == GT::PARAM_U) {
                    throw std::runtime_error(
                        "Unresolved parameterised gate: call assign_parameters() first.");
                }
                // Structured ops: precompute the full-register permutation
                // (MCX/PERMUTATION) or phase mask (MCP) once.
                if (inst.type == GT::MCX || inst.type == GT::PERMUTATION) {
                    op_kind[ii] = 1;
                    std::vector<int> fp(dim);
                    if (inst.type == GT::MCX) {
                        size_t ctrl_mask = 0;
                        for (size_t c = 0; c + 1 < inst.qubits.size(); ++c)
                            ctrl_mask |= (1ULL << inst.qubits[c]);
                        const size_t tbit = 1ULL << inst.qubits.back();
                        for (size_t a = 0; a < dim; ++a)
                            fp[a] = static_cast<int>(
                                ((a & ctrl_mask) == ctrl_mask) ? (a ^ tbit) : a);
                    } else {
                        const int k = static_cast<int>(inst.qubits.size());
                        const size_t sub_dim = size_t(1) << k;
                        size_t tgt_mask = 0;
                        std::vector<size_t> sub_off(sub_dim, 0);
                        for (int q : inst.qubits) tgt_mask |= (1ULL << q);
                        for (size_t x = 0; x < sub_dim; ++x)
                            for (int b = 0; b < k; ++b)
                                if ((x >> b) & 1)
                                    sub_off[x] |= (1ULL << inst.qubits[static_cast<size_t>(b)]);
                        for (size_t a = 0; a < dim; ++a) {
                            size_t x = 0;
                            for (int b = 0; b < k; ++b)
                                if ((a >> inst.qubits[static_cast<size_t>(b)]) & 1) x |= (size_t(1) << b);
                            fp[a] = static_cast<int>(
                                (a & ~tgt_mask) | sub_off[static_cast<size_t>(inst.permutation[x])]);
                        }
                    }
                    op_perm[ii] = std::move(fp);
                } else if (inst.type == GT::MCP) {
                    op_kind[ii] = 2;
                    size_t mask = 0;
                    for (int q : inst.qubits) mask |= (1ULL << q);
                    op_mask[ii] = mask;
                    op_lambda[ii] = inst.params[0];
                } else {
                    gate_mats[ii] = gate_matrix_for_dm(inst);
                }
                if (!ideal) {
                    const auto* bucket =
                        noise_model.errors_for_gate_ref(inst.gate_name());
                    if (bucket) {
                        for (const auto& ge : *bucket) {
                            if (!ge.qubits.empty() && ge.qubits != inst.qubits)
                                continue;
                            const std::vector<int>& eq =
                                ge.qubits.empty() ? inst.qubits : ge.qubits;
                            const int ek = static_cast<int>(eq.size());

                            // The superoperator build below reads each operator
                            // as a sub_dim x sub_dim block chosen by ek, not by
                            // the channel. Handed a channel of the wrong width
                            // it reads past the operators it was given and
                            // produces a density matrix that is entirely NaN,
                            // returned as if it were an answer. The operator size
                            // is the authority here rather than the channel's
                            // own n_qubits, since a hand-built channel can
                            // disagree with itself.
                            const std::size_t expected =
                                (std::size_t{1} << ek) * (std::size_t{1} << ek);
                            for (const auto& K : ge.channel.operators) {
                                if (K.size() != expected) {
                                    FailurePoint point;
                                    point.instruction = static_cast<int>(ii);
                                    point.gate = inst.gate_name();
                                    point.qubits = inst.qubits;
                                    detail::raise<InvalidArgument>(
                                        "DensityMatrixSimulator::run",
                                        "the noise model's channel attached to '" +
                                            inst.gate_name() + "' acts on " +
                                            std::to_string(ge.channel.n_qubits) +
                                            " qubit(s), but it is being applied to " +
                                            std::to_string(ek) +
                                            ". A channel and the gate it is attached "
                                            "to have to cover the same qubits.",
                                        point);
                                }
                            }

                            ResolvedError re;
                            re.superop = dm_channel_superop(
                                ge.channel.operators, ek,
                                /*internal_convention=*/true);
                            dm_build_tables(circuit.n_qubits, dim, eq,
                                            re.sub_off, re.bg);
                            re.sub_dim = size_t(1) << ek;
                            re.after_gate = ge.after_gate;
                            inst_errors[ii].push_back(std::move(re));
                        }
                    }
                }
            }
        }

        // Apply instruction `ii` (except MEASURE/BARRIER) to a DM, using the
        // pre-resolved plan (no per-call Kraus copy or gate-matrix rebuild).
        auto apply_inst = [&](DensityMatrix& dm, size_t ii) {
            const auto& inst = circuit.instructions[ii];
            if (inst.type == Instruction::GateType::RESET) {
                // The reset operators are built here, not supplied, so their
                // trace preservation is a property of this file rather than
                // something a caller can get wrong.
                dm.apply_kraus({K0_reset, K1_reset}, inst.qubits,
                               {Validation::Ignore});
                return;
            }
            for (const auto& re : inst_errors[ii])
                if (!re.after_gate)
                    dm_superop_apply_inplace(dm.data.data(), re.superop,
                                             re.sub_off, re.bg, re.sub_dim,
                                             dm.dim);
            if (op_kind[ii] == 1)      dm.apply_permutation(op_perm[ii]);
            else if (op_kind[ii] == 2) dm.apply_mcp_phase(op_mask[ii], op_lambda[ii]);
            else                       dm.apply_gate(gate_mats[ii], inst.qubits,
                                                     {Validation::Ignore});
            for (const auto& re : inst_errors[ii])
                if (re.after_gate)
                    dm_superop_apply_inplace(dm.data.data(), re.superop,
                                             re.sub_off, re.bg, re.sub_dim,
                                             dm.dim);
        };

        // Anchors resolve against the circuit before any state is touched, so
        // an anchor that cannot fire stops the run here.
        runner.emplace(plan, circuit, StateForm::DensityMatrix, "DensityMatrixSimulator::run");
        runner->set_bundle(&result.observations);
        detail::ObservationRunner* watcher = runner->active() ? &*runner : nullptr;
        // Everything the run allocates beyond its matrix is charged here before
        // it is allocated: the copies and conversions its observers take.
        detail::RunBudget budget(cap_bytes, one_matrix, "DensityMatrixSimulator::run");
        runner->set_budget(&budget);

        // The run's team (team_settle.hpp). Under the automatic rule every pass
        // runs on one team: the register width's from the sweep, or the one
        // this circuit's structure was settled on.
        detail::DmTeamModel* const model = dm_team_scope->model();
        DmSettling settling;
        std::optional<detail::SamplingTeam> sampling_team;
        // The instructions that pass over the matrix in every walk.
        std::vector<std::size_t> steady_passes;
        for (std::size_t ii = 0; ii < n_inst; ++ii) {
            const Instruction& inst = circuit.instructions[ii];
            if (inst.type != Instruction::GateType::MEASURE &&
                inst.type != Instruction::GateType::BARRIER && !inst.has_condition)
                steady_passes.push_back(ii);
        }
        // A run whose shots may share the threads between them weighs its
        // shapes in place of its team.
        const bool shapes_vary = needs_per_shot && shots > 1 &&
                                 detail::shot_threads_asked(options.max_parallel_shots) != 1 &&
                                 (watcher == nullptr || watcher->forkable());
        // Decides what this run does about its team.
        //   passes = the passes over the matrix one shot runs after its prefix
        //   held   = the bytes the run holds with one working matrix
        const auto ask_settling = [&](std::size_t passes, std::uint64_t held, bool reuse) {
            if (model == nullptr) return;
            if (!model->measured()) {
                settling.status = TeamSettlingStatus::PinnedCosts;
                return;
            }
            if (detail::inside_parallel_region()) {
                settling.status = TeamSettlingStatus::InsideParallelRegion;
                return;
            }
            const detail::DmWork width{dim * dim, circuit.n_qubits, detail::DmClass::Ket1, dim};
            const bool adaptive = options.team_settling == TeamSettling::Adaptive;
            settling.shortlist = model->shortlist(width);
            // One candidate leaves an Adaptive circuit nothing to weigh, now or
            // later, on the word of a sweep a busy machine may have misled.
            if (adaptive && settling.shortlist.size() == 1)
                settling.shortlist = model->shortlist(width, true);
            settling.candidates = static_cast<int>(settling.shortlist.size());
            if (settling.shortlist.empty()) {
                settling.status = TeamSettlingStatus::OneCandidate;
                return;
            }
            const detail::TeamChoice one_team = settling.shortlist.front();
            if (shapes_vary) {
                settling.contenders = dm_split_contenders(circuit.n_qubits, shots, passes, options,
                                                          cap_bytes, held, *model, false);
                if (adaptive && settling.contenders.size() == 1)
                    settling.contenders = dm_split_contenders(circuit.n_qubits, shots, passes,
                                                              options, cap_bytes, held, *model,
                                                              true);
                if (!settling.contenders.empty()) settling.shape = settling.contenders.front();
            }
            model->set_run_choice(one_team);
            // The trial's workers hold a matrix each beside the run's own.
            const auto trial_fits = [&](const std::vector<detail::SplitShape>& weighed) {
                int widest = 1;
                for (const detail::SplitShape& s : weighed) widest = std::max(widest, s.workers);
                return detail::saturating_mul(static_cast<std::uint64_t>(widest), one_matrix) <=
                       (cap_bytes > held ? cap_bytes - held : 0);
            };
            if (options.team_settling == TeamSettling::Off) {
                settling.status = TeamSettlingStatus::Off;
                return;
            }
            if (shapes_vary && (settling.contenders.size() < 2 || !trial_fits(settling.contenders))) {
                settling.status = TeamSettlingStatus::ParallelShots;
                return;
            }
            if (!shapes_vary && (settling.shortlist.size() < 2 || steady_passes.empty())) {
                settling.status = TeamSettlingStatus::OneCandidate;
                return;
            }
            if (shapes_vary) settling.candidates = static_cast<int>(settling.contenders.size());
            detail::SettleKeyBuilder kb;
            kb.add_structure(circuit);
            // The channels each instruction carries, by width and place.
            for (const auto& errors : inst_errors) {
                kb.add(errors.size());
                for (const auto& re : errors) kb.add(2 * re.sub_dim + (re.after_gate ? 1 : 0));
            }
            kb.add(static_cast<std::uint64_t>(shots));
            kb.add(needs_per_shot ? 1 : 0);
            kb.add(shapes_vary ? 1 : 0);
            kb.add(static_cast<std::uint64_t>(options.max_parallel_shots));
            kb.add(static_cast<std::uint64_t>(options.shot_team_min_cached_states));
            kb.add(reuse ? 1 : 0);
            kb.add(adaptive ? 1 : 0);
            kb.add(hw::available_threads());
            kb.add(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model->table())));
            settling.key = kb.key();
            settling.ticket = detail::SettleRegistry::instance().ticket(
                *settling.key, options.team_settling,
                shapes_vary ? detail::settle_split_cost(settling.contenders, n_inst)
                            : detail::settle_team_cost(
                                  settling.shortlist, steady_passes.size(),
                                  detail::settle_memory_bound(static_cast<double>(one_matrix))));
            switch (settling.ticket.step) {
                case detail::SettleStep::UseSettled: {
                    const detail::SettledTeam& settled = settling.ticket.settled;
                    if (shapes_vary)
                        settling.shape = {settled.workers, settled.team.threads};
                    else
                        model->set_run_choice(settled.team);
                    settling.status = TeamSettlingStatus::Settled;
                    break;
                }
                case detail::SettleStep::Settle:
                    settling.status = TeamSettlingStatus::SettledNow;
                    if (!settling.ticket.settled.known()) break;
                    // Weighed again: against every candidate of the sweep.
                    if (shapes_vary) {
                        std::vector<detail::SplitShape> every =
                            dm_split_contenders(circuit.n_qubits, shots, passes, options,
                                                cap_bytes, held, *model, true);
                        if (trial_fits(every)) settling.contenders = std::move(every);
                        settling.candidates = static_cast<int>(settling.contenders.size());
                    } else {
                        settling.shortlist = model->shortlist(width, true);
                        settling.candidates = static_cast<int>(settling.shortlist.size());
                    }
                    break;
                case detail::SettleStep::Pending:
                    settling.status = TeamSettlingStatus::Pending;
                    break;
                case detail::SettleStep::Busy:
                    settling.status = TeamSettlingStatus::Busy;
                    break;
            }
        };
        // Settles the run's team on `dm`, which it overwrites, when this run is
        // the one to do it.
        const auto settle_team = [&](DensityMatrix& dm) {
            if (settling.ticket.step != detail::SettleStep::Settle || shapes_vary) return;
            detail::SettleGuard guard(*settling.key);
            const detail::TeamChoice winner =
                dm_settle_team(settling.shortlist, steady_passes, plan, apply_inst, dm, *model,
                               detail::settled_index(settling.shortlist, settling.ticket.settled));
            settling.status = guard.done({winner, 1});
            model->set_run_choice(winner);
        };

        if (needs_per_shot) {
            // Per-shot trajectories (feedforward and/or mid-circuit
            // measurement): every shot restarts from the same matrix, walks
            // the instructions with their conditions, and collapses the matrix
            // at each MEASURE. shots == 0 walks one trajectory, shot 0, for
            // final_state and records no counts.
            //
            // The shots are cut into chunks (detail::chunk_shots) that depend
            // on the shot count only; chunk c draws from its own stream, seeded
            // from the run's seed and c, and a thread always runs a whole chunk
            // (detail::run_shot_chunks). The counts, the final state and a
            // failure's record are therefore the same whether one thread runs
            // every chunk or a team shares them.
            using GT = Instruction::GateType;
            const char* const ctx = "DensityMatrixSimulator::run";
            const int n_shots = std::max(1, shots);
            DensityMatrix& dm = dm_slot.emplace(circuit.n_qubits);
            runner->begin_run(circuit.n_qubits, n_shots);

            // The stretch before the first MEASURE or conditioned instruction
            // is the same in every shot and draws nothing (RESET and noise are
            // channels here). When Options::prefix_reuse allows, an unobserved
            // run of more than one shot runs it once into a snapshot every
            // shot copies, and the seeded counts are those of a rerun. The
            // snapshot is a second density matrix for the length of the loop.
            const std::uint64_t matrix_bytes = detail::complex_bytes(dm.data.size());
            const bool reuse =
                !watcher && n_shots > 1 &&
                detail::take_prefix_snapshot(options.prefix_reuse, matrix_bytes,
                                             detail::saturating_mul(2, matrix_bytes),
                                             options.max_memory_mb);
            std::size_t prefix_end = 0;
            if (reuse) {
                while (prefix_end < n_inst) {
                    const auto& inst = circuit.instructions[prefix_end];
                    if (inst.type == GT::MEASURE || inst.has_condition) break;
                    ++prefix_end;
                }
            }

            // The team, sized before any instruction runs, so a refusal comes
            // before the first gate. Every extra shot thread holds one more
            // matrix.
            const detail::ShotChunks chunks = detail::chunk_shots(shots);
            detail::ShotTeamRequest request;
            request.entry_point = ctx;
            request.modelled = options.min_amplitudes_per_thread == 0;
            request.costs = &options.threading_costs;
            request.key_bits = n_clbits;
            request.max_parallel_shots = options.max_parallel_shots;
            request.memory = options.shot_memory;
            request.min_cached_states = options.shot_team_min_cached_states;
            request.cap_bytes = cap_bytes;
            request.held_bytes = detail::saturating_add(one_matrix, reuse ? matrix_bytes : 0);
            request.per_thread_bytes = matrix_bytes;
            request.serial_only = watcher != nullptr && !watcher->forkable();
            // Every refusal depends on the options and the memory, never on the
            // work or the split, so it is asked here with no work counted: a
            // run that is refused measures and settles nothing.
            (void)detail::shot_team(request, chunks);
            request.work_per_shot = dm_shot_work(dm.data.size(), n_inst - prefix_end);
            // A gate is a ket and a bra multiply, and a channel one pass more.
            std::size_t passes = 0;
            for (std::size_t ii = prefix_end; ii < n_inst; ++ii)
                passes += 2 + inst_errors[ii].size();
            ask_settling(passes, request.held_bytes, reuse);
            settle_team(dm);
            if (shapes_vary && settling.ticket.step == detail::SettleStep::Settle) {
                detail::SettleGuard guard(*settling.key);
                settling.shape = dm_settle_split(settling.contenders, settling.shortlist.front(),
                                                 shots, circuit, noise_model, plan, apply_inst,
                                                 prefix_end, reuse, n_clbits, dm, *model,
                                                 detail::settled_index(settling.contenders,
                                                                       settling.ticket.settled));
                settling.status = guard.done({{settling.shape.threads, detail::TeamLayout::Packed},
                                              settling.shape.workers});
            }
            request.split = settling.shape;
            const detail::ShotTeam team = detail::shot_team(request, chunks);
            // The prefix runs on the calling thread's share of the split.
            if (team.kernel_threads > 1)
                model->set_run_choice({team.kernel_threads, detail::TeamLayout::Packed});

            std::unique_ptr<DensityMatrix> snapshot;
            if (reuse) {
                detail::apply_initial_state(plan, dm, ctx);
                for (std::size_t ii = 0; ii < prefix_end; ++ii) {
                    const auto& inst = circuit.instructions[ii];
                    failure.at_instruction(static_cast<int>(ii), &inst);
                    if (inst.type != GT::BARRIER) apply_inst(dm, ii);
                }
                failure.leave_instructions();
                snapshot = std::make_unique<DensityMatrix>(dm);
                budget.set_held(detail::saturating_mul(2, matrix_bytes));
            }

            // One shot thread's work. Thread 0 is the calling thread and runs
            // on the run's own matrix; every other thread allocates its own,
            // on that thread, so its pages are first touched where they are
            // used. While a team runs, each thread's kernels run on that
            // thread alone, or on the kernel threads of its split. apply_inst reads only the plan
            // resolved above, and the kernels keep their scratch per thread,
            // so every thread may call it at once.
            struct ShotWorker {
                DensityMatrix* dm;
                const DensityMatrix* snapshot;
                const RunPlan* plan;
                const QuantumCircuit* circuit;
                const NoiseModel* noise_model;
                const decltype(apply_inst)* apply;
                std::size_t first;
                int n_clbits;
                bool record;                           // shots > 0
                int gate_threads;                      // 0 leaves the run's cap
                detail::ChunkObservers* observers;     // null when nothing is watched
                std::optional<detail::RunBudget> budget;  // a team thread's observers charge it
                std::vector<int> clreg;
                detail::ShotPosition pos;

                void run_chunk(int c, int first_shot, int n, ShotRng& rng,
                               detail::ShotCounts& counts, detail::ShotFailure& out) {
                    const char* const where = "DensityMatrixSimulator::run";
                    int shot = first_shot;
                    try {
                        const detail::ScopedThreadCap gates(gate_threads, where);
                        detail::ObservationRunner* const watcher =
                            observers ? observers->begin_chunk(c, budget ? &*budget : nullptr)
                                      : nullptr;
                        for (; shot < first_shot + n; ++shot) {
                            pos.set_shot(shot);
                            if (snapshot)
                                *dm = *snapshot;
                            else
                                detail::apply_initial_state(*plan, *dm, where);
                            clreg.assign(clreg.size(), 0);
                            if (watcher) watcher->begin_shot(shot, clreg);
                            dm_run_trajectory(*dm, *circuit, *noise_model, *apply, first,
                                              n_clbits, clreg, rng, pos, watcher);

                            if (record) counts.add(clreg);
                        }
                    } catch (...) {
                        out.shot = shot;
                        out.instruction = pos.instruction;
                        out.inst = pos.inst;
                        out.started = pos.started;
                        out.error = std::current_exception();
                        out.partial = std::move(counts);
                        out.state = std::move(*dm);
                    }
                }
            };

            DensityMatrix* const run_matrix = &dm;
            const DensityMatrix* const snap = snapshot.get();
            const bool serial = team.threads <= 1;
            detail::ChunkObservers chunk_observers(watcher, chunks.count, !serial);
            std::vector<std::unique_ptr<DensityMatrix>> own(
                static_cast<std::size_t>(team.threads));
            detail::WorkerModels<detail::DmTeamModel> worker_models(
                model, {team.threads, team.kernel_threads});
            const auto make_worker = [&](int t) {
                worker_models.install(t, detail::t_dm_team_model);
                DensityMatrix* m = run_matrix;
                if (t != 0) {
                    own[static_cast<std::size_t>(t)] =
                        std::make_unique<DensityMatrix>(circuit.n_qubits);
                    m = own[static_cast<std::size_t>(t)].get();
                }
                return ShotWorker{m,
                                  snap,
                                  &plan,
                                  &circuit,
                                  &noise_model,
                                  &apply_inst,
                                  prefix_end,
                                  n_clbits,
                                  shots > 0,
                                  serial ? 0 : team.kernel_threads,
                                  watcher ? &chunk_observers : nullptr,
                                  detail::team_budget(!serial && watcher != nullptr, team,
                                                      cap_bytes, request.held_bytes,
                                                      matrix_bytes,
                                                      "DensityMatrixSimulator::run"),
                                  std::vector<int>(static_cast<std::size_t>(n_clbits), 0),
                                  {}};
            };

            detail::OrderedCounts chunk_counts("DensityMatrixSimulator::run", chunks.count,
                                               n_clbits,
                                               options.shot_counting,
                                               options.shot_counting_distinct_fraction);
            detail::ChunkFailures chunk_failures(chunks.count);
            const int owner = detail::run_shot_chunks(chunks, team, base_seed, 0, chunk_counts,
                                                      chunk_failures, make_worker);
            worker_models.fold();
            // The one trajectory of a run of no shots gives the final state and
            // is no shot: such a run reports no shot loop.
            if (shots > 0) {
                detail::report_shot_team(
                    result.execution, team, options.threading_costs,
                    1 + static_cast<int>(std::count_if(own.begin(), own.end(),
                                                       [](const auto& m) { return m != nullptr; })),
                    serial ? static_cast<int>(hw::available_threads()) : team.kernel_threads);
            }
            if (std::optional<detail::ShotFailure> failed = chunk_failures.take()) {
                // The serial record: the shots before the failing one, and that
                // shot's matrix, whichever thread ran it.
                result.counts = chunk_counts.take(std::move(failed->partial));
                failure.adopt_shot_failure(failed->shot, failed->instruction, failed->inst,
                                           failed->shot, failed->started);
                if (!std::holds_alternative<std::monostate>(failed->state))
                    adopted_state = std::move(failed->state);
                // The observers hold the firings of every shot before the
                // failing one and of the failing shot up to its instruction.
                chunk_observers.merge_through(failed->shot / chunks.chunk);
                std::rethrow_exception(failed->error);
            }
            result.counts = chunk_counts.take();
            chunk_observers.merge_through(chunks.count - 1);
            // The final state is the last shot's, held by the thread that ran
            // the last chunk; its matrix becomes the run's.
            if (owner != 0) std::swap(dm, *own[static_cast<std::size_t>(owner)]);
            failure.begin_work();
            failure.set_shot(n_shots - 1);
            failure.set_shots_completed(shots);

            if (!dm_is_finite_with_trace(dm)) {
                detail::raise<RuntimeFailure>("DensityMatrixSimulator::run",
                    "the final state is zero or not finite, so there is no state to "
                    "return; a matrix or channel let through by ValidationOptions Warn "
                    "or Ignore can do this");
            }
        } else {
            // Standard single-pass mode: gates applied once, MEASURE deferred.
            // A sampling thread holds no matrix, so every refusal shot_team can
            // make follows from the options alone and comes before the first
            // gate. The team itself is sized after the pass, from the work the
            // sampling will do.
            const detail::ShotChunks chunks = detail::chunk_shots(shots);
            detail::ShotTeamRequest request;
            request.entry_point = "DensityMatrixSimulator::run";
            request.modelled = options.min_amplitudes_per_thread == 0;
            request.costs = &options.threading_costs;
            request.sampling = true;
            request.max_parallel_shots = options.max_parallel_shots;
            request.memory = options.shot_memory;
            request.min_cached_states = options.shot_team_min_cached_states;
            request.cap_bytes = cap_bytes;
            request.per_thread_bytes = 0;
            if (shots > 0) (void)detail::shot_team(request, chunks);

            DensityMatrix& dm = dm_slot.emplace(circuit.n_qubits);
            ask_settling(0, one_matrix, false);
            settle_team(dm);
            detail::apply_initial_state(plan, dm, "DensityMatrixSimulator::run");

            // Nothing before the deferred measurements is stochastic, so this
            // one evolution describes every shot and the observers fire once.
            const StateView view(StateForm::DensityMatrix, &dm, circuit.n_qubits);
            const std::vector<int> no_clreg;
            runner->begin_run(circuit.n_qubits, 1);
            runner->begin_shot(0, no_clreg);
            if (watcher) watcher->at_start(view);

            for (size_t ii = 0; ii < n_inst; ++ii) {
                const auto& inst = circuit.instructions[ii];
                using GT = Instruction::GateType;
                if (watcher) {
                    watcher->before_instruction(static_cast<int>(ii), inst, view);
                }
                failure.at_instruction(static_cast<int>(ii), &inst);
                detail::FiringGuard fire(watcher, static_cast<int>(ii), inst, view);
                if (inst.type == GT::BARRIER) continue;
                if (inst.type == GT::MEASURE) continue;  // deferred to sampling below
                apply_inst(dm, ii);
            }
            if (watcher) watcher->at_end(view, static_cast<int>(n_inst) - 1);
            failure.leave_instructions();

            // Sample measurements from the diagonal of the density matrix.
            // Keys follow the qubit -> clbit mapping of the (terminal)
            // MEASURE instructions; clbit 0 is the rightmost character. When
            // the circuit has no MEASURE at all, the full register is sampled
            // with qubit-indexed keys.
            if (shots > 0) {
                std::vector<std::pair<int, int>> meas;  // (qubit, clbit)
                for (const auto& inst : circuit.instructions)
                    if (inst.type == Instruction::GateType::MEASURE)
                        meas.emplace_back(inst.qubits[0],
                                          inst.clbits.empty() ? inst.qubits[0]
                                                              : inst.clbits[0]);

                // The trace is judged on the raw diagonal, before
                // probabilities() clamps each entry at 0, since the clamp
                // would turn a NaN into a zero and hide it.
                detail::require_norm_to_sample(dm.trace(), "DensityMatrixSimulator::run");
                auto probs = dm.probabilities();
                // Build cumulative probability array and sample via binary search —
                // avoids the O(2^N) alias table built by std::discrete_distribution.
                std::vector<double> cum(probs.size());
                std::partial_sum(probs.begin(), probs.end(), cum.begin());

                // Each shot is one draw from cum and, under readout error, one
                // flip draw per measured qubit. The shots run in chunks across
                // a team (detail::run_shot_chunks), chunk c drawing from its
                // own stream, so the counts do not depend on the team. A
                // thread holds no matrix of its own, only its chunk's counts.
                struct SampleWorker {
                    const std::vector<double>* cum;
                    const std::vector<std::pair<int, int>>* meas;
                    const NoiseModel* noise_model;
                    int n_clbits;
                    std::vector<int> reg;  // n_clbits; the shot's register

                    void run_chunk(int, int first_shot, int n, ShotRng& rng,
                                   detail::ShotCounts& counts, detail::ShotFailure& out) {
                        int shot = first_shot;
                        try {
                            std::uniform_real_distribution<double> udist(0.0, 1.0);
                            for (; shot < first_shot + n; ++shot)
                                add_key(counts, detail::born_draw_cumulative(*cum, udist(rng)),
                                        rng, udist);
                        } catch (...) {
                            out.shot = shot;
                            out.started = true;
                            out.error = std::current_exception();
                            out.partial = std::move(counts);
                        }
                    }

                    // Counts the shot's key. With no MEASURE the whole
                    // register is read, qubit-indexed; otherwise each measured
                    // qubit's bit lands at its clbit, flipped through the
                    // qubit's confusion matrix under readout error (issue
                    // #33). Two measures onto one clbit OR their bits. An
                    // ideal model draws nothing extra.
                    void add_key(detail::ShotCounts& counts, std::size_t outcome, ShotRng& rng,
                                 std::uniform_real_distribution<double>& udist) {
                        if (meas->empty()) {
                            counts.add_value(outcome);
                            return;
                        }
                        std::fill(reg.begin(), reg.end(), 0);
                        for (const auto& [q, c] : *meas) {
                            if (c < 0 || c >= n_clbits) continue;
                            int bit = static_cast<int>((outcome >> q) & 1);
                            auto ro_it = noise_model->readout_errors.find(q);
                            if (ro_it != noise_model->readout_errors.end()) {
                                const double flip_p = (bit == 0)
                                    ? ro_it->second.prob_meas_1_prep_0
                                    : ro_it->second.prob_meas_0_prep_1;
                                if (flip_p > 0.0 && udist(rng) < flip_p) bit ^= 1;
                            }
                            if (bit) reg[static_cast<std::size_t>(c)] = 1;
                        }
                        counts.add(reg);
                    }
                };

                request.key_bits = meas.empty() ? circuit.n_qubits : n_clbits;
                // The matrix, its probabilities and their running sum.
                request.held_bytes = detail::saturating_add(
                    one_matrix, detail::saturating_mul(2 * sizeof(double), probs.size()));
                request.work_per_shot = static_cast<std::size_t>(circuit.n_qubits) + meas.size();
                sampling_team.emplace(
                    request, chunks, options.team_settling, circuit,
                    std::initializer_list<std::uint64_t>{
                        static_cast<std::uint64_t>(StateForm::DensityMatrix), watcher ? 1u : 0u,
                        static_cast<std::uint64_t>(options.shot_counting),
                        noise_model.readout_errors.size(),
                        settling.key ? settling.key->lo : 0});
                const detail::ShotTeam& team = sampling_team->team();
                detail::report_shot_costs(result.execution, team, options.threading_costs);

                // Each thread takes its own copy of the sampler (its register).
                const SampleWorker sampler{&cum, &meas, &noise_model, n_clbits,
                                           std::vector<int>(static_cast<std::size_t>(n_clbits), 0)};
                detail::OrderedCounts chunk_counts("DensityMatrixSimulator::run", chunks.count,
                                                   meas.empty() ? circuit.n_qubits : n_clbits,
                                               options.shot_counting,
                                               options.shot_counting_distinct_fraction);
                detail::ChunkFailures chunk_failures(chunks.count);
                detail::run_shot_chunks(chunks, team, base_seed, 0, chunk_counts,
                                        chunk_failures, [&](int) { return sampler; });
                std::optional<detail::ShotFailure> failed = chunk_failures.take();
                // The shots drawn before a failing one stay in the record.
                // Sampling belongs to no shot's trajectory, so the record names
                // none.
                result.counts = chunk_counts.take(failed ? std::move(failed->partial)
                                                         : detail::ShotCounts());
                if (failed) {
                    failure.set_shots_completed(failed->shot);
                    std::rethrow_exception(failed->error);
                }
                failure.set_shots_completed(shots);
            }

            if (!dm_is_finite_with_trace(dm)) {
                detail::raise<RuntimeFailure>("DensityMatrixSimulator::run",
                    "the final state is zero or not finite, so there is no state to "
                    "return; a matrix or channel let through by ValidationOptions Warn "
                    "or Ignore can do this");
            }
        }

        // Flushes every labelled observer into result.observations, before the
        // timer stops: collecting what was observed is part of the work.
        runner->end_run();

        // The matrix leaves its slot only once nothing after it can fail, so a
        // failure in end_run() still finds it there for the failed-run record.
        result.final_state = std::move(*dm_slot);
        dm_slot.reset();

        auto t_end = std::chrono::high_resolution_clock::now();
        result.simulation_time_seconds =
            std::chrono::duration<double>(t_end - t_start).count();
        if (settling.key && (settling.status == TeamSettlingStatus::Pending ||
                             settling.status == TeamSettlingStatus::Busy ||
                             (settling.status == TeamSettlingStatus::Settled &&
                              options.team_settling == TeamSettling::Adaptive)))
            detail::SettleRegistry::instance().charge(
                *settling.key, result.simulation_time_seconds,
                static_cast<double>(needs_per_shot ? std::max(1, shots) : 1) *
                    static_cast<double>(n_inst));
        // A run timed before the gates' own team is settled, or while it is
        // being settled, says nothing about the sampling's.
        if (sampling_team)
            sampling_team->done(result.execution, result.simulation_time_seconds,
                                settling.status != TeamSettlingStatus::Pending &&
                                    settling.status != TeamSettlingStatus::Busy &&
                                    settling.status != TeamSettlingStatus::SettledNow &&
                                    settling.status != TeamSettlingStatus::Kept &&
                                    settling.status != TeamSettlingStatus::Switched);
        result.execution.team_settling = settling.status;
        result.execution.settling_candidates = settling.candidates;
        result.execution.threads_available = hw::available_threads();
        result.execution.parallel_grain = options.min_amplitudes_per_thread;
        if (dm_team_scope) dm_team_scope->fill_report(result.execution, options.min_amplitudes_per_thread);
        if (placement)
            placement->fill_report(result.execution, options.min_amplitudes_per_thread > 0,
                                   !options.threading_costs.unset());

    } catch (...) {
        // The failure path, as in the statevector backend: what the run had
        // computed goes into the failed-run record and the failure is
        // rethrown; one before the first instruction is rethrown untouched.
        FailedRun::State state;
        if (failure.work_started()) {
            try {
                std::vector<std::string> notes;
                if (runner) runner->flush_on_failure(notes);
                for (auto& text : notes) failure.note(std::move(text));
                record_options(failure, options);
            } catch (...) {
                // These allocate, and may fail under the memory pressure that
                // failed the run; the run's own failure is what the caller
                // must see.
            }
            if (adopted_state) {
                // A shot loop's failing shot: its matrix is the record's,
                // whichever thread held it.
                state = std::move(*adopted_state);
                dm_slot.reset();
            } else if (dm_slot) {
                state = std::move(*dm_slot);
                dm_slot.reset();
            }
        }
        failure.fail(std::current_exception(), std::move(result.counts),
                     std::move(result.observations), std::move(state));
    }

    return result;
}

} // namespace lindblad
