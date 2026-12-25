// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// =============================================================================
// for_each_run - a statevector gate's work, split evenly across threads
// =============================================================================
// A gate on the sorted qubits q_0 < ... < q_{m-1} acts on dim / 2^m groups of
// 2^m amplitudes. Group g's base index is g with a zero bit inserted at every
// q_j (insert_zeros); its members are that base with the target bits set.
// Inserting the zeros moves only the bits of g at or above q_0, so groups
// g, g+1, ... have consecutive base indices until g crosses a multiple of
// 2^(q_0): they come in RUNS of 2^(q_0) groups, each a contiguous stretch of
// memory one SIMD loop can sweep.
//
// for_each_run calls body(base, len) for every run, where base is the base
// index of the first group swept and len how many groups the call sweeps. The
// groups are divided among the threads BY COUNT, in contiguous shares, so
// every thread has the same work whichever qubits the gate touches. Dividing
// by blocks of 2^(q_{m-1}+1) amplitudes instead would leave
// dim / 2^(q_{m-1}+1) blocks, which is 1 for a gate on the top qubit: one
// thread working and the rest idle.
//
// The team is sv_team(work) threads (the model's choice, or min(
// hw::available_threads(), dim / parallel_grain()) under the grain rule:
// parallel_grain in thread_cap.hpp, DEFAULT_MIN_AMPLITUDES_PER_THREAD unless a
// simulator's option sets it), and a team of one runs serially.
//
// Two shapes, by how many runs there are:
//
//   whole runs  at least kRunsPerThread runs per thread: shares are cut on run
//               boundaries, so every call sweeps one complete run and len is
//               always 2^(q_0). For 2^(q_0) up to kConstRunMax, len is passed
//               as a std::integral_constant, so the body's loop has a trip
//               count the compiler knows: a run of one pair is straight-line
//               code with no loop entry to pay for. That matters most on the
//               lowest qubits, where a gate is millions of one-pair runs.
//               Longer runs take a run-time len, which the compiler
//               vectorises as an ordinary loop.
//   cut runs    fewer runs than that (q_0 is high, so the runs are long): each
//               share is a stretch of kRunAlign-aligned groups and may begin
//               or end inside a run, costing one extra call per thread.
//
// Within a share the next run's base is found from the last index swept, as
// the next index with every target bit clear: ((last | tmask) + 1) & ~tmask.
// Bodies take len as `auto` so both shapes instantiate them.
//
// The per-amplitude arithmetic is the body's alone and each amplitude is
// written by exactly one call. Where a share cuts a run follows the team, though,
// and with it which groups the compiler's vectorised loop leaves over, which it
// may round differently. So a kernel computes the same bits on any team only if
// its body is exact (a swap, a sign) or max_team holds it to one thread.

#include "lindblad/detail/team_model.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lindblad {
namespace detail {

// Groups per share unit in the cut-runs shape: one 64-byte cache line of
// doubles, so two threads do not write one line at a share boundary.
inline constexpr std::size_t kRunAlign = 8;

// Whole runs per thread needed before shares are cut on run boundaries; with
// fewer, a share of whole runs can be uneven by a whole run.
inline constexpr std::size_t kRunsPerThread = 8;

// The longest run passed with a compile-time length. Runs of 1 and 2 groups
// gain from it: no loop entry per run. Runs of 4 and 8 run faster with a
// run-time length: given those trip counts as constants, the compiler emits
// code for the body that takes about twice as long as its vectorised loop.
inline constexpr std::size_t kConstRunMax = 2;

// k with a zero bit inserted at each position of sorted_q, lowest first, so
// every later position is counted in the index already widened.
inline std::size_t insert_zeros(std::size_t k, const int* sorted_q, int m) noexcept {
    for (int j = 0; j < m; ++j) {
        const int q = sorted_q[j];
        const std::size_t low = k & ((std::size_t{1} << q) - 1);
        k = ((k >> q) << (q + 1)) | low;
    }
    return k;
}

// The next index after b with every bit of mask clear, b's own mask bits
// being clear: setting them and adding one carries into the next free bit, and
// clearing them again leaves the next such index.
inline std::size_t next_clear(std::size_t b, std::size_t mask) noexcept {
    return ((b | mask) + 1) & ~mask;
}

// The grain rule: the threads for a pass worth `work` amplitudes, each thread
// getting at least parallel_grain() of them, never more than the threads a
// region may use, and one (serial) for a pass with only one thread's worth.
// Work is counted in one-qubit-gate amplitudes: a pass doing more per amplitude
// than a one-qubit gate passes more than its amplitude count and reaches a
// team sooner, one doing less (a flat pass) passes fewer and reaches it later.
inline int sv_team_grain(std::size_t work) {
    const std::size_t team = std::min(hw::available_threads(), work / parallel_grain());
    return static_cast<int>(std::max<std::size_t>(team, 1));
}

// The team for a statevector pass. With a TeamModel in force (a simulator
// whose min_amplitudes_per_thread is 0) the model's team and layout for the
// pass; with none, or where the model has no figure for the pass, the grain
// rule's team in the layout of the scope (t_forced_layout: Unplaced unless a
// team model is timing a layout).
inline TeamChoice sv_team(const SvWork& work) {
    TeamModel* model = t_team_model;
    if (!model) return {sv_team_grain(work.grain_work), t_forced_layout};
    const TeamChoice modelled = model->team(work);
    const bool fell_back = modelled.threads <= 0;
    const int team = fell_back ? sv_team_grain(work.grain_work)
                               : static_cast<int>(std::min<std::size_t>(
                                     static_cast<std::size_t>(modelled.threads), hw::available_threads()));
    const TeamLayout layout = fell_back ? t_forced_layout : modelled.layout;
    model->note(work.cls, team, layout, fell_back);
    return {std::max(team, 1), layout};
}

// The passes the statevector code asks the team rule about, by what they do
// per amplitude. gate_work, diagonal_work and dense_work are a gate kernel's
// pass over the whole state; flat_work a pass with no gate structure, which
// reads and writes each amplitude once with one or two operations (a fill, a
// scale, a sum, a collapse): half a gate's work, as measured at 2^12
// amplitudes, where a team of two loses to one thread on every such pass and
// wins on a one-qubit gate.
inline SvWork class_work(SvClass cls, std::size_t dim) noexcept { return {dim, dim, cls, 0}; }
inline SvWork gate_work(std::size_t dim) noexcept { return class_work(SvClass::Gate, dim); }
inline SvWork diagonal_work(std::size_t dim) noexcept { return class_work(SvClass::Diagonal, dim); }
inline SvWork dense_work(std::size_t dim, int k, std::size_t grain_work) noexcept {
    return {grain_work, dim, dense_class(k), 0};
}
// `amplitudes` is the work counted in amplitudes (and where they live);
// the grain rule sees half of it.
inline SvWork flat_work(std::size_t amplitudes) noexcept {
    return {amplitudes / 2, amplitudes, SvClass::Gate, -1};
}
// A Gate-class pass doing 2^weight_log2 times a one-qubit gate's work per
// amplitude, whose grain-rule work is `grain_work` (a permutation's two to
// three times, a unitary beyond six qubits).
inline SvWork weighted_gate_work(std::size_t dim, int weight_log2, std::size_t grain_work) noexcept {
    return {grain_work, dim, SvClass::Gate, weight_log2};
}

namespace sv_runs_impl {

// Share t of `threads` over n_units units of `unit` items: contiguous, in
// thread order, sizes differing by at most one unit.
struct Share {
    std::size_t begin;
    std::size_t end;
};

inline Share share_of(std::size_t n_units, std::size_t unit, std::size_t threads,
                      std::size_t t) noexcept {
    const std::size_t share = n_units / threads;
    const std::size_t extra = n_units % threads;
    const std::size_t begin = (t * share + std::min(t, extra)) * unit;
    return {begin, begin + (share + (t < extra ? 1 : 0)) * unit};
}

// Items per share unit: kRunAlign when it divides the count, so shares of an
// amplitude array begin on a cache line, else 1.
inline std::size_t share_unit(std::size_t count) noexcept {
    return count % kRunAlign == 0 ? kRunAlign : 1;
}

}  // namespace sv_runs_impl

// =============================================================================
// for_each_share / reduce_shares - a flat pass split across a team
// =============================================================================
// For passes with no gate structure: a fill, a scale, a sum over the state.
// The items [0, count) are cut into one contiguous share per thread of a team
// of sv_team(work), never more threads than share units.
//
// for_each_share calls body(begin, end) once per share.
//
// reduce_shares does not cut by thread. It cuts the items into segments whose
// number depends on the count alone (reduce_segments), has each segment return
// its partial, body(begin, end) -> T, and folds the partials with
// combine(acc, partial) starting from init, in SEGMENT ORDER. A thread computes
// a contiguous run of whole segments. The fold is therefore the same sequence
// of operations on any team, one thread included, so a floating-point sum has
// the same bits whatever max_parallel_threads, the grain, or a shot loop that
// caps the kernels to one thread allows: a seeded run's collapses, and so its
// counts and final state, do not depend on the thread count. An OpenMP
// reduction clause would leave the order to the runtime (libomp combines small
// teams atomically, in arrival order). T must be default-constructible.
template <class Body>
inline void for_each_share(std::size_t count, const SvWork& work, Body&& body) {
    if (count == 0) return;
    const std::size_t unit = sv_runs_impl::share_unit(count);
    const std::size_t n_units = count / unit;
    const TeamChoice choice = sv_team(work);
    const int team = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(choice.threads), n_units));
    if (team <= 1) {
        body(std::size_t{0}, count);
        return;
    }
    const RegionPlacement placement = region_placement(choice.layout);
    #pragma omp parallel num_threads(team)
    {
        enter_region(placement);
        std::size_t threads = 1;
        std::size_t t = 0;
#ifdef _OPENMP
        threads = static_cast<std::size_t>(omp_get_num_threads());
        t = static_cast<std::size_t>(omp_get_thread_num());
#endif
        const sv_runs_impl::Share s = sv_runs_impl::share_of(n_units, unit, threads, t);
        if (s.begin < s.end) body(s.begin, s.end);
    }
}

// The number of segments reduce_shares cuts n_units share units into: one per
// kSegmentMinUnits units, at least 1 and at most kReduceSegments. Both bounds
// are fixed, so the cut depends on the count only. kReduceSegments keeps a
// full team balanced to within a few percent (24 threads take 42 or 43
// segments each) for a partials array of a few KiB; kSegmentMinUnits keeps a
// small state's pass from paying a body call per cache line.
inline constexpr std::size_t kReduceSegments = 1024;
inline constexpr std::size_t kSegmentMinUnits = 16;

inline std::size_t reduce_segments(std::size_t n_units) noexcept {
    return std::clamp<std::size_t>(n_units / kSegmentMinUnits, 1, kReduceSegments);
}

namespace sv_runs_impl {

// One segment's partial. The ONE compiled copy of the segment body, called by
// every path that reduces (a team's threads, the calling thread alone): the
// build allows floating-point contraction and reassociation, and two inlined
// copies of one body are optimised separately, so a sum computed by each could
// differ in its last bit, and with it a seeded outcome drawn against it. A
// call per segment (at most kReduceSegments a pass) costs nothing against the
// segment's own sweep.
template <class T, class Body>
[[gnu::noinline]] T segment_partial(Body& body, std::size_t begin, std::size_t end) {
    return body(begin, end);
}

// One step of the fold. Likewise the one compiled copy, and never inlined, so
// that no loop of the fold is a loop the compiler may vectorise: a fold over the
// partials array reassociated into interleaved sums would add them in another
// order than the serial fold, which cannot be (a call sits in each of its steps).
template <class T, class Combine>
[[gnu::noinline]] T combine_partial(Combine& combine, const T& acc, const T& part) {
    return combine(acc, part);
}

}  // namespace sv_runs_impl

// reduce_shares on the calling thread alone: the same segments folded in the
// same order, so it returns the same bits as reduce_shares on any team. For a
// caller that is itself one of a team's threads.
template <class T, class Body, class Combine>
inline T fold_segments(std::size_t count, T init, Body&& body, Combine&& combine) {
    if (count == 0) return init;
    const std::size_t unit = sv_runs_impl::share_unit(count);
    const std::size_t n_units = count / unit;
    const std::size_t n_seg = reduce_segments(n_units);
    T acc = init;
    for (std::size_t s = 0; s < n_seg; ++s) {
        const sv_runs_impl::Share g = sv_runs_impl::share_of(n_units, unit, n_seg, s);
        acc = sv_runs_impl::combine_partial<T>(combine, acc, sv_runs_impl::segment_partial<T>(body, g.begin, g.end));
    }
    return acc;
}

// reduce_shares with the team named by the caller instead of asked of the
// statevector's team rule: a pass over another kind of state (the density
// matrix's) sizes its own team and still folds the same fixed segments, so its
// sum has the bits of the serial fold on any team. A team above the number of
// segments is cut to it.
template <class T, class Body, class Combine>
inline T reduce_shares_team(std::size_t count, TeamChoice requested, T init, Body&& body,
                            Combine&& combine) {
    if (count == 0) return init;
    const std::size_t unit = sv_runs_impl::share_unit(count);
    const std::size_t n_units = count / unit;
    const std::size_t n_seg = reduce_segments(n_units);
    const auto segment = [&](std::size_t s) {
        return sv_runs_impl::share_of(n_units, unit, n_seg, s);
    };
    const int team = static_cast<int>(
        std::min<std::size_t>(static_cast<std::size_t>(std::max(requested.threads, 1)), n_seg));
    // The partials are allocated without throwing, so a pass that cannot get
    // them runs serially and reduce_shares adds no exception of its own (the
    // finite check that calls it is noexcept).
    std::unique_ptr<T[]> partial;
    if (team > 1) partial.reset(new (std::nothrow) T[n_seg]);
    if (!partial) return fold_segments(count, init, body, combine);
    const RegionPlacement placement = region_placement(requested.layout);
    #pragma omp parallel num_threads(team)
    {
        enter_region(placement);
        std::size_t threads = 1;
        std::size_t t = 0;
#ifdef _OPENMP
        threads = static_cast<std::size_t>(omp_get_num_threads());
        t = static_cast<std::size_t>(omp_get_thread_num());
#endif
        const sv_runs_impl::Share mine = sv_runs_impl::share_of(n_seg, 1, threads, t);
        for (std::size_t s = mine.begin; s < mine.end; ++s) {
            const sv_runs_impl::Share g = segment(s);
            partial[s] = sv_runs_impl::segment_partial<T>(body, g.begin, g.end);
        }
    }
    T acc = init;
    for (std::size_t s = 0; s < n_seg; ++s) acc = sv_runs_impl::combine_partial<T>(combine, acc, partial[s]);
    return acc;
}

template <class T, class Body, class Combine>
inline T reduce_shares(std::size_t count, const SvWork& work, T init, Body&& body,
                       Combine&& combine) {
    if (count == 0) return init;
    return reduce_shares_team(count, sv_team(work), init, body, combine);
}

namespace sv_runs_impl {

// Sweeps groups [begin, end) of one share. Len = std::integral_constant (whole
// runs of a known length) or std::size_t (anything else).
template <class Len, class Body>
inline void sweep_share(std::size_t begin, std::size_t end, const int* sorted_q, int m,
                        std::size_t run_cap, std::size_t tmask, Len whole, Body& body) {
    if (begin >= end) return;
    std::size_t base = insert_zeros(begin, sorted_q, m);
    std::size_t g = begin;
    while (g < end) {
        std::size_t len;
        if constexpr (std::is_same_v<Len, std::size_t>) {
            len = std::min(run_cap - (g & (run_cap - 1)), end - g);
            body(base, len);
        } else {
            len = Len::value;
            body(base, whole);
        }
        g += len;
        base = ((base + len - 1) | tmask) + 1;
        base &= ~tmask;
    }
}

}  // namespace sv_runs_impl

// The pairs [begin, end) of one qubit, swept on the calling thread in the runs
// for_each_run would make of them: the body of a for_each_share share or a
// reduce_shares segment over a state's dim / 2 pairs. Pair p is the amplitude
// pair whose qubit = 0 member is p with a zero bit inserted at the qubit, and
// the 2^qubit pairs of one run are contiguous. A range made of whole runs is
// swept run by run with no bookkeeping: runs of up to kConstRunMax pairs with a
// compile-time length, longer ones with a run-time one (a compile-time length
// of 4 or 8 makes a two-term pass slower, as it does a gate). Share and
// segment bounds are multiples of kRunAlign pairs, so every range is whole runs
// while a run is at most kRunAlign pairs; a longer run is cut at those bounds,
// and a range that begins or ends inside a run gets the part it holds.
// body = callable as body(std::size_t base, Len len), base the index of the
//        first pair's qubit = 0 member
template <class Body>
inline void sweep_pairs(std::size_t begin, std::size_t end, int qubit, Body&& body) {
    const std::size_t run = std::size_t{1} << qubit;
    if (((begin | end) & (run - 1)) == 0) {
        const std::size_t first = begin >> qubit;
        const std::size_t last = end >> qubit;
        const int stride = qubit + 1;
        if (run == 1) {
            for (std::size_t r = first; r < last; ++r) body(r << stride, std::integral_constant<std::size_t, 1>{});
        } else if (run == kConstRunMax) {
            for (std::size_t r = first; r < last; ++r)
                body(r << stride, std::integral_constant<std::size_t, kConstRunMax>{});
        } else {
            for (std::size_t r = first; r < last; ++r) body(r << stride, run);
        }
        return;
    }
    sv_runs_impl::sweep_share(begin, end, &qubit, 1, run, run, std::size_t{0}, body);
}

// sorted_q = the gate's qubits in ascending order, m of them
// body     = callable as body(std::size_t base, Len len) for every Len above
// max_team = the most threads the pass may take, whatever sv_team names
template <class Body>
inline void for_each_run(const SvWork& work, const int* sorted_q, int m, Body&& body,
                         int max_team = std::numeric_limits<int>::max()) {
    const std::size_t dim = work.amplitudes;
    const std::size_t n_groups = dim >> m;
    const std::size_t run_cap = std::size_t{1} << sorted_q[0];
    const std::size_t n_runs = n_groups / run_cap;
    std::size_t tmask = 0;
    for (int j = 0; j < m; ++j) tmask |= std::size_t{1} << sorted_q[j];

    const TeamChoice choice = sv_team(work);
    const int team_size = std::min(choice.threads, max_team);
    const RegionPlacement placement = region_placement(choice.layout, team_size > 1);

    #pragma omp parallel num_threads(team_size) if(team_size > 1)
    {
        enter_region(placement);
        std::size_t threads = 1;
        std::size_t t = 0;
#ifdef _OPENMP
        threads = static_cast<std::size_t>(omp_get_num_threads());
        t = static_cast<std::size_t>(omp_get_thread_num());
#endif
        const bool whole = n_runs >= kRunsPerThread * threads;
        const std::size_t unit = whole ? run_cap : sv_runs_impl::share_unit(n_groups);
        const sv_runs_impl::Share s =
            sv_runs_impl::share_of(n_groups / unit, unit, threads, t);
        const std::size_t begin = s.begin;
        const std::size_t end = s.end;

        using sv_runs_impl::sweep_share;
        if (whole && run_cap <= kConstRunMax) {
            if (run_cap == 1)
                sweep_share(begin, end, sorted_q, m, run_cap, tmask,
                            std::integral_constant<std::size_t, 1>{}, body);
            else
                sweep_share(begin, end, sorted_q, m, run_cap, tmask,
                            std::integral_constant<std::size_t, 2>{}, body);
        } else {
            sweep_share(begin, end, sorted_q, m, run_cap, tmask, std::size_t{0}, body);
        }
    }
}

} // namespace detail
} // namespace lindblad
