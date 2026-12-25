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
// TeamModel - the threads a statevector pass deserves
// =============================================================================
// A pass over the state is asked how many threads it should start. The grain
// rule answers from the pass's size alone: every thread gets at least
// parallel_grain() amplitudes. The automatic team answers from what the
// machine does with that pass. The pass is described by SvWork:
//
//   cls          which pass it resembles: a one-qubit gate (Gate), a
//                diagonal gate (Diagonal), a dense k-qubit block (Dense1 to
//                Dense6); the costs rule decides by it, the measured rule
//                gives every class of a size one team. Passes with no
//                figure of their own take Gate's, at
//                the weight their work per amplitude has against a one-qubit
//                gate (weight_log2, a power of two: a flat pass over the
//                state, which reads and writes each amplitude once with one or
//                two operations, is half a gate's work, so -1).
//   amplitudes   how many amplitudes the pass runs over, which with the class
//                and the weight is the cell the answer is kept under.
//   grain_work   the number the grain rule divides by the grain, kept so that
//                a grain set by the caller reproduces its teams exactly.
//
// Two sources fill the answers, both kept in a table of one cell per (class,
// weight, floor of log2 of the amplitudes) that a decision reads with one
// atomic load:
//
//   measured     the default. The first time a state of a given size is
//                met, a sweep of mixed passes (one-qubit gates, a diagonal
//                gate and a dense block, the targets changing from call to
//                call as a circuit's gates change them) is timed on a scratch
//                state of that size, once at each team size the machine's
//                topology suggests (threading_team_sizes); the two fastest
//                teams meet again in a run-off (cell_runoff.hpp), and its
//                winner is kept for the rest of the process. Every class of
//                that size takes it: a pass on a team of another size, or
//                laid over other L3 domains, finds the amplitudes in caches
//                its threads do not share and moves them first, a cost no
//                pass timed on its own pays. Timing sees what a model of the
//                machine does not: how far amplitudes move between cores at
//                that state size, on the placement this process got, whatever
//                the wait policy. A state larger than twice the L3 caches
//                together is timed on a window of that size, and its cells
//                share the answer. The scratch state is charged to the
//                caller's memory room (what the cap leaves beside the run's
//                own buffers): a size that does not fit holds no team and is
//                asked again by the next decision, so a later call with room
//                measures it.
//   costs        Options::threading_costs set: for each class, the team that
//                minimises the region's cost plus the pass's time, from those
//                costs alone; nothing is measured.
//
// The sweep's ranking is kept with the cell: shortlist() gives the candidates
// within SHORTLIST_RATIO of the fastest, the run-off's winner first, for the
// settling that weighs them on a circuit's own passes (team_settle.hpp). A
// call's TeamModel can then pin the team of every pass of the call
// (set_run_choice), whatever its class and size.
//
// A cell with no figure (no L3 size detected, a figure missing from costs the
// caller set, a state of one amplitude) takes the grain rule; the
// execution report counts those.
//
// With placement in force (placement.hpp) a measured size is timed at each
// team size under both layouts, packed into the fewest L3 domains and spread
// evenly over them (one of them where the two coincide), and the run-off is
// between the two fastest (team, layout) pairs. Unplaced is not timed there:
// its time is wherever this process's threads happened to land. A table made with placement in force
// is kept apart from one made without, so a cell always holds what its runs
// can use. A table made from costs places nothing: costs hold no figure for a
// layout.

#include "lindblad/detail/placement.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lindblad {
namespace detail {

// True when the calling thread is inside an active parallel region.
inline bool inside_parallel_region() noexcept {
#ifdef _OPENMP
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

enum class SvClass : int {
    Gate = 0,
    Diagonal,
    Dense1,
    Dense2,
    Dense3,
    Dense4,
    Dense5,
    Dense6,
};
inline constexpr int kSvClasses = 8;

inline SvClass dense_class(int k) noexcept {
    return static_cast<SvClass>(static_cast<int>(SvClass::Dense1) + std::clamp(k, 1, 6) - 1);
}

const char* sv_class_name(SvClass cls) noexcept;

struct SvWork {
    std::size_t grain_work;
    std::size_t amplitudes;
    SvClass cls = SvClass::Gate;
    int weight_log2 = 0;
};

// Weights a Gate pass may carry: 2^-1 to 2^4, and heavier ones are rated as 2^4.
inline constexpr int kMinWeightLog2 = -1;
inline constexpr int kMaxWeightLog2 = 4;
inline constexpr int kWeightSlots = kMaxWeightLog2 - kMinWeightLog2 + 1;
// Buckets by floor of log2 of the amplitudes.
inline constexpr int kAmplitudeBuckets = 48;

// What a cell holds besides a team: kCellUnknown, kCellNoFigure, kCellRetry,
// or above 0 a team (1 and up) and its layout, packed by encode_cell.
inline constexpr std::int16_t kCellUnknown = 0;
inline constexpr std::int16_t kCellNoFigure = -1;   // the grain rule decides
inline constexpr std::int16_t kCellRetry = -2;      // no room to measure now; ask again

// A team and its layout in one cell: team * 4 + layout. The largest team a
// cell holds is therefore (INT16_MAX - 3) / 4, far above any thread count.
inline constexpr int kCellLayoutSlots = 4;
inline constexpr int kCellMaxTeam = (INT16_MAX - (kCellLayoutSlots - 1)) / kCellLayoutSlots;
inline std::int16_t encode_cell(int team, TeamLayout layout) noexcept {
    return static_cast<std::int16_t>(std::clamp(team, 1, kCellMaxTeam) * kCellLayoutSlots +
                                     static_cast<int>(layout));
}
// The team and layout a cell holds, or threads 0 when it holds none.
inline TeamChoice decode_cell(int value) noexcept {
    if (value <= 0) return {0, TeamLayout::Unplaced};
    return {value / kCellLayoutSlots, static_cast<TeamLayout>(value % kCellLayoutSlots)};
}

// =============================================================================
// SvSweep - the mixed passes a team is timed on
// =============================================================================
// One call is three one-qubit gates, a diagonal gate and a dense block, the mix
// of a fused circuit, on a scratch state of its own of 2^m amplitudes (m >= 1).
// The targets move from call to call as a circuit's gates change them, and
// depend on `calls` alone, so a stretch that starts it at 0 walks the same
// ones. kPasses is the passes in a call, walk() the calls after which the
// one-qubit gates have been on every qubit and the blocks on the top one as
// often as over the whole cycle of targets. A state larger than every L3
// together is read from memory whatever the targets, and one call is a walk.
class SvSweep {
public:
    static constexpr int kPasses = 5;

    explicit SvSweep(int m);
    void operator()();
    unsigned walk() const noexcept { return walk_; }

    unsigned calls = 0;

private:
    Statevector scratch_;
    int m_;
    bool tiled_;
    int k_;
    unsigned walk_;
    std::vector<Complex128> matrix_;
};

// A candidate of a measured sweep and the sweep's seconds per call on it.
struct TeamOffer {
    TeamChoice choice;
    double seconds;
};

// The candidates settling weighs (team_settle.hpp): `kept`, the sweep's choice,
// then the other offers by time, each within SHORTLIST_RATIO of the fastest and
// at most SHORTLIST_MAX in all. The sweep ranks a circuit's fastest team second
// to fourth on the statevector circuits measured, never slower than 1.6 times
// the sweep's fastest; past four candidates the settling's cost grows with no
// candidate seen to win. With `every`, all the offers: a circuit weighed again
// (TeamSettling::Adaptive) may owe its sweep's ranking to a busy machine.
inline constexpr double SHORTLIST_RATIO = 2.0;
inline constexpr std::size_t SHORTLIST_MAX = 4;
std::vector<TeamChoice> shortlist_of(const TeamChoice& kept, std::vector<TeamOffer> offers,
                                     bool every = false);

// =============================================================================
// TeamTable - the answers, shared by every run of the process that has the
// same thread limit and processors
// =============================================================================
class TeamTable {
public:
    // The table of measured cells for the calling thread's thread limit and
    // processors, with or without placement in force, made once per process.
    static std::shared_ptr<TeamTable> measured(bool placed);

    // A table decided from `costs` alone (analytic: nothing is measured).
    static std::shared_ptr<TeamTable> from_costs(ThreadingCosts costs);

    // The team for `work` (threads 1 and up) and its layout, or threads 0 when
    // the table has no figure for it and the grain rule must decide.
    // `room_bytes` is the memory a measurement may use for its scratch state.
    TeamChoice team(const SvWork& work, std::uint64_t room_bytes) {
        std::atomic<std::int16_t>& cell = cells_[index(work)];
        int value = cell.load(std::memory_order_relaxed);
        if (value == kCellUnknown || value == kCellRetry) {
            // A cell is timed on a team the process chooses, which a region
            // that is itself one thread of a team cannot start (nested regions
            // run on one thread): every candidate would take the same time and
            // the noise would be kept for the process. Nothing is measured or
            // stored there; the grain rule decides.
            if (inside_parallel_region()) return {0, TeamLayout::Unplaced};
            value = compute(work, room_bytes);
            cell.store(static_cast<std::int16_t>(value), std::memory_order_relaxed);
        }
        return decode_cell(value);
    }

    // The (team, layout) candidates of the measured sweep for a state of
    // `work.amplitudes`, the cell's own choice first and then the others by
    // sweep time, each within SHORTLIST_RATIO of the fastest and at most
    // SHORTLIST_MAX of them unless `every`. Measures the cell first when it is unknown, as
    // team() does. Empty for a table made from costs, or where the cell holds
    // no figure.
    std::vector<TeamChoice> shortlist(const SvWork& work, std::uint64_t room_bytes,
                                      bool every = false);

    // The sweep's seconds per call on the cell's own choice, or 0 where the
    // cell holds none. sweep_qubits is the width a state of `work.amplitudes`
    // is timed at.
    double sweep_seconds(const SvWork& work, std::uint64_t room_bytes);
    int sweep_qubits(const SvWork& work) const noexcept { return window_bucket(work); }

    // The costs a table made from costs decides by; empty for a measured one.
    const ThreadingCosts* costs() const noexcept { return pinned_ ? &costs_ : nullptr; }

    TeamTable(const TeamTable&) = delete;
    TeamTable& operator=(const TeamTable&) = delete;

private:
    TeamTable(ThreadingCosts costs, int limit, bool placed);

    static std::size_t index(const SvWork& w) noexcept {
        const int widx = w.cls == SvClass::Gate
                             ? std::clamp(w.weight_log2, kMinWeightLog2, kMaxWeightLog2) - kMinWeightLog2
                             : 0;
        const int bucket = w.amplitudes == 0
                               ? 0
                               : std::min(static_cast<int>(std::bit_width(w.amplitudes)) - 1,
                                          kAmplitudeBuckets - 1);
        return (static_cast<std::size_t>(w.cls) * kWeightSlots + static_cast<std::size_t>(widx)) *
                   kAmplitudeBuckets +
               static_cast<std::size_t>(bucket);
    }

    int compute(const SvWork& work, std::uint64_t room_bytes);
    int window_bucket(const SvWork& work) const noexcept;
    int compute_measured(const SvWork& work, std::uint64_t room_bytes);
    int compute_from_costs(const SvWork& work);
    double reachable_cache_bytes(int t) const noexcept;

    ThreadingCosts costs_;   // set for a table made from costs
    bool pinned_;            // made from costs: costs_ is not unset
    int limit_;
    bool placed_;            // cells are timed under the two layouts
    double llc_bytes_ = 0.0;
    std::size_t llc_instances_ = 0;
    std::size_t threads_per_llc_ = 0;
    std::mutex mutex_;
    // The team and layout (encode_cell) a state of each window size was timed
    // to run its passes on, shared by every class (see compute_measured).
    std::array<std::int16_t, kAmplitudeBuckets> uniform_{};
    // Every candidate's sweep time at each window size, in the order timed.
    std::array<std::vector<TeamOffer>, kAmplitudeBuckets> offers_{};
    std::unique_ptr<std::atomic<std::int16_t>[]> cells_;
};

// =============================================================================
// TeamModel - one call's view of a table: its room and what it decided
// =============================================================================
class TeamModel {
public:
    TeamModel(std::shared_ptr<TeamTable> table, std::uint64_t room_bytes)
        : table_(std::move(table)), room_(room_bytes), limit_(static_cast<int>(hw::available_threads())) {}

    TeamChoice team(const SvWork& work) {
        if (run_choice_.threads > 0) return run_choice_;
        return table_->team(work, room_);
    }

    // The sweep's candidates for a state of `work.amplitudes` (TeamTable::
    // shortlist), with this call's room.
    std::vector<TeamChoice> shortlist(const SvWork& work, bool every = false) {
        return table_->shortlist(work, room_, every);
    }

    // Pins the team of every pass of the call to `choice`, or lifts the pin
    // (threads 0). The run's passes over its state, its passes over smaller
    // arrays (the sampler's, a reduction's partials) and the fusion
    // calibration's then all run on one team. A run whose passes over smaller
    // arrays took their own size's team switched teams between passes, which
    // moves the amplitudes between the caches of the two teams' cores: qft
    // n14 took 0.21 ms a run that way against 0.15 ms on one team.
    void set_run_choice(TeamChoice choice) noexcept { run_choice_ = choice; }
    TeamChoice run_choice() const noexcept { return run_choice_; }

    // The sweep's time on the state size's own team (TeamTable::sweep_seconds)
    // and the width it is timed at.
    double sweep_seconds(const SvWork& work) { return table_->sweep_seconds(work, room_); }
    int sweep_qubits(const SvWork& work) const noexcept { return table_->sweep_qubits(work); }

    // A model over the same table with the same pinned team and nothing noted,
    // for another thread of the run (WorkerModels, shot_split.hpp), and the
    // notes of one added to this model's.
    TeamModel worker_view() const {
        TeamModel view(table_, room_);
        view.limit_ = limit_;
        view.run_choice_ = run_choice_;
        return view;
    }
    void absorb(const TeamModel& other) {
        for (std::size_t c = 0; c < use_.size(); ++c) use_[c].add(other.use_[c]);
    }

    // True when the table is measured (not made from costs).
    bool measured() const noexcept { return table_->costs() == nullptr; }

    // The table, as an identity: one per thread limit, processors and
    // placement, alive for the process.
    const TeamTable* table() const noexcept { return table_.get(); }

    // One decision, for the execution report: the pass class, the team it got
    // and its layout, and whether the grain rule decided because the table
    // had no figure.
    void note(SvClass cls, int team, TeamLayout layout, bool fell_back) noexcept {
        Use& u = use_[static_cast<std::size_t>(cls)];
        ++u.decisions;
        if (fell_back) ++u.fallbacks;
        if (layout == TeamLayout::Packed) ++u.packed;
        if (layout == TeamLayout::Spread) ++u.spread;
        const std::size_t t = static_cast<std::size_t>(std::max(team, 1));
        if (u.histogram.size() <= t) u.histogram.resize(std::max<std::size_t>(t, static_cast<std::size_t>(limit_)) + 1, 0);
        ++u.histogram[t];
    }

    // The report's team rule and kernel teams from what has been noted, and the
    // costs the decisions were made from when the table was made from costs.
    void fill_report(ExecutionReport& report) const;

private:
    struct Use {
        std::uint64_t decisions = 0;
        std::uint64_t fallbacks = 0;
        std::uint64_t packed = 0;
        std::uint64_t spread = 0;
        std::vector<std::uint64_t> histogram;

        void add(const Use& other) {
            decisions += other.decisions;
            fallbacks += other.fallbacks;
            packed += other.packed;
            spread += other.spread;
            if (histogram.size() < other.histogram.size()) histogram.resize(other.histogram.size(), 0);
            for (std::size_t t = 0; t < other.histogram.size(); ++t) histogram[t] += other.histogram[t];
        }
    };

    std::shared_ptr<TeamTable> table_;
    std::uint64_t room_;
    int limit_;
    TeamChoice run_choice_{0, TeamLayout::Unplaced};
    std::array<Use, kSvClasses> use_{};
};

// =============================================================================
// ScopedTeamModel - the model for the length of one simulator call
// =============================================================================
// With `automatic` false it installs nothing and every pass takes the grain
// rule. Otherwise it makes a model the calling thread's: over the table made
// from `pinned` when that is set, else over the process's measured table
// (the placed one when the calling thread's call has placement in force, so
// a ScopedPlacement must be made first). It measures nothing itself. The
// previous model comes back when it ends.
class ScopedTeamModel {
public:
    ScopedTeamModel(bool automatic, const ThreadingCosts& pinned, std::uint64_t scratch_room_bytes);
    ~ScopedTeamModel();

    ScopedTeamModel(const ScopedTeamModel&) = delete;
    ScopedTeamModel& operator=(const ScopedTeamModel&) = delete;

    // Writes what the call decided into `report`.
    void fill_report(ExecutionReport& report) const;

    // The call's model, or null when the grain rule decides.
    TeamModel* model() const noexcept { return model_.get(); }

private:
    std::unique_ptr<TeamModel> model_;
    TeamModel* previous_ = nullptr;
};

// Puts `model` in force on the calling thread for its lifetime: a trial's
// passes are noted in a view of the run's model, never in the run's report.
class ScopedTrialModel {
public:
    explicit ScopedTrialModel(TeamModel& model) : previous_(t_team_model) {
        t_team_model = &model;
    }
    ~ScopedTrialModel() { t_team_model = previous_; }
    ScopedTrialModel(const ScopedTrialModel&) = delete;
    ScopedTrialModel& operator=(const ScopedTrialModel&) = delete;

private:
    TeamModel* previous_;
};

}  // namespace detail
}  // namespace lindblad
