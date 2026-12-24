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
// shot_split - a shot loop of k workers with m kernel threads each
// =============================================================================
// Between a register so small that every shot wants a thread of its own and
// one so large that every gate wants the whole machine, a run is fastest with
// a few shots side by side, each on the cores of one L3 domain: its state
// stays in that domain's cache, and no pass moves amplitudes between domains.
//
// Each worker is a thread of its own that opens top-level OpenMP teams (the
// calling thread is worker 0, the others are std::threads). A nested region
// would not hold its threads: LLVM's OpenMP runtime moves them between the
// workers' teams from region to region, and GCC's starts new ones for every
// region. A worker's teams are placed on its own group of processors
// (PlacementContext::groups), and every pass takes the worker's whole team: a
// pass on fewer threads hands the rest to a pool the other workers draw from,
// and they come back bound to another domain.
//
// The shape (k, m) is measured. The sweep that chose the single team
// (SvSweep, DmSweep) is timed on every worker at once, one scratch state each,
// so the figure holds whatever the workers cost one another in memory
// bandwidth and clock speed, and it is compared with the single team's time
// for the same sweep. A shape's figure is kept for the process.
//
// A split needs placement in force (placement.hpp), so it is never taken on a
// machine with one L3 domain, under the caller's own OpenMP binding, or
// inside a parallel region.

#include "lindblad/detail/placement.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace lindblad {
namespace detail {

// workers = shots at a time; threads = kernel threads of each. {1, 1} is no
// split.
struct SplitShape {
    int workers = 1;
    int threads = 1;
    bool split() const noexcept { return workers > 1 && threads > 1; }
};

enum class SplitKind : int { Statevector, DensityMatrix };

// What a run knows when it asks for a shape.
struct SplitQuery {
    SplitKind kind = SplitKind::Statevector;
    int sweep_qubits = 0;              // the register width the sweep is timed at
    std::uint64_t state_bytes = 0;     // one worker's working state
    std::uint64_t scratch_bytes = 0;   // one worker's sweep state
    std::uint64_t room_bytes = 0;      // what the cap leaves for the other workers' states
    int named = 0;                     // max_parallel_shots: 0 automatic, k >= 2 a named team
    std::size_t min_cached_states = 0; // the automatic rule's margin (shot_loop.hpp)
    int chunks = 1;                    // the run's shot chunks
    double run_sweeps = 0.0;           // the run's passes over all its shots, in sweeps
    bool at_once = false;              // time the shapes now, repaid or not (TeamSettling::FirstCall)
    bool every = false;                // split_contenders gives every shape it has timed
    double one_team_seconds = 0.0;     // the sweep's time on the single team; 0 not known
    // Makes a worker's sweep, on the worker's thread. Each call of the result
    // is one sweep.
    std::function<std::function<void()>()> make_sweep;
};

// The shape for a run, or {1, 1}:
//   - without placement in force, or where shots go one to a thread already
//     (SHOT_TEAM_MIN_CACHED_STATES states fit one cache instance, or the run's
//     own margin does under the automatic rule), no split.
//   - automatic: 1, 2, 4, ... workers per L3 domain while their states fit
//     its cache (whether states that fill it still pay is timed), each on its group's physical
//     cores or on all its processors; the shape that finishes the run's chunks
//     first, when that is before the single team would.
//   - named: that many workers, one kernel thread included among the sizes; a
//     single thread winning is {1, 1}, the plain team.
// Never more threads in all than the calling thread may start.
//
// A shape is timed only once the runs that asked for it have been long enough
// to repay the timing (their predicted time on the single team, summed over
// the process), or at once when the query says so; until then the answer is
// {1, 1}.
SplitShape split_shape(const SplitQuery& query);

// The shapes worth weighing on the run's own shots, split_shape's first: those
// whose sweep time for the run is within a factor of 2 of its, at most four
// (SplitQuery::every lifts both bounds, for a circuit weighed again),
// {1, 1} standing for the single team (automatic) and {k, 1} for a named team
// of one thread each. Empty where no shape is a candidate or the shapes are
// not timed yet.
std::vector<SplitShape> split_contenders(const SplitQuery& query);

// Seconds of wall time per call when every worker of `shape` makes a sweep of
// its own and calls it at once, one figure for each of `rounds` rounds, the
// fastest first; a round is at least one call and a short stretch long. Every
// pass takes its worker's whole team. Empty when a worker could not be started
// or a call threw. Needs placement in force.
std::vector<double> time_split(const SplitShape& shape, int rounds,
                               const std::function<std::function<void()>()>& make_sweep);

// The run's time under `shape` at `seconds` of wall time per call, in calls:
// the chunks go round the workers, and the last round is a whole one however
// few it holds.
inline double split_run_seconds(const SplitShape& shape, int chunks, double seconds) noexcept {
    return static_cast<double>((chunks + shape.workers - 1) / shape.workers * shape.workers) * seconds;
}

// Runs body(t) on `shape.workers` threads, t = 0 on the calling thread, each
// under a thread cap of shape.threads and placed on its own group, its team
// already awake there. started(count), when given, is called on the calling
// thread once the workers exist and before any body runs. `body` lets no
// exception out. A worker the system cannot start is left out: the bodies that
// run are 0 .. count - 1. Returns count. Needs placement in force.
int run_split(const SplitShape& shape, const std::function<void(int)>& body,
              const std::function<void(int)>& started = {});

// =============================================================================
// WorkerModels - the split's workers' views of the run's team model
// =============================================================================
// A team model belongs to one thread (its notes are plain counters), so every
// worker but the calling thread gets a view of the run's: the same table, the
// same pinned team, counters of its own that fold() adds to the run's once the
// workers are gone. Model is TeamModel or DmTeamModel.
template <class Model>
class WorkerModels {
public:
    WorkerModels(Model* run, const SplitShape& shape)
        : run_(shape.split() ? run : nullptr), views_(static_cast<std::size_t>(shape.workers)) {}

    // Makes worker t's view the calling thread's model. The thread ends with
    // the split, and the setting with it.
    void install(int t, Model*& slot) {
        if (run_ == nullptr || t == 0) return;
        std::unique_ptr<Model>& view = views_[static_cast<std::size_t>(t)];
        view = std::make_unique<Model>(run_->worker_view());
        slot = view.get();
    }
    void fold() {
        for (std::unique_ptr<Model>& view : views_)
            if (view) run_->absorb(*view);
    }

private:
    Model* run_;
    std::vector<std::unique_ptr<Model>> views_;
};

}  // namespace detail
}  // namespace lindblad
