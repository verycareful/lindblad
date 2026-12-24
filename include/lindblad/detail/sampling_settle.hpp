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
// SamplingTeam - the shot team of a sampling run, settled on the runs themselves
// =============================================================================
// A run that evolves one state and draws every shot from it (terminal sampling
// on the Clifford, MPS and density-matrix simulators) has the same counts on
// any team. So a circuit run again and again finds its team without a trial of
// its own: its runs take the candidate teams in turn, each whole run is timed,
// and the fastest team is kept for every later run of the structure in the
// process.
//
// The search starts at the team the shot model gives (shot_model.hpp) and walks
// the candidate sizes (threading_team_sizes) down from there, then up. It leaves
// a direction once a size is slower than the fastest so far by more than
// SAMPLING_STOP_RATIO, which steps over the small rise some circuits have
// between one thread and a few; a size slower by SAMPLING_DROP_RATIO in its
// first round is left at once, so a poor size costs a few runs.
// One thread is tried even when the walk down ends above it, unless its run
// could take longer than SAMPLING_ONE_THREAD_SECONDS: it starts no region and
// merges nothing, so the sizes above it do not foretell its time, and where the
// system puts a team's threads can make one size slow in one process.
//
// The time of a run counts only when it says something about its team:
//   - The first run of a structure pays for whatever the process measures
//     once, and is not counted.
//   - Workers of a wider team wait for their next region by spinning
//     (worker_spin_seconds), and slow the runs beside them. After the first
//     run, whose measurements use every thread, and after each step to a
//     smaller team, runs do not count until those workers sleep. They still
//     run on the candidate team.
//   - The first runs on a wider team wake or start its threads and fill their
//     allocators: SAMPLING_WARM_RUNS of them, and at least SETTLE_STRETCH, go
//     untimed (a 14 ms run took 17 ms twice on a new team of two, then 10).
//   - A run that shared the process with another run of the structure, or whose
//     gates changed team meanwhile, is not counted.
//
// The whole run is timed, not only its sampling: a team's waiting workers slow
// the gates of the run after it, and that is part of what the team costs.

#include "lindblad/circuit.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/team_settle.hpp"
#include "lindblad/types.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <mutex>
#include <optional>
#include <vector>

namespace lindblad {
namespace detail {

inline constexpr double SAMPLING_STOP_RATIO = 1.1;
inline constexpr double SAMPLING_DROP_RATIO = 1.5;
// One round of a size: whole runs until this much time has gone.
inline constexpr double SAMPLING_ROUND_SECONDS = 10e-3;
inline constexpr int SAMPLING_WARM_RUNS = 2;
// The most a one-thread run may take, at perfect scaling from the fastest team.
inline constexpr double SAMPLING_ONE_THREAD_SECONDS = 10e-3;

// =============================================================================
// SamplingSearch - one structure's walk over the candidate teams
// =============================================================================
// Holds no lock and reads no clock: every time is handed in.
class SamplingSearch {
public:
    using Clock = std::chrono::steady_clock;

    // sizes = the candidate teams, ascending and distinct; start = the index
    // the walk begins at; held = whether that team is settled already and is
    // being weighed again.
    SamplingSearch(std::vector<int> sizes, std::size_t start, bool held);

    int team() const noexcept { return sizes_[current_]; }
    std::size_t candidates() const noexcept { return sizes_.size(); }
    // Counts the steps of the walk: a run that began on another step is not
    // this team's.
    std::uint64_t step() const noexcept { return step_; }
    // Every run's time since the search began, counted or not.
    double spent_seconds() const noexcept { return spent_; }

    // Runs that begin before `t` do not count.
    void count_from(Clock::time_point t) noexcept { count_from_ = t; }
    bool counts(Clock::time_point begun) const noexcept { return begun >= count_from_; }

    // A run on team() took `seconds`.
    void spend(double seconds) noexcept { spent_ += seconds; }
    // The same run counts as a timing of team(). now = when it ended; spin =
    // how long a wider team's workers stay awake. The settled team once the
    // walk is over.
    std::optional<int> count(double seconds, Clock::time_point now, Clock::duration spin);

private:
    void step_to(std::size_t next, Clock::time_point now, Clock::duration spin);
    int winner() const;

    std::vector<int> sizes_;
    std::size_t start_ = 0;
    std::size_t current_ = 0;
    bool held_ = false;
    bool upward_ = false;
    std::uint64_t step_ = 0;
    std::vector<std::vector<double>> rounds_;  // per size, the mean run of each round
    double round_seconds_ = 0.0;
    long round_runs_ = 0;
    bool warm_ = true;  // false from a step to a wider team until its warm-up is over
    double spent_ = 0.0;
    Clock::time_point count_from_{};
};

// =============================================================================
// SamplingTeam - one run's use of the search
// =============================================================================
// Made once the sampling's work is known, before its first draw; done() is
// called when the run has ended. A run that fails calls nothing and leaves the
// search as it was.
class SamplingTeam {
public:
    // request, chunks = what shot_team takes; mode = Options::team_settling.
    // traits = whatever else sets the cost of a run apart beside the circuit's
    // structure and the request (the backend, a bond dimension).
    SamplingTeam(const ShotTeamRequest& request, const ShotChunks& chunks, TeamSettling mode,
                 const QuantumCircuit& circuit, std::initializer_list<std::uint64_t> traits);
    ~SamplingTeam();
    SamplingTeam(const SamplingTeam&) = delete;
    SamplingTeam& operator=(const SamplingTeam&) = delete;

    const ShotTeam& team() const noexcept { return team_; }

    // The run took run_seconds; steady = its gates ran on the team they will
    // keep. Writes the team and its settling into `report`.
    void done(ExecutionReport& report, double run_seconds, bool steady = true);

private:
    ShotTeam team_;
    TeamSettlingStatus status_ = TeamSettlingStatus::OneCandidate;
    int candidates_ = 0;
    std::optional<SettleKey> key_;  // set while the run is entered in the registry
    std::uint64_t entry_run_ = 0;   // the structure's run count as this one began
    std::uint64_t step_ = 0;
    bool counts_ = false;
};

}  // namespace detail
}  // namespace lindblad
