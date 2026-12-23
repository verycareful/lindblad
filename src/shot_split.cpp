// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/detail/shot_split.hpp"

#include "lindblad/detail/dm_team.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
#include <tuple>

namespace lindblad {
namespace detail {

namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kContext = "shot split";

// Rounds and stretch length of one shape's timing, as the statevector's team
// sweep times a team (team_model.cpp), so the two figures compare.
constexpr int kRounds = 3;
constexpr double kStretchSeconds = 2e-3;

double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// One region of the calling thread's group: binds its team there and leaves
// it awake.
void wake_team(int threads) {
    const RegionPlacement placement = region_placement(TeamLayout::Packed);
#pragma omp parallel num_threads(threads)
    enter_region(placement);
}

int workers_per_domain(int workers, int domains) { return (workers + domains - 1) / domains; }

// Seconds of wall time per sweep when every worker of `shape` sweeps its own
// scratch state at once: each round every worker runs for a stretch, and the
// round's figure is one over the sum of their rates. The fastest round.
// Infinite when a worker could not be started or found no memory.
double time_shape(const SplitShape& shape, const SplitQuery& query) {
    constexpr double kNever = std::numeric_limits<double>::infinity();
    std::vector<std::array<double, kRounds>> rates(static_cast<std::size_t>(shape.workers));
    std::optional<std::barrier<>> together;
    std::atomic<bool> failed{false};
    const int ran = run_split(
        shape,
        [&](int t) {
            // Every pass takes the worker's whole team, as it does in a run,
            // with the run's team models set aside.
            const ScopedParallelGrain grain(1);
            const ScopedDmForcedTeam dm_team;
            const ScopedForcedLayout layout(TeamLayout::Packed);
            std::function<void()> sweep;
            try {
                sweep = query.make_sweep();
                sweep();
            } catch (...) {
                failed.store(true);
            }
            together->arrive_and_wait();
            if (failed.load()) return;
            for (int round = 0; round < kRounds; ++round) {
                together->arrive_and_wait();
                const auto t0 = Clock::now();
                long calls = 0;
                double took = 0.0;
                do {
                    sweep();
                    ++calls;
                    took = seconds_since(t0);
                } while (took < kStretchSeconds);
                rates[static_cast<std::size_t>(t)][static_cast<std::size_t>(round)] =
                    static_cast<double>(calls) / took;
            }
        },
        [&](int count) { together.emplace(count); });
    if (failed.load() || ran < shape.workers) return kNever;
    double best = kNever;
    for (std::size_t round = 0; round < static_cast<std::size_t>(kRounds); ++round) {
        double rate = 0.0;
        for (const auto& r : rates) rate += r[round];
        best = std::min(best, 1.0 / rate);
    }
    return best;
}

// The timed shapes of one kind of sweep at one width, for one placement and
// thread limit. `asked_seconds` is the time the runs that asked for a shape
// not timed yet were predicted to take.
struct Cell {
    std::map<std::pair<int, int>, double> seconds;  // (workers, threads) -> per sweep
    double asked_seconds = 0.0;
};

// The shapes a run may take, fewest threads in all first, so that no shape is
// timed beside the spinning workers of a larger one.
std::vector<SplitShape> candidates(const SplitQuery& query) {
    std::vector<SplitShape> out;
    const PlacementContext& placement = *t_placement;
    const int domains = placement.domains();
    const int limit = static_cast<int>(hw::available_threads());
    const auto add = [&](int workers) {
        const std::vector<ProcessorGroup> groups =
            placement.groups(workers_per_domain(workers, domains));
        if (groups.empty()) return false;
        int cores = std::numeric_limits<int>::max(), processors = cores;
        for (int g = 0; g < workers; ++g) {
            cores = std::min(cores, groups[static_cast<std::size_t>(g)].cores);
            processors = std::min(processors, groups[static_cast<std::size_t>(g)].processors);
        }
        const int most = std::min(processors, limit / workers);
        std::vector<int> sizes{std::min(cores, most), most};
        if (query.named >= 2) sizes.push_back(1);
        for (const int m : sizes) {
            if (m < (query.named >= 2 ? 1 : 2)) continue;
            if (std::none_of(out.begin(), out.end(), [&](const SplitShape& s) {
                    return s.workers == workers && s.threads == m;
                }))
                out.push_back({workers, m});
        }
        return true;
    };
    if (query.named >= 2) {
        const int workers = std::min(query.named, query.chunks);
        if (workers < 2 || workers > limit) return out;
        add(workers);
        // One kernel thread is the plain team: nothing to weigh it against.
        if (std::none_of(out.begin(), out.end(), [](const SplitShape& s) { return s.split(); }))
            out.clear();
    } else {
        const std::uint64_t llc = hw::llc_bytes();
        for (int per = 1; static_cast<std::uint64_t>(per) * query.state_bytes <= llc; per *= 2) {
            const int workers = per * domains;
            if (workers > query.chunks || limit / workers < 2) break;
            if (static_cast<std::uint64_t>(workers - 1) * query.state_bytes > query.room_bytes) break;
            if (!add(workers)) break;
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const SplitShape& a, const SplitShape& b) {
        return a.workers * a.threads < b.workers * b.threads;
    });
    return out;
}

}  // namespace

int run_split(const SplitShape& shape, const std::function<void(int)>& body,
              const std::function<void(int)>& started) {
    PlacementContext* const outer = t_placement;
    const std::vector<ProcessorGroup> groups =
        outer->groups(workers_per_domain(shape.workers, outer->domains()));
    std::vector<std::unique_ptr<PlacementContext>> contexts;
    for (int t = 0; t < shape.workers; ++t)
        contexts.push_back(
            std::make_unique<PlacementContext>(*outer, groups[static_cast<std::size_t>(t)]));

    int count = 1;
    {
        const ScopedThreadCap cap(shape.threads, kContext);
        t_placement = contexts[0].get();
        // First, so that the threads a wider team of the calling thread's held
        // are free for the other workers' teams instead of spinning beside
        // new ones.
        wake_team(shape.threads);

        std::atomic<int> awake{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(static_cast<std::size_t>(shape.workers - 1));
        for (int t = 1; t < shape.workers; ++t) {
            try {
                threads.emplace_back([&, t] {
                    const ScopedThreadCap own_cap(shape.threads, kContext);
                    t_placement = contexts[static_cast<std::size_t>(t)].get();
                    wake_team(shape.threads);
                    awake.fetch_add(1);
                    awake.notify_one();
                    go.wait(false);
                    body(t);
                });
            } catch (const std::system_error&) {
                break;
            }
            ++count;
        }
        for (int seen = awake.load(); seen < count - 1; seen = awake.load()) awake.wait(seen);
        if (started) started(count);
        go.store(true);
        go.notify_all();
        body(0);
        for (std::thread& thread : threads) thread.join();
        t_placement = outer;
    }
    for (const auto& context : contexts) outer->add_failures(context->failures());
    return count;
}

SplitShape split_shape(const SplitQuery& query) {
    if (!placement_in_force() || query.chunks < 2 || query.one_team_seconds <= 0.0) return {};
    if (states_fit_cache(query.state_bytes, 0)) return {};
    if (query.named == 0 && states_fit_cache(query.state_bytes, query.min_cached_states)) return {};
    const std::vector<SplitShape> shapes = candidates(query);
    if (shapes.empty()) return {};

    // One cell per sweep, width, thread limit and starting mask.
    using Key = std::tuple<int, int, std::size_t, std::vector<unsigned long>>;
    static std::mutex mutex;
    static std::map<Key, Cell> cells;
    const std::lock_guard<std::mutex> lock(mutex);
    Cell& cell = cells[Key{static_cast<int>(query.kind), query.sweep_qubits, hw::available_threads(),
                           t_placement->start_mask()}];

    std::vector<SplitShape> untimed;
    int most_workers = 0;
    for (const SplitShape& s : shapes) {
        most_workers = std::max(most_workers, s.workers);
        if (!cell.seconds.contains({s.workers, s.threads})) untimed.push_back(s);
    }
    if (!untimed.empty()) {
        const std::optional<double> spin = worker_spin_seconds();
        // Each shape's rounds, each up to a stretch and one sweep long, and
        // the sweep that warms it.
        const double cost =
            spin.value_or(0.0) + static_cast<double>(untimed.size()) *
                                     (kRounds * kStretchSeconds + (kRounds + 1) * query.one_team_seconds);
        cell.asked_seconds += query.run_sweeps * query.one_team_seconds;
        if (cell.asked_seconds < cost) return {};
        // The scratch states answer to the memory the run has left.
        if (static_cast<std::uint64_t>(most_workers) * query.scratch_bytes > query.room_bytes) return {};
        // The workers of a wider team before this spin on the shapes' cores.
        if (spin) std::this_thread::sleep_for(std::chrono::duration<double>(*spin));
        for (const SplitShape& s : untimed) {
            const double seconds = time_shape(s, query);
            // A shape that could not be timed now is asked again.
            if (seconds == std::numeric_limits<double>::infinity()) return {};
            cell.seconds[{s.workers, s.threads}] = seconds;
        }
        cell.asked_seconds = 0.0;
    }

    // The run's time under each: the chunks go round the workers, and the last
    // round is a whole one however few it holds.
    const double chunks = static_cast<double>(query.chunks);
    SplitShape best;
    double best_seconds = query.named >= 2 ? std::numeric_limits<double>::infinity()
                                           : chunks * query.one_team_seconds;
    for (const SplitShape& s : shapes) {
        const double rounds = static_cast<double>((query.chunks + s.workers - 1) / s.workers);
        const double seconds = rounds * s.workers * cell.seconds.at({s.workers, s.threads});
        if (seconds < best_seconds) {
            best_seconds = seconds;
            best = s;
        }
    }
    return best.split() ? best : SplitShape{};
}

}  // namespace detail
}  // namespace lindblad
