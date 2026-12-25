// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// The masks of a team's threads, for the 1.1.32.1 suites of thread placement
// (detail/placement.hpp).
//
// Everything expected of a placement is derived from the process's starting
// mask and the hw:: topology. What a test does with a placement it does on a
// thread of its own: the library keeps what a calling thread learnt (its home
// domain, whether it had to give way) and the OpenMP runtime its workers, so a
// thread that made calls before is not where a new one begins.

#include <gtest/gtest.h>

#include "lindblad/detail/placement.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

namespace v11321 {

using Processors = std::set<std::size_t>;
using Clock = std::chrono::steady_clock;

inline double seconds_since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

// =============================================================================
// Masks
// =============================================================================

// The processors the calling thread may run on; none where they cannot be read.
inline Processors my_processors() {
    Processors out;
#if defined(__linux__)
    cpu_set_t mask;
    if (::sched_getaffinity(0, sizeof mask, &mask) == 0)
        for (std::size_t p = 0; p < CPU_SETSIZE; ++p)
            if (CPU_ISSET(p, &mask)) out.insert(p);
#endif
    return out;
}

// As the process started: a mask read in a test would already be the narrow one
// if a run before it had left the thread bound.
inline const Processors kStartingMask = my_processors();

inline std::vector<std::size_t> listed(const Processors& p) { return {p.begin(), p.end()}; }

// =============================================================================
// Topology - the domains and cores of hw::, as a mask leaves them
// =============================================================================
struct Topology {
    std::vector<Processors> domains;            // those the mask offers
    std::map<std::size_t, std::size_t> domain;  // processor -> index in domains
    std::map<std::size_t, std::size_t> core;    // processor -> its core; empty when not known

    explicit Topology(const Processors& mask) {
        for (const auto& d : lindblad::hw::llc_domains()) {
            Processors here;
            for (const std::size_t p : d)
                if (mask.contains(p)) here.insert(p);
            if (here.empty()) continue;
            for (const std::size_t p : here) domain[p] = domains.size();
            domains.push_back(std::move(here));
        }
        const auto& cores = lindblad::hw::core_processors();
        for (std::size_t c = 0; c < cores.size(); ++c)
            for (const std::size_t p : cores[c])
                if (mask.contains(p)) core[p] = c;
    }

    bool cores_known() const { return !core.empty(); }
    std::size_t cores_of(const Processors& p) const {
        std::set<std::size_t> out;
        for (const std::size_t x : p) out.insert(core.at(x));
        return out.size();
    }
    // The processors of p's core, itself included.
    std::size_t width_at(std::size_t p) const {
        return static_cast<std::size_t>(std::count_if(
            core.begin(), core.end(), [&](const auto& c) { return c.second == core.at(p); }));
    }
    // Whether `p` is one of the domains, whole.
    bool is_domain(const Processors& p) const {
        return std::find(domains.begin(), domains.end(), p) != domains.end();
    }
};

// Why teams cannot be placed here; empty when they can. Asked of the operating
// system, of OpenMP and of hw::, never of the placement under test.
inline std::string no_placement_here() {
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
    if (omp_get_proc_bind() != omp_proc_bind_false) return "the caller binds OpenMP's threads";
    if (Topology(kStartingMask).domains.size() < 2) return "fewer than two L3 domains to run on";
    unsigned long long ran = 0;
    std::ifstream("/proc/thread-self/schedstat") >> ran;
    if (ran == 0) return "the kernel does not say how long a thread waited";
    return "";
#else
    return "no thread placement on this platform";
#endif
}

// =============================================================================
// Threads
// =============================================================================

// The mask of each thread of a placed region of `threads`, as the library
// opens one; shorter when the runtime gave fewer.
inline std::vector<Processors> placed_team(lindblad::detail::TeamLayout layout, int threads) {
    std::vector<Processors> at(static_cast<std::size_t>(threads));
    int got = 1;
    const lindblad::detail::RegionPlacement region = lindblad::detail::region_placement(layout);
#pragma omp parallel num_threads(threads)
    {
        lindblad::detail::enter_region(region);
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
        if (t == 0) got = omp_get_num_threads();
#endif
        at[static_cast<std::size_t>(t)] = my_processors();
    }
    at.resize(static_cast<std::size_t>(got));
    return at;
}

// The mask of each thread of a region of the caller's own, which the library
// has no part in.
inline std::vector<Processors> callers_team(int threads) {
    std::vector<Processors> at(static_cast<std::size_t>(threads));
    int got = 1;
#pragma omp parallel num_threads(threads)
    {
        int t = 0;
#ifdef _OPENMP
        t = omp_get_thread_num();
        if (t == 0) got = omp_get_num_threads();
#endif
        at[static_cast<std::size_t>(t)] = my_processors();
    }
    at.resize(static_cast<std::size_t>(got));
    return at;
}

// Puts the calling thread on `mask`; false where that is not possible.
inline bool run_on(const Processors& mask) {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const std::size_t p : mask) CPU_SET(p, &set);
    return ::sched_setaffinity(0, sizeof set, &set) == 0;
#else
    (void)mask;
    return false;
#endif
}

// Runs `body` on a thread of its own, which starts on the starting mask with
// workers on that mask that hold no binding. An ASSERT_ in it ends it alone.
//
// The thread opens a region first. LLVM's OpenMP runtime puts a thread on the
// whole mask of the process when it first uses OpenMP, which would undo a
// narrower one the body asks for, and it hands the workers of a thread that
// ended to the next one, on whatever mask they were left.
inline void on_a_new_thread(const std::function<void()>& body) {
    std::thread([&] {
#pragma omp parallel num_threads(static_cast<int>(kStartingMask.size()) + 2)
        {
            lindblad::detail::enter_region({});
            (void)run_on(kStartingMask);
        }
        body();
    }).join();
}

// How many workers of a team (thread 0 is the caller) are narrower than `mask`.
inline int narrowed(const std::vector<Processors>& team, const Processors& mask = kStartingMask) {
    return static_cast<int>(
        std::count_if(team.begin() + 1, team.end(), [&](const auto& m) { return m != mask; }));
}

// Whether a next region would be asked to look for blocked threads. Nothing
// runs, so no thread is found blocked however busy the machine is.
inline bool asked_to_look() {
    return lindblad::detail::region_placement(lindblad::detail::TeamLayout::Packed).look;
}

// =============================================================================
// PlacementStatus by name
// =============================================================================
inline std::string name_of(lindblad::PlacementStatus s) {
    using P = lindblad::PlacementStatus;
    switch (s) {
        case P::Placed: return "Placed";
        case P::GaveWay: return "GaveWay";
        case P::Off: return "Off";
        case P::GrainRule: return "GrainRule";
        case P::PinnedCosts: return "PinnedCosts";
        case P::CallerBinding: return "CallerBinding";
        case P::OneDomain: return "OneDomain";
        case P::InsideParallelRegion: return "InsideParallelRegion";
        case P::Unavailable: return "Unavailable";
        case P::Unsupported: return "Unsupported";
    }
    return "?";
}

}  // namespace v11321
