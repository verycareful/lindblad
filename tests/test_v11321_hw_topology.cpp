// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - what hw:: says about the machine.
//
// Nothing here names a figure of one machine. A query is held to what the
// operating system says by another road (sysconf, the core and package numbers
// in sysfs, the affinity mask), and to the relations its documentation gives.
// Where the operating system says nothing, the case is skipped by name.

#include <gtest/gtest.h>

#include "lindblad/detail/hw_reach.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif

using namespace lindblad;

namespace {

using Groups = std::vector<std::vector<std::size_t>>;

std::size_t processors_in(const Groups& groups) {
    std::size_t n = 0;
    for (const auto& g : groups) n += g.size();
    return n;
}

// Sorted lists, ordered by their lowest processor, none empty and no processor
// in two of them.
void expect_a_partition(const Groups& groups) {
    std::set<std::size_t> seen;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        ASSERT_FALSE(groups[g].empty()) << "group " << g;
        EXPECT_TRUE(std::is_sorted(groups[g].begin(), groups[g].end())) << "group " << g;
        if (g > 0) {
            EXPECT_LT(groups[g - 1].front(), groups[g].front());
        }
        for (const std::size_t p : groups[g])
            EXPECT_TRUE(seen.insert(p).second) << "processor " << p << " is in two groups";
    }
}

std::size_t largest(const Groups& groups) {
    std::size_t n = 0;
    for (const auto& g : groups) n = std::max(n, g.size());
    return n;
}

#if defined(__linux__)
std::size_t online_processors() {
    const long n = ::sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<std::size_t>(n) : 0;
}

// The processors the calling thread may run on.
std::vector<std::size_t> own_mask() {
    cpu_set_t set;
    std::vector<std::size_t> out;
    if (::sched_getaffinity(0, sizeof set, &set) != 0) return out;
    for (std::size_t p = 0; p < static_cast<std::size_t>(CPU_SETSIZE); ++p)
        if (CPU_ISSET(p, &set)) out.push_back(p);
    return out;
}

// The part of each domain the calling thread may run on, the largest first.
Groups reachable_domains() {
    const std::vector<std::size_t> mask = own_mask();
    Groups out;
    for (const auto& domain : hw::llc_domains()) {
        std::vector<std::size_t> part;
        std::set_intersection(domain.begin(), domain.end(), mask.begin(), mask.end(),
                              std::back_inserter(part));
        if (!part.empty()) out.push_back(std::move(part));
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const auto& a, const auto& b) { return a.size() > b.size(); });
    return out;
}

// The runtime spreads a bound team over its places, whatever the caller's mask.
bool bound_by_the_environment() {
#ifdef _OPENMP
    return omp_get_proc_bind() != omp_proc_bind_false;
#else
    return false;
#endif
}

// What a team started under a mask of `processors` may use.
void expect_the_team_held_to(const std::vector<std::size_t>& processors, std::size_t per_llc) {
    const v11321::ScopedAffinity held(processors);
    if (!held.ok()) GTEST_SKIP() << "the affinity mask cannot be set";
    EXPECT_EQ(hw::threads_per_llc(), per_llc);
    std::vector<bool> allowed;
    ASSERT_TRUE(detail::team_processors(allowed));
    std::vector<std::size_t> named;
    for (std::size_t p = 0; p < allowed.size(); ++p)
        if (allowed[p]) named.push_back(p);
    EXPECT_EQ(named, processors);
}
#endif

}  // namespace

// =============================================================================
// Every query
// =============================================================================

TEST(V11321HwTopology, AQueryAnswersTheSameTwiceAndOnAnyThread) {
    struct Reading {
        std::size_t llc_bytes = hw::llc_bytes();
        std::size_t llc_instances = hw::llc_instances();
        Groups llc_domains = hw::llc_domains();
        std::vector<std::size_t> llc_domain_bytes = hw::llc_domain_bytes();
        std::vector<std::size_t> processor_ratings = hw::processor_ratings();
        Groups core_processors = hw::core_processors();
        std::size_t physical_cores = hw::physical_cores();
        std::size_t smt_width = hw::smt_width();
        std::size_t threads_per_llc = hw::threads_per_llc();
        std::size_t available_threads = hw::available_threads();
        std::size_t page_bytes = hw::page_bytes();
        bool operator==(const Reading&) const = default;
    };
    const Reading first;
    EXPECT_TRUE(Reading{} == first);
    bool same = false;
    std::thread([&] { same = Reading{} == first; }).join();
    EXPECT_TRUE(same) << "another thread reads another machine";
}

// =============================================================================
// Caches and cores
// =============================================================================

TEST(V11321HwTopology, TheDomainsPartitionTheProcessors) {
    const Groups& domains = hw::llc_domains();
    if (domains.empty()) GTEST_SKIP() << "the L3 domains are not known here";
    expect_a_partition(domains);
    EXPECT_EQ(hw::llc_instances(), domains.size());
#if defined(__linux__)
    EXPECT_EQ(processors_in(domains), online_processors());
#endif
}

TEST(V11321HwTopology, TheCoresPartitionTheProcessors) {
    const Groups& cores = hw::core_processors();
    if (cores.empty()) GTEST_SKIP() << "which processors share a core is not known here";
    expect_a_partition(cores);
    EXPECT_EQ(hw::physical_cores(), cores.size());
#if defined(__linux__)
    EXPECT_EQ(processors_in(cores), online_processors());
#endif
    // Two threads of one core share every cache.
    for (const auto& core : cores)
        for (const auto& domain : hw::llc_domains())
            EXPECT_EQ(std::binary_search(domain.begin(), domain.end(), core.front()),
                      std::binary_search(domain.begin(), domain.end(), core.back()))
                << "the core of processor " << core.front() << " lies in two domains";
}

TEST(V11321HwTopology, ACoreIsCountedOnceHoweverManyThreadsItRuns) {
    const std::size_t cores = hw::physical_cores();
    if (cores == 0) GTEST_SKIP() << "the core count is not known here";
#if defined(__linux__)
    // The kernel also numbers the cores of each package, which hw does not read.
    std::set<std::pair<long, long>> numbered;
    std::size_t widest = 0;
    for (const auto& core : hw::core_processors()) {
        widest = std::max(widest, core.size());
        for (const std::size_t p : core) {
            const std::string dir =
                "/sys/devices/system/cpu/cpu" + std::to_string(p) + "/topology/";
            long package = 0, id = 0;
            if (!(std::ifstream(dir + "physical_package_id") >> package) ||
                !(std::ifstream(dir + "core_id") >> id))
                GTEST_SKIP() << "the kernel numbers no cores here";
            numbered.emplace(package, id);
        }
    }
    EXPECT_EQ(cores, numbered.size());
    if (hw::smt_width() != 0) {
        EXPECT_EQ(hw::smt_width(), widest);
        EXPECT_EQ(cores * hw::smt_width(), online_processors());
    }
#else
    GTEST_SKIP() << "nothing here counts the cores by another road";
#endif
}

TEST(V11321HwTopology, EachDomainHasItsSizeOrNoneHas) {
    const std::vector<std::size_t>& sizes = hw::llc_domain_bytes();
    if (sizes.empty()) GTEST_SKIP() << "the size of each L3 is not known here";
    const Groups& domains = hw::llc_domains();
    ASSERT_EQ(sizes.size(), domains.size());
    for (std::size_t d = 0; d < sizes.size(); ++d) {
        EXPECT_GT(sizes[d], 0u) << "domain " << d;
        // llc_bytes() is processor 0's cache.
        if (hw::llc_bytes() != 0 && domains[d].front() == 0) {
            EXPECT_EQ(sizes[d], hw::llc_bytes());
        }
    }
}

TEST(V11321HwTopology, EachProcessorHasItsRatingOrNoneHas) {
    const std::vector<std::size_t>& ratings = hw::processor_ratings();
    if (ratings.empty()) GTEST_SKIP() << "processors are not rated here";
    std::set<std::size_t> listed;
    for (const auto& domain : hw::llc_domains()) listed.insert(domain.begin(), domain.end());
    ASSERT_FALSE(listed.empty());
    EXPECT_EQ(ratings.size(), *listed.rbegin() + 1);
    for (std::size_t p = 0; p < ratings.size(); ++p)
        EXPECT_EQ(ratings[p] > 0, listed.count(p) == 1) << "processor " << p;
}

TEST(V11321HwTopology, APageIsAPowerOfTwo) {
    const std::size_t page = hw::page_bytes();
    if (page == 0) GTEST_SKIP() << "the page size is not known here";
    EXPECT_TRUE(std::has_single_bit(page)) << page;
#if defined(__linux__)
    EXPECT_EQ(page, static_cast<std::size_t>(::getpagesize()));
#endif
}

// =============================================================================
// What a team may use
// =============================================================================

TEST(V11321HwTopology, OneDomainOffersNoMoreThanItsProcessors) {
    if (hw::llc_domains().empty()) {
        EXPECT_EQ(hw::threads_per_llc(), 0u);
        GTEST_SKIP() << "the L3 domains are not known here";
    }
    EXPECT_GE(hw::threads_per_llc(), 1u);
    EXPECT_LE(hw::threads_per_llc(), largest(hw::llc_domains()));
#if defined(__linux__)
    if (!bound_by_the_environment()) {
        EXPECT_EQ(hw::threads_per_llc(), largest(reachable_domains()));
    }
#endif
}

TEST(V11321HwTopology, AMaskOfHalfADomainOffersThatHalf) {
#if defined(__linux__)
    if (bound_by_the_environment()) GTEST_SKIP() << "OpenMP binding is in force";
    const Groups reachable = reachable_domains();
    if (reachable.empty() || reachable.front().size() < 2)
        GTEST_SKIP() << "no L3 domain offers two processors";
    std::vector<std::size_t> half = reachable.front();
    half.resize(half.size() / 2);
    const std::size_t before = hw::threads_per_llc();
    expect_the_team_held_to(half, half.size());
    EXPECT_EQ(hw::threads_per_llc(), before) << "read once and kept";
#else
    GTEST_SKIP() << "a thread's processors are read on Linux only";
#endif
}

TEST(V11321HwTopology, AMaskOverTwoDomainsOffersTheLargerPart) {
#if defined(__linux__)
    if (bound_by_the_environment()) GTEST_SKIP() << "OpenMP binding is in force";
    const Groups reachable = reachable_domains();
    if (reachable.size() < 2 || reachable.front().size() < 2)
        GTEST_SKIP() << "no two L3 domains, one of them offering two processors";
    std::vector<std::size_t> mask{reachable[0][0], reachable[0][1], reachable[1][0]};
    std::sort(mask.begin(), mask.end());
    expect_the_team_held_to(mask, 2);
#else
    GTEST_SKIP() << "a thread's processors are read on Linux only";
#endif
}

TEST(V11321HwTopology, TheThreadsAvailableFollowTheLimitInForce) {
#ifdef _OPENMP
    const std::size_t before = hw::available_threads();
    EXPECT_EQ(before, static_cast<std::size_t>(omp_get_max_threads()));
    // The limit is the calling thread's own: another thread keeps its first one.
    const auto on_another_thread = [] {
        std::size_t threads = 0;
        std::thread([&] { threads = hw::available_threads(); }).join();
        return threads;
    };
    const std::size_t elsewhere = on_another_thread();
    for (const int cap : {1, 2, 3}) {
        const detail::ScopedThreadCap held(cap, "V11321HwTopology");
        EXPECT_EQ(hw::available_threads(), static_cast<std::size_t>(cap));
        EXPECT_EQ(on_another_thread(), elsewhere);
    }
    EXPECT_EQ(hw::available_threads(), before);
#else
    EXPECT_EQ(hw::available_threads(), 1u);
#endif
}
