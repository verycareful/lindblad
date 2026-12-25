// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - the L3 domain a calling thread starts on, by made-up ratings and
// cache sizes: a machine has one set of its own, on which most of the rule
// never shows. On the machine's own: test_v11321_give_way.cpp.
//
// placement.cpp is compiled into this file with the namespaces it is in and
// asks renamed: the library's own copy is linked into the same program. No
// header of the library may come before the renaming, nor any test helper that
// includes one.

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__) && defined(_OPENMP)
#include <omp.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#define hw v11321_rated_hw
#define detail v11321_rated
#include "../src/placement.cpp"
#undef hw
#undef detail

namespace lindblad {
namespace hw {
// The library's own, declared again under their name.
const std::vector<std::vector<std::size_t>>& llc_domains();
const std::vector<std::vector<std::size_t>>& core_processors();
}  // namespace hw

namespace {
std::vector<std::size_t> made_up_ratings, made_up_bytes;
}

namespace v11321_rated_hw {
const std::vector<std::vector<std::size_t>>& llc_domains() { return hw::llc_domains(); }
const std::vector<std::vector<std::size_t>>& core_processors() { return hw::core_processors(); }
const std::vector<std::size_t>& processor_ratings() { return made_up_ratings; }
const std::vector<std::size_t>& llc_domain_bytes() { return made_up_bytes; }
}  // namespace v11321_rated_hw

namespace v11321_rated {
std::optional<double> worker_spin_seconds() { return std::nullopt; }
}  // namespace v11321_rated
}  // namespace lindblad

using namespace lindblad;

namespace {

using Processors = std::set<std::size_t>;

Processors my_processors() {
    Processors out;
    cpu_set_t mask;
    if (::sched_getaffinity(0, sizeof mask, &mask) == 0)
        for (std::size_t p = 0; p < CPU_SETSIZE; ++p)
            if (CPU_ISSET(p, &mask)) out.insert(p);
    return out;
}
const Processors kStartingMask = my_processors();

bool run_on(const Processors& mask) {
    cpu_set_t set;
    CPU_ZERO(&set);
    for (const std::size_t p : mask) CPU_SET(p, &set);
    return ::sched_setaffinity(0, sizeof set, &set) == 0;
}

// The domains of the starting mask, each cut to as many cores as the smallest
// has, one processor of each, so that nothing but the ratings and sizes made up
// tells them apart.
std::vector<Processors> like_domains() {
    std::vector<Processors> out;
    for (const auto& domain : hw::llc_domains()) {
        Processors here;
        for (const auto& core : hw::core_processors()) {
            const auto p = std::find_if(core.begin(), core.end(), [&](std::size_t c) {
                return kStartingMask.contains(c) &&
                       std::find(domain.begin(), domain.end(), c) != domain.end();
            });
            if (p != core.end()) here.insert(*p);
        }
        if (!here.empty()) out.push_back(here);
    }
    std::size_t fewest = kStartingMask.size();
    for (const Processors& d : out) fewest = std::min(fewest, d.size());
    for (Processors& d : out)
        while (d.size() > fewest) d.erase(std::prev(d.end()));
    return out;
}

// Which of `domains` a thread running in `own` starts on, under a mask of them
// all; -1 when no thread stayed where it was put.
int started_on(const std::vector<Processors>& domains, std::size_t own) {
    Processors mask;
    for (const Processors& d : domains) mask.insert(d.begin(), d.end());
    int got = -1;
    for (int i = 0; i < 1000 && got < 0; ++i)
        std::thread([&] {
#pragma omp parallel num_threads(2)
            {
            }
            // The library keeps the layouts of the last mask it saw.
            if (!run_on(domains[0])) return;
            { const v11321_rated::PlacementContext forget(true); }
            const auto here = [&] {
                return domains[own].contains(static_cast<std::size_t>(::sched_getcpu()));
            };
            if (!run_on(domains[own]) || !run_on(mask) || !here()) return;
            v11321_rated::ScopedPlacement placement(ThreadPlacement::Auto);
            if (!placement.placed() || !here()) return;
            v11321_rated::t_placement->hold();
            const auto region = v11321_rated::region_placement(v11321_rated::TeamLayout::Packed);
            Processors bound;
#pragma omp parallel num_threads(1)
            {
                v11321_rated::enter_region(region);
                bound = my_processors();
            }
            for (std::size_t d = 0; d < domains.size(); ++d)
                if (domains[d].contains(*bound.begin())) got = static_cast<int>(d);
        }).join();
    return got;
}

}  // namespace

class V11321RatedDomains : public ::testing::Test {
protected:
    void SetUp() override {
        if (omp_get_proc_bind() != omp_proc_bind_false)
            GTEST_SKIP() << "the caller binds OpenMP's threads";
        domains_ = like_domains();
        if (domains_.size() < 2) GTEST_SKIP() << "fewer than two L3 domains with known cores";
        unsigned long long ran = 0;
        std::ifstream("/proc/thread-self/schedstat") >> ran;
        if (ran == 0) GTEST_SKIP() << "the kernel does not say how long a thread waited";
        made_up_bytes.assign(hw::llc_domains().size(), std::size_t{1} << 25);
    }
    void TearDown() override {
        made_up_ratings.clear();
        made_up_bytes.clear();
    }
    // Every processor of a domain rated alike; 0 for a domain not listed.
    static void rate(const std::vector<Processors>& domains, const std::vector<std::size_t>& by) {
        made_up_ratings.assign(*kStartingMask.rbegin() + 1, 0);
        for (std::size_t d = 0; d < by.size(); ++d)
            for (const std::size_t p : domains[d]) made_up_ratings[p] = by[d];
    }
    std::vector<Processors> domains_;
};

TEST_F(V11321RatedDomains, TheFastestDomainIsTheStart) {
    for (std::size_t fast = 0; fast < 2; ++fast)
        for (std::size_t own = 0; own < 2; ++own) {
            SCOPED_TRACE("fast " + std::to_string(fast) + ", own " + std::to_string(own));
            rate(domains_, fast == 0 ? std::vector<std::size_t>{200, 100}
                                     : std::vector<std::size_t>{100, 200});
            EXPECT_EQ(started_on(domains_, own), static_cast<int>(fast));
        }
}

TEST_F(V11321RatedDomains, ADomainIsRatedByTheMeanOfItsProcessors) {
    if (domains_[0].size() < 2) GTEST_SKIP() << "domains of one core";
    // The first domain has the one fastest processor and the lower mean.
    rate(domains_, {50, 150});
    made_up_ratings[*domains_[0].begin()] = 200;
    EXPECT_EQ(started_on(domains_, 0), 1);
}

TEST_F(V11321RatedDomains, BetweenEqualsAThreadStartsWhereItRuns) {
    for (std::size_t own = 0; own < 2; ++own) {
        SCOPED_TRACE("own " + std::to_string(own));
        rate(domains_, {150, 150});
        EXPECT_EQ(started_on(domains_, own), static_cast<int>(own));
        made_up_ratings.clear();  // a machine that publishes none
        EXPECT_EQ(started_on(domains_, own), static_cast<int>(own));
    }
}

TEST_F(V11321RatedDomains, DomainsThatAreNotAlikeStartOnTheFirst) {
    rate(domains_, {100, 200});
    {
        SCOPED_TRACE("L3s of two sizes");
        const std::vector<std::size_t> alike = made_up_bytes;
        made_up_bytes.back() *= 3;
        // The last listed domain may not be the second the mask offers.
        if (hw::llc_domains().size() == 2) {
            EXPECT_EQ(started_on(domains_, 1), 0);
        }
        made_up_bytes = alike;
        made_up_bytes.pop_back();  // one whose size is not known
        EXPECT_EQ(started_on(domains_, 1), 0);
        made_up_bytes = alike;
        EXPECT_EQ(started_on(domains_, 1), 1);
    }
    if (domains_[1].size() < 2) return;
    SCOPED_TRACE("a processor fewer");
    std::vector<Processors> fewer = domains_;
    fewer[1].erase(fewer[1].begin());
    EXPECT_EQ(started_on(fewer, 1), 0);
}

#else
TEST(V11321RatedDomains, NeedsLinuxAndOpenMP) {
    GTEST_SKIP() << "threads are placed on Linux, with OpenMP, only";
}
#endif
