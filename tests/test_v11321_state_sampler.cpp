// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - the two-level sampler (StateSampler), and the memory a
// Statevector is built in.
//
// The sampler is compared with a search of the running sum of every amplitude.
// The amplitudes are small integers, so both sums are exact and the two agree
// on every uniform, the ones on a boundary between outcomes included.

#include <gtest/gtest.h>

#include "lindblad/detail/sv_sampler.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

using namespace lindblad;
using detail::ScopedParallelGrain;
using detail::ScopedThreadCap;
using detail::StateSampler;
using v11321::teams;

namespace {

constexpr const char* kContext = "V11321StateSampler";

// =============================================================================
// Weights - integer amplitudes, and the outcome a uniform stands for
// =============================================================================
struct Weights {
    std::vector<double> re, im;
    std::vector<double> running;  // running[i] = the weight of outcomes 0 to i

    std::size_t dim() const { return re.size(); }
    double total() const { return running.back(); }
    double weight(std::size_t i) const { return re[i] * re[i] + im[i] * im[i]; }

    // The first outcome whose running sum is above u times the total. There is
    // one for every u below 1: the largest is 2^-53 short of it, which takes at
    // least half a unit in the last place off the total.
    std::size_t outcome(double u) const {
        const double target = u * total();
        const auto at = std::upper_bound(running.begin(), running.end(), target);
        return static_cast<std::size_t>(at - running.begin());
    }
};

// Stretches of weight zero run through the state and close it, longer than the
// widest block where the state is.
Weights integer_weights(int n, std::mt19937_64& rng) {
    std::uniform_int_distribution<int> part(-3, 3);
    Weights w;
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t stretch = std::max<std::size_t>(dim / 6, 1);
    double sum = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const bool empty = n > 1 && (i / stretch) % 2 == 1;
        w.re.push_back(empty ? 0.0 : part(rng));
        w.im.push_back(empty ? 0.0 : part(rng));
        if (i == 0) w.re[0] = 2.0;
        sum += w.weight(i);
        w.running.push_back(sum);
    }
    return w;
}

// 0, the largest uniform, either side of outcome boundaries (the edges of
// blocks among them), and random ones.
std::vector<double> uniforms(const Weights& w, std::mt19937_64& rng) {
    const double largest = std::nextafter(1.0, 0.0);
    std::vector<double> out{0.0, largest};
    const auto around = [&](std::size_t i) {
        const double u = w.running[i] / w.total();
        for (const double v : {std::nextafter(u, 0.0), u, std::nextafter(u, 2.0)})
            out.push_back(std::min(v, largest));
    };
    const std::size_t step = std::max<std::size_t>(w.dim() / 64, 1);
    for (std::size_t edge = step; edge <= w.dim(); edge += step) around(edge - 1);
    std::uniform_int_distribution<std::size_t> any(0, w.dim() - 1);
    for (int k = 0; k < 64; ++k) around(any(rng));
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int k = 0; k < 2000; ++k) out.push_back(uniform(rng));
    return out;
}

// Draw counts that give blocks from one amplitude to the widest.
std::vector<std::size_t> shot_counts(std::size_t dim) {
    std::vector<std::size_t> out{0, 1, 3, 100};
    for (std::size_t block = 1; block <= std::min(dim, 2 * StateSampler::kMaxBlock); block *= 2)
        out.push_back(dim / block);
    out.push_back(4 * dim);
    return out;
}

// =============================================================================
// States
// =============================================================================

// Widths whose arrays lie either side of 128 KiB, from which freed arrays are
// kept for the next state.
std::vector<int> widths_about_the_pool() {
    constexpr std::size_t kPooledBytes = std::size_t{128} << 10;
    const int first = std::countr_zero(kPooledBytes / sizeof(double));
    return {1, first - 1, first, first + 1, first + 2};
}

void fill(Statevector& s, double value) {
    std::fill(s.real_parts, s.real_parts + s.dim, value);
    std::fill(s.imag_parts, s.imag_parts + s.dim, -value);
}

// |k⟩ with every other bit of both arrays clear.
bool is_basis_state(const Statevector& s, std::size_t k = 0) {
    std::vector<double> want(s.dim, 0.0);
    if (std::memcmp(s.imag_parts, want.data(), s.dim * sizeof(double)) != 0) return false;
    want[k] = 1.0;
    return std::memcmp(s.real_parts, want.data(), s.dim * sizeof(double)) == 0;
}

bool holds(const Statevector& s, double value) {
    return std::all_of(s.real_parts, s.real_parts + s.dim, [value](double v) { return v == value; }) &&
           std::all_of(s.imag_parts, s.imag_parts + s.dim, [value](double v) { return v == -value; });
}

bool aligned(const double* p, std::size_t alignment) {
    return std::bit_cast<std::uintptr_t>(p) % alignment == 0;
}

}  // namespace

// =============================================================================
// Draws
// =============================================================================

TEST(V11321StateSampler, ADrawIsASearchOfTheRunningSum) {
    std::mt19937_64 rng(0xA5);
    for (const int n : {1, 2, 5, 10, 13}) {
        const Weights w = integer_weights(n, rng);
        const std::vector<double> u = uniforms(w, rng);
        for (const std::size_t shots : shot_counts(w.dim())) {
            SCOPED_TRACE(testing::Message() << n << " qubits, a table for " << shots << " draws");
            const StateSampler sampler(w.re.data(), w.im.data(), w.dim(), shots);
            ASSERT_EQ(sampler.total(), w.total());
            ASSERT_EQ(sampler.dim(), w.dim());
            for (const double v : u) {
                const std::size_t got = sampler.draw(v);
                ASSERT_EQ(got, w.outcome(v)) << "u = " << v;
                ASSERT_GT(w.weight(got), 0.0) << "u = " << v;
            }
        }
    }
}

TEST(V11321StateSampler, DrawingTogetherIsDrawingOneByOneOnEveryTeam) {
    std::mt19937_64 rng(0xA6);
    const Weights w = integer_weights(12, rng);
    const std::vector<double> u = uniforms(w, rng);
    const ScopedParallelGrain grain(1);
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        for (const std::size_t shots : {std::size_t{1}, std::size_t{200}, w.dim()}) {
            SCOPED_TRACE(testing::Message() << team << " threads, a table for " << shots << " draws");
            const StateSampler sampler(w.re.data(), w.im.data(), w.dim(), shots);
            std::vector<std::size_t> got(u.size());
            sampler.draw_all(u.data(), got.data(), u.size());
            for (std::size_t i = 0; i < u.size(); ++i) ASSERT_EQ(got[i], w.outcome(u[i])) << i;
        }
    }
}

// Weights that round: the block sums, and so every draw, still have the same
// bits on every team.
TEST(V11321StateSampler, ATableHasTheSameBitsOnEveryTeam) {
    std::mt19937_64 rng(0xA7);
    std::normal_distribution<double> part;
    Weights w;
    for (std::size_t i = 0; i < (std::size_t{1} << 13); ++i) {
        w.re.push_back(part(rng));
        w.im.push_back(part(rng));
    }
    const ScopedParallelGrain grain(1);
    std::optional<double> serial;
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        const double total = StateSampler(w.re.data(), w.im.data(), w.dim(), 64).total();
        if (!serial) serial = total;
        EXPECT_EQ(std::bit_cast<std::uint64_t>(total), std::bit_cast<std::uint64_t>(*serial)) << team;
    }
}

// A block's sum and the walk through it add the same weights in different
// orders, so a target near the block's edge can lie above everything the walk
// adds up. The draw is then the last outcome of the block that can occur, not
// one of the empty ones that close it.
TEST(V11321StateSampler, ATargetAtABlocksEdgeStaysOnAnOutcomeThatCanOccur) {
    std::mt19937_64 rng(0xA8);
    std::normal_distribution<double> part;
    constexpr std::size_t kBlock = StateSampler::kMaxBlock;
    constexpr std::size_t kBlocks = 16;
    constexpr std::size_t kEmpty = 24;
    Weights w;
    std::vector<long double> edges;
    long double sum = 0.0L;
    for (std::size_t i = 0; i < kBlocks * kBlock; ++i) {
        const bool empty = i % kBlock >= kBlock - kEmpty;
        w.re.push_back(empty ? 0.0 : part(rng));
        w.im.push_back(empty ? 0.0 : part(rng));
        sum += static_cast<long double>(w.re[i]) * w.re[i] + static_cast<long double>(w.im[i]) * w.im[i];
        if (i % kBlock == kBlock - 1) edges.push_back(sum);
    }
    const StateSampler sampler(w.re.data(), w.im.data(), w.dim(), 1);
    ASSERT_EQ(StateSampler::block_for(w.dim(), 1), kBlock);
    for (const long double edge : edges) {
        double u = std::min(static_cast<double>(edge / sum), std::nextafter(1.0, 0.0));
        constexpr int kSteps = 200;
        for (int k = 0; k < kSteps; ++k) u = std::nextafter(u, 0.0);
        for (int k = 0; k < 2 * kSteps && u < 1.0; ++k, u = std::nextafter(u, 2.0))
            ASSERT_GT(w.weight(sampler.draw(u)), 0.0) << "u = " << u;
    }
}

TEST(V11321StateSampler, OnlyTheOneOutcomeOfABasisStateIsDrawn) {
    for (const std::size_t k : {std::size_t{0}, std::size_t{2049}, std::size_t{4095}}) {
        Statevector s(12);
        s.initialize_basis(k);
        for (const std::size_t shots : {std::size_t{1}, std::size_t{64}, s.dim}) {
            const StateSampler sampler(s.real_parts, s.imag_parts, s.dim, shots);
            for (const double u : {0.0, 0.5, std::nextafter(1.0, 0.0)}) EXPECT_EQ(sampler.draw(u), k);
        }
    }
}

// =============================================================================
// Tallies and sizes
// =============================================================================

TEST(V11321StateSampler, BothTalliesCountEveryDraw) {
    std::mt19937_64 rng(0xB0);
    struct Case {
        int n;
        std::size_t shots;
        bool dense;
    };
    // Counted in an array and in a map, within one chunk of draws and over
    // several with a short last one.
    const std::size_t many = 2 * detail::kSampleChunk + 5;
    const int wide = std::bit_width(detail::kDenseTallyPerShot * many);
    // 2^10 amplitudes are more than 300 draws and fewer than four times that.
    for (const Case& c : {Case{6, 300, true}, Case{10, 300, true}, Case{14, 300, false}, Case{6, many, true}, Case{wide, many, false}}) {
        SCOPED_TRACE(testing::Message() << c.n << " qubits, " << c.shots << " draws");
        const Weights w = integer_weights(c.n, rng);
        ASSERT_EQ(StateSampler::dense_tally(w.dim(), c.shots), c.dense);
        std::mt19937_64 stream(0x51);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::map<std::uint64_t, int> want;
        for (std::size_t i = 0; i < c.shots; ++i) ++want[w.outcome(uniform(stream))];

        stream.seed(0x51);
        uniform.reset();
        std::map<std::uint64_t, int> got;
        const StateSampler sampler(w.re.data(), w.im.data(), w.dim(), c.shots);
        detail::sample_outcomes(
            sampler, c.shots, [&] { return uniform(stream); },
            [&got](std::uint64_t outcome, int count) {
                EXPECT_TRUE(got.emplace(outcome, count).second) << outcome << " was reported twice";
            });
        EXPECT_EQ(got, want);
    }
}

TEST(V11321StateSampler, NoDrawsReportNothing) {
    std::mt19937_64 rng(0xB1);
    const Weights w = integer_weights(4, rng);
    const StateSampler sampler(w.re.data(), w.im.data(), w.dim(), 0);
    detail::sample_outcomes(
        sampler, 0,
        [] {
            ADD_FAILURE() << "a uniform was drawn";
            return 0.0;
        },
        [](std::uint64_t, int) { ADD_FAILURE() << "an outcome was reported"; });
}

TEST(V11321StateSampler, ABlockIsThePowerOfTwoBelowTheAmplitudesPerDraw) {
    for (int n = 0; n <= 45; ++n) {
        const std::size_t dim = std::size_t{1} << n;
        for (const std::size_t shots : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                                        std::size_t{1000}, std::size_t{4097}, dim, 3 * dim}) {
            SCOPED_TRACE(testing::Message() << dim << " amplitudes, " << shots << " draws");
            const std::size_t draws = std::max<std::size_t>(shots, 1);
            const std::size_t block = StateSampler::block_for(dim, shots);
            EXPECT_TRUE(std::has_single_bit(block));
            EXPECT_LE(block, std::min(dim, StateSampler::kMaxBlock));
            // No wider than a draw's share, and as wide as that and the limits allow.
            if (block > 1) {
                EXPECT_LE(block, dim / draws);
            }
            if (block < std::min(dim, StateSampler::kMaxBlock)) {
                EXPECT_GT(2 * block, dim / draws);
            }
        }
    }
}

TEST(V11321StateSampler, TheBytesChargedCoverEveryArray) {
    for (const int n : {1, 6, 14, 20, 40}) {
        const std::size_t dim = std::size_t{1} << n;
        for (const std::size_t shots : {std::size_t{0}, std::size_t{1}, std::size_t{100},
                                        detail::kSampleChunk, 3 * detail::kSampleChunk}) {
            const std::uint64_t table = dim / StateSampler::block_for(dim, shots) * sizeof(double);
            const std::uint64_t chunk = std::min(shots, detail::kSampleChunk);
            const std::uint64_t draws = chunk * (sizeof(double) + sizeof(std::size_t));
            const bool counted_in_an_array = shots > 0 && StateSampler::dense_tally(dim, shots);
            const std::uint64_t tally = counted_in_an_array ? dim * sizeof(int) : 0;
            EXPECT_GE(StateSampler::scratch_bytes(dim, shots), table + draws + tally)
                << n << " qubits, " << shots << " draws";
        }
    }
    // A register too wide to hold reads as needing more than any cap.
    constexpr std::size_t kWidest = std::size_t{1} << 63;
    EXPECT_EQ(StateSampler::scratch_bytes(kWidest, kWidest), std::numeric_limits<std::uint64_t>::max());
}

// =============================================================================
// The memory of a state
// =============================================================================

TEST(V11321StateSampler, AStateAfterAFreedOneReadsZero) {
    for (const int n : widths_about_the_pool()) {
        SCOPED_TRACE(n);
        for (int repeat = 0; repeat < 4; ++repeat) {
            {
                Statevector used(n);
                EXPECT_TRUE(is_basis_state(used));
                fill(used, 7.25);
            }
            Statevector next(n);
            EXPECT_TRUE(is_basis_state(next));
            fill(next, 3.5);
            next.initialize_basis(next.dim - 1);
            EXPECT_TRUE(is_basis_state(next, next.dim - 1));
        }
    }
}

TEST(V11321StateSampler, LiveStatesShareNoMemory) {
    for (const int n : widths_about_the_pool()) {
        SCOPED_TRACE(n);
        {
            std::vector<Statevector> freed;
            for (int k = 0; k < 4; ++k) freed.emplace_back(n);
        }
        std::vector<Statevector> live;
        for (int k = 0; k < 6; ++k) {
            live.emplace_back(n);
            fill(live.back(), k + 1.0);
        }
        for (int k = 0; k < 6; ++k) EXPECT_TRUE(holds(live[static_cast<std::size_t>(k)], k + 1.0)) << k;
    }
}

TEST(V11321StateSampler, FreedStatesHoldNoMoreThanTheCachesTogether) {
#if defined(__linux__) && defined(__GLIBC__)
    const std::uint64_t caches = std::uint64_t{hw::llc_bytes()} * hw::llc_instances();
    // Several of the largest arrays the pool takes, and one far too large for it.
    // What the pool held before the test is at most the caches once more.
    const std::uint64_t largest = std::bit_floor(caches);
    constexpr std::uint64_t kSlack = std::uint64_t{16} << 20;  // what else the process may touch
    if (largest <= kSlack) GTEST_SKIP() << "no L3 size, or one too small to tell apart";
    if (hw::available_memory_bytes() < 32 * largest) GTEST_SKIP() << "too little memory";
    const auto resident = [] {
        ::malloc_trim(0);  // the allocator's own leftovers are not the pool's
        std::uint64_t size = 0, pages = 0;
        std::ifstream("/proc/self/statm") >> size >> pages;
        return pages * hw::page_bytes();
    };
    for (const auto& [bytes, count] : {std::pair{largest, 4}, std::pair{4 * largest, 1}}) {
        SCOPED_TRACE(std::to_string(bytes >> 20) + " MiB an array");
        const int n = std::countr_zero(bytes / sizeof(double));
        const std::uint64_t before = resident();
        {
            std::vector<Statevector> states;
            for (int k = 0; k < count; ++k) states.emplace_back(n);
            for (Statevector& s : states) fill(s, 1.0);
            ASSERT_GT(resident(), before + 2 * caches) << "the states take more than may be kept";
        }
        EXPECT_LE(resident(), before + caches + kSlack);
    }
#else
    GTEST_SKIP() << "the memory a process holds is read on Linux with glibc only";
#endif
}

TEST(V11321StateSampler, AStateFreedOnAnotherThreadLeavesNoTrace) {
    for (const int n : widths_about_the_pool()) {
        SCOPED_TRACE(n);
        Statevector used(n);
        fill(used, 7.25);
        std::thread([taken = std::move(used)]() mutable { const Statevector last = std::move(taken); }).join();
        EXPECT_TRUE(is_basis_state(Statevector(n)));
    }
    // Several threads building and freeing one width at once.
    const int n = widths_about_the_pool()[2];
    std::vector<int> wrong(4, 0);
    std::vector<std::thread> threads;
    for (std::size_t t = 0; t < wrong.size(); ++t) {
        threads.emplace_back([&wrong, t, n] {
            for (int repeat = 0; repeat < 50; ++repeat) {
                Statevector s(n);
                if (!is_basis_state(s)) ++wrong[t];
                fill(s, static_cast<double>(t) + 1.0);
                if (!holds(s, static_cast<double>(t) + 1.0)) ++wrong[t];
            }
        });
    }
    for (std::thread& thread : threads) thread.join();
    EXPECT_EQ(wrong, std::vector<int>(wrong.size(), 0));
}

TEST(V11321StateSampler, AMovedFromStateIsEmptyAndCanBeAssigned) {
    for (const int n : widths_about_the_pool()) {
        SCOPED_TRACE(n);
        Statevector from(n);
        fill(from, 2.0);
        Statevector to = std::move(from);
        EXPECT_TRUE(holds(to, 2.0));
        EXPECT_EQ(from.n_qubits, 0);
        EXPECT_EQ(from.dim, 0u);
        EXPECT_EQ(from.real_parts, nullptr);
        EXPECT_EQ(from.imag_parts, nullptr);

        from = Statevector(n);
        EXPECT_TRUE(is_basis_state(from));
        EXPECT_TRUE(holds(to, 2.0));

        Statevector& itself = to;
        to = std::move(itself);
        EXPECT_EQ(to.n_qubits, n);
        EXPECT_TRUE(holds(to, 2.0));
    }
}

TEST(V11321StateSampler, ArraysOfAPageOrMoreBeginOnOne) {
    const std::size_t page = hw::page_bytes();
    if (page < CACHE_LINE_SIZE || !std::has_single_bit(page)) GTEST_SKIP() << "this host gives no page size";
    for (int repeat = 0; repeat < 2; ++repeat) {
        for (int n = 1; n <= 18; ++n) {
            const Statevector s(n);
            const std::size_t alignment = s.dim * sizeof(double) >= page ? page : CACHE_LINE_SIZE;
            EXPECT_TRUE(aligned(s.real_parts, alignment)) << n << " qubits";
            EXPECT_TRUE(aligned(s.imag_parts, alignment)) << n << " qubits";
        }
    }
}
