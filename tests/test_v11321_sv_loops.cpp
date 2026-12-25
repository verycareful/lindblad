// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - the loops a statevector pass is built from: for_each_run,
// for_each_share, reduce_shares, sweep_pairs, for_each_block_run, and the lane
// shuffles.
//
// The bodies record where they were called and touch no amplitude, so the
// register can be wider than any state this host could hold: 2^31 groups and
// more, where an index held in an int wraps.

#include <gtest/gtest.h>

#include "lindblad/detail/sv_groups.hpp"
#include "lindblad/detail/sv_lanes.hpp"
#include "lindblad/detail/sv_runs.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "v11321_helpers.hpp"
#include "v11321_lane_checks.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::ScopedParallelGrain;
using detail::ScopedThreadCap;
using v11321::teams;

namespace {

constexpr const char* kContext = "V11321SvLoops";

const std::vector<int>& wide_registers() {
    static const std::vector<int> widths{20, 30, 31, 32, 33, 34, 38, 45};
    return widths;
}

constexpr std::size_t bit(int q) { return std::size_t{1} << q; }

// =============================================================================
// Ranges - the stretches [begin, begin + len) a loop visited
// =============================================================================
class Ranges {
public:
    void add(std::size_t begin, std::size_t len) {
        const std::lock_guard<std::mutex> lock(mutex_);
        // A bound that wrapped can leave a loop with no end, and nothing can
        // leave a parallel region early: the process stops here instead.
        if (ranges_.size() == kMostCalls) {
            std::fputs("a loop called its body without end\n", stderr);
            std::abort();
        }
        ranges_.push_back({begin, len});
    }

    std::size_t calls() const { return ranges_.size(); }

    // Each index of [0, dim) with every bit of `mask` clear once, and no other.
    // A stretch lies in one gap of the mask, so checking that no two overlap,
    // that each is inside a gap and that they add up is checking every index.
    void expect_every_clear_index_once(std::size_t dim, std::size_t mask) {
        std::sort(ranges_.begin(), ranges_.end());
        const std::size_t gap = mask == 0 ? dim : mask & (~mask + 1);
        std::size_t next = 0;
        std::size_t visited = 0;
        for (const auto& [begin, len] : ranges_) {
            ASSERT_GT(len, 0u);
            ASSERT_GE(begin, next) << "visited twice";
            ASSERT_EQ(begin & mask, 0u) << "not the base of a group: " << begin;
            ASSERT_LE((begin & (gap - 1)) + len, gap) << "runs past its gap: " << begin;
            next = begin + len;
            visited += len;
        }
        EXPECT_LE(next, dim);
        EXPECT_EQ(visited, dim >> std::popcount(mask));
    }

private:
    // Far above the calls any loop here makes.
    static constexpr std::size_t kMostCalls = std::size_t{1} << 20;

    std::mutex mutex_;
    std::vector<std::pair<std::size_t, std::size_t>> ranges_;
};

// The indices of [0, dim) with every bit of `mask` clear, ascending.
std::vector<std::size_t> clear_indices(std::size_t dim, std::size_t mask) {
    std::vector<std::size_t> out;
    for (std::size_t i = 0; i < dim; ++i)
        if ((i & mask) == 0) out.push_back(i);
    return out;
}

std::vector<int> qubits_of(std::size_t mask) {
    std::vector<int> out;
    for (int q = 0; bit(q) <= mask; ++q)
        if ((mask & bit(q)) != 0) out.push_back(q);
    return out;
}

// m qubits, every other one, the highest the register's top.
std::vector<int> top_qubits(int n, int m) {
    std::vector<int> out;
    for (int j = 0; j < m; ++j) out.push_back(n - 1 - 2 * (m - 1 - j));
    return out;
}

std::size_t mask_of(const std::vector<int>& qubits) {
    std::size_t mask = 0;
    for (const int q : qubits) mask |= bit(q);
    return mask;
}

// =============================================================================
// Block runs
// =============================================================================

template <int M>
void expect_block_runs(int n, const std::vector<int>& qubits) {
    const detail::sv_groups_impl::BlockGates<M> gates(qubits.data());
    const std::vector<std::size_t> want = clear_indices(bit(n - detail::kLaneBits), gates.mask);
    ASSERT_EQ(want.size(), bit(n - detail::kLaneBits - M));
    // Every share of the block-groups, so every way of beginning or ending
    // inside a run.
    for (std::size_t begin = 0; begin <= want.size(); ++begin) {
        for (std::size_t end = begin; end <= want.size(); ++end) {
            std::vector<std::size_t> got;
            detail::sv_groups_impl::for_each_block_run<M>(
                begin, end, gates, [&got](std::size_t first, std::size_t len) {
                    for (std::size_t k = 0; k < len; ++k) got.push_back(first + k);
                });
            ASSERT_EQ(got, std::vector<std::size_t>(want.begin() + static_cast<std::ptrdiff_t>(begin),
                                                    want.begin() + static_cast<std::ptrdiff_t>(end)))
                << "groups " << begin << " to " << end;
        }
    }
}

// The library's Lane8.
struct Vector {
    using Lane = detail::Lane8;
    using Mask = detail::LaneMask;
    static void load(Lane& v, const double* p) { detail::lane_load(v, p); }
    static void store(double* p, const Lane& v) { detail::lane_store(p, v); }
    template <std::size_t S>
    static void deinterleave(const Lane& x, const Lane& y, Lane& c, Lane& d) {
        detail::deinterleave<S>(x, y, c, d);
    }
    template <std::size_t S>
    static void interleave(const Lane& c, const Lane& d, Lane& x, Lane& y) {
        detail::interleave<S>(c, d, x, y);
    }
    static void lanes_with(std::size_t bits, Mask& m) { detail::lanes_with(bits, m); }
    static void select(const Mask& m, const Lane& a, const Lane& b, Lane& out) {
        detail::lane_select(m, a, b, out);
    }
};

}  // namespace

// =============================================================================
// Registers wider than a state could be
// =============================================================================

TEST(V11321SvLoops, RunsVisitEveryGroupOnceAtAnyWidth) {
    for (const int n : wide_registers()) {
        for (int m = 1; m <= 3; ++m) {
            SCOPED_TRACE(testing::Message() << n << " qubits, a gate on " << m);
            const std::vector<int> qubits = top_qubits(n, m);
            Ranges seen;
            detail::for_each_run(detail::gate_work(bit(n)), qubits.data(), m,
                                 [&seen](std::size_t base, auto len) { seen.add(base, len); });
            seen.expect_every_clear_index_once(bit(n), mask_of(qubits));
        }
    }
}

TEST(V11321SvLoops, SharesVisitEveryItemOnceAtAnyWidth) {
    for (const int n : wide_registers()) {
        SCOPED_TRACE(testing::Message() << n << " qubits");
        Ranges shares;
        detail::for_each_share(bit(n), detail::flat_work(bit(n)),
                               [&shares](std::size_t b, std::size_t e) { shares.add(b, e - b); });
        shares.expect_every_clear_index_once(bit(n), 0);

        Ranges segments;
        const std::size_t counted = detail::reduce_shares(
            bit(n), detail::flat_work(bit(n)), std::size_t{0},
            [&segments](std::size_t b, std::size_t e) {
                segments.add(b, e - b);
                return e - b;
            },
            [](std::size_t a, std::size_t b) { return a + b; });
        EXPECT_EQ(counted, bit(n));
        segments.expect_every_clear_index_once(bit(n), 0);
    }
}

TEST(V11321SvLoops, PairsOfTheTopQubitAreVisitedOnceAtAnyWidth) {
    for (const int n : wide_registers()) {
        SCOPED_TRACE(testing::Message() << n << " qubits");
        const int top = n - 1;
        Ranges seen;
        detail::for_each_share(bit(n) / 2, detail::flat_work(bit(n)),
                               [&seen, top](std::size_t b, std::size_t e) {
                                   detail::sweep_pairs(b, e, top, [&seen](std::size_t base, auto len) {
                                       seen.add(base, len);
                                   });
                               });
        seen.expect_every_clear_index_once(bit(n), bit(top));
    }
}

TEST(V11321SvLoops, BlockRunsVisitEveryBlockGroupOnceAtAnyWidth) {
    for (const int n : wide_registers()) {
        SCOPED_TRACE(testing::Message() << n << " qubits");
        const std::vector<int> qubits = top_qubits(n, 2);
        const detail::sv_groups_impl::BlockGates<2> gates(qubits.data());
        const std::size_t blocks = bit(n - detail::kLaneBits);
        Ranges seen;
        detail::for_each_share(blocks / 4, detail::gate_work(bit(n)),
                               [&](std::size_t b, std::size_t e) {
                                   detail::sv_groups_impl::for_each_block_run<2>(
                                       b, e, gates,
                                       [&seen](std::size_t first, std::size_t len) { seen.add(first, len); });
                               });
        seen.expect_every_clear_index_once(blocks, mask_of(qubits) >> detail::kLaneBits);
    }
}

// The short runs of a low qubit are too many to sweep whole, so the sweep
// starts either side of pair 2^31, whose base is 2^32.
TEST(V11321SvLoops, ShortRunsPastTwoToTheThirtyOneKeepTheirBase) {
    constexpr std::size_t kMiddle = std::size_t{1} << 31;
    for (const int qubit : {0, 1, 2, 3}) {
        SCOPED_TRACE(qubit);
        std::vector<std::size_t> want;
        for (std::size_t p = kMiddle - 5; p < kMiddle + 6; ++p) {
            const std::size_t inside = p % bit(qubit);
            want.push_back((p - inside) * 2 + inside);
        }
        std::vector<std::size_t> got;
        detail::sweep_pairs(kMiddle - 5, kMiddle + 6, qubit, [&got](std::size_t base, auto len) {
            for (std::size_t k = 0; k < len; ++k) got.push_back(base + k);
        });
        EXPECT_EQ(got, want);
    }
}

// =============================================================================
// Every shape of run on every team
// =============================================================================

TEST(V11321SvLoops, RunsVisitEveryGroupOnceOnEveryTeam) {
    const ScopedParallelGrain grain(1);
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        for (const int n : {1, 2, 5, 9}) {
            for (std::size_t mask = 1; mask < bit(n); ++mask) {
                if (std::popcount(mask) > 3) continue;
                SCOPED_TRACE(testing::Message() << team << " threads, " << n << " qubits, mask " << mask);
                const std::vector<int> qubits = qubits_of(mask);
                Ranges seen;
                detail::for_each_run(detail::gate_work(bit(n)), qubits.data(),
                                     static_cast<int>(qubits.size()),
                                     [&seen](std::size_t base, auto len) { seen.add(base, len); });
                seen.expect_every_clear_index_once(bit(n), mask);
                if (HasFailure()) return;
            }
        }
    }
}

TEST(V11321SvLoops, SharesGoOneToAThread) {
    const ScopedParallelGrain grain(1);
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        // Either side of a whole number of cache lines, where a share is cut
        // on lines or on single items.
        for (const std::size_t count : {std::size_t{1}, std::size_t{7}, std::size_t{8}, std::size_t{24},
                                        std::size_t{1023}, std::size_t{4096}}) {
            SCOPED_TRACE(testing::Message() << team << " threads, " << count << " items");
            Ranges shares;
            detail::for_each_share(count, detail::flat_work(2 * count),
                                   [&shares](std::size_t b, std::size_t e) { shares.add(b, e - b); });
            shares.expect_every_clear_index_once(count, 0);
            const std::size_t units = count % detail::kRunAlign == 0 ? count / detail::kRunAlign : count;
            EXPECT_EQ(shares.calls(), std::min(static_cast<std::size_t>(team), units));
        }
    }
}

// Runs of 1, 2 and longer; ranges of whole runs, ranges that begin or end
// inside one, and the whole state.
TEST(V11321SvLoops, PairsOfAnyRangeAreVisitedInOrder) {
    constexpr int kQubits = 6;
    for (int qubit = 0; qubit < kQubits; ++qubit) {
        const std::vector<std::size_t> want = clear_indices(bit(kQubits), bit(qubit));
        for (std::size_t begin = 0; begin <= want.size(); ++begin) {
            for (std::size_t end = begin; end <= want.size(); ++end) {
                std::vector<std::size_t> got;
                detail::sweep_pairs(begin, end, qubit, [&got](std::size_t base, auto len) {
                    for (std::size_t k = 0; k < len; ++k) got.push_back(base + k);
                });
                ASSERT_EQ(got,
                          std::vector<std::size_t>(want.begin() + static_cast<std::ptrdiff_t>(begin),
                                                   want.begin() + static_cast<std::ptrdiff_t>(end)))
                    << "qubit " << qubit << ", pairs " << begin << " to " << end;
            }
        }
    }
}

TEST(V11321SvLoops, BlockRunsOfAnyRangeAreVisitedInOrder) {
    constexpr int kQubits = 9;
    for (int a = detail::kLaneBits; a < kQubits; ++a) {
        SCOPED_TRACE(a);
        expect_block_runs<1>(kQubits, {a});
        for (int b = detail::kLaneBits; b < kQubits; ++b) {
            if (a == b) continue;
            SCOPED_TRACE(b);
            expect_block_runs<2>(kQubits, {a, b});
        }
    }
}

// =============================================================================
// Sums
// =============================================================================

// Magnitudes 80 binary orders apart and of both signs, so a sum taken in
// another order has other bits.
TEST(V11321SvLoops, ASumHasTheSerialBitsOnEveryTeam) {
    std::mt19937_64 rng(0x4A1);
    std::uniform_real_distribution<double> mantissa(-1.0, 1.0);
    std::uniform_int_distribution<int> exponent(-40, 40);
    const std::size_t most = (detail::kReduceSegments + 3) * detail::kSegmentMinUnits * detail::kRunAlign;
    std::vector<double> values(most);
    for (double& v : values) v = std::ldexp(mantissa(rng), exponent(rng));

    const auto body = [&values](std::size_t b, std::size_t e) {
        double sum = 0.0;
        for (std::size_t i = b; i < e; ++i) sum += values[i];
        return sum;
    };
    const auto add = [](double a, double b) { return a + b; };
    const auto bits = [](double v) { return std::bit_cast<std::uint64_t>(v); };

    const ScopedParallelGrain grain(1);
    bool order_matters = false;
    for (const std::size_t count : {std::size_t{1}, std::size_t{9}, std::size_t{128}, std::size_t{1001},
                                    std::size_t{4096}, most}) {
        SCOPED_TRACE(count);
        const double serial = detail::fold_segments(count, 0.0, body, add);

        std::vector<double> partials;
        detail::fold_segments(count, 0.0, body, [&partials](double, double part) {
            partials.push_back(part);
            return 0.0;
        });
        EXPECT_EQ(partials.size(),
                  detail::reduce_segments(count % detail::kRunAlign == 0 ? count / detail::kRunAlign : count));
        volatile double backwards = 0.0;
        for (std::size_t k = partials.size(); k-- > 0;) backwards = backwards + partials[k];
        order_matters = order_matters || bits(backwards) != bits(serial);

        for (const int team : teams()) {
            SCOPED_TRACE(testing::Message() << team << " threads");
            const ScopedThreadCap cap(team, kContext);
            for (int repeat = 0; repeat < 5; ++repeat) {
                EXPECT_EQ(bits(detail::reduce_shares(count, detail::flat_work(2 * count), 0.0, body, add)),
                          bits(serial));
                EXPECT_EQ(bits(detail::reduce_shares_team(count, {team, detail::TeamLayout::Unplaced}, 0.0,
                                                          body, add)),
                          bits(serial));
            }
        }
    }
    EXPECT_TRUE(order_matters) << "these values add up the same in any order, so nothing was shown";
}

TEST(V11321SvLoops, NothingToSumIsTheStartValue) {
    const auto body = [](std::size_t, std::size_t) -> double {
        ADD_FAILURE() << "called for no items";
        return 1.0;
    };
    const auto add = [](double a, double b) { return a + b; };
    EXPECT_EQ(detail::reduce_shares(0, detail::flat_work(0), 2.5, body, add), 2.5);
    EXPECT_EQ(detail::fold_segments(0, 2.5, body, add), 2.5);
}

// =============================================================================
// Lanes
// =============================================================================

TEST(V11321SvLoops, LanesSortByALaneBitAndBack) {
    ASSERT_EQ(detail::kLanes, v11321::kLaneCount);
    v11321::expect_lanes_sorted_and_put_back<Vector, 1>();
    v11321::expect_lanes_sorted_and_put_back<Vector, 2>();
    v11321::expect_lanes_sorted_and_put_back<Vector, 4>();
}

TEST(V11321SvLoops, LaneArithmeticActsLaneByLane) {
    v11321::expect_arithmetic_lane_by_lane<Vector>();
}

TEST(V11321SvLoops, LanesAreSelectedBitForBit) {
    v11321::expect_lanes_selected_bit_for_bit<Vector>();
}
