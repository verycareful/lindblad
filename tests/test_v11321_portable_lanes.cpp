// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - Lane8 as a plain array, the implementation for compilers that are
// neither GCC nor Clang.
//
// sv_lanes.hpp chooses by the compiler's own macros, so they are hidden while
// it is read, and it is read inside a namespace, so that its Lane8 and the
// library's stay two types. The headers it includes come first, at file scope.

#include <gtest/gtest.h>

#include "v11321_lane_checks.hpp"

#include <cstddef>
#include <cstring>

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wbuiltin-macro-redefined"
#endif
#pragma push_macro("__GNUC__")
#pragma push_macro("__clang__")
#undef __GNUC__
#undef __clang__
namespace portable {
#include "lindblad/detail/sv_lanes.hpp"
}
#pragma pop_macro("__clang__")
#pragma pop_macro("__GNUC__")

namespace {

namespace lanes = portable::lindblad::detail;

struct Portable {
    using Lane = lanes::Lane8;
    using Mask = lanes::LaneMask;
    static void load(Lane& v, const double* p) { lanes::lane_load(v, p); }
    static void store(double* p, const Lane& v) { lanes::lane_store(p, v); }
    template <std::size_t S>
    static void deinterleave(const Lane& x, const Lane& y, Lane& c, Lane& d) {
        lanes::deinterleave<S>(x, y, c, d);
    }
    template <std::size_t S>
    static void interleave(const Lane& c, const Lane& d, Lane& x, Lane& y) {
        lanes::interleave<S>(c, d, x, y);
    }
    static void lanes_with(std::size_t bits, Mask& m) { lanes::lanes_with(bits, m); }
    static void select(const Mask& m, const Lane& a, const Lane& b, Lane& out) {
        lanes::lane_select(m, a, b, out);
    }
};

// The lanes whose bit S is `set`, counted off in lane order.
template <std::size_t S>
void expect_ranks_in_lane_order() {
    for (const bool set : {false, true}) {
        std::size_t rank = 0;
        for (std::size_t lane = 0; lane < v11321::kLaneCount; ++lane) {
            if (((lane & S) != 0) != set) continue;
            EXPECT_EQ(lanes::lane_of_rank<S>(rank, set), lane) << "bit " << S << ", rank " << rank;
            ++rank;
        }
    }
}

}  // namespace

TEST(V11321PortableLanes, SortByALaneBitAndBack) {
    ASSERT_EQ(lanes::kLanes, v11321::kLaneCount);
    v11321::expect_lanes_sorted_and_put_back<Portable, 1>();
    v11321::expect_lanes_sorted_and_put_back<Portable, 2>();
    v11321::expect_lanes_sorted_and_put_back<Portable, 4>();
}

TEST(V11321PortableLanes, ARankIsAPlaceAmongTheLanesOfOneBitValue) {
    expect_ranks_in_lane_order<1>();
    expect_ranks_in_lane_order<2>();
    expect_ranks_in_lane_order<4>();
}

TEST(V11321PortableLanes, ArithmeticActsLaneByLane) {
    v11321::expect_arithmetic_lane_by_lane<Portable>();
}

TEST(V11321PortableLanes, LanesAreSelectedBitForBit) {
    v11321::expect_lanes_selected_bit_for_bit<Portable>();
}
