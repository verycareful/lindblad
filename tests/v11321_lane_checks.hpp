// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


#pragma once

// Checks of Lane8 (sv_lanes.hpp), written once for its two implementations: the
// vector type GCC and Clang compile, and the plain array of every other
// compiler. Api names the one under test:
//
//   Lane                           the type
//   load(v, p), store(p, v)        lane_load and lane_store
//   deinterleave<S>, interleave<S>
//   Mask, lanes_with, select       LaneMask, lanes_with and lane_select

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <limits>
#include <vector>

namespace v11321 {

inline constexpr std::size_t kLaneCount = 8;

template <class Api>
std::vector<double> lanes_of(const typename Api::Lane& v) {
    std::vector<double> out(kLaneCount);
    Api::store(out.data(), v);
    return out;
}

// x holds 0 to 7 and y holds 8 to 15, so a lane's value says where it came from.
template <class Api, std::size_t S>
void expect_lanes_sorted_and_put_back() {
    SCOPED_TRACE(S);
    std::vector<double> source(2 * kLaneCount);
    std::vector<double> clear;
    std::vector<double> set;
    for (std::size_t k = 0; k < source.size(); ++k) {
        source[k] = static_cast<double>(k);
        ((k & S) != 0 ? set : clear).push_back(source[k]);
    }
    typename Api::Lane x, y, c, d;
    Api::load(x, source.data());
    Api::load(y, source.data() + kLaneCount);
    Api::template deinterleave<S>(x, y, c, d);
    EXPECT_EQ(lanes_of<Api>(c), clear);
    EXPECT_EQ(lanes_of<Api>(d), set);

    typename Api::Lane back_x, back_y;
    Api::template interleave<S>(c, d, back_x, back_y);
    EXPECT_EQ(lanes_of<Api>(back_x), lanes_of<Api>(x));
    EXPECT_EQ(lanes_of<Api>(back_y), lanes_of<Api>(y));
}

// Small integers, so every result is exact.
template <class Api>
void expect_arithmetic_lane_by_lane() {
    std::vector<double> a(kLaneCount);
    std::vector<double> b(kLaneCount);
    for (std::size_t k = 0; k < kLaneCount; ++k) {
        a[k] = static_cast<double>(k + 1);
        b[k] = static_cast<double>(10 * k + 3);
    }
    typename Api::Lane x, y;
    Api::load(x, a.data());
    Api::load(y, b.data());
    const auto expect_each = [&](const typename Api::Lane& got, auto formula) {
        std::vector<double> want(kLaneCount);
        for (std::size_t k = 0; k < kLaneCount; ++k) want[k] = formula(a[k], b[k]);
        EXPECT_EQ(lanes_of<Api>(got), want);
    };
    expect_each(x + y, [](double p, double q) { return p + q; });
    expect_each(x - y, [](double p, double q) { return p - q; });
    expect_each(x * y, [](double p, double q) { return p * q; });
    expect_each(-x, [](double p, double) { return -p; });
    expect_each(2.0 * x, [](double p, double) { return 2.0 * p; });
    expect_each(x * 3.0, [](double p, double) { return 3.0 * p; });
}

// The lanes on both sides hold values that a sum or a product would not hand
// back as they were, so the comparison is of bytes.
template <class Api>
void expect_lanes_selected_bit_for_bit() {
    using Limits = std::numeric_limits<double>;
    const std::vector<double> a{-0.0, Limits::denorm_min(), Limits::quiet_NaN(), -Limits::infinity(),
                                1.0, -0.0, Limits::max(), -Limits::denorm_min()};
    const std::vector<double> b{0.0, -Limits::denorm_min(), Limits::infinity(), -0.0,
                                -0.0, 2.0, Limits::quiet_NaN(), Limits::min()};
    typename Api::Lane x, y, out;
    Api::load(x, a.data());
    Api::load(y, b.data());
    for (std::size_t bits = 0; bits < kLaneCount; ++bits) {
        SCOPED_TRACE(bits);
        typename Api::Mask picked;
        Api::lanes_with(bits, picked);
        Api::select(picked, x, y, out);
        const std::vector<double> got = lanes_of<Api>(out);
        for (std::size_t k = 0; k < kLaneCount; ++k) {
            const double& want = (k & bits) == bits ? a[k] : b[k];
            EXPECT_EQ(std::memcmp(&got[k], &want, sizeof want), 0) << "lane " << k;
        }
    }
}

}  // namespace v11321
