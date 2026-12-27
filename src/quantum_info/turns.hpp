// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// turns.hpp - integers of 128 bits, and angles as such a number of 2^-128 turns
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.

#include "lindblad/constants.hpp"

#include <cmath>
#include <cstdint>

namespace lindblad {
namespace detail {

// A signed integer of 128 bits that wraps. Two words, because no such type is standard.
struct Int128 {
    std::uint64_t high = 0, low = 0;

    bool negative() const { return high >> 63 != 0; }
};

inline Int128 to_int128(std::int64_t x) {
    return {x < 0 ? ~std::uint64_t{0} : 0, static_cast<std::uint64_t>(x)};
}

// An angle modulo one turn, as a number of 2^-128 turns: half a turn and more is negative.
// Sums and integer multiples are exact, since the integers wrap where angles do. Only the
// conversion from a double and a division round.
using Turns = Int128;

inline Int128 operator+(Int128 a, Int128 b) {
    const std::uint64_t low = a.low + b.low;
    return {a.high + b.high + (low < a.low ? 1U : 0U), low};
}
inline Int128 operator-(Int128 a) {
    return {~a.high + (a.low == 0 ? 1U : 0U), ~a.low + 1U};
}
inline Int128 operator-(Int128 a, Int128 b) { return a + -b; }

inline Int128 operator*(std::int64_t m, Int128 a) {
    const std::uint64_t size = m < 0 ? std::uint64_t{0} - static_cast<std::uint64_t>(m)
                                     : static_cast<std::uint64_t>(m);
    // size * a.low in 32-bit halves, for its upper word.
    constexpr std::uint64_t kHalf = 0xFFFFFFFFU;
    const std::uint64_t s0 = size & kHalf, s1 = size >> 32;
    const std::uint64_t a0 = a.low & kHalf, a1 = a.low >> 32;
    const std::uint64_t cross = s1 * a0 + (s0 * a0 >> 32);
    const std::uint64_t middle = s0 * a1 + (cross & kHalf);
    const Int128 out = {size * a.high + s1 * a1 + (cross >> 32) + (middle >> 32), size * a.low};
    return m < 0 ? -out : out;
}

// a / d rounded down, with a read as a number from 0 to 1 turn, for 0 < d < 2^63.
inline Turns divided(Turns a, std::int64_t d) {
    const std::uint64_t by = static_cast<std::uint64_t>(d);
    std::uint64_t left = a.high % by, low = 0;
    for (int bit = 63; bit >= 0; --bit) {
        left = left << 1 | (a.low >> bit & 1U);
        low <<= 1;
        if (left >= by) {
            left -= by;
            low |= 1U;
        }
    }
    return {a.high / by, low};
}

// From radians. The rounding is that of 2π and of one division by it.
inline Turns to_turns(double angle) {
    const double turns = std::remainder(angle, TWO_PI) / TWO_PI;  // at most 1/2 in size
    const double words = std::ldexp(std::abs(turns), 64), high = std::floor(words);
    const Turns out = {static_cast<std::uint64_t>(high),
                       static_cast<std::uint64_t>(std::ldexp(words - high, 64))};
    return turns < 0.0 ? -out : out;
}

// In radians, from -π to π.
inline double to_radians(Turns a) {
    const Turns size = a.negative() ? -a : a;
    const double turns = std::ldexp(static_cast<double>(size.high), -64) +
                         std::ldexp(static_cast<double>(size.low), -128);
    return (a.negative() ? -turns : turns) * TWO_PI;
}

}  // namespace detail
}  // namespace lindblad
