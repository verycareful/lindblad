// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - ShotCounts, the outcome counts of a chunk or a run, and what
// ShotCounting makes of them at the end of a chunk.
//
// A key is a register read as an integer, clbit c being bit c, and its string
// has clbit 0 rightmost. Every key below is non-symmetric, so a string built
// back to front is another string.

#include <gtest/gtest.h>

#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::OrderedCounts;
using detail::ShotCounts;

namespace {

constexpr const char* kEntryPoint = "V11321ShotCounts";
constexpr int kPacked = ShotCounts::PACKED_MAX_WIDTH;
const std::vector<int> kWidths = {5, kPacked - 1, kPacked, kPacked + 1};

// The register of `width` clbits whose ones are `ones`.
std::vector<int> reg_of(int width, std::initializer_list<int> ones) {
    std::vector<int> reg(static_cast<std::size_t>(width), 0);
    for (const int c : ones) reg[static_cast<std::size_t>(c)] = 1;
    return reg;
}

// Its string, one character at a time from the highest clbit down.
std::string text_of(const std::vector<int>& reg) {
    std::string bits;
    for (std::size_t c = reg.size(); c-- > 0;) bits += reg[c] != 0 ? '1' : '0';
    return bits;
}

std::uint64_t bit(int b) { return std::uint64_t{1} << b; }

// `times` shots of each key.
ShotCounts counted(int width, bool strings,
                   std::initializer_list<std::pair<std::uint64_t, int>> keys) {
    ShotCounts c(width, strings);
    for (const auto& [key, times] : keys)
        for (int i = 0; i < times; ++i) c.add_value(key);
    return c;
}

}  // namespace

// =============================================================================
// Keys
// =============================================================================

TEST(V11321ShotCounts, KeysArePackedUpToTheWidthOfAWord) {
    EXPECT_EQ(kPacked, std::numeric_limits<std::uint64_t>::digits);
    for (const int width : kWidths) {
        SCOPED_TRACE("width " + std::to_string(width));
        EXPECT_EQ(ShotCounts(width).under_strings(), width > kPacked);
        EXPECT_TRUE(ShotCounts(width, true).under_strings());
        EXPECT_EQ(ShotCounts(width).width(), width);
        EXPECT_TRUE(ShotCounts(width).empty());
    }
}

TEST(V11321ShotCounts, AddAndAddValueAgree) {
    for (const int width : kWidths) {
        for (const bool strings : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(width) + (strings ? ", strings" : ""));
            // The highest clbit a packed key holds is among the ones.
            const int top = std::min(width, kPacked) - 1;
            const std::vector<int> reg = reg_of(width, {0, 1, top});
            ShotCounts by_register(width, strings), by_value(width, strings);
            by_register.add(reg);
            by_register.add(reg);
            by_register.add(reg_of(width, {1}));
            by_value.add_value(bit(0) | bit(1) | bit(top));
            by_value.add_value(bit(0) | bit(1) | bit(top));
            by_value.add_value(bit(1));
            EXPECT_EQ(by_register.size(), 2u);
            EXPECT_EQ(by_value.size(), 2u);
            const ShotCounts::Strings expected = {{text_of(reg), 2},
                                                  {text_of(reg_of(width, {1})), 1}};
            EXPECT_EQ(by_register.strings(), expected);
            EXPECT_EQ(by_value.strings(), expected);
        }
    }
}

TEST(V11321ShotCounts, AnyNonzeroReadsAsOne) {
    std::vector<int> reg = {3, 0, -1, 0, 0};
    for (const bool strings : {false, true}) {
        ShotCounts c(5, strings);
        c.add(reg);
        EXPECT_EQ(c.strings(), (ShotCounts::Strings{{"00101", 1}}));
    }
}

TEST(V11321ShotCounts, BitsAboveTheWidthAreMasked) {
    for (const int width : {5, kPacked - 1}) {
        for (const bool strings : {false, true}) {
            SCOPED_TRACE("width " + std::to_string(width) + (strings ? ", strings" : ""));
            ShotCounts c(width, strings);
            c.add_value(bit(1));
            c.add_value(bit(1) | bit(width));
            c.add_value(bit(1) | bit(kPacked - 1));
            // One outcome, not three that happen to share a string.
            EXPECT_EQ(c.size(), 1u);
            EXPECT_EQ(c.strings(),
                      (ShotCounts::Strings{{text_of(reg_of(width, {1})), 3}}));
        }
    }
    // A word holds a whole key of its own width, and of a wider one the clbits
    // below it: the rest read 0.
    ShotCounts whole(kPacked);
    whole.add_value(bit(kPacked - 1) | bit(1));
    EXPECT_EQ(whole.strings(),
              (ShotCounts::Strings{{text_of(reg_of(kPacked, {1, kPacked - 1})), 1}}));
    ShotCounts wider(kPacked + 1);
    wider.add_value(bit(kPacked - 1) | bit(1));
    EXPECT_EQ(wider.strings(),
              (ShotCounts::Strings{{text_of(reg_of(kPacked + 1, {1, kPacked - 1})), 1}}));
}

TEST(V11321ShotCounts, StringsPutClbitZeroRightmost) {
    for (const bool strings : {false, true}) {
        SCOPED_TRACE(strings ? "strings" : "packed");
        ShotCounts c(5, strings);
        c.add_value(0b00010);
        c.add_value(0b01011);
        c.add(reg_of(5, {0}));
        EXPECT_EQ(c.strings(),
                  (ShotCounts::Strings{{"00010", 1}, {"01011", 1}, {"00001", 1}}));
        EXPECT_TRUE(c.empty()) << "strings() hands the counts over";
        EXPECT_EQ(c.width(), 5);
    }
}

TEST(V11321ShotCounts, CountingGoesOnUnderStrings) {
    ShotCounts c = counted(5, false, {{0b00010, 2}});
    c.to_strings();
    EXPECT_TRUE(c.under_strings());
    EXPECT_EQ(c.size(), 1u);
    c.add_value(0b00010);
    c.add(reg_of(5, {0, 1}));
    EXPECT_EQ(c.strings(), (ShotCounts::Strings{{"00010", 3}, {"00011", 1}}));
}

// =============================================================================
// Merging
// =============================================================================

TEST(V11321ShotCounts, MergeSumsAndEmptiesTheOther) {
    for (const bool into_strings : {false, true}) {
        for (const bool from_strings : {false, true}) {
            SCOPED_TRACE(std::string(into_strings ? "strings" : "packed") + " from " +
                         (from_strings ? "strings" : "packed"));
            const auto merged = [&](std::initializer_list<std::pair<std::uint64_t, int>> a,
                                    std::initializer_list<std::pair<std::uint64_t, int>> b) {
                ShotCounts into = counted(5, into_strings, a);
                ShotCounts from = counted(5, from_strings, b);
                into.merge(std::move(from), kEntryPoint);
                // merge() promises an empty map of the same width back.
                EXPECT_TRUE(from.empty());  // NOLINT(bugprone-use-after-move)
                EXPECT_EQ(from.width(), 5);
                return into.strings();
            };
            // Disjoint.
            EXPECT_EQ(merged({{1, 2}, {2, 1}}, {{4, 3}}),
                      (ShotCounts::Strings{{"00001", 2}, {"00010", 1}, {"00100", 3}}));
            // Overlapping, the other map the smaller and then the larger one.
            EXPECT_EQ(merged({{1, 2}, {2, 1}, {8, 1}}, {{2, 5}, {4, 3}}),
                      (ShotCounts::Strings{
                          {"00001", 2}, {"00010", 6}, {"01000", 1}, {"00100", 3}}));
            EXPECT_EQ(merged({{2, 5}}, {{1, 2}, {2, 1}, {8, 1}}),
                      (ShotCounts::Strings{{"00001", 2}, {"00010", 6}, {"01000", 1}}));
            // An empty map on either side.
            EXPECT_EQ(merged({}, {{2, 5}}), (ShotCounts::Strings{{"00010", 5}}));
            EXPECT_EQ(merged({{2, 5}}, {}), (ShotCounts::Strings{{"00010", 5}}));
        }
    }
}

TEST(V11321ShotCounts, MergeRefusesAnotherWidth) {
    ShotCounts into = counted(5, false, {{1, 1}});
    ShotCounts from = counted(6, false, {{1, 1}});
    const auto error = v11311::thrown<InternalError>(
        [&] { into.merge(std::move(from), kEntryPoint); });
    ASSERT_TRUE(error.has_value());
    EXPECT_EQ(error->entry_point(), kEntryPoint);
    v11311::expect_message(*error, {"width 6", "width 5"});
    EXPECT_EQ(into.strings(), (ShotCounts::Strings{{"00001", 1}}));

    // Counts of nothing have no keys to be of another width.
    ShotCounts kept = counted(5, false, {{1, 1}});
    kept.merge(ShotCounts(6), kEntryPoint);
    EXPECT_EQ(kept.strings(), (ShotCounts::Strings{{"00001", 1}}));
}

// =============================================================================
// The end of a chunk
// =============================================================================

TEST(V11321ShotCounts, EndChunkFollowsTheMode) {
    constexpr int kShots = 1000;
    struct Case {
        double fraction;   // the option
        double effective;  // what it means
    };
    for (const Case& f : {Case{0.0, SHOT_COUNTING_DISTINCT_FRACTION}, Case{0.25, 0.25},
                          Case{1.0, 1.0}}) {
        // The most distinct outcomes that do not exceed the fraction.
        const auto at = static_cast<std::size_t>(std::floor(f.effective * kShots));
        for (const std::size_t gained : {at, at + 1}) {
            for (const bool team : {false, true}) {
                SCOPED_TRACE("fraction " + std::to_string(f.fraction) + ", gained " +
                             std::to_string(gained) + (team ? ", team" : ", one thread"));
                struct Expected {
                    ShotCounting mode;
                    bool next_strings;  // what end_chunk returns
                    bool converted;     // whether packed counts went under strings
                };
                const bool over = gained > at;
                for (const Expected& e : {Expected{ShotCounting::Strings, true, false},
                                          Expected{ShotCounting::Packed, false, false},
                                          Expected{ShotCounting::PackedPerChunk, false, team},
                                          Expected{ShotCounting::Auto, over, over}}) {
                    SCOPED_TRACE(to_string(e.mode));
                    const OrderedCounts run(kEntryPoint, 1, 5, e.mode, f.fraction);
                    EXPECT_EQ(run.begin_strings(), e.mode == ShotCounting::Strings);
                    ShotCounts c = counted(5, false, {{0b00010, 2}});
                    EXPECT_EQ(run.end_chunk(c, kShots, gained, team), e.next_strings);
                    EXPECT_EQ(c.under_strings(), e.converted);
                    EXPECT_EQ(c.strings(), (ShotCounts::Strings{{"00010", 2}}));
                }
            }
        }
    }
}

TEST(V11321ShotCounts, AutoStaysUnderStringsOnceThere) {
    const OrderedCounts run(kEntryPoint, 1, 5, ShotCounting::Auto, 0.0);
    ShotCounts c = counted(5, true, {{0b00010, 2}});
    EXPECT_TRUE(run.end_chunk(c, 1000, 0, false));
    EXPECT_TRUE(c.under_strings());
}

TEST(V11321ShotCounts, FreshMapsHaveTheRunsWidth) {
    const OrderedCounts run(kEntryPoint, 1, 5, ShotCounting::Auto, 0.0);
    for (const bool strings : {false, true}) {
        const ShotCounts c = run.fresh(strings);
        EXPECT_EQ(c.width(), 5);
        EXPECT_EQ(c.under_strings(), strings);
        EXPECT_TRUE(c.empty());
    }
}
