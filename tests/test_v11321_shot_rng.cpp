// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - ShotRng, the engine a run's shots draw from, and the streams a
// run cuts from its seed.
//
// The oracle is a second implementation, written from the published
// algorithms (Blackman and Vigna's xoshiro256**, Steele, Lea and Flood's
// splitmix64) and anchored to published outputs of both, so it does not lean
// on the engine it checks.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/shot_rng.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "v11321_helpers.hpp"

#include <array>
#include <bit>
#include <concepts>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using namespace lindblad;

namespace {

// =============================================================================
// The published generators
// =============================================================================

std::uint64_t reference_splitmix64(std::uint64_t& x) {
    x += 0x9e3779b97f4a7c15u;
    std::uint64_t z = x;
    z ^= z >> 30;
    z *= 0xbf58476d1ce4e5b9u;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebu;
    z ^= z >> 31;
    return z;
}

struct ReferenceXoshiro {
    std::array<std::uint64_t, 4> s{};

    static ReferenceXoshiro seeded(std::uint64_t seed) {
        ReferenceXoshiro g;
        for (std::uint64_t& word : g.s) word = reference_splitmix64(seed);
        return g;
    }
    std::uint64_t next() {
        const std::uint64_t out = std::rotl(s[1] * 5, 7) * 9;
        const std::uint64_t t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = std::rotl(s[3], 45);
        return out;
    }
};

// =============================================================================
// States to measure
// =============================================================================

constexpr int kQubits = 4;

const std::array<Complex128, 4> kX = {Complex128(0.0, 0.0), Complex128(1.0, 0.0),
                                      Complex128(1.0, 0.0), Complex128(0.0, 0.0)};
const std::array<Complex128, 4> kH = {Complex128(INV_SQRT2, 0.0), Complex128(INV_SQRT2, 0.0),
                                      Complex128(INV_SQRT2, 0.0), Complex128(-INV_SQRT2, 0.0)};

// Qubit 0 reads 1 and qubit 1 reads 0 in every outcome; qubits 2 and 3 hold a
// Bell pair, so each of them is a fair coin and they agree.
StabilizerState tableau() {
    StabilizerState s(kQubits);
    s.apply_x(0);
    s.apply_h(2);
    s.apply_cx(2, 3);
    return s;
}

MPSState chain() {
    MPSState s(kQubits);
    s.apply_single_qubit_gate(kX, 0);
    s.apply_single_qubit_gate(kH, 2);
    // CX with its control on the first qubit, the low bit of the index.
    std::array<Complex128, 16> cx{};
    for (const int target : {0, 1}) {
        cx[static_cast<std::size_t>((target << 1) * 4 + (target << 1))] = Complex128(1.0, 0.0);
        cx[static_cast<std::size_t>((1 | (target << 1)) * 4 + (1 | ((1 - target) << 1)))] =
            Complex128(1.0, 0.0);
    }
    s.apply_two_qubit_gate(cx, 2, 3);
    return s;
}

// Seeds tried until both engines have given every outcome a fair coin has. A
// correct engine misses one with probability 2^(1 - kSeeds).
constexpr std::uint64_t kSeeds = 64;

}  // namespace

// =============================================================================
// The engine
// =============================================================================

TEST(V11321ShotRng, TheReferenceReproducesPublishedOutputs) {
    // splitmix64 from seed 1234567, and xoshiro256** from the state 1, 2, 3, 4,
    // as other implementations of the two publish them. A guard on the oracle:
    // no change to the library turns it red.
    std::uint64_t x = 1234567;
    for (const std::uint64_t expected :
         {6457827717110365317u, 3203168211198807973u, 9817491932198370423u}) {
        EXPECT_EQ(reference_splitmix64(x), expected);
    }
    ReferenceXoshiro g{{1, 2, 3, 4}};
    for (const std::uint64_t expected : {std::uint64_t{11520}, std::uint64_t{0},
                                         std::uint64_t{1509978240},
                                         std::uint64_t{1215971899390074240}}) {
        EXPECT_EQ(g.next(), expected);
    }
}

TEST(V11321ShotRng, MatchesThePublishedGenerator) {
    constexpr int kOutputs = 1000;
    for (const std::uint64_t seed :
         {std::uint64_t{0}, std::uint64_t{1}, std::numeric_limits<std::uint64_t>::max()}) {
        SCOPED_TRACE("seed " + std::to_string(seed));
        ShotRng rng(seed);
        ReferenceXoshiro reference = ReferenceXoshiro::seeded(seed);
        std::uint64_t mixer = seed, reference_mixer = seed;
        for (int i = 0; i < kOutputs; ++i) {
            ASSERT_EQ(rng(), reference.next()) << "output " << i;
            ASSERT_EQ(ShotRng::splitmix64(mixer), reference_splitmix64(reference_mixer))
                << "splitmix64 output " << i;
            ASSERT_EQ(mixer, reference_mixer) << "splitmix64 state " << i;
        }
    }
}

TEST(V11321ShotRng, IsAUniformRandomBitGenerator) {
    // Checked when this file compiles: a break is a failed build, not a red test.
    static_assert(std::uniform_random_bit_generator<ShotRng>);
    static_assert(std::same_as<ShotRng::result_type, std::uint64_t>);
    static_assert(ShotRng::min() == 0);
    static_assert(ShotRng::max() == std::numeric_limits<std::uint64_t>::max());
}

// =============================================================================
// The streams of a run
// =============================================================================

TEST(V11321ShotRng, StreamsDiffer) {
    // Every (seed, salt, index) of the chunk streams and every (seed, salt) of
    // the prefix streams starts somewhere else. Seeds, salts and indices are
    // drawn from the same small numbers, so a stream that mixed two of them
    // up would meet another's. index -1 stands for the prefix stream.
    const std::vector<std::uint64_t> seeds = {0, 1, 2, 77, std::uint64_t{1} << 32,
                                              std::numeric_limits<std::uint64_t>::max()};
    const std::vector<std::uint32_t> salts = {0, 1, 2, 77,
                                              std::numeric_limits<std::uint32_t>::max()};
    const auto first = [](std::uint64_t seed, std::uint32_t salt, int index) {
        ShotRng rng = index < 0 ? detail::prefix_stream(seed, salt)
                                : detail::chunk_stream(seed, salt, index);
        return rng();
    };
    std::map<std::uint64_t, std::tuple<std::uint64_t, std::uint32_t, int>> seen;
    for (const std::uint64_t seed : seeds) {
        for (const std::uint32_t salt : salts) {
            for (int index = -1; index < SHOT_CHUNK_TARGET; ++index) {
                const std::uint64_t output = first(seed, salt, index);
                const auto [at, fresh] = seen.emplace(output, std::tuple(seed, salt, index));
                ASSERT_TRUE(fresh)
                    << "seed " << seed << " salt " << salt << " index " << index
                    << " starts as seed " << std::get<0>(at->second) << " salt "
                    << std::get<1>(at->second) << " index " << std::get<2>(at->second);
                ASSERT_EQ(first(seed, salt, index), output) << "the same stream, asked again";
            }
        }
    }
}

// =============================================================================
// Measurement on a shot stream
// =============================================================================
// Each overload is compared with the one that takes std::mt19937_64: from the
// same state, the same outcome must leave the same bits behind.

TEST(V11321ShotRng, StabilizerMeasureTakesIt) {
    // A certain outcome is exact and draws nothing.
    for (const int qubit : {0, 1}) {
        StabilizerState s = tableau();
        ShotRng rng(3), untouched(3);
        EXPECT_EQ(s.measure(qubit, true, rng), qubit == 0 ? 1 : 0) << "qubit " << qubit;
        EXPECT_EQ(rng(), untouched()) << "a certain outcome drew from the stream";
    }

    std::map<int, StabilizerState> after;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        StabilizerState s = tableau();
        std::mt19937_64 rng(seed);
        const int outcome = s.measure(2, true, rng);
        after.emplace(outcome, s);
    }
    ASSERT_EQ(after.size(), 2u);
    std::set<int> met;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        StabilizerState s = tableau();
        ShotRng rng(seed);
        const int outcome = s.measure(2, true, rng);
        ASSERT_TRUE(outcome == 0 || outcome == 1);
        EXPECT_TRUE(v11321::same_bits(s, after.at(outcome))) << "seed " << seed;
        EXPECT_EQ(s.measure(3, true, rng), outcome) << "the pair disagrees, seed " << seed;
        met.insert(outcome);
    }
    EXPECT_EQ(met.size(), 2u) << "a fair coin gave one side only";
}

TEST(V11321ShotRng, MpsMeasureQubitTakesIt) {
    for (const int qubit : {0, 1}) {
        MPSState s = chain();
        ShotRng rng(3);
        EXPECT_EQ(s.measure_qubit(qubit, rng), qubit == 0 ? 1 : 0) << "qubit " << qubit;
    }

    std::map<int, MPSState> after;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        MPSState s = chain();
        std::mt19937_64 rng(seed);
        const int outcome = s.measure_qubit(2, rng);
        after.emplace(outcome, s);
    }
    ASSERT_EQ(after.size(), 2u);
    std::set<int> met;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        MPSState s = chain();
        ShotRng rng(seed);
        const int outcome = s.measure_qubit(2, rng);
        ASSERT_TRUE(outcome == 0 || outcome == 1);
        EXPECT_TRUE(v11321::same_bits(s, after.at(outcome))) << "seed " << seed;
        EXPECT_EQ(s.measure_qubit(3, rng), outcome) << "the pair disagrees, seed " << seed;
        met.insert(outcome);
    }
    EXPECT_EQ(met.size(), 2u) << "a fair coin gave one side only";
}

TEST(V11321ShotRng, MpsMeasureSequentialTakesIt) {
    // Qubit 0 is the rightmost character.
    MPSState certain(kQubits);
    certain.apply_single_qubit_gate(kX, 0);
    certain.apply_single_qubit_gate(kX, 1);
    ShotRng any(3);
    EXPECT_EQ(certain.measure_sequential(any), "0011");

    std::map<std::string, MPSState> after;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        MPSState s = chain();
        std::mt19937_64 rng(seed);
        const std::string outcome = s.measure_sequential(rng);
        after.emplace(outcome, s);
    }
    ASSERT_EQ(after.size(), 2u);
    ASSERT_TRUE(after.contains("0001") && after.contains("1101"));
    std::set<std::string> met;
    for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
        MPSState s = chain();
        ShotRng rng(seed);
        const std::string outcome = s.measure_sequential(rng);
        ASSERT_TRUE(after.contains(outcome)) << outcome;
        EXPECT_TRUE(v11321::same_bits(s, after.at(outcome))) << "seed " << seed;
        met.insert(outcome);
    }
    EXPECT_EQ(met.size(), 2u) << "a fair coin gave one side only";
}
