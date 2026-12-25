// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - how a run's shots are cut into chunks, and the driver that runs
// the chunks on a team.
//
// The driver is exercised with synthetic workers, so a test decides which
// chunk fails and which finishes first. What the counts must be is worked out
// apart from the driver: the shots of chunk c drawn one after another from
// chunk_stream(seed, salt, c).

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/detail/failure_collector.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace lindblad;
using detail::ChunkFailures;
using detail::OrderedCounts;
using detail::ShotChunks;
using detail::ShotCounts;
using detail::ShotFailure;
using detail::ShotTeam;

namespace {

constexpr const char* kEntryPoint = "V11321ShotChunks";
constexpr std::uint64_t kSeed = 0x1234;
constexpr std::uint32_t kSalt = 7;
constexpr int kWidth = 3;  // clbits of a synthetic shot
constexpr int kFailedInstruction = 4;

// Four shots to a chunk, the last chunk short of that.
constexpr int kShots = 3 * SHOT_CHUNK_TARGET + 1;

// One synthetic shot: kWidth bits of its chunk's stream.
std::uint64_t draw(ShotRng& rng) { return rng() >> (ShotRng::result_type(64) - kWidth); }

std::string key_text(std::uint64_t key) {
    std::string bits;
    for (int c = kWidth - 1; c >= 0; --c) bits += ((key >> c) & 1u) != 0 ? '1' : '0';
    return bits;
}

// The counts of shots 0 to `shots` - 1 of a run cut into `chunks`.
ShotCounts::Strings expected_counts(const ShotChunks& chunks, int shots) {
    ShotCounts::Strings counts;
    int shot = 0;
    for (int c = 0; c < chunks.count; ++c) {
        ShotRng rng = detail::chunk_stream(kSeed, kSalt, c);
        for (int i = 0; i < chunks.size(c); ++i, ++shot) {
            if (shot >= shots) return counts;
            ++counts[key_text(draw(rng))];
        }
    }
    return counts;
}

// Waits for `ready`. The bound is only there so that a driver that never gets
// there fails the test instead of hanging it.
bool wait_for(const std::function<bool()>& ready) {
    const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!ready()) {
        if (std::chrono::steady_clock::now() > give_up) return false;
        std::this_thread::yield();
    }
    return true;
}

// What a test decides about its workers.
struct Script {
    std::function<void(int thread)> on_build;          // may throw
    // Before a chunk's first shot.
    std::function<void(const Script& script, int thread, int chunk)> before;
    std::function<void(int thread, int chunk)> after;   // after its last shot, or its failure
    std::vector<int> failing_shots;
    const ChunkFailures* failures = nullptr;  // the run's own, set by run()
};

struct Worker {
    const Script* script;
    int thread;

    void run_chunk(int c, int first, int n, ShotRng& rng, ShotCounts& counts,
                   ShotFailure& failure) {
        if (script->before) script->before(*script, thread, c);
        for (int shot = first; shot < first + n; ++shot) {
            for (const int failing : script->failing_shots) {
                if (shot != failing) continue;
                failure.shot = shot;
                failure.instruction = kFailedInstruction;
                failure.started = true;
                failure.error = std::make_exception_ptr(
                    std::runtime_error("shot " + std::to_string(shot)));
                failure.partial = std::move(counts);
                if (script->after) script->after(thread, c);
                return;
            }
            counts.add_value(draw(rng));
        }
        if (script->after) script->after(thread, c);
    }
};

struct Outcome {
    int owner = -1;
    int committed = 0;
    std::optional<ShotFailure> failure;
    ShotCounts::Strings counts;  // with the failing chunk's shots before the failure
};

Outcome run(const ShotChunks& chunks, int team, Script script) {
    OrderedCounts counts(kEntryPoint, chunks.count, kWidth, ShotCounting::Auto, 0.0);
    ChunkFailures failures(chunks.count);
    script.failures = &failures;
    ShotTeam shape;
    shape.threads = team;
    Outcome out;
    out.owner = detail::run_shot_chunks(chunks, shape, kSeed, kSalt, counts, failures,
                                        [&](int thread) {
                                            if (script.on_build) script.on_build(thread);
                                            return Worker{&script, thread};
                                        });
    out.committed = counts.shots_committed(chunks);
    out.failure = failures.take();
    out.counts = counts.take(out.failure ? std::move(out.failure->partial) : ShotCounts());
    return out;
}

std::string error_text(const std::exception_ptr& error) {
    if (!error) return "no error";
    try {
        std::rethrow_exception(error);
    } catch (const std::exception& e) {
        return e.what();
    }
}

}  // namespace

// =============================================================================
// The cut
// =============================================================================

TEST(V11321ShotChunks, ChunksCoverEveryShotOnce) {
    // Up to kMax - kRoundUp the sum that rounds a chunk up stays an int; past it
    // a 32-bit sum overflows.
    constexpr int kMax = std::numeric_limits<int>::max();
    constexpr int kRoundUp = SHOT_CHUNK_TARGET - 1;
    for (const int shots :
         {0, 1, SHOT_CHUNK_TARGET - 1, SHOT_CHUNK_TARGET, SHOT_CHUNK_TARGET + 1,
          10 * SHOT_CHUNK_TARGET + 1, kMax - kRoundUp - 1, kMax - kRoundUp,
          kMax - kRoundUp + 1, kMax}) {
        SCOPED_TRACE("shots " + std::to_string(shots));
        const ShotChunks chunks = detail::chunk_shots(shots);
        // A run of no shots walks one trajectory, held as one shot.
        const std::int64_t covered = shots == 0 ? 1 : shots;
        EXPECT_EQ(chunks.shots, covered);
        ASSERT_GE(chunks.count, 1);
        ASSERT_LE(chunks.count, SHOT_CHUNK_TARGET);
        std::int64_t next = 0;
        for (int c = 0; c < chunks.count; ++c) {
            ASSERT_EQ(chunks.first(c), next) << "chunk " << c;
            ASSERT_GE(chunks.size(c), 1) << "chunk " << c;
            ASSERT_LE(chunks.size(c), chunks.chunk) << "chunk " << c;
            next += chunks.size(c);
        }
        EXPECT_EQ(next, covered);
        // A chunk is the smallest that keeps to SHOT_CHUNK_TARGET of them.
        EXPECT_LT(static_cast<std::int64_t>(chunks.chunk - 1) * SHOT_CHUNK_TARGET, covered);
    }
}

// =============================================================================
// The driver
// =============================================================================

TEST(V11321ShotChunks, EveryTeamDrawsTheSameShots) {
    for (const int shots : {1, 7, SHOT_CHUNK_TARGET, kShots}) {
        const ShotChunks chunks = detail::chunk_shots(shots);
        for (const int team : v11321::teams()) {
            SCOPED_TRACE(std::to_string(shots) + " shots, team of " + std::to_string(team));
            const Outcome out = run(chunks, team, {});
            EXPECT_FALSE(out.failure.has_value());
            EXPECT_EQ(out.committed, shots);
            EXPECT_EQ(out.counts, expected_counts(chunks, shots));
        }
    }
}

TEST(V11321ShotChunks, AFailureKeepsOnlyTheShotsBeforeIt) {
    const ShotChunks chunks = detail::chunk_shots(kShots);
    constexpr int kFailing = 3, kLater = 5;
    ASSERT_GE(chunks.size(kFailing), 3);
    const int failing_shot = chunks.first(kFailing) + 2;
    for (const int team : v11321::teams()) {
        SCOPED_TRACE("team of " + std::to_string(team));
        // On a team, chunk 3 holds until chunk 5 has finished.
        std::atomic<bool> later_done{false};
        std::atomic<bool> in_order{true};
        Script script;
        script.failing_shots = {failing_shot};
        script.before = [&](const Script&, int, int c) {
            if (team > 1 && c == kFailing)
                in_order = wait_for([&] { return later_done.load(); });
        };
        script.after = [&](int, int c) {
            if (c == kLater) later_done = true;
        };
        const Outcome out = run(chunks, team, script);
        ASSERT_TRUE(in_order) << "no other thread ran chunk " << kLater;
        ASSERT_TRUE(out.failure.has_value());
        EXPECT_EQ(out.failure->shot, failing_shot);
        EXPECT_EQ(out.failure->instruction, kFailedInstruction);
        EXPECT_EQ(error_text(out.failure->error), "shot " + std::to_string(failing_shot));
        EXPECT_EQ(out.counts, expected_counts(chunks, failing_shot));
        // A team of one keeps a single map and commits it only at the end.
        EXPECT_EQ(out.committed, team == 1 ? 0 : chunks.first(kFailing));
    }
}

TEST(V11321ShotChunks, TheLowestFailingChunkWins) {
    // Handed over in either order.
    for (const bool lowest_first : {true, false}) {
        SCOPED_TRACE(lowest_first ? "the lowest first" : "the lowest last");
        constexpr int kChunks = 10, kLow = 2, kHigh = 6;
        ChunkFailures failures(kChunks);
        EXPECT_EQ(failures.limit(), kChunks);
        for (const int c : lowest_first ? std::vector<int>{kLow, kHigh}
                                        : std::vector<int>{kHigh, kLow}) {
            ShotFailure f;
            f.shot = 100 * c;
            f.instruction = c;
            failures.offer(c, std::move(f));
        }
        EXPECT_EQ(failures.limit(), kLow);
        const auto held = failures.take();
        ASSERT_TRUE(held.has_value());
        EXPECT_EQ(held->shot, 100 * kLow);
        EXPECT_EQ(held->instruction, kLow);
        EXPECT_FALSE(failures.take().has_value()) << "taken twice";
    }

    // Through the driver: chunk 5 fails while chunk 3 is still running, and
    // chunk 3 then fails too.
    const ShotChunks chunks = detail::chunk_shots(kShots);
    constexpr int kFirst = 3, kSecond = 5;
    const int first_shot = chunks.first(kFirst) + 1;
    for (const int team : v11321::teams()) {
        SCOPED_TRACE("team of " + std::to_string(team));
        std::atomic<bool> second_failed{false};
        std::atomic<bool> in_order{true};
        Script script;
        script.failing_shots = {first_shot, chunks.first(kSecond)};
        script.before = [&](const Script&, int, int c) {
            if (team > 1 && c == kFirst)
                in_order = wait_for([&] { return second_failed.load(); });
        };
        script.after = [&](int, int c) {
            if (c == kSecond) second_failed = true;
        };
        const Outcome out = run(chunks, team, script);
        ASSERT_TRUE(in_order) << "no other thread ran chunk " << kSecond;
        ASSERT_TRUE(out.failure.has_value());
        EXPECT_EQ(out.failure->shot, first_shot);
        EXPECT_EQ(error_text(out.failure->error), "shot " + std::to_string(first_shot));
        EXPECT_EQ(out.counts, expected_counts(chunks, first_shot));
    }
}

TEST(V11321ShotChunks, AThrowFromMakeWorkerIsReported) {
    const ShotChunks chunks = detail::chunk_shots(kShots);
    for (const int team : v11321::teams()) {
        SCOPED_TRACE("team of " + std::to_string(team));
        // The last thread cannot build its worker; every other thread holds its
        // first chunk until the failure is recorded, so there is always a chunk
        // left for it to take.
        const int broken = team - 1;
        std::atomic<bool> in_order{true};
        Script script;
        script.on_build = [&](int thread) {
            if (thread == broken) throw std::runtime_error("no worker");
        };
        script.before = [&](const Script& self, int, int) {
            if (!wait_for([&] { return self.failures->limit() < chunks.count; }))
                in_order = false;
        };
        const Outcome out = run(chunks, team, script);
        ASSERT_TRUE(in_order) << "the failure was never recorded";
        ASSERT_TRUE(out.failure.has_value());
        EXPECT_EQ(error_text(out.failure->error), "no worker");
        EXPECT_EQ(out.failure->instruction, -1) << "no instruction had been reached";
        EXPECT_FALSE(out.failure->started);
        // At the first shot of the chunk it would have run, with every shot
        // before that counted.
        EXPECT_EQ(out.failure->shot % chunks.chunk, 0);
        if (team == 1) {
            EXPECT_EQ(out.failure->shot, 0);
        }
        EXPECT_EQ(out.committed, out.failure->shot);
        EXPECT_EQ(out.counts, expected_counts(chunks, out.failure->shot));
    }
}

TEST(V11321ShotChunks, TheOwnerIsTheLastChunksThread) {
    const ShotChunks chunks = detail::chunk_shots(kShots);
    for (const int team : v11321::teams()) {
        // Every thread is made to run the last chunk in turn: the others leave
        // the loop to it by holding their chunk until it is done.
        for (int wanted = 0; wanted < team; ++wanted) {
            SCOPED_TRACE("team of " + std::to_string(team) + ", thread " +
                         std::to_string(wanted));
            std::atomic<bool> last_done{false};
            std::atomic<int> last_thread{-1};
            Script script;
            script.before = [&](const Script&, int thread, int) {
                if (thread != wanted) (void)wait_for([&] { return last_done.load(); });
            };
            script.after = [&](int thread, int c) {
                if (c != chunks.count - 1) return;
                last_thread = thread;
                last_done = true;
            };
            const Outcome out = run(chunks, team, script);
            EXPECT_EQ(last_thread.load(), wanted);
            EXPECT_EQ(out.owner, wanted);
            EXPECT_EQ(out.counts, expected_counts(chunks, kShots));
        }
    }
}

// =============================================================================
// OrderedCounts
// =============================================================================

TEST(V11321ShotChunks, OrderedCountsTakeAddsATail) {
    const ShotChunks chunks{8, 2, 4};
    const auto counted = [](std::initializer_list<std::uint64_t> keys) {
        ShotCounts c(kWidth);
        for (const std::uint64_t key : keys) c.add_value(key);
        return c;
    };
    OrderedCounts counts(kEntryPoint, chunks.count, kWidth, ShotCounting::Packed, 0.0);
    // Chunk 1 waits for chunk 0, and chunk 3 is never reached past the gap
    // chunk 2 leaves.
    counts.commit(1, counted({6, 1}));
    EXPECT_EQ(counts.shots_committed(chunks), 0);
    counts.commit(3, counted({7, 7}));
    counts.commit(0, counted({1, 1}));
    EXPECT_EQ(counts.shots_committed(chunks), chunks.first(2));
    // The tail holds a key the merged counts have and one they lack.
    EXPECT_EQ(counts.take(counted({6, 4})),
              (ShotCounts::Strings{{"001", 3}, {"110", 2}, {"100", 1}}));
    EXPECT_TRUE(counts.take().empty()) << "taken twice";
}

// =============================================================================
// ShotPosition
// =============================================================================

TEST(V11321ShotChunks, StartedWaitsForAnInstruction) {
    const Instruction instruction{};
    detail::ShotPosition position;
    EXPECT_FALSE(position.started);
    position.set_shot(5);
    EXPECT_FALSE(position.started) << "a shot has begun, no instruction has";
    EXPECT_EQ(position.shot, 5);
    EXPECT_EQ(position.instruction, -1);
    position.at_instruction(2, &instruction);
    EXPECT_TRUE(position.started);
    EXPECT_EQ(position.instruction, 2);
    EXPECT_EQ(position.inst, &instruction);
    position.set_shot(6);
    EXPECT_TRUE(position.started) << "the run has computed something";
    EXPECT_EQ(position.instruction, -1);
    EXPECT_EQ(position.inst, nullptr);
}

TEST(V11321ShotChunks, AShotThatReachedNoInstructionStartsNoRecord) {
    // A simulator leaves a record only when its collector says work has
    // started, and a worker's failure tells it through adopt_shot_failure.
    const QuantumCircuit qc(1, 1);
    const RunPlan plan;
    for (const bool started : {false, true}) {
        detail::FailureCollector failure(kEntryPoint, "synthetic", qc, 10, plan);
        EXPECT_FALSE(failure.work_started());
        failure.adopt_shot_failure(4, started ? 0 : -1, nullptr, 4, started);
        EXPECT_EQ(failure.work_started(), started);
    }
    detail::FailureCollector tracked(kEntryPoint, "synthetic", qc, 10, plan);
    tracked.set_shot(3);
    EXPECT_FALSE(tracked.work_started());
    tracked.position().at_instruction(0, nullptr);
    EXPECT_TRUE(tracked.work_started());
}
