// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.32.1 - what needs a process of its own.
//
// An OpenMP runtime reads its wait policy, its places and its binding once,
// when the process starts, so no test can change them from inside. This
// binary is run four times by CTest: as it is, under OMP_WAIT_POLICY=passive
// for the suites named V11321Passive*, under KMP_BLOCKTIME=infinite for those
// named V11321Endless*, and under OMP_PLACES=cores with OMP_PROC_BIND=close for
// those named V11321Bound*. Each of those suites skips
// when its environment is not set, so the plain run stays green.
//
// The circuits, teams and comparisons every 1.1.32.1 suite relies on
// (v11321_helpers.hpp) are checked here too.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/detail/hw_reach.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/gates.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/qudit/qudit_simulator.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"
#include "v11321_placement.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <sched.h>
#include <spawn.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;
#endif

using namespace lindblad;

namespace {

bool environment_is(const char* name, const std::string& value) {
    const char* set = std::getenv(name);
    return set != nullptr && value == set;
}

// The label compiled into the library, as opposed to the one this file was
// compiled with: a failed run's record carries it.
std::string library_label() {
    QuantumCircuit qc(1, 1);
    qc.h(0).measure(0, 0);
    RunPlan plan;
    plan.options.save_failed_runs = RunPlan::Options::SaveFailedRuns::DoNotSave;
    plan.observations.observe(
        Anchor::at_end(), std::make_shared<CallbackObserver>([](const ObservationContext&) {
            throw std::runtime_error("the observer fails");
        }));
    (void)take_failed_run();
    (void)v11311::thrown<std::runtime_error>(
        [&] { (void)StatevectorSimulator().run(qc, 1, 1, plan); });
    const auto record = take_failed_run();
    return record ? record->library_version : std::string();
}

#if defined(__linux__)
// Everything this binary prints to a terminal when asked only to list its
// tests, or nothing where a pseudo-terminal or the child cannot be had. The
// banner prints to terminals only.
std::optional<std::string> listing_on_a_terminal() {
    const int master = ::posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
    if (master < 0) return std::nullopt;
    const char* name = nullptr;
    if (::grantpt(master) == 0 && ::unlockpt(master) == 0) name = ::ptsname(master);
    if (name == nullptr) {
        ::close(master);
        return std::nullopt;
    }
    const std::string terminal = name;

    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, terminal.c_str(),
                                       O_RDWR | O_NOCTTY, 0);
    std::string program = "/proc/self/exe";
    std::string list = "--gtest_list_tests";
    char* argv[] = {program.data(), list.data(), nullptr};
    pid_t child = 0;
    const int spawned =
        ::posix_spawn(&child, program.c_str(), &actions, nullptr, argv, environ);
    ::posix_spawn_file_actions_destroy(&actions);
    if (spawned != 0) {
        ::close(master);
        return std::nullopt;
    }

    // Reading fails with EIO once the child, the terminal's last user, exits.
    std::string text;
    char buffer[4096];
    for (ssize_t got; (got = ::read(master, buffer, sizeof buffer)) > 0;)
        text.append(buffer, static_cast<std::size_t>(got));
    int status = 0;
    const bool ended = ::waitpid(child, &status, 0) == child;
    ::close(master);
    if (!ended || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return std::nullopt;
    return text;
}
#endif

// What a child process is asked for and answers with.
constexpr const char* kFusedStateRequest = "V11321_PRINT_FUSED_STATE";
constexpr const char* kFusedStateMark = "fused state ";

// Every bit of the state a seeded run with set fusion costs ends in, as text.
std::string fused_state_text() {
    QuantumCircuit qc(9, 0);
    for (int layer = 0; layer < 4; ++layer) {
        for (int q = 0; q < qc.n_qubits; ++q) qc.ry(0.37 + 0.11 * q + 0.7 * layer, q).rz(1.3 - 0.2 * q, q);
        for (int q = 0; q + 1 < qc.n_qubits; ++q) qc.cx(q, q + 1);
    }
    StatevectorSimulator sim;
    sim.options.fusion_costs = v11321::merging_costs();
    const auto result = sim.run(qc, 0, 11);
    std::string text;
    for (const double* part : {result.final_state.real_parts, result.final_state.imag_parts})
        for (std::size_t i = 0; i < result.final_state.dim; ++i)
            text += std::to_string(std::bit_cast<std::uint64_t>(part[i])) + ",";
    return text;
}

#if defined(__linux__)
// The text after kFusedStateMark that this binary prints in a process of its
// own, started with `threads` OpenMP threads; nothing where the child cannot be
// had or prints none.
std::optional<std::string> fused_state_of_a_child(int threads) {
    int ends[2];
    if (::pipe2(ends, O_CLOEXEC) != 0) return std::nullopt;
    posix_spawn_file_actions_t actions;
    ::posix_spawn_file_actions_init(&actions);
    ::posix_spawn_file_actions_adddup2(&actions, ends[1], STDOUT_FILENO);
    std::vector<std::string> settings;
    for (char** entry = environ; *entry != nullptr; ++entry)
        if (std::string(*entry).rfind("OMP_NUM_THREADS=", 0) != 0) settings.emplace_back(*entry);
    settings.push_back("OMP_NUM_THREADS=" + std::to_string(threads));
    settings.push_back(std::string(kFusedStateRequest) + "=1");
    std::vector<char*> environment;
    for (std::string& setting : settings) environment.push_back(setting.data());
    environment.push_back(nullptr);
    std::string program = "/proc/self/exe";
    std::string filter = "--gtest_filter=V11321Child.PrintsItsFusedState";
    char* argv[] = {program.data(), filter.data(), nullptr};
    pid_t child = 0;
    const int spawned =
        ::posix_spawn(&child, program.c_str(), &actions, nullptr, argv, environment.data());
    ::posix_spawn_file_actions_destroy(&actions);
    ::close(ends[1]);
    std::string text;
    char buffer[4096];
    if (spawned == 0)
        for (ssize_t got; (got = ::read(ends[0], buffer, sizeof buffer)) > 0;)
            text.append(buffer, static_cast<std::size_t>(got));
    ::close(ends[0]);
    if (spawned != 0) return std::nullopt;
    int status = 0;
    if (::waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        return std::nullopt;
    const std::size_t mark = text.find(kFusedStateMark);
    if (mark == std::string::npos) return std::nullopt;
    const std::size_t begin = mark + std::string(kFusedStateMark).size();
    return text.substr(begin, text.find('\n', begin) - begin);
}
#endif

using Counts = std::unordered_map<std::string, int>;

struct Backend {
    const char* name;
    std::function<Counts(const QuantumCircuit&, int shots, std::uint64_t seed)> counts;
};

std::vector<Backend> backends() {
    return {
        {"statevector",
         [](const QuantumCircuit& qc, int shots, std::uint64_t seed) {
             return StatevectorSimulator().run(qc, shots, seed).counts;
         }},
        {"density_matrix",
         [](const QuantumCircuit& qc, int shots, std::uint64_t seed) {
             return DensityMatrixSimulator().run(qc, NoiseModel{}, shots, seed).counts;
         }},
        {"mps",
         [](const QuantumCircuit& qc, int shots, std::uint64_t seed) {
             return MPSSimulator().run(qc, 64, shots, seed).counts;
         }},
        {"clifford",
         [](const QuantumCircuit& qc, int shots, std::uint64_t seed) {
             return CliffordSimulator().run(qc, shots, seed).counts;
         }},
    };
}

}  // namespace

// =============================================================================
// The binary itself
// =============================================================================

TEST(V11321Process, TheBannerLabelIsTheLibrarys) {
    // The banner is compiled apart from the library and given its label
    // separately, and a run is judged stale or current by what it prints.
#if defined(__linux__)
    const std::string label = library_label();
    ASSERT_FALSE(label.empty());
    EXPECT_EQ(label, LINDBLAD_VERSION_LABEL) << "this file was compiled for another label";
    const auto text = listing_on_a_terminal();
    if (!text) GTEST_SKIP() << "no pseudo-terminal, or no child process, to print the banner to";
    EXPECT_TRUE(
        v11311::contains(*text, "Welcome to Lindblad Quantum Toolkit " + label + " |"))
        << *text;
    EXPECT_TRUE(
        v11311::contains(*text, "Thank you for using Lindblad Quantum Toolkit " + label + "\r\n"))
        << *text;
#else
    GTEST_SKIP() << "the banner is read through /proc and a pseudo-terminal, Linux only";
#endif
}

// =============================================================================
// The shared helpers
// =============================================================================

TEST(V11321Process, TeamsStayWithinTheMachine) {
    const std::vector<int> teams = v11321::teams();
    const int available = static_cast<int>(hw::available_threads());
    ASSERT_FALSE(teams.empty());
    EXPECT_EQ(teams.front(), 1);
    EXPECT_EQ(teams.back(), available);
    EXPECT_TRUE(std::adjacent_find(teams.begin(), teams.end(), std::greater_equal<>()) ==
                teams.end())
        << "not strictly ascending";
#ifdef _OPENMP
    // Under a tighter limit the list follows it.
    omp_set_num_threads(1);
    EXPECT_EQ(v11321::teams(), std::vector<int>{1});
    omp_set_num_threads(available);
    EXPECT_EQ(v11321::teams(), teams);
#endif
}

TEST(V11321Process, TheSharedCircuitsAreAsymmetricOnEverySimulator) {
    // What the suites count on: clbit 0 reads 1 in every shot and clbit n - 1
    // reads both values, so the two ends of a register cannot be exchanged
    // unseen. The rightmost character is clbit 0.
    constexpr int kShots = 200;
    constexpr std::uint64_t kSeed = 5;
    for (const int n : {3, 4, 5, 8}) {
        const std::vector<std::pair<const char*, QuantumCircuit>> circuits = {
            {"trajectory", v11321::trajectory(n, n)},
            {"trajectory, wide register", v11321::trajectory(n, n + 2)},
            {"terminal", v11321::terminal(n)},
        };
        for (const auto& [name, qc] : circuits) {
            for (const Backend& b : backends()) {
                SCOPED_TRACE(std::string(b.name) + ", " + name + ", n = " + std::to_string(n));
                int total = 0, bottom = 0, top = 0;
                for (const auto& [bits, count] : b.counts(qc, kShots, kSeed)) {
                    ASSERT_EQ(bits.size(), static_cast<std::size_t>(qc.n_clbits));
                    total += count;
                    if (bits[bits.size() - 1] == '1') bottom += count;
                    if (bits[bits.size() - static_cast<std::size_t>(n)] == '1') top += count;
                }
                EXPECT_EQ(total, kShots);
                EXPECT_EQ(bottom, kShots);
                EXPECT_GT(top, 0);
                EXPECT_LT(top, kShots);
            }
        }
    }
}

TEST(V11321Process, SameBitsTellsStatesApart) {
    Statevector sv(3), sv_other(3);
    EXPECT_TRUE(v11321::same_bits(sv, sv_other));
    // Written as bytes: under -ffast-math a compiler may drop the sign of a zero.
    const std::uint64_t negative_zero = std::uint64_t{1} << 63;
    std::memcpy(&sv_other.imag_parts[5], &negative_zero, sizeof negative_zero);
    EXPECT_FALSE(v11321::same_bits(sv, sv_other)) << "a negative zero is another bit pattern";

    DensityMatrix dm(2), dm_other(2);
    EXPECT_TRUE(v11321::same_bits(dm, dm_other));
    std::memcpy(&dm_other.data[1].real, &negative_zero, sizeof negative_zero);
    EXPECT_FALSE(v11321::same_bits(dm, dm_other));

    StabilizerState tableau(3), phase(3), row(3);
    EXPECT_TRUE(v11321::same_bits(tableau, phase));
    phase.apply_x(1);  // changes a sign only
    EXPECT_FALSE(v11321::same_bits(tableau, phase));
    // A Z only permutes signs of X rows: |000> is unchanged and its
    // destabilizer is not.
    row.apply_z(1);
    EXPECT_FALSE(v11321::same_bits(tableau, row)) << "the destabilizers were not compared";

    MPSState chain(3), gate(3);
    EXPECT_TRUE(v11321::same_bits(chain, gate));
    std::vector<MPSTensor> sites = gate.tensors();
    std::swap(sites[1].data[0], sites[1].data[1]);
    gate.set_tensors(std::move(sites));
    EXPECT_FALSE(v11321::same_bits(chain, gate));
}

TEST(V11321Process, TheSyntheticCostsAreCoherent) {
    const ThreadingCosts costs = v11321::costs_with(1e-6, 1e-9);
    EXPECT_EQ(detail::threading_costs_problem(costs), "");
    EXPECT_EQ(costs.team_sizes.back(), static_cast<int>(hw::available_threads()));
}

TEST(V11321Process, AScopedAffinityHoldsAndRestoresTheMask) {
#if defined(__linux__)
    cpu_set_t before, held, after;
    if (::sched_getaffinity(0, sizeof before, &before) != 0)
        GTEST_SKIP() << "the affinity mask cannot be read";
    std::size_t last = 0;
    for (int p = 0; p < CPU_SETSIZE; ++p)
        if (CPU_ISSET(p, &before)) last = static_cast<std::size_t>(p);
    {
        const v11321::ScopedAffinity one({last});
        if (!one.ok()) GTEST_SKIP() << "the affinity mask cannot be set";
        ASSERT_EQ(::sched_getaffinity(0, sizeof held, &held), 0);
        EXPECT_EQ(CPU_COUNT(&held), 1);
        EXPECT_TRUE(CPU_ISSET(last, &held));
    }
    ASSERT_EQ(::sched_getaffinity(0, sizeof after, &after), 0);
    EXPECT_TRUE(CPU_EQUAL(&before, &after));
#else
    EXPECT_FALSE(v11321::ScopedAffinity({0}).ok());
#endif
}

// =============================================================================
// The longest run
// =============================================================================

TEST(V11321Process, CliffordCountsIntMaxShots) {
    // Every int is a legal shot count, the largest included: a chunk sum that
    // passes it in 32 bits would lose shots. A Bell pair, so both outcomes are
    // drawn and no other is.
    constexpr int kShots = std::numeric_limits<int>::max();
    QuantumCircuit bell(2, 2);
    bell.h(0).cx(0, 1).measure(0, 0).measure(1, 1);
    const auto counts = CliffordSimulator().run(bell, kShots, 7).counts;
    std::int64_t total = 0;
    for (const auto& [bits, count] : counts) {
        EXPECT_TRUE(bits == "00" || bits == "11") << bits;
        EXPECT_GT(count, 0) << bits;
        total += count;
    }
    EXPECT_EQ(counts.size(), 2u);
    EXPECT_EQ(total, kShots);
}

// =============================================================================
// Two processes
// =============================================================================

// Run by SetFusionCostsGiveTwoProcessesTheSameBits, in a child.
TEST(V11321Child, PrintsItsFusedState) {
    if (std::getenv(kFusedStateRequest) == nullptr)
        GTEST_SKIP() << "only for the process another test starts";
    std::printf("%s%s\n", kFusedStateMark, fused_state_text().c_str());
}

TEST(V11321Process, SetFusionCostsGiveTwoProcessesTheSameBits) {
#if defined(__linux__)
    const std::string here = fused_state_text();
    const int available = static_cast<int>(hw::available_threads());
    for (const int threads : {1, available}) {
        const auto child = fused_state_of_a_child(threads);
        ASSERT_TRUE(child.has_value()) << "the child gave no state";
        EXPECT_TRUE(*child == here) << "a child with " << threads << " threads ends in other bits";
    }
#else
    GTEST_SKIP() << "the child is started through /proc, Linux only";
#endif
}

// =============================================================================
// What a call without placement asks the operating system
// =============================================================================
// Such a call needs its thread's mask only for workers that a placed call has
// bound, so a process that never places a team is to read none. The library's
// reads and changes of masks are counted by standing in for the two functions
// of the C library it makes them with; OpenMP's runtime does not go through
// them. A child does the work, since a process stays one that has placed a team.

namespace {
constexpr const char* kMaskCallsRequest = "V11321_COUNT_MASK_CALLS";
std::atomic<int> g_mask_reads{0};
std::atomic<int> g_mask_changes{0};
}  // namespace

#if defined(__linux__)
extern "C" int sched_getaffinity(pid_t thread, std::size_t bytes, cpu_set_t* mask) noexcept {
    g_mask_reads.fetch_add(1);
    const long got = ::syscall(SYS_sched_getaffinity, thread, bytes, mask);
    if (got < 0) return -1;
    std::memset(reinterpret_cast<char*>(mask) + got, 0, bytes - static_cast<std::size_t>(got));
    return 0;
}
extern "C" int sched_setaffinity(pid_t thread, std::size_t bytes, const cpu_set_t* mask) noexcept {
    g_mask_changes.fetch_add(1);
    return ::syscall(SYS_sched_setaffinity, thread, bytes, mask) < 0 ? -1 : 0;
}
#endif

// Run by OnlyAProcessThatHasPlacedATeamReadsItsMask, in a child.
TEST(V11321Child, CountsItsMaskCalls) {
    if (std::getenv(kMaskCallsRequest) == nullptr)
        GTEST_SKIP() << "only for the process another test starts";
    using detail::ScopedPlacement;
    using detail::TeamLayout;
    using v11321::placed_team;
    constexpr int kRegions = 5;
    const auto regions = [] {
        for (int i = 0; i < kRegions; ++i) (void)detail::region_placement(TeamLayout::Unplaced);
    };
    const auto without_placement = [&] {
        const ScopedPlacement placement(ThreadPlacement::None);
        regions();
    };
    const auto one_thread_gates = [] {
        Statevector small(2);
        for (int i = 0; i < kRegions; ++i) gates::apply_h(small, 0);
    };
    // 3^8 amplitudes, above the serial cut of 2^12.
    const auto qudit_run = [] {
        QuditStatevector q(8, 3);
        const std::vector<Complex128> identity = {{1, 0}, {0, 0}, {0, 0}, {0, 0}, {1, 0},
                                                  {0, 0}, {0, 0}, {0, 0}, {1, 0}};
        std::vector<QuditGateOp> gates;
        for (int i = 0; i < kRegions; ++i)
            gates.push_back({QuditGateOp::Type::SINGLE, i, -1, identity});
        (void)QuditSimulator::run(q, gates, 1);
    };
    const auto statevector_run = [] {
        StatevectorSimulator sim;
        sim.options.thread_placement = ThreadPlacement::None;
        sim.options.min_amplitudes_per_thread = 1;
        QuantumCircuit qc(10);
        for (int q = 0; q < qc.n_qubits; ++q) qc.ry(0.3 + q, q);
        (void)sim.run(qc, 0, 1);
    };
    const auto shot_run = [] {
        CliffordSimulator sim;
        sim.options.max_parallel_shots = 2;
        QuantumCircuit qc(3, 3);
        qc.h(0).measure(0, 0).cx(0, 1).measure(1, 1);
        (void)sim.run(qc, 4096, 1);
    };
    const auto reads = [](const std::function<void()>& work) {
        const int before = g_mask_reads.load();
        work();
        return g_mask_reads.load() - before;
    };

    const std::vector<std::pair<const char*, std::function<void()>>> all = {
        {"regions", regions},           {"without placement", without_placement},
        {"one-thread gates", one_thread_gates}, {"a qudit run", qudit_run},
        {"a statevector run", statevector_run}, {"a shot run", shot_run}};
    // What the library reads once in a process, the topology say, is read here.
    for (const auto& [name, work] : all) work();
    const int changes = g_mask_changes.load();
    for (const auto& [name, work] : all) EXPECT_EQ(reads(work), 0) << name;
    EXPECT_EQ(g_mask_changes.load(), changes);

    {
        const ScopedPlacement placement(ThreadPlacement::Auto);
        ASSERT_TRUE(placement.placed());
        detail::t_placement->hold();
        (void)placed_team(TeamLayout::Packed, 2);
    }
    EXPECT_EQ(reads(regions), kRegions) << "each is a call of its own";
    EXPECT_EQ(reads(without_placement), 1);
    EXPECT_EQ(reads(one_thread_gates), 0);
    EXPECT_EQ(reads(qudit_run), 1);
    EXPECT_EQ(reads(statevector_run), 1);
    EXPECT_EQ(reads(shot_run), 1);
    // The team that starts decides, not the one the grain asks for: under a
    // grain of 1 every state is worth a team, and one of a few groups or of
    // less than a block still runs on one thread.
    const detail::ScopedParallelGrain grain(1);
    for (const auto& [qubits, expected] : {std::pair{3, 0}, std::pair{10, 1}}) {
        SCOPED_TRACE(std::to_string(qubits) + " qubits");
        Statevector state(qubits);
        EXPECT_EQ(reads([&] { gates::apply_ry(state, 0, 0.3); }), expected);
        EXPECT_EQ(reads([&] { gates::apply_mcp(state, {0, 1}, 0.3); }), expected);
    }
    // The worker is released by now, and the mask has not changed.
    (void)placed_team(TeamLayout::Unplaced, 2);
    const int released = g_mask_changes.load();
    for (int i = 0; i < kRegions; ++i) (void)placed_team(TeamLayout::Unplaced, 2);
    EXPECT_EQ(g_mask_changes.load(), released);
}

TEST(V11321Process, OnlyAProcessThatHasPlacedATeamReadsItsMask) {
#if defined(__linux__)
    if (const std::string why = v11321::no_placement_here(); !why.empty()) GTEST_SKIP() << why;
    if (hw::available_threads() < 2) GTEST_SKIP() << "one thread has no team";
    const std::string request = std::string(kMaskCallsRequest) + "=1";
    std::vector<char*> environment{const_cast<char*>(request.c_str())};
    for (char** setting = environ; *setting != nullptr; ++setting) environment.push_back(*setting);
    environment.push_back(nullptr);
    std::string program = "/proc/self/exe";
    std::string filter = "--gtest_filter=V11321Child.CountsItsMaskCalls";
    char* argv[] = {program.data(), filter.data(), nullptr};
    pid_t child = 0;
    ASSERT_EQ(::posix_spawn(&child, program.c_str(), nullptr, nullptr, argv, environment.data()), 0);
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << "the child's own output says why";
#else
    GTEST_SKIP() << "thread placement needs Linux";
#endif
}

// =============================================================================
// The theta harvest of a build made for it
// =============================================================================
// LINDBLAD_MPS_THETA_HARVEST counts every split of an MPS run by its shape and
// writes the counts as the process ends. A child does the run, since shot
// threads that got in each other's way there would end the process.

namespace {
constexpr const char* kHarvestRequest = "LINDBLAD_V11321_HARVEST_TEAM";
}

// Run by ShotThreadsAreAllCountedInTheHarvest, in a child.
TEST(V11321Child, WalksShotsForTheHarvest) {
    const char* const team = std::getenv(kHarvestRequest);
    if (team == nullptr) GTEST_SKIP() << "only for the process another test starts";
#if defined(__linux__)
    // Counts shared without a lock can leave the harvest's map with a loop in
    // it: the walk of it then never ends, and neither does the file it writes.
    // The child takes under a second and its largest file a few kilobytes.
    const rlimit largest_file{rlim_t{1} << 20, rlim_t{1} << 20};
    ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &largest_file), 0);
    ::alarm(60);
#endif
    QuantumCircuit qc(8, 8);
    qc.h(0);
    qc.measure(0, 0);
    for (int layer = 0; layer < 4; ++layer) {
        for (int q = 0; q < 8; ++q) qc.ry(0.3 + 0.2 * q + layer, q);
        for (int q = 0; q + 1 < 8; ++q) qc.cx(q, q + 1);
    }
    for (int q = 0; q < 8; ++q) qc.measure(q, q);
    MPSSimulator sim;
    sim.options.max_parallel_shots = std::atoi(team);
    (void)sim.run(qc, 16, 4000, 7);
}

TEST(V11321Process, ShotThreadsAreAllCountedInTheHarvest) {
#if !defined(LINDBLAD_MPS_THETA_HARVEST)
    GTEST_SKIP() << "a build without LINDBLAD_MPS_THETA_HARVEST";
#elif !defined(__linux__) || !defined(__GLIBC__)
    GTEST_SKIP() << "the child is started through /proc, Linux with glibc only";
#else
    const int all = static_cast<int>(hw::available_threads());
    if (all < 2) GTEST_SKIP() << "one thread shares its counts with nobody";
    // What the harvest of a run on `team` shot threads says it counted; empty
    // when the child did not end well.
    const auto harvested = [](int team) -> std::string {
        const v11311::TempDir dir("harvest");
        posix_spawn_file_actions_t actions;
        ::posix_spawn_file_actions_init(&actions);
        ::posix_spawn_file_actions_addchdir_np(&actions, dir.path().c_str());
        ::posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null", O_WRONLY, 0);
        const std::string request = std::string(kHarvestRequest) + "=" + std::to_string(team);
        std::vector<char*> environment{const_cast<char*>(request.c_str())};
        for (char** setting = environ; *setting != nullptr; ++setting) environment.push_back(*setting);
        environment.push_back(nullptr);
        std::string program = "/proc/self/exe";
        std::string filter = "--gtest_filter=V11321Child.WalksShotsForTheHarvest";
        char* argv[] = {program.data(), filter.data(), nullptr};
        pid_t child = 0;
        const int spawned =
            ::posix_spawn(&child, program.c_str(), &actions, nullptr, argv, environment.data());
        ::posix_spawn_file_actions_destroy(&actions);
        int status = 0;
        if (spawned != 0 || ::waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
            WEXITSTATUS(status) != 0)
            return {};
        std::ifstream shapes(dir.path() / "theta_harvest" / "shapes.txt");
        return {std::istreambuf_iterator<char>(shapes), {}};
    };
    const std::string one = harvested(1);
    ASSERT_FALSE(one.empty()) << "one shot thread left no harvest";
    for (int run = 0; run < 3; ++run) {
        const std::string shared = harvested(all);
        ASSERT_FALSE(shared.empty()) << "the process of " << all << " shot threads did not end well";
        ASSERT_EQ(shared, one) << "splits were lost";
    }
#endif
}

// =============================================================================
// Under OMP_WAIT_POLICY=passive
// =============================================================================

TEST(V11321Passive, TheMeasuredBlockTimeIsZero) {
    if (!environment_is("OMP_WAIT_POLICY", "passive"))
        GTEST_SKIP() << "OMP_WAIT_POLICY=passive is not set";
    const ThreadingCosts costs = detail::measure_threading_costs(detail::ThreadingParts::Region);
    if (!costs.block_time_ms.has_value())
        GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
    EXPECT_EQ(*costs.block_time_ms, 0);
}

TEST(V11321Passive, AColdRegionIsMeasuredWithoutAsking) {
    if (!environment_is("OMP_WAIT_POLICY", "passive"))
        GTEST_SKIP() << "OMP_WAIT_POLICY=passive is not set";
    if (!detail::worker_spin_seconds())
        GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
    EXPECT_TRUE(detail::threading_cold_regions_quick());
    const ThreadingCosts costs = StatevectorSimulator::measured_threading_costs();
    EXPECT_EQ(detail::threading_costs_problem(costs), "");
    ASSERT_EQ(costs.cold_region_seconds.size(), costs.team_sizes.size());
    for (const double seconds : costs.cold_region_seconds) {
        EXPECT_TRUE(std::isfinite(seconds));
        EXPECT_GT(seconds, 0.0);
    }
}

// =============================================================================
// Under KMP_BLOCKTIME=infinite
// =============================================================================

TEST(V11321Endless, WorkersThatNeverSleepHaveNoColdRegion) {
    if (!environment_is("KMP_BLOCKTIME", "infinite"))
        GTEST_SKIP() << "KMP_BLOCKTIME=infinite is not set";
    const ThreadingCosts region = detail::measure_threading_costs(detail::ThreadingParts::Region);
    if (!region.block_time_ms.has_value())
        GTEST_SKIP() << "this OpenMP runtime does not say how long a worker spins";
    EXPECT_EQ(*region.block_time_ms, std::numeric_limits<int>::max());
    EXPECT_FALSE(detail::threading_cold_regions_quick());
    EXPECT_FALSE(detail::worker_spin_seconds().has_value());
    // Asked for by name, there is still nothing to wait for.
    const ThreadingCosts costs = StatevectorSimulator::measured_threading_costs(true);
    EXPECT_TRUE(costs.cold_region_seconds.empty());
    EXPECT_EQ(detail::threading_costs_problem(costs), "");
}

// =============================================================================
// Under OMP_PLACES=cores OMP_PROC_BIND=close
// =============================================================================

TEST(V11321Bound, TheRuntimeHasPlacesAndBindsToThem) {
    if (!environment_is("OMP_PLACES", "cores") || !environment_is("OMP_PROC_BIND", "close"))
        GTEST_SKIP() << "OMP_PLACES=cores and OMP_PROC_BIND=close are not set";
#if defined(_OPENMP) && _OPENMP >= 201511
    if (omp_get_num_places() == 0) GTEST_SKIP() << "this OpenMP runtime gives no places here";
    EXPECT_EQ(omp_get_proc_bind(), omp_proc_bind_close);
#else
    GTEST_SKIP() << "no OpenMP with places in this build";
#endif
}

TEST(V11321Bound, ADomainOffersItsPlacesNotTheCallersOwn) {
    if (!environment_is("OMP_PLACES", "cores") || !environment_is("OMP_PROC_BIND", "close"))
        GTEST_SKIP() << "OMP_PLACES=cores and OMP_PROC_BIND=close are not set";
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
    if (omp_get_num_places() == 0) GTEST_SKIP() << "this OpenMP runtime gives no places here";
    if (hw::llc_domains().empty()) GTEST_SKIP() << "the L3 domains are not known here";
    std::vector<int> placed;
    for (int p = 0; p < omp_get_num_places(); ++p) {
        std::vector<int> ids(static_cast<std::size_t>(omp_get_place_num_procs(p)));
        omp_get_place_proc_ids(p, ids.data());
        placed.insert(placed.end(), ids.begin(), ids.end());
    }
    std::size_t most = 0;
    for (const auto& domain : hw::llc_domains())
        most = std::max(most, static_cast<std::size_t>(std::count_if(
                                  placed.begin(), placed.end(), [&](int id) {
                                      return std::binary_search(domain.begin(), domain.end(),
                                                                static_cast<std::size_t>(id));
                                  })));
    // The runtime binds the calling thread to one place when a region starts.
    int joined = 0;
#pragma omp parallel reduction(+ : joined)
    joined += 1;
    ASSERT_GE(joined, 1);
    EXPECT_EQ(hw::threads_per_llc(), most);
    std::vector<bool> allowed;
    ASSERT_TRUE(detail::team_processors(allowed));
    EXPECT_EQ(static_cast<std::size_t>(std::count(allowed.begin(), allowed.end(), true)),
              placed.size());
    for (const int id : placed) {
        ASSERT_LT(static_cast<std::size_t>(id), allowed.size());
        EXPECT_TRUE(allowed[static_cast<std::size_t>(id)]) << "processor " << id;
    }
#else
    GTEST_SKIP() << "no OpenMP with places in this build";
#endif
}

TEST(V11321Bound, TheCallersBindingIsKept) {
    if (!environment_is("OMP_PLACES", "cores") || !environment_is("OMP_PROC_BIND", "close"))
        GTEST_SKIP() << "OMP_PLACES=cores and OMP_PROC_BIND=close are not set";
#if defined(__linux__) && defined(_OPENMP) && _OPENMP >= 201511
    if (omp_get_proc_bind() == omp_proc_bind_false) GTEST_SKIP() << "this runtime binds nothing here";
    const int all = omp_get_max_threads();
    const std::vector<v11321::Processors> before = v11321::callers_team(all);
    const QuantumCircuit qc = v11321::terminal(14);
    StatevectorSimulator sv;
    const ExecutionReport s = sv.run(qc, 100, 7).execution;
    EXPECT_EQ(v11321::name_of(s.placement), "CallerBinding");
    EXPECT_FALSE(s.placement_per_core);
    for (const KernelTeamUse& use : s.kernel_teams) EXPECT_EQ(use.packed + use.spread, 0u);
    DensityMatrixSimulator dm;
    EXPECT_EQ(v11321::name_of(dm.run(v11321::terminal(6), NoiseModel{}, 100, 7).execution.placement),
              "CallerBinding");
    EXPECT_EQ(v11321::callers_team(all), before) << "a thread was moved off its place";
#else
    GTEST_SKIP() << "no OpenMP with places in this build";
#endif
}
