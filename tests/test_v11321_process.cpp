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
// binary is run three times by CTest: as it is, under OMP_WAIT_POLICY=passive
// for the suites named V11321Passive*, and under OMP_PLACES=cores with
// OMP_PROC_BIND=close for those named V11321Bound*. Each of those suites skips
// when its environment is not set, so the plain run stays green.
//
// The circuits, teams and comparisons every 1.1.32.1 suite relies on
// (v11321_helpers.hpp) are checked here too.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/observation.hpp"
#include "lindblad/observers.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/types.hpp"
#include "v11311_helpers.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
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
    sv_other.imag_parts[5] = -0.0;
    EXPECT_FALSE(v11321::same_bits(sv, sv_other)) << "a negative zero is another bit pattern";

    DensityMatrix dm(2), dm_other(2);
    EXPECT_TRUE(v11321::same_bits(dm, dm_other));
    dm_other.data[1] = Complex128(-0.0, 0.0);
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
