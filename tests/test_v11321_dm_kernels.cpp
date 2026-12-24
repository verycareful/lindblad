// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.


// 1.1.32.1 - the passes of the density-matrix simulator against a direct
// matrix product, and the same bits on every team.
//
// A pass is given its matrix in the kernels' own index order: sub-index bit j
// is the state of the j-th target from the last.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/detail/dm_groups.hpp"
#include "lindblad/detail/dm_kernels.hpp"
#include "lindblad/detail/dm_team.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "v11321_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace lindblad;
using detail::ScopedDmTeam;
using detail::ScopedThreadCap;
using v11321::same_bits;
using v11321::teams;

namespace {

using C = std::complex<double>;
constexpr const char* kContext = "V11321DmKernels";

using Entries = std::vector<Complex128>;

C value(const Complex128& e) { return {e.real, e.imag}; }

// n x n random entries, `zeros` in four of them exactly zero.
Entries random_matrix(std::size_t n, unsigned zeros, std::mt19937_64& rng) {
    std::normal_distribution<double> part;
    Entries out(n * n);
    for (Complex128& e : out)
        if (rng() % 4 >= zeros) e = Complex128(part(rng), part(rng));
    return out;
}

// =============================================================================
// Pass - one kernel, and the product it stands for
// =============================================================================
enum class Pass { Ket, Bra, Channel };

constexpr Pass kPasses[] = {Pass::Ket, Pass::Bra, Pass::Channel};

std::string name(Pass pass) {
    switch (pass) {
        case Pass::Ket: return "ket";
        case Pass::Bra: return "bra";
        case Pass::Channel: return "channel";
    }
    return {};
}

struct Targets {
    std::vector<int> qubits;

    std::size_t members() const { return std::size_t{1} << qubits.size(); }

    // The sub-index an index holds, and the index with it replaced by `sub`.
    std::size_t sub(std::size_t index) const {
        std::size_t out = 0;
        for (const int q : qubits) out = out << 1 | ((index >> q) & 1);
        return out;
    }
    std::size_t with(std::size_t index, std::size_t sub) const {
        for (std::size_t j = 0; j < qubits.size(); ++j) {
            const std::size_t bit = std::size_t{1} << qubits[qubits.size() - 1 - j];
            index = ((sub >> j) & 1) != 0 ? index | bit : index & ~bit;
        }
        return index;
    }
};

// The members one new entry is summed over.
std::size_t terms(Pass pass, const Targets& t) {
    return pass == Pass::Channel ? t.members() * t.members() : t.members();
}

void apply(Pass pass, Entries& rho, int n, const Entries& m, const Targets& t) {
    const std::size_t dim = std::size_t{1} << n;
    std::vector<std::size_t> sub_off, bg;
    detail::dm_build_tables(n, dim, t.qubits, sub_off, bg);
    const auto kernel = pass == Pass::Ket   ? detail::dm_ket_apply_inplace
                        : pass == Pass::Bra ? detail::dm_bra_apply_inplace
                                            : detail::dm_superop_apply_inplace;
    kernel(rho.data(), m, sub_off, bg, t.members(), dim);
}

// `got` is the pass on `rho`, each entry within the rounding of its own sum:
// about one unit in the last place of the summed magnitudes per term.
void expect_product(Pass pass, const Entries& got, const Entries& rho, int n, const Entries& m,
                    const Targets& t) {
    const std::size_t dim = std::size_t{1} << n;
    const std::size_t d = t.members();
    const std::size_t width = terms(pass, t);
    const double unit = 4.0 * static_cast<double>(width + 2) * std::numeric_limits<double>::epsilon();
    for (std::size_t r = 0; r < dim; ++r) {
        for (std::size_t c = 0; c < dim; ++c) {
            C want = 0.0;
            double magnitude = 0.0;
            for (std::size_t s = 0; s < width; ++s) {
                C term;
                if (pass == Pass::Ket) {
                    term = value(m[t.sub(r) * d + s]) * value(rho[t.with(r, s) * dim + c]);
                } else if (pass == Pass::Bra) {
                    term = value(rho[r * dim + t.with(c, s)]) * std::conj(value(m[t.sub(c) * d + s]));
                } else {
                    term = value(m[(t.sub(r) * d + t.sub(c)) * width + s]) *
                           value(rho[t.with(r, s / d) * dim + t.with(c, s % d)]);
                }
                want += term;
                magnitude += std::abs(term);
            }
            ASSERT_LE(std::abs(value(got[r * dim + c]) - want), unit * magnitude)
                << "entry " << r << ", " << c;
        }
    }
}

bool same_bytes(const Entries& a, const Entries& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(Complex128)) == 0;
}

// The pass on one thread against the product, and on every team against the
// one thread.
void expect_pass(Pass pass, int n, const Targets& t, unsigned zeros, std::mt19937_64& rng) {
    std::string trace = name(pass) + " on";
    for (const int q : t.qubits) trace += " " + std::to_string(q);
    SCOPED_TRACE(trace + " of " + std::to_string(n) + ", " + std::to_string(zeros) + " in 4 entries zero");
    const Entries rho = random_matrix(std::size_t{1} << n, 0, rng);
    const Entries m = random_matrix(terms(pass, t), zeros, rng);
    const ScopedDmTeam grain(1, {}, 0);
    Entries serial = rho;
    {
        const ScopedThreadCap one(1, kContext);
        apply(pass, serial, n, m, t);
    }
    expect_product(pass, serial, rho, n, m, t);
    for (const int team : teams()) {
        const ScopedThreadCap cap(team, kContext);
        Entries got = rho;
        apply(pass, got, n, m, t);
        ASSERT_TRUE(same_bytes(got, serial)) << team << " threads";
    }
}

std::vector<int> scattered(int n, int k, std::mt19937_64& rng) {
    std::vector<int> qubits(static_cast<std::size_t>(n));
    std::iota(qubits.begin(), qubits.end(), 0);
    std::shuffle(qubits.begin(), qubits.end(), rng);
    qubits.resize(static_cast<std::size_t>(k));
    return qubits;
}

// =============================================================================
// A noisy run
// =============================================================================

NoiseModel noise(int n) {
    NoiseModel out;
    out.add_all_qubit_quantum_error(NoiseChannels::amplitude_damping(0.03), "h");
    out.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.02), "rx");
    out.add_all_qubit_quantum_error(NoiseChannels::depolarizing(0.04, 2), "cx");
    for (int q = 0; q < n; ++q) out.add_readout_error(ReadoutError{0.02, 0.05}, q);
    return out;
}

// Gates of one to three qubits, a permutation, a phase on three qubits and
// noise on one and two, reaching the lowest and the highest qubit.
QuantumCircuit noisy_circuit(int n, bool measured_midway) {
    QuantumCircuit qc(n, n);
    for (int q = 0; q < n; ++q) qc.h(q).rx(0.3 + 0.2 * q, q);
    for (int q = 0; q + 1 < n; ++q) qc.cx(q, q + 1);
    qc.u(0.7, -1.1, 2.3, 1);
    qc.ccx(0, n - 1, 1);
    qc.mcx({0, 1}, n - 1);
    qc.mcp(0.9, {0, 2, n - 1});
    if (measured_midway) qc.measure(0, 0);
    qc.rx(1.2, 0).cx(n - 1, 0).rzz(0.8, 1, n - 1);
    for (int q = 0; q < n; ++q) qc.measure(q, q);
    return qc;
}

struct Rule {
    std::string name;
    std::function<void(DensityMatrixSimulator::Options&)> set;
};

std::vector<Rule> thread_rules() {
    using Options = DensityMatrixSimulator::Options;
    std::vector<Rule> out;
    for (const int team : teams())
        out.push_back({"grain 1 on " + std::to_string(team), [team](Options& o) {
                           o.min_amplitudes_per_thread = 1;
                           o.max_parallel_threads = team;
                       }});
    out.push_back({"automatic", [](Options&) {}});
    out.push_back({"a grain nothing reaches",
                   [](Options& o) { o.min_amplitudes_per_thread = std::size_t{1} << 60; }});
    // A region that costs next to nothing, so every pass takes a team.
    out.push_back({"set costs", [](Options& o) { o.threading_costs = v11321::costs_with(1e-12, 1e-9); }});
    return out;
}

SparsePauliOp observable(int n) {
    std::vector<PauliString> strings;
    std::mt19937_64 rng(0xD7);
    for (int t = 0; t < 12; ++t) {
        std::string label(static_cast<std::size_t>(n), 'I');
        for (char& p : label) p = "IXYZ"[rng() % 4];
        strings.push_back(PauliString(label, Complex128(0.5 + 0.1 * t, 0.0)));
    }
    return SparsePauliOp(strings);
}

std::uint64_t bits(double v) { return std::bit_cast<std::uint64_t>(v); }

}  // namespace

// =============================================================================
// Passes
// =============================================================================

// One and two targets everywhere they can lie: runs of 1, 2, 4 and more
// consecutive groups, and registers with fewer groups than are taken at once.
TEST(V11321DmKernels, EveryTargetPositionIsTheMatrixProduct) {
    std::mt19937_64 rng(0xD1);
    for (int n = 1; n <= 5; ++n) {
        for (const Pass pass : kPasses) {
            for (int a = 0; a < n; ++a) {
                expect_pass(pass, n, Targets{{a}}, 0, rng);
                for (int b = 0; b < n; ++b) {
                    if (b == a) continue;
                    expect_pass(pass, n, Targets{{a, b}}, 0, rng);
                    expect_pass(pass, n, Targets{{a, b}}, 3, rng);
                }
                if (HasFatalFailure()) return;
            }
        }
    }
}

// Up to the widest group that is held on the stack and one above it, where a
// thread is given room on the heap.
TEST(V11321DmKernels, EveryWidthIsTheMatrixProduct) {
    std::mt19937_64 rng(0xD2);
    const auto widest = [](Pass pass) { return pass == Pass::Channel ? 4 : 7; };
    for (const Pass pass : kPasses) {
        const Targets above{scattered(widest(pass), widest(pass), rng)};
        ASSERT_GT(terms(pass, above), detail::kStackMembers);
        const Targets below{scattered(widest(pass), widest(pass) - 1, rng)};
        ASSERT_LE(terms(pass, below), detail::kStackMembers);
        for (int k = 0; k <= widest(pass); ++k) {
            for (const int extra : {0, 1, 2}) {
                const int n = std::max(k + extra, 1);
                if (n > 8) continue;
                for (const unsigned zeros : {0u, 3u})
                    expect_pass(pass, n, Targets{scattered(n, k, rng)}, zeros, rng);
                if (HasFatalFailure()) return;
            }
        }
    }
}

// =============================================================================
// Runs
// =============================================================================

TEST(V11321DmKernels, ANoisyRunHasTheSameBitsUnderEveryThreadRule) {
    for (const int n : {4, 6, 8}) {
        const SparsePauliOp op = observable(n);
        for (const bool measured_midway : {false, true}) {
            const QuantumCircuit qc = noisy_circuit(n, measured_midway);
            const auto run = [&](const Rule* rule) {
                DensityMatrixSimulator sim;
                sim.options.max_parallel_shots = 1;  // the kernels have the threads
                if (rule != nullptr) rule->set(sim.options);
                else sim.options.max_parallel_threads = 1;
                return sim.run(qc, noise(n), 40, 99);
            };
            const auto serial = run(nullptr);
            for (const Rule& rule : thread_rules()) {
                SCOPED_TRACE(rule.name + ", " + std::to_string(n) + " qubits" +
                             (measured_midway ? ", measured midway" : ""));
                const auto got = run(&rule);
                EXPECT_EQ(got.counts, serial.counts);
                EXPECT_TRUE(same_bits(got.final_state, serial.final_state));
            }

            const ScopedDmTeam grain(1, {}, 0);
            std::uint64_t want = 0;
            for (const int team : teams()) {
                const ScopedThreadCap cap(team, kContext);
                const std::uint64_t got = bits(serial.final_state.expectation_value_sparse(op));
                if (team == 1) want = got;
                EXPECT_EQ(got, want) << team << " threads";
            }
        }
    }
}

// =============================================================================
// Pauli traces
// =============================================================================

TEST(V11321DmKernels, APauliTraceIsTheSerialSum) {
    std::mt19937_64 rng(0xD4);
    const ScopedDmTeam grain(1, {}, 0);
    for (int n = 1; n <= 9; ++n) {
        const std::size_t dim = std::size_t{1} << n;
        const Entries rho = random_matrix(dim, 0, rng);
        for (int repeat = 0; repeat < 6; ++repeat) {
            const std::size_t flip = repeat == 0 ? 0 : rng() % dim;
            const std::size_t sign = repeat == 1 ? 0 : rng() % dim;
            SCOPED_TRACE(testing::Message() << n << " qubits, flips " << flip << ", signs " << sign);
            C want = 0.0;
            double magnitude = 0.0;
            for (std::size_t r = 0; r < dim; ++r) {
                const C entry = value(rho[r * dim + (r ^ flip)]);
                want += std::popcount(r & sign) % 2 != 0 ? -entry : entry;
                magnitude += std::abs(entry);
            }
            const double tolerance =
                2.0 * static_cast<double>(dim) * std::numeric_limits<double>::epsilon() * magnitude;
            detail::DmPauliTrace serial;
            for (const int team : teams()) {
                const ScopedThreadCap cap(team, kContext);
                const auto got = detail::dm_pauli_term_trace(rho.data(), dim, flip, sign);
                if (team == 1) serial = got;
                EXPECT_NEAR(got.re, want.real(), tolerance);
                EXPECT_NEAR(got.im, want.imag(), tolerance);
                EXPECT_EQ(bits(got.re), bits(serial.re)) << team << " threads";
                EXPECT_EQ(bits(got.im), bits(serial.im)) << team << " threads";
            }
        }
    }
}

// Every entry read is on the diagonal, so I on every qubit gives the trace and
// a Z anywhere cancels it.
TEST(V11321DmKernels, StringsOfIAndZReadTheTraceOfTheIdentity) {
    for (int n = 1; n <= 7; ++n) {
        const std::size_t dim = std::size_t{1} << n;
        Entries identity(dim * dim);
        for (std::size_t i = 0; i < dim; ++i) identity[i * dim + i] = Complex128(1.0, 0.0);
        for (std::size_t sign = 0; sign < dim; ++sign) {
            const auto got = detail::dm_pauli_term_trace(identity.data(), dim, 0, sign);
            EXPECT_EQ(got.re, sign == 0 ? static_cast<double>(dim) : 0.0) << sign;
            EXPECT_EQ(got.im, 0.0) << sign;
        }
    }
}
