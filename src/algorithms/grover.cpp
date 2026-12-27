// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/algorithms.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/qudit/qudit_backend.hpp"
#include "lindblad/qudit/qudit_density_matrix.hpp"
#include "lindblad/detail/qudit_mps_run.hpp"
#include "lindblad/qudit/qudit_mps.hpp"
#include "lindblad/qudit/qudit_clifford.hpp"
#include "lindblad/qudit/qudit_noise_model.hpp"

#include <cmath>
#include <map>
#include <random>
#include <vector>

namespace lindblad {
namespace algorithms {

QuantumCircuit Grover::build_circuit(
    const QuantumCircuit& oracle,
    int num_iterations
) {
    int nq = oracle.n_qubits;

    if (num_iterations < 0) {
        // Exact-angle optimum: theta = asin(1/sqrt(N)), r* = round(pi/(4*theta) - 1/2).
        // The rounded textbook pi/4*sqrt(N) over-shoots for small N (N = 4:
        // 2 iterations instead of the optimal 1, success 0.25 instead of 1.0).
        // Mirrors qudit_grover_auto_iters below. Fixes issue #32.
        const double theta =
            std::asin(1.0 / std::sqrt(static_cast<double>(1 << nq)));
        num_iterations = static_cast<int>(std::round(PI / (4.0 * theta) - 0.5));
        if (num_iterations < 1) num_iterations = 1;
    }

    QuantumCircuit qc(nq);

    for (int q = 0; q < nq; ++q) qc.h(q);

    for (int iter = 0; iter < num_iterations; ++iter) {
        for (const auto& inst : oracle.instructions)
            qc.instructions.push_back(inst);

        // Diffusion operator: 2|s><s| - I
        for (int q = 0; q < nq; ++q) qc.h(q);
        for (int q = 0; q < nq; ++q) qc.x(q);

        if (nq >= 2) {
            // Diffusion phase flip: H-wrapped multi-controlled X on qubit nq-1,
            // controlled on qubits 0..nq-2. A native MCX
            // (a two-amplitude swap) instead of a dense 2^n x 2^n matrix built
            // per iteration. mcx with 1 control reduces to CX, 2 to CCX, so
            // this covers every nq >= 2 uniformly.
            qc.h(nq - 1);
            std::vector<int> controls;
            controls.reserve(static_cast<size_t>(nq - 1));
            for (int c = 0; c < nq - 1; ++c) controls.push_back(c);
            qc.mcx(controls, nq - 1);
            qc.h(nq - 1);
        }

        for (int q = 0; q < nq; ++q) qc.x(q);
        for (int q = 0; q < nq; ++q) qc.h(q);
    }

    return qc;
}

Grover::Result Grover::search(
    const QuantumCircuit& oracle,
    int num_iterations,
    int shots,
    uint64_t seed
) {
    // Resolve auto-iteration count before calling build_circuit so that
    // result.num_iterations reflects what the circuit was actually built with.
    // Note: the default formula assumes a single marked item. For k solutions
    // the optimal count is round(π/4 · √(2^n / k)); pass num_iterations
    // explicitly when k > 1.
    int nq = oracle.n_qubits;
    if (num_iterations < 0) {
        // Exact-angle optimum, kept in lockstep with build_circuit (issue #32).
        const double theta =
            std::asin(1.0 / std::sqrt(static_cast<double>(1 << nq)));
        num_iterations = static_cast<int>(std::round(PI / (4.0 * theta) - 0.5));
        if (num_iterations < 1) num_iterations = 1;
    }

    auto circuit = build_circuit(oracle, num_iterations);
    circuit.measure_all();

    StatevectorSimulator sim;
    auto sim_result = sim.run(circuit, shots, seed);

    Result result;
    int max_count = 0;
    for (const auto& [bits, count] : sim_result.counts) {
        if (count > max_count) {
            max_count = count;
            result.solution = bits;
        }
    }
    result.probability = static_cast<double>(max_count) / shots;
    result.num_iterations = num_iterations;

    return result;
}

// =============================================================================
// QuditGrover
// =============================================================================

namespace {
// Exact optimal Grover iteration count: minimises |(2R+1)θ - π/2| where sin(θ)=1/√N.
// Approximation round(π/4·√N) is inaccurate for small N (e.g. N=4→gives 2, optimal=1).
int qudit_grover_auto_iters(int n, int d) {
    const double N = std::pow(static_cast<double>(d), static_cast<double>(n));
    const double theta = std::asin(1.0 / std::sqrt(N));
    return std::max(1, static_cast<int>(std::round(PI / (4.0 * theta) - 0.5)));
}

// The search both entry points run, on arguments they have checked. Each brings
// a QuditMpsRun of its own, so a message names the function the caller called.
//
// is_marked = whether the oracle marks a state, by its digits
// mps_run   = the options of the call's chains, and what they lost
QuditGrover::Result run_qudit_grover(
    int n, int d,
    const std::function<bool(const std::vector<int>&)>& is_marked,
    int num_iterations, int shots, uint64_t seed,
    QuditBackend backend, const QuditNoiseModel* noise,
    detail::QuditMpsRun& mps_run)
{
    if (shots < 1) shots = 1;

    if (backend == QuditBackend::CLIFFORD)
        throw std::invalid_argument(
            "QuditGrover: CLIFFORD backend is not supported "
            "(Grover's phase oracle applies -1 to marked states, which is non-Clifford)");

    if (num_iterations < 0) num_iterations = qudit_grover_auto_iters(n, d);

    const auto oracle_phase = [&](const std::vector<int>& digits) -> Complex128 {
        return is_marked(digits) ? Complex128(-1.0, 0.0) : Complex128(1.0, 0.0);
    };
    const auto diffusion_phase = [](const std::vector<int>& digits) -> Complex128 {
        for (int x : digits)
            if (x != 0) return Complex128(-1.0, 0.0);
        return Complex128(1.0, 0.0);
    };
    const auto F  = qudit_gates::qft_matrix(d);
    const auto Fd = qudit_gates::iqft_matrix(d);

    std::mt19937_64 rng(seed == 0
        ? static_cast<uint64_t>(std::random_device{}())
        : seed);
    std::map<std::vector<int>, int> counts;

    // ── DENSITY_MATRIX path ──────────────────────────────────────────────────
    if (backend == QuditBackend::DENSITY_MATRIX) {
        for (int shot = 0; shot < shots; ++shot) {
            QuditDensityMatrix dm(n, d);
            for (int q = 0; q < n; ++q) dm.apply_1qudit(q, F);
            for (int iter = 0; iter < num_iterations; ++iter) {
                dm.apply_phase_oracle(oracle_phase);
                for (int q = 0; q < n; ++q) dm.apply_1qudit(q, Fd);
                dm.apply_phase_oracle(diffusion_phase);
                for (int q = 0; q < n; ++q) dm.apply_1qudit(q, F);
            }
            if (noise) dm.apply_noise(*noise);
            counts[dm.measure(rng())]++;
        }
    }
    // ── MPS path ─────────────────────────────────────────────────────────────
    else if (backend == QuditBackend::MPS) {
        for (int shot = 0; shot < shots; ++shot) {
            QuditMPS mps = mps_run.chain(n, d);
            for (int q = 0; q < n; ++q) mps.apply_1qudit(q, F);
            for (int iter = 0; iter < num_iterations; ++iter) {
                mps.apply_phase_oracle(oracle_phase);
                for (int q = 0; q < n; ++q) mps.apply_1qudit(q, Fd);
                mps.apply_phase_oracle(diffusion_phase);
                for (int q = 0; q < n; ++q) mps.apply_1qudit(q, F);
            }
            mps_run.record(mps);
            counts[mps.measure(rng())]++;
        }
    }
    // ── STATEVECTOR path (default) ───────────────────────────────────────────
    else {
        const detail::ScopedCallersMask callers;
        for (int shot = 0; shot < shots; ++shot) {
            QuditStatevector sv(n, d);
            for (int q = 0; q < n; ++q) sv.apply_1qudit(q, F);
            for (int iter = 0; iter < num_iterations; ++iter) {
                sv.apply_phase_oracle(oracle_phase);
                for (int q = 0; q < n; ++q) sv.apply_1qudit(q, Fd);
                sv.apply_phase_oracle(diffusion_phase);
                for (int q = 0; q < n; ++q) sv.apply_1qudit(q, F);
            }
            counts[sv.measure(rng())]++;
        }
    }

    QuditGrover::Result result;
    result.num_iterations = num_iterations;
    result.d = d;
    result.n = n;
    result.loss = mps_run.finish();
    int max_count = 0;
    for (const auto& [outcome, count] : counts) {
        if (count > max_count) {
            max_count = count;
            result.solution = outcome;
        }
    }
    result.probability = static_cast<double>(max_count) / static_cast<double>(shots);
    return result;
}
} // anonymous namespace

QuditGrover::Result QuditGrover::search(
    int n, int d,
    const std::vector<int>& target,
    int num_iterations, int shots, uint64_t seed,
    QuditBackend backend, const QuditNoiseModel* noise,
    const QuditMPSOptions& mps_options)
{
    detail::QuditMpsRun mps_run("QuditGrover::search", mps_options);
    if (d < 2)
        throw std::invalid_argument("QuditGrover::search: d must be >= 2");
    if (n < 1)
        throw std::invalid_argument("QuditGrover::search: n must be >= 1");
    if (static_cast<int>(target.size()) != n)
        throw std::invalid_argument(
            "QuditGrover::search: target size must equal n");
    for (int v : target)
        if (v < 0 || v >= d)
            throw std::invalid_argument(
                "QuditGrover::search: target digit out of [0, d)");

    return run_qudit_grover(n, d,
        [&](const std::vector<int>& x) -> bool { return x == target; },
        num_iterations, shots, seed, backend, noise, mps_run);
}

QuditGrover::Result QuditGrover::search_with_oracle(
    int n, int d,
    const std::function<bool(const std::vector<int>&)>& is_marked,
    int num_iterations, int shots, uint64_t seed,
    QuditBackend backend, const QuditNoiseModel* noise,
    const QuditMPSOptions& mps_options)
{
    detail::QuditMpsRun mps_run("QuditGrover::search_with_oracle", mps_options);
    if (d < 2)
        throw std::invalid_argument(
            "QuditGrover::search_with_oracle: d must be >= 2");
    if (n < 1)
        throw std::invalid_argument(
            "QuditGrover::search_with_oracle: n must be >= 1");
    return run_qudit_grover(n, d, is_marked, num_iterations, shots, seed, backend, noise,
                            mps_run);
}

} // namespace algorithms
} // namespace lindblad
