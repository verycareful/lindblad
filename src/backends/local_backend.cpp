// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/backends/local_backend.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/sv_sampler.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/simulators/clifford_sim.hpp"
#include "lindblad/simulators/mps_sim.hpp"

namespace lindblad {
namespace backends {

namespace {

// The options every simulator has.
template <class Options>
void set_shared_options(Options& options, const LocalBackend::Config& config) {
    options.max_parallel_threads = config.max_parallel_threads;
    options.threading_costs = config.threading_costs;
    options.team_settling = config.team_settling;
    options.max_memory_mb = config.max_memory_mb;
    options.prefix_reuse = config.prefix_reuse;
    options.max_parallel_shots = config.max_parallel_shots;
    options.shot_memory = config.shot_memory;
    options.shot_counting = config.shot_counting;
    options.shot_counting_distinct_fraction = config.shot_counting_distinct_fraction;
}

// The options of a simulator whose gates run across threads.
template <class Options>
void set_team_options(Options& options, const LocalBackend::Config& config) {
    options.min_amplitudes_per_thread = config.min_amplitudes_per_thread;
    options.thread_placement = config.thread_placement;
}

template <class SimulatorResult>
void take_result(BackendResult& out, SimulatorResult&& from) {
    out.counts = std::move(from.counts);
    out.simulation_time_seconds = from.simulation_time_seconds;
    out.execution = std::move(from.execution);
}

// Whether the statevector simulator would accept the run: the two limits it
// refuses a register by, its qubit limit and its memory cap.
bool statevector_fits(const QuantumCircuit& circuit, int shots,
                      const LocalBackend::Config& config) {
    return circuit.n_qubits <= max_statevector_qubits(config.qubit_limit) &&
           detail::StateSampler::run_bytes(circuit.n_qubits, shots) <=
               detail::resolve_memory_cap_bytes(config.max_memory_mb);
}

// The simulator AUTO gives a run.
LocalBackend::SimType select_simulator(const QuantumCircuit& circuit, int shots,
                                       const NoiseModel& noise_model,
                                       const LocalBackend::Config& config) {
    using SimType = LocalBackend::SimType;
    if (!noise_model.is_ideal()) return SimType::DENSITY_MATRIX;
    if (CliffordSimulator::is_clifford(circuit)) return SimType::CLIFFORD;
    switch (config.auto_select) {
        case LocalBackend::AutoSelect::ExactFirst:
            return statevector_fits(circuit, shots, config) ? SimType::STATEVECTOR
                                                            : SimType::MPS;
    }
    detail::raise<InvalidArgument>("LocalBackend::run",
        "Config::auto_select holds " + std::to_string(static_cast<int>(config.auto_select)) +
            ", which is not one of the LocalBackend::AutoSelect values");
}

}  // namespace

BackendResult LocalBackend::run(
    const QuantumCircuit& circuit,
    int shots,
    uint64_t seed
) {
    BackendResult result;
    result.backend_name = name();
    result.shots = shots;

    // No catch here: the backend a run reaches throws on failure with the
    // failed-run record in this thread's slot, and converting that into a flag
    // would hand the caller a result to read as an answer.

    // Every backend the run reaches works under Config::
    // max_parallel_threads; the caller's own setting is back on return.
    const detail::ScopedThreadCap threads(config.max_parallel_threads,
                                          "LocalBackend::run");
    detail::check_require(config.max_parallel_shots >= 0, "LocalBackend::run",
                          "Config::max_parallel_shots must be >= 0 (0 = automatic, 1 = "
                          "serial), got " + std::to_string(config.max_parallel_shots));
    detail::check_shot_counting("LocalBackend::run", config.shot_counting_distinct_fraction);
    detail::check_max_loss("LocalBackend::run", config.max_loss);
    const SimType sim_type =
        config.simulator == SimType::AUTO
            ? select_simulator(circuit, shots, noise_model, config)
            : config.simulator;
    result.simulator = sim_type;

    switch (sim_type) {
        case SimType::STATEVECTOR: {
            StatevectorSimulator sim;
            set_shared_options(sim.options, config);
            set_team_options(sim.options, config);
            sim.options.shot_team_min_cached_states = config.shot_team_min_cached_states;
            sim.options.qubit_limit = config.qubit_limit;
            sim.options.fusion_enable = config.fusion_enable;
            sim.options.fusion_threshold = config.fusion_threshold;
            sim.options.fusion_max_qubit = config.fusion_max_qubit;
            sim.options.fusion_costs = config.fusion_costs;
            sim.options.fusion_calibration = config.fusion_calibration;
            take_result(result, sim.run(circuit, shots, seed));
            break;
        }
        case SimType::DENSITY_MATRIX: {
            DensityMatrixSimulator sim;
            set_shared_options(sim.options, config);
            set_team_options(sim.options, config);
            sim.options.shot_team_min_cached_states = config.shot_team_min_cached_states;
            take_result(result, sim.run(circuit, noise_model, shots, seed));
            break;
        }
        case SimType::CLIFFORD: {
            CliffordSimulator sim;
            set_shared_options(sim.options, config);
            sim.options.shot_team_min_cached_states = config.shot_team_min_cached_states;
            take_result(result, sim.run(circuit, shots, seed));
            break;
        }
        case SimType::MPS: {
            MPSSimulator sim;
            set_shared_options(sim.options, config);
            sim.options.qubit_limit = config.qubit_limit;
            sim.options.max_loss = config.max_loss;
            sim.options.loss_response = config.loss_response;
            auto run = sim.run(circuit, config.mps_bond_dim, shots, seed);
            result.loss = run.loss;
            result.shots_over_max_loss = run.shots_over_max_loss;
            result.fidelity_estimate = run.final_state.fidelity_estimate();
            result.fidelity_lower_bound = run.final_state.fidelity_lower_bound();
            take_result(result, std::move(run));
            break;
        }
        default:
            // An out-of-range SimType can only come from the caller's config.
            detail::raise<InvalidArgument>("LocalBackend::run",
                "Config::simulator holds " + std::to_string(static_cast<int>(sim_type)) +
                    ", which is not one of the LocalBackend::SimType values");
    }

    return result;
}

std::vector<BackendResult> LocalBackend::run_batch(
    const std::vector<QuantumCircuit>& circuits,
    int shots,
    uint64_t seed
) {
    std::vector<BackendResult> results;
    results.reserve(circuits.size());

    for (const auto& circuit : circuits) {
        results.push_back(run(circuit, shots, seed));
    }

    return results;
}

} // namespace backends
} // namespace lindblad
