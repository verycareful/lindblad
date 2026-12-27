// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/circuit.hpp"
#include "lindblad/noise.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace lindblad {
namespace backends {

struct BackendResult;

// =============================================================================
// LocalBackend — wraps the simulators
// =============================================================================

class LocalBackend {
public:
    enum class SimType {
        STATEVECTOR,
        DENSITY_MATRIX,
        CLIFFORD,
        MPS,
        AUTO  // chosen per run; see AutoSelect
    };

    // How AUTO chooses the simulator of a run. A noise model that is not ideal
    // goes to the density matrix and a Clifford circuit to the tableau under
    // every value; this decides the rest, between the statevector and MPS.
    //
    //   ExactFirst = the statevector while the register is within its qubit
    //                limit and the run fits the memory cap, MPS beyond either.
    //                The statevector is exact and MPS may truncate, so the
    //                default never approximates an answer it could compute. A
    //                shallow wide circuit can take longer than it would on MPS;
    //                name SimType::MPS for those. With max_memory_mb = 0 the
    //                cap is the memory available at that moment, so near it the
    //                choice can differ between runs: BackendResult::simulator
    //                says which one ran.
    enum class AutoSelect { ExactFirst };

    struct Config {
        SimType simulator = SimType::AUTO;
        // Read when simulator is AUTO.
        AutoSelect auto_select = AutoSelect::ExactFirst;
        // The most OpenMP threads the run may use on whichever backend it
        // reaches; 0 leaves OpenMP's own choice. Restored on return.
        int max_parallel_threads = 0;
        // How a pass over the state chooses its threads, on the statevector and
        // density-matrix backends (the others have no threaded passes of this
        // kind); see StatevectorSimulator::Options::min_amplitudes_per_thread
        // and DensityMatrixSimulator::Options::min_amplitudes_per_thread. 0 is
        // automatic.
        std::size_t min_amplitudes_per_thread = 0;
        // Whether the statevector and density-matrix backends place their
        // teams' threads on L3 domains; see StatevectorSimulator::Options::
        // thread_placement.
        ThreadPlacement thread_placement = ThreadPlacement::Auto;
        // Whether the backend the run reaches settles its automatic teams per
        // circuit: the gates' on the statevector and density-matrix backends,
        // the one that samples a finished state on the density-matrix, Clifford
        // and MPS backends. See TeamSettling in types.hpp.
        TeamSettling team_settling = TeamSettling::Auto;
        // The costs the automatic teams are decided from, on whichever backend
        // the run reaches: the passes' and the shots' on the statevector and
        // density-matrix backends, the shots' on Clifford and MPS. Default
        // constructed, each measures what it needs; see StatevectorSimulator::
        // Options::threading_costs.
        ThreadingCosts threading_costs;
        // The memory cap, passed to whichever backend the run reaches; see
        // StatevectorSimulator::Options::max_memory_mb. 0 is automatic.
        uint64_t max_memory_mb = 0;
        // How many threads a run sampled shot by shot runs its shots on, and
        // how they share max_memory_mb, on whichever backend the run reaches;
        // see StatevectorSimulator::Options::max_parallel_shots and
        // ShotMemory in types.hpp. 0 is automatic; negative is refused.
        int max_parallel_shots = 0;
        ShotMemory shot_memory = ShotMemory::Shrink;
        // On the statevector, density-matrix and Clifford backends; see
        // StatevectorSimulator::Options::shot_team_min_cached_states. 0 is
        // automatic. The MPS backend does not consult it: its shots are
        // compute-bound and it has no threaded kernels to trade a team against.
        std::size_t shot_team_min_cached_states = 0;
        // How the run's counts are kept, on whichever backend the run reaches;
        // see ShotCounting in types.hpp and StatevectorSimulator::Options::
        // shot_counting_distinct_fraction.
        ShotCounting shot_counting = ShotCounting::Auto;
        double shot_counting_distinct_fraction = 0.0;
        // Whether a per-shot run keeps a snapshot of the stretch its shots
        // share, on whichever backend the run reaches; see PrefixReuse in
        // types.hpp.
        PrefixReuse prefix_reuse = PrefixReuse::Hardware;
        // The statevector backend's gate fusion; see the options of the same
        // names in StatevectorSimulator::Options. Setting fusion_costs fixes
        // the fusion plan, so that a seeded run repeats the same bits in every
        // process.
        bool fusion_enable = true;
        int fusion_threshold = 0;
        int fusion_max_qubit = 5;
        StatevectorSimulator::FusionCosts fusion_costs;
        StatevectorSimulator::FusionCalibration fusion_calibration =
            StatevectorSimulator::FusionCalibration::Hybrid;
        int mps_bond_dim = 64;
        // The largest share of the state an MPS run's truncation may discard,
        // in [0, 1], and what happens past it; see MPSSimulator::Options::
        // max_loss and LossResponse in types.hpp. The other simulators discard
        // nothing. A value outside [0, 1] is refused whichever one runs.
        double max_loss = MPS_LOSS_DEFAULT;
        LossResponse loss_response = LossResponse::Warn;
        // Passed to the backend the run reaches: the statevector limit (30
        // qubits under Enforce, 59 under Lift) and the MPS dense-fallback limit
        // (25 and 31). See QubitLimit in types.hpp.
        QubitLimit qubit_limit = QubitLimit::Enforce;
    };

    Config config;
    NoiseModel noise_model;

    LocalBackend() = default;
    explicit LocalBackend(const Config& cfg) : config(cfg) {}

    BackendResult run(
        const QuantumCircuit& circuit,
        int shots = 1024,
        uint64_t seed = 0
    );

    std::vector<BackendResult> run_batch(
        const std::vector<QuantumCircuit>& circuits,
        int shots = 1024,
        uint64_t seed = 0
    );

    std::string name() const { return "lindblad_local_simulator"; }
    std::string version() const { return LINDBLAD_VERSION_LABEL; }
    // The widest register the statevector backend accepts under
    // config.qubit_limit.
    int max_qubits() const { return max_statevector_qubits(config.qubit_limit); }
};

// The enumerators' names, for diagnostics.
constexpr const char* to_string(LocalBackend::SimType s) noexcept {
    switch (s) {
        case LocalBackend::SimType::STATEVECTOR:    return "STATEVECTOR";
        case LocalBackend::SimType::DENSITY_MATRIX: return "DENSITY_MATRIX";
        case LocalBackend::SimType::CLIFFORD:       return "CLIFFORD";
        case LocalBackend::SimType::MPS:            return "MPS";
        case LocalBackend::SimType::AUTO:           return "AUTO";
    }
    return "SimType(?)";
}
constexpr const char* to_string(LocalBackend::AutoSelect a) noexcept {
    switch (a) {
        case LocalBackend::AutoSelect::ExactFirst: return "ExactFirst";
    }
    return "AutoSelect(?)";
}

// =============================================================================
// BackendResult — unified result type
// =============================================================================

struct BackendResult {
    std::unordered_map<std::string, int> counts;
    double simulation_time_seconds = 0.0;
    std::string backend_name;
    // The simulator that ran, never AUTO on a result run() returns.
    LocalBackend::SimType simulator = LocalBackend::SimType::AUTO;
    int shots = 0;
    // What truncation discarded, and how many shots lost more than
    // Config::max_loss; see MPSSimulator::Result. Both are 0 on the other
    // simulators, which discard nothing.
    double loss = 0.0;
    int shots_over_max_loss = 0;
    // MPSState::fidelity_estimate and fidelity_lower_bound of the final chain.
    // Empty when the simulator was not MPS and where the chain has none: a
    // collapse or a gate that is not unitary ends them. loss still counts then.
    std::optional<double> fidelity_estimate;
    std::optional<double> fidelity_lower_bound;
    // The report of the simulator the run reached (ExecutionReport in
    // types.hpp).
    ExecutionReport execution;
};

} // namespace backends
} // namespace lindblad
