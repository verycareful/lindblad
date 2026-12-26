// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/types.hpp"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace lindblad {

// =============================================================================
// KrausChannel — Kraus representation of a quantum channel
// =============================================================================

struct KrausChannel {
    std::vector<std::vector<Complex128>> operators;  // list of Kraus matrices
    int n_qubits = 1;

    // Both throw InvalidArgument for a channel with no operators, or one whose
    // operator does not hold 4^n_qubits entries. The tolerance matches
    // ValidationOptions::atol, so a channel that passes here is one the Kraus
    // primitives will also accept.
    bool is_valid(double atol = 1e-12) const;  // Check sum_k K_k†K_k = I
    double trace_preserving_error() const;
};

// =============================================================================
// Standard noise channels
// =============================================================================

namespace NoiseChannels {
    KrausChannel depolarizing(double p, int n_qubits = 1);
    KrausChannel amplitude_damping(double gamma);
    KrausChannel phase_damping(double lambda);
    KrausChannel thermal_relaxation(
        double T1, double T2, double gate_time,
        double excited_state_population = 0.0
    );
    KrausChannel pauli(double px, double py, double pz);
    KrausChannel bit_flip(double p);
    KrausChannel phase_flip(double p);
    KrausChannel bit_phase_flip(double p);
    KrausChannel reset(double p0, double p1);
    KrausChannel coherent_unitary(double theta, double phi, double lambda);
}

// =============================================================================
// ReadoutError
// =============================================================================

struct ReadoutError {
    double prob_meas_0_prep_1;  // P(measure 0 | prepared 1)
    double prob_meas_1_prep_0;  // P(measure 1 | prepared 0)

    std::array<std::array<double, 2>, 2> assignment_matrix() const;
};

// =============================================================================
// NoiseModel — attaches errors to gates
// =============================================================================

class NoiseModel {
public:
    struct GateError {
        KrausChannel channel;
        std::vector<int> qubits;  // empty = all qubits
        bool after_gate = true;
    };

    // Attach a Kraus channel to a gate. after_gate=true (default) applies the
    // channel after the gate; pass false to apply it before. Both orderings are
    // honoured by the DensityMatrixSimulator.
    void add_quantum_error(
        const KrausChannel& error,
        const std::string& gate_name,
        const std::vector<int>& qubits = {},
        bool after_gate = true
    );

    void add_readout_error(
        const ReadoutError& error,
        int qubit
    );

    void add_all_qubit_quantum_error(
        const KrausChannel& error,
        const std::string& gate_name,
        bool after_gate = true
    );

    std::vector<GateError> errors_for_gate(
        const std::string& gate_name,
        const std::vector<int>& qubits
    ) const;

    // Zero-copy access to the raw error bucket for a gate name (nullptr when
    // the gate has no registered errors). Callers filter by qubits themselves
    // (ge.qubits.empty() means all qubits). Used by simulators to pre-resolve
    // noise ONCE per circuit instead of deep-copying every Kraus matrix per
    // instruction application.
    const std::vector<GateError>* errors_for_gate_ref(
        const std::string& gate_name
    ) const;

    bool is_ideal() const;

    // Construct a per-qubit T1/T2 thermal-relaxation noise model.
    //
    // t1[q]        = T1 time for qubit q (µs)
    // t2[q]        = T2 time for qubit q (µs, must satisfy T2 ≤ 2·T1)
    // gate_times   = map from gate name → gate duration (µs)
    // gate_qubits  = optional: map from gate name → qubits to apply to.
    //                If empty for a gate, applies to all qubits.
    //
    // For each (gate, qubit) pair the thermal_relaxation channel is added as
    // an after-gate error, matching Qiskit's NoiseModel.from_backend() workflow.
    static NoiseModel from_t1_t2(
        const std::vector<double>& t1,
        const std::vector<double>& t2,
        const std::unordered_map<std::string, double>& gate_times,
        const std::unordered_map<std::string, std::vector<int>>& gate_qubits = {}
    );

    // Lossless round trip: every channel's Kraus operators at full double
    // precision, its qubits and whether it acts before or after the gate,
    // every readout error, and the noisy-gate list in its stored order. Gate
    // names and readout qubits are written sorted, so the same model always
    // produces the same text. from_json restores the members exactly as they
    // were written, without re-running add_quantum_error's checks, and throws
    // lindblad::InvalidArgument for a document that is not this format, a
    // version it does not read, or an operator whose length does not match
    // its channel's width; a malformed document throws the JSON reader's
    // std::runtime_error, as QuantumCircuit::from_json does.
    std::string to_json() const;
    static NoiseModel from_json(const std::string& json);

    std::unordered_map<std::string, std::vector<GateError>> basis_gate_errors;
    std::unordered_map<int, ReadoutError> readout_errors;
    std::vector<std::string> noisy_gates;
};

} // namespace lindblad
