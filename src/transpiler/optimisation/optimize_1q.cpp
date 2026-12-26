// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// optimize_1q.cpp — Single-qubit gate optimization passes
//
// Optimize1qGates: Collect runs of consecutive 1Q gates on the same qubit,
//   compose their unitary matrices (2x2 complex multiply), then decompose the
//   result into a single U3(theta, phi, lambda) via ZYZ decomposition.
//   This is the exact same approach Qiskit's Optimize1qGatesDecomposition uses.
//
// CXCancellation: Cancel adjacent CX pairs (CX·CX = I) scanning backward.
//
// ConsolidateBlocks: Identify maximal 2Q gate blocks (on the same pair of qubits),
//   compose their 4x4 unitaries, then KAK-decompose to ≤3 CNOTs + 1Q corrections.
//
// PassManager, preset_pass_manager and transpile() live in
// preset_pass_manager.cpp: pipeline composition is not a 1-qubit-optimisation
// concern (SRP).

#include "lindblad/transpiler.hpp"
#include "lindblad/gates.hpp"
#include "lindblad/simulators/statevector_sim.hpp"

#include "../../quantum_info/kak.hpp"
#include "../two_qubit_decompose.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <optional>
#include <vector>

namespace lindblad {

// =============================================================================
// ZYZ single-qubit decomposition
// Given a 2x2 unitary U, find (phi, theta, lam, global_phase) such that
//   U = e^{i*global_phase} * RZ(phi) * RY(theta) * RZ(lam)
// =============================================================================

struct ZYZParams {
    double phi, theta, lam, global_phase;
};

static ZYZParams zyz_decompose(const Eigen::Matrix2cd& U) {
    // Normalise to SU(2) by extracting global phase
    std::complex<double> det = U.determinant();
    double global_phase = std::arg(det) / 2.0;
    Eigen::Matrix2cd SU = U / std::exp(std::complex<double>(0, global_phase));

    // With RZ(x) = diag(e^{-ix/2}, e^{ix/2}):
    //   RZ(phi)*RY(theta)*RZ(lam) =
    //     [[ cos(t/2)*e^{-i(phi+lam)/2}, -sin(t/2)*e^{-i(phi-lam)/2} ],
    //      [ sin(t/2)*e^{+i(phi-lam)/2},  cos(t/2)*e^{+i(phi+lam)/2} ]]
    // so from the matrix elements:
    //   arg(SU[0,0]) = -(phi+lam)/2      arg(SU[1,0]) = +(phi-lam)/2
    // The signs are load-bearing: arg(a) = +(phi+lam)/2 instead yields a
    // merged gate with the correct theta but wrong phi/lambda, so
    // transpilation silently changes circuit unitaries (issue #31).
    auto a = SU(0, 0);
    auto b = SU(1, 0);

    double abs_a = std::abs(a);
    double abs_b = std::abs(b);

    // theta = 2 * atan2(|b|, |a|)
    double theta = 2.0 * std::atan2(abs_b, abs_a);

    double phi, lam;
    if (abs_a > 1e-10 && abs_b > 1e-10) {
        // phi+lam = -2*arg(a), phi-lam = +2*arg(b)
        double arg_a = std::arg(a);
        double arg_b = std::arg(b);
        phi = arg_b - arg_a;
        lam = -(arg_a + arg_b);
    } else if (abs_a < 1e-10) {
        // theta ≈ pi: only phi-lam = 2*arg(b) is defined; set phi + lam = 0
        phi = std::arg(b);
        lam = -phi;
    } else {
        // theta ≈ 0: only phi+lam = -2*arg(a) is defined; set lam = 0
        phi = -2.0 * std::arg(a);
        lam = 0.0;
    }

    return {phi, theta, lam, global_phase};
}

// Build 2x2 complex matrix from an Instruction
static Eigen::Matrix2cd instruction_to_2x2(const Instruction& inst) {
    using GT = Instruction::GateType;
    const auto& p = inst.params;
    constexpr double inv_sqrt2 = INV_SQRT2;
    Eigen::Matrix2cd U = Eigen::Matrix2cd::Zero();

    switch (inst.type) {
        case GT::H:   U << inv_sqrt2, inv_sqrt2, inv_sqrt2, -inv_sqrt2; break;
        case GT::X:   U << 0, 1, 1, 0; break;
        case GT::Y:   U << 0, std::complex<double>(0,-1), std::complex<double>(0,1), 0; break;
        case GT::Z:   U << 1, 0, 0, -1; break;
        case GT::S:   U << 1, 0, 0, std::complex<double>(0,1); break;
        case GT::SDG: U << 1, 0, 0, std::complex<double>(0,-1); break;
        case GT::T:   U << 1, 0, 0, std::complex<double>(inv_sqrt2, inv_sqrt2); break;
        case GT::TDG: U << 1, 0, 0, std::complex<double>(inv_sqrt2, -inv_sqrt2); break;
        case GT::SX:
            U << std::complex<double>(0.5,0.5), std::complex<double>(0.5,-0.5),
                 std::complex<double>(0.5,-0.5), std::complex<double>(0.5,0.5); break;
        case GT::SXDG:
            U << std::complex<double>(0.5,-0.5), std::complex<double>(0.5,0.5),
                 std::complex<double>(0.5,0.5), std::complex<double>(0.5,-0.5); break;
        case GT::RX: {
            double c = std::cos(p[0]/2), s = std::sin(p[0]/2);
            U << c, std::complex<double>(0,-s), std::complex<double>(0,-s), c; break;
        }
        case GT::RY: {
            double c = std::cos(p[0]/2), s = std::sin(p[0]/2);
            U << c, -s, s, c; break;
        }
        case GT::RZ: {
            double c = std::cos(p[0]/2), s = std::sin(p[0]/2);
            U << std::complex<double>(c,-s), 0, 0, std::complex<double>(c,s); break;
        }
        case GT::P: {
            U << 1, 0, 0, std::exp(std::complex<double>(0, p[0])); break;
        }
        case GT::U: case GT::U3: {
            double th=p[0], ph=p[1], la=p[2];
            double c=std::cos(th/2), s=std::sin(th/2);
            U << c, -s*std::exp(std::complex<double>(0,la)),
                 s*std::exp(std::complex<double>(0,ph)), c*std::exp(std::complex<double>(0,ph+la)); break;
        }
        case GT::U1: U << 1, 0, 0, std::exp(std::complex<double>(0, p[0])); break;
        case GT::U2: {
            double ph=p[0], la=p[1];
            U << inv_sqrt2, -inv_sqrt2*std::exp(std::complex<double>(0,la)),
                 inv_sqrt2*std::exp(std::complex<double>(0,ph)),
                 inv_sqrt2*std::exp(std::complex<double>(0,ph+la)); break;
        }
        default:
            U = Eigen::Matrix2cd::Identity(); break;
    }
    return U;
}

// Determine whether an instruction is a single-qubit gate (non-parameterised run)
static bool is_single_qubit_gate(const Instruction& inst) {
    using GT = Instruction::GateType;
    switch (inst.type) {
        case GT::H: case GT::X: case GT::Y: case GT::Z:
        case GT::S: case GT::SDG: case GT::T: case GT::TDG:
        case GT::SX: case GT::SXDG:
        case GT::RX: case GT::RY: case GT::RZ:
        case GT::P: case GT::U: case GT::U1: case GT::U2: case GT::U3:
            return true;
        default:
            return false;
    }
}

// Check if a 2x2 matrix is close to identity
static bool is_identity_2x2(const Eigen::Matrix2cd& U, double atol = 1e-10) {
    return (U - Eigen::Matrix2cd::Identity()).norm() < atol;
}

// =============================================================================
// Optimize1qGates — merge consecutive 1Q runs via ZYZ decomposition
// =============================================================================

DAGCircuit Optimize1qGates::run(const DAGCircuit& dag, const TranspilationContext& /*ctx*/) const {
    QuantumCircuit qc = dag.to_circuit();
    QuantumCircuit optimized(qc.n_qubits, qc.n_clbits);

    // Track accumulated unitary per qubit and where the run started in output
    struct RunInfo {
        Eigen::Matrix2cd accum = Eigen::Matrix2cd::Identity();
        bool active = false;
        int qubit = -1;
    };

    std::vector<RunInfo> run(qc.n_qubits);

    // Helper: flush an accumulated run for qubit q into `optimized`
    auto flush = [&](int q) {
        if (!run[q].active) return;
        run[q].active = false;

        auto& U = run[q].accum;

        // If it's identity (up to global phase), emit nothing
        // Detect global phase: U / U[0,0] should be I if |U[0,0]|≈1
        double det_abs = std::abs(U.determinant());
        if (std::abs(det_abs - 1.0) > 1e-9) {
            // Not unitary — shouldn't happen, but emit as-is via UNITARY
            // (safeguard)
        }

        auto [phi, theta, lam, gphase] = zyz_decompose(U);
        (void)gphase;  // global phase has no observable effect

        // Remove trivial angles
        constexpr double atol = 1e-10;
        bool has_theta = std::abs(theta) > atol;
        bool has_phi   = std::abs(phi)   > atol;
        bool has_lam   = std::abs(lam)   > atol;

        // Emit the minimum gate set
        if (!has_theta && !has_phi && !has_lam) {
            // Identity — emit nothing
        } else if (has_theta && has_phi && has_lam) {
            // Full U3
            Instruction u3;
            u3.type = Instruction::GateType::U;
            u3.qubits = {q};
            u3.params = {theta, phi, lam};
            optimized.instructions.push_back(u3);
        } else if (has_theta && !has_phi && !has_lam) {
            // RY(theta)
            Instruction ry;
            ry.type = Instruction::GateType::RY;
            ry.qubits = {q};
            ry.params = {theta};
            optimized.instructions.push_back(ry);
        } else if (!has_theta && (has_phi || has_lam)) {
            // Single RZ(phi + lam)
            Instruction rz;
            rz.type = Instruction::GateType::RZ;
            rz.qubits = {q};
            rz.params = {phi + lam};
            optimized.instructions.push_back(rz);
        } else {
            // Generic: emit RZ(phi) * RY(theta) * RZ(lam)
            if (std::abs(lam) > atol) {
                Instruction rz; rz.type = Instruction::GateType::RZ;
                rz.qubits = {q}; rz.params = {lam};
                optimized.instructions.push_back(rz);
            }
            if (has_theta) {
                Instruction ry; ry.type = Instruction::GateType::RY;
                ry.qubits = {q}; ry.params = {theta};
                optimized.instructions.push_back(ry);
            }
            if (std::abs(phi) > atol) {
                Instruction rz; rz.type = Instruction::GateType::RZ;
                rz.qubits = {q}; rz.params = {phi};
                optimized.instructions.push_back(rz);
            }
        }

        run[q].accum = Eigen::Matrix2cd::Identity();
    };

    for (const auto& inst : qc.instructions) {
        // Classically-conditioned gates depend on runtime state: they must
        // never be merged into an unconditional run (the merged rotation
        // would silently drop the condition). They break the run and pass
        // through untouched, like multi-qubit gates.
        if (is_single_qubit_gate(inst) && !inst.has_condition) {
            int q = inst.qubits[0];
            Eigen::Matrix2cd gate_mat = instruction_to_2x2(inst);
            // Accumulate: new_U = gate_mat * accum  (gates applied left-to-right)
            run[q].accum = gate_mat * run[q].accum;
            run[q].active = true;
            run[q].qubit = q;
        } else {
            // Multi-qubit, special, or conditioned gate: flush affected qubits
            for (int q : inst.qubits) {
                flush(q);
            }
            optimized.instructions.push_back(inst);
        }
    }

    // Flush all remaining runs
    for (int q = 0; q < qc.n_qubits; ++q) {
        flush(q);
    }

    return DAGCircuit::from_circuit(optimized);
}

// =============================================================================
// CXCancellation — cancel adjacent CX pairs: CX·CX = I
// Also handles CZ·CZ = I and SWAP·SWAP = I
// =============================================================================

DAGCircuit CXCancellation::run(const DAGCircuit& dag, const TranspilationContext& /*ctx*/) const {
    QuantumCircuit qc = dag.to_circuit();
    QuantumCircuit optimized(qc.n_qubits, qc.n_clbits);

    using GT = Instruction::GateType;
    auto is_self_inverse_2q = [](GT t) {
        return t == GT::CX || t == GT::CY || t == GT::CZ || t == GT::CH ||
               t == GT::SWAP || t == GT::ECR;
    };

    for (const auto& inst : qc.instructions) {
        if (is_self_inverse_2q(inst.type) && !optimized.instructions.empty()) {
            const auto& prev = optimized.instructions.back();
            // Cancellation also requires IDENTICAL classical conditioning:
            // a conditional CX must never cancel an unconditional one (they
            // fire under different runtime states). Equal-condition pairs,
            // both unconditioned included, cancel validly.
            if (prev.type == inst.type &&
                prev.qubits == inst.qubits &&
                prev.has_condition == inst.has_condition &&
                prev.condition_clbit == inst.condition_clbit &&
                prev.condition_value == inst.condition_value) {
                // Cancel
                optimized.instructions.pop_back();
                continue;
            }
        }
        optimized.instructions.push_back(inst);
    }

    return DAGCircuit::from_circuit(optimized);
}

// =============================================================================
// ConsolidateBlocks — KAK decomposition of 2Q blocks
// Collect maximal runs of gates on a fixed qubit pair, compose into 4x4 unitary,
// then KAK-decompose to ≤3 CNOTs.
//
// KAK decomposition: any 2Q unitary U = (V1 ⊗ V0) * exp(i*(kx*XX + ky*YY + kz*ZZ)) * (W1 ⊗ W0)
// This limits 2Q gate count to 3 CX (or fewer if interaction coefficients are zero).
// =============================================================================

// The 4x4 a UNITARY instruction already holds. Instruction::matrix stores it
// row-major with bit 0 of the index addressing qubits[0], which is how Eigen is
// indexed below, so this is a copy rather than a conversion.
//
// Reading the matrix beats rebuilding it by simulation on two counts. The
// operand does not have to be unitary, which matters because an optimisation
// pass must decline what it cannot factor rather than decide whether a program
// runs, and the kernel that would rebuild it enforces unitarity under whatever
// policy it was handed. And four basis-state applications are not paid to
// recover sixteen numbers already in hand.
// R1214KakDiagnostic.BasisColumnSimulationEqualsTheStoredMatrix holds the two
// against each other, for a unitary operand and a non-unitary one.
static std::optional<Eigen::Matrix4cd> stored_2q_matrix(const Instruction& inst) {
    if (inst.type != Instruction::GateType::UNITARY) return std::nullopt;
    if (inst.matrix.size() != 16) return std::nullopt;

    Eigen::Matrix4cd U;
    for (int row = 0; row < 4; ++row) {
        for (int col = 0; col < 4; ++col) {
            const Complex128& e = inst.matrix[static_cast<size_t>(row) * 4 + col];
            U(row, col) = std::complex<double>(e.real, e.imag);
        }
    }
    return U;
}

// The 4x4 of a 2-qubit instruction, for consolidation. A UNITARY carries its
// matrix as data; every other supported type is a rule, so its matrix is
// recovered by pushing the four basis states through the gate.
//
// Returns nullopt for anything that cannot (or must not) be consolidated: a
// classically-conditioned gate, since folding one that may not fire into a
// block that always does changes the circuit, and an unknown gate type, which
// has no 4x4 here at all. Callers hand such an instruction back untouched; an
// identity fallback would delete it from the circuit.
static std::optional<Eigen::Matrix4cd> instruction_to_4x4(const Instruction& inst) {
    using GT = Instruction::GateType;
    if (inst.has_condition) return std::nullopt;
    if (inst.type == GT::UNITARY) return stored_2q_matrix(inst);
    Eigen::Matrix4cd U = Eigen::Matrix4cd::Zero();

    for (int col = 0; col < 4; ++col) {
        Statevector basis(2);
        basis.initialize_basis(col);
        const auto& p = inst.params;
        switch (inst.type) {
            case GT::CX:    gates::apply_cx(basis, 0, 1); break;
            case GT::CY:    gates::apply_cy(basis, 0, 1); break;
            case GT::CZ:    gates::apply_cz(basis, 0, 1); break;
            case GT::CH:    gates::apply_ch(basis, 0, 1); break;
            case GT::SWAP:  gates::apply_swap(basis, 0, 1); break;
            case GT::ISWAP: gates::apply_iswap(basis, 0, 1); break;
            case GT::CRX:   gates::apply_crx(basis, 0, 1, p[0]); break;
            case GT::CRY:   gates::apply_cry(basis, 0, 1, p[0]); break;
            case GT::CRZ:   gates::apply_crz(basis, 0, 1, p[0]); break;
            case GT::CP:    gates::apply_cp(basis, 0, 1, p[0]); break;
            case GT::CU:    gates::apply_cu(basis, 0, 1, p[0], p[1], p[2], p[3]); break;
            case GT::ECR:   gates::apply_ecr(basis, 0, 1); break;
            case GT::RZX:   gates::apply_rzx(basis, 0, 1, p[0]); break;
            case GT::RXX:   gates::apply_rxx(basis, 0, 1, p[0]); break;
            case GT::RYY:   gates::apply_ryy(basis, 0, 1, p[0]); break;
            case GT::RZZ:   gates::apply_rzz(basis, 0, 1, p[0]); break;
            default: return std::nullopt;
        }
        for (int row = 0; row < 4; ++row) {
            U(row, col) = std::complex<double>(basis.real_parts[row], basis.imag_parts[row]);
        }
    }
    return U;
}

// 4x4 matrix of a 2-qubit circuit on qubits {0,1} (basis-column simulation).
static Eigen::Matrix4cd circuit_to_4x4(const QuantumCircuit& qc2) {
    Eigen::Matrix4cd U = Eigen::Matrix4cd::Zero();
    StatevectorSimulator sim;
    for (int col = 0; col < 4; ++col) {
        Statevector basis(2);
        basis.initialize_basis(col);
        // A basis-column extraction, not an execution: the operands here came
        // from the circuit under optimisation, which is judged where it enters
        // and again by run()'s pre-flight.
        for (const auto& ki : qc2.instructions)
            sim.apply_instruction(basis, ki, {Validation::Ignore});
        for (int row = 0; row < 4; ++row)
            U(row, col) = std::complex<double>(basis.real_parts[row],
                                               basis.imag_parts[row]);
    }
    return U;
}

// Equality up to a global phase, anchored on B's largest-magnitude entry.
static bool matrices_equal_up_to_phase(const Eigen::Matrix4cd& A,
                                       const Eigen::Matrix4cd& B,
                                       double tol = 1e-6) {
    int bi = 0, bj = 0;
    double best = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (std::abs(B(i, j)) > best) {
                best = std::abs(B(i, j));
                bi = i;
                bj = j;
            }
    if (best < 1e-12) return A.norm() < tol;
    const std::complex<double> phase = A(bi, bj) / B(bi, bj);
    if (std::abs(std::abs(phase) - 1.0) > tol) return false;
    return (A - phase * B).norm() < tol;
}

// Emit a single-qubit U3 gate, or nothing if the matrix is identity.
static void emit_1q(QuantumCircuit& circ, const Eigen::Matrix2cd& U2, int q) {
    if (is_identity_2x2(U2, 1e-10)) return;
    auto [phi, theta, lam, gphase] = zyz_decompose(U2);
    (void)gphase;
    constexpr double atol = 1e-10;
    if (std::abs(theta) < atol && std::abs(phi) < atol && std::abs(lam) < atol) return;
    Instruction u3;
    u3.type = Instruction::GateType::U;
    u3.qubits = {q};
    u3.params = {theta, phi, lam};
    circ.instructions.push_back(u3);
}

static Eigen::Matrix2cd to_eigen(const std::array<Complex128, 4>& m) {
    Eigen::Matrix2cd out;
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            out(i, j) = std::complex<double>(m[i * 2 + j].real, m[i * 2 + j].imag);
    return out;
}

// The KAK decomposition of U4 as a circuit on [q0, q1], q0 the qubit of the
// least significant bit: (W1⊗W0), then the interaction, then (V1⊗V0). The
// global phase is dropped. nullopt when U4 has no decomposition that rebuilds
// it to within kRebuildTol.
static std::optional<QuantumCircuit> kak_decompose(const Eigen::Matrix4cd& U4,
                                                   int q0, int q1) {
    constexpr double kRebuildTol = 1e-6;
    constexpr double kOrderTol = 1e-12;
    std::array<Complex128, 16> u;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            u[i * 4 + j] = Complex128(U4(i, j).real(), U4(i, j).imag());
    const auto kak = detail::kak_core(u.data(), kRebuildTol, kOrderTol);
    if (!kak) return std::nullopt;

    QuantumCircuit result(2);
    // The angle below which a rotation is left out.
    constexpr double atol = 1e-10;
    const auto emit_interaction = [&](Instruction::GateType type, double k) {
        if (std::abs(k) <= atol) return;
        Instruction rotation;
        rotation.type = type;
        rotation.qubits = {0, 1};
        rotation.params = {2.0 * k};
        result.instructions.push_back(rotation);
    };

    emit_1q(result, to_eigen(kak->W0), 0);
    emit_1q(result, to_eigen(kak->W1), 1);
    emit_interaction(Instruction::GateType::RZZ, kak->k[2]);
    emit_interaction(Instruction::GateType::RYY, kak->k[1]);
    emit_interaction(Instruction::GateType::RXX, kak->k[0]);
    emit_1q(result, to_eigen(kak->V0), 0);
    emit_1q(result, to_eigen(kak->V1), 1);

    // Remap qubits from [0,1] to actual [q0,q1]
    for (auto& inst : result.instructions)
        for (auto& q : inst.qubits) q = (q == 0) ? q0 : q1;

    return result;
}

// =============================================================================
// tqd::lower_2q_unitary - the ConsolidateBlocks numerics, reached by the QASM
// exporters through src/transpiler/two_qubit_decompose.hpp
// =============================================================================

namespace tqd {

std::optional<Lowered> lower_2q_unitary(const Instruction& inst) {
    if (inst.qubits.size() != 2) return std::nullopt;

    // Not instruction_to_4x4: that routine declines a classically-conditioned
    // operand, which is right for consolidation and wrong here. A condition is
    // carried onto every emitted instruction below, so lowering one is exact.
    const auto u4 = stored_2q_matrix(inst);
    if (!u4) return std::nullopt;

    // Both the 4x4 above and the circuit below live on qubits [0, 1]; the
    // operand order of `inst` is applied at the end, so the two never disagree
    // about which wire is which.
    const auto kak = kak_decompose(*u4, 0, 1);
    if (!kak) return std::nullopt;
    const Eigen::Matrix4cd rebuilt = circuit_to_4x4(*kak);
    if (!matrices_equal_up_to_phase(rebuilt, *u4)) return std::nullopt;

    // Recover the phase the emitted sequence dropped. The comparison is taken
    // at the largest-magnitude entry, which is the best-conditioned place to
    // divide; U(theta, phi, lambda) spans SU(2), so a U(2) operand always
    // leaves exactly one global phase behind and never more.
    int bi = 0, bj = 0;
    double best = 0.0;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (std::abs(rebuilt(i, j)) > best) {
                best = std::abs(rebuilt(i, j));
                bi = i;
                bj = j;
            }
        }
    }

    Lowered out;
    out.global_phase =
        (best > 1e-12) ? std::arg((*u4)(bi, bj) / rebuilt(bi, bj)) : 0.0;
    out.instructions = kak->instructions;
    for (auto& emitted : out.instructions) {
        for (auto& q : emitted.qubits) q = (q == 0) ? inst.qubits[0] : inst.qubits[1];
        emitted.copy_condition(inst);
        emitted.validation = inst.validation;
    }
    return out;
}

}  // namespace tqd

DAGCircuit ConsolidateBlocks::run(const DAGCircuit& dag, const TranspilationContext& /*ctx*/) const {
    QuantumCircuit qc = dag.to_circuit();
    QuantumCircuit optimized(qc.n_qubits, qc.n_clbits);

    // Collect consecutive 2Q gates on the same qubit pair
    // and compose their unitaries, then KAK-decompose.
    int n = static_cast<int>(qc.instructions.size());
    std::vector<bool> consumed(n, false);

    for (int i = 0; i < n; ++i) {
        if (consumed[i]) continue;
        const auto& inst = qc.instructions[i];

        // Only consolidate 2Q gates
        if (inst.qubits.size() != 2) {
            optimized.instructions.push_back(inst);
            continue;
        }

        int qa = inst.qubits[0];
        int qb = inst.qubits[1];

        // Collect all consecutive gates involving only {qa, qb}.
        // Stop when we see a gate on qa or qb that isn't on both, or a gate
        // we cannot represent as a 4x4 (conditioned / unknown): those must
        // never be absorbed into the block, since an identity fallback would
        // silently delete them.
        auto accum_opt = instruction_to_4x4(inst);
        if (!accum_opt) {
            optimized.instructions.push_back(inst);
            continue;
        }
        Eigen::Matrix4cd accum = *accum_opt;
        std::vector<Instruction> block_insts = {inst};
        consumed[i] = true;
        int block_count = 1;
        int j = i + 1;
        while (j < n) {
            const auto& next = qc.instructions[j];
            if (consumed[j]) { ++j; continue; }

            bool involves_qa = false, involves_qb = false;
            for (int q : next.qubits) {
                if (q == qa) involves_qa = true;
                if (q == qb) involves_qb = true;
            }

            // If it uses qa or qb but is NOT a 2Q gate on {qa,qb}: stop the run
            if ((involves_qa || involves_qb) && !(involves_qa && involves_qb && next.qubits.size() == 2)) {
                break;
            }
            if (involves_qa && involves_qb && next.qubits.size() == 2 &&
                next.qubits[0] == qa && next.qubits[1] == qb) {
                auto gate_opt = instruction_to_4x4(next);
                if (!gate_opt) break;  // unsupported: leave it for the outer loop
                accum = (*gate_opt) * accum;  // gates applied in order -> rightmost first in circuit
                block_insts.push_back(next);
                consumed[j] = true;
                ++block_count;
            } else if (!involves_qa && !involves_qb) {
                // Independent gate: skip over it, outer loop handles it
                ++j;
                continue;
            } else {
                break;
            }
            ++j;
        }

        // A lone gate skips the decomposition entirely. Nothing is lost by
        // that: its block holds one two-qubit gate, so the count guard below
        // could only accept a replacement with fewer instructions overall, and
        // a decomposition emitting an interaction rotation plus local
        // corrections never has fewer. Skipping is the same verdict, reached
        // without doing the work.
        if (block_count == 1) {
            optimized.instructions.push_back(inst);
        } else {
            const auto kak_circ = kak_decompose(accum, qa, qb);
            if (!kak_circ) {
                for (const auto& bi : block_insts) optimized.instructions.push_back(bi);
                continue;
            }

            // Two independent gates decide whether the decomposition is used,
            // and both are load-bearing. The verification net answers "is this
            // decomposition VALID": rebuild its 4x4 and require equality with
            // the block up to global phase. The count guard below answers "is
            // it WORTH keeping". Folding the two together would let a
            // numerical failure hide behind a size comparison.
            QuantumCircuit local(2);
            for (auto ki : kak_circ->instructions) {
                for (auto& q : ki.qubits) q = (q == qa) ? 0 : 1;
                local.instructions.push_back(std::move(ki));
            }
            const bool exact =
                matrices_equal_up_to_phase(circuit_to_4x4(local), accum);

            // Two-qubit gates are the metric. They dominate cost in every
            // backend, and they are the only count that is trustworthy at this
            // point: the cleanup sweep that follows this pass at level 3
            // merges and cancels single-qubit gates, so a total-gate
            // comparison taken here judges a circuit that no longer exists by
            // the time it runs. The two-qubit count is stable across that
            // sweep, since CXCancellation matches only CX pairs and this pass
            // emits RXX/RYY/RZZ.
            //
            // A tie is declined. The block holds two-qubit gates only, so a
            // replacement with as many of them is at best the same length, and
            // accepting one of the same length would rewrite this pass's own
            // output, moving its angles by a rounding on every run.
            const auto count_2q = [](const std::vector<Instruction>& v) {
                int n = 0;
                for (const auto& in : v)
                    if (in.qubits.size() == 2) ++n;
                return n;
            };
            const int kak_2q = count_2q(kak_circ->instructions);
            const int block_2q = count_2q(block_insts);
            const bool cheaper = kak_2q < block_2q;

            if (exact && cheaper) {
                for (const auto& ki : kak_circ->instructions) {
                    optimized.instructions.push_back(ki);
                }
            } else {
                for (const auto& bi : block_insts) {
                    optimized.instructions.push_back(bi);
                }
            }
        }
    }

    return DAGCircuit::from_circuit(optimized);
}

} // namespace lindblad
