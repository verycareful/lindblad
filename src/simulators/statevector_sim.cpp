// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/detail/born_draw.hpp"
#include "lindblad/detail/failure_collector.hpp"
#include "lindblad/detail/json.hpp"
#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/preflight.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/chunk_observers.hpp"
#include "lindblad/detail/shot_loop.hpp"
#include "lindblad/detail/sv_dense.hpp"
#include "lindblad/detail/sv_groups.hpp"
#include "lindblad/detail/sv_runs.hpp"
#include "lindblad/detail/sv_sampler.hpp"
#include "lindblad/detail/team_settle.hpp"
#include "lindblad/detail/sv_timing.hpp"
#include "lindblad/detail/team_model.hpp"
#include "lindblad/detail/threading_model.hpp"
#include "lindblad/detail/thread_cap.hpp"
#include "lindblad/detail/trivial_resets.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"
#include "lindblad/gates.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/operators.hpp"
#include <optional>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <thread>
#include <numeric>
#include <chrono>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <string>
#include <tuple>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lindblad {

// Thread-local RNG for mid-circuit measurement collapse.
// Seeded from run() for reproducibility; default-initialised from random_device otherwise.
thread_local std::mt19937_64 sv_sim_rng{std::random_device{}()};

// Forward declaration: shared Born-rule collapse helper (defined with the
// trajectory helpers below; used by the MEASURE/RESET dispatch cases).
template <class Rng>
static int sv_collapse_qubit(Statevector& sv, int qubit, Rng& rng, const char* ctx);

// =============================================================================
// apply_instruction — dispatch to the appropriate gate function
// =============================================================================

void StatevectorSimulator::apply_instruction(Statevector& sv,
                                            const Instruction& inst) {
    apply_instruction(sv, inst, inst.validation);
}

void StatevectorSimulator::apply_instruction(Statevector& sv,
                                            const Instruction& inst,
                                            ValidationOptions physical) {
    using GT = Instruction::GateType;
    const auto& q = inst.qubits;
    const auto& p = inst.params;

    switch (inst.type) {
        // Single-qubit gates
        case GT::H:    gates::apply_h(sv, q[0]); break;
        case GT::X:    gates::apply_x(sv, q[0]); break;
        case GT::Y:    gates::apply_y(sv, q[0]); break;
        case GT::Z:    gates::apply_z(sv, q[0]); break;
        case GT::S:    gates::apply_s(sv, q[0]); break;
        case GT::SDG:  gates::apply_sdg(sv, q[0]); break;
        case GT::T:    gates::apply_t(sv, q[0]); break;
        case GT::TDG:  gates::apply_tdg(sv, q[0]); break;
        case GT::SX:   gates::apply_sx(sv, q[0]); break;
        case GT::SXDG: gates::apply_sxdg(sv, q[0]); break;
        case GT::RX:   gates::apply_rx(sv, q[0], p[0]); break;
        case GT::RY:   gates::apply_ry(sv, q[0], p[0]); break;
        case GT::RZ:   gates::apply_rz(sv, q[0], p[0]); break;
        case GT::P:    gates::apply_p(sv, q[0], p[0]); break;
        case GT::U:    gates::apply_u(sv, q[0], p[0], p[1], p[2]); break;
        case GT::U1:   gates::apply_u1(sv, q[0], p[0]); break;
        case GT::U2:   gates::apply_u2(sv, q[0], p[0], p[1]); break;
        case GT::U3:   gates::apply_u3(sv, q[0], p[0], p[1], p[2]); break;

        // Two-qubit gates
        case GT::CX:   gates::apply_cx(sv, q[0], q[1]); break;
        case GT::CY:   gates::apply_cy(sv, q[0], q[1]); break;
        case GT::CZ:   gates::apply_cz(sv, q[0], q[1]); break;
        case GT::CH:   gates::apply_ch(sv, q[0], q[1]); break;
        case GT::SWAP: gates::apply_swap(sv, q[0], q[1]); break;
        case GT::ISWAP: gates::apply_iswap(sv, q[0], q[1]); break;
        case GT::CRX:  gates::apply_crx(sv, q[0], q[1], p[0]); break;
        case GT::CRY:  gates::apply_cry(sv, q[0], q[1], p[0]); break;
        case GT::CRZ:  gates::apply_crz(sv, q[0], q[1], p[0]); break;
        case GT::CP:   gates::apply_cp(sv, q[0], q[1], p[0]); break;
        case GT::CU:   gates::apply_cu(sv, q[0], q[1], p[0], p[1], p[2], p[3]); break;
        case GT::ECR:  gates::apply_ecr(sv, q[0], q[1]); break;
        case GT::RZX:  gates::apply_rzx(sv, q[0], q[1], p[0]); break;
        case GT::RXX:  gates::apply_rxx(sv, q[0], q[1], p[0]); break;
        case GT::RYY:  gates::apply_ryy(sv, q[0], q[1], p[0]); break;
        case GT::RZZ:  gates::apply_rzz(sv, q[0], q[1], p[0]); break;

        // Three-qubit gates
        case GT::CCX:   gates::apply_ccx(sv, q[0], q[1], q[2]); break;
        case GT::CCZ:   gates::apply_ccz(sv, q[0], q[1], q[2]); break;
        case GT::CSWAP: gates::apply_cswap(sv, q[0], q[1], q[2]); break;
        case GT::RCCX:  gates::apply_rccx(sv, q[0], q[1], q[2]); break;

        // Custom unitary
        case GT::UNITARY:
            gates::apply_unitary(sv, q, inst.matrix, physical);
            break;

        // Multi-controlled X: qubits = [controls..., target].
        case GT::MCX: {
            std::vector<int> controls(q.begin(), q.end() - 1);
            gates::apply_mcx(sv, controls, q.back());
            break;
        }
        // Multi-controlled phase (symmetric controls).
        case GT::MCP:
            gates::apply_mcp(sv, q, p[0]);
            break;
        // Basis permutation on the target subspace.
        case GT::PERMUTATION:
            gates::apply_permutation(sv, q, inst.permutation);
            break;

        // BARRIER — no effect on statevector
        case GT::BARRIER:
            break;

        // MEASURE: project the qubit to a random outcome, collapse and
        // renormalise via the shared Born-rule helper (outcome recording
        // happens in the trajectory runner, which calls the helper directly).
        case GT::MEASURE:
            sv_collapse_qubit(sv, q[0], sv_sim_rng,
                              "StatevectorSimulator::apply_instruction");
            break;

        // RESET: measure the qubit, then apply X if the outcome was |1⟩ so
        // the post-state is |0⟩.
        case GT::RESET:
            if (sv_collapse_qubit(sv, q[0], sv_sim_rng,
                                  "StatevectorSimulator::apply_instruction") == 1)
                gates::apply_x(sv, q[0]);
            break;

        // Parameterised — should have been resolved
        case GT::PARAM_RX:
        case GT::PARAM_RY:
        case GT::PARAM_RZ:
        case GT::PARAM_P:
        case GT::PARAM_U:
            throw std::runtime_error(
                "Unresolved parameterised gate: " + inst.gate_name() +
                ". Call assign_parameters() first."
            );
    }
}

// =============================================================================
// Trajectory helpers
// =============================================================================

// Collapse `qubit` to a sampled outcome (Born rule), renormalise, return it.
// Shared by the MEASURE/RESET dispatch cases and the trajectory runner
// rather than triplicating the same O(dim) loops at each call site. Both
// passes sweep the dim / 2 amplitude pairs (qubit = 0, qubit = 1) in runs of
// 2^qubit consecutive pairs, and divide them among the threads by pair count,
// so every thread has the same work whichever qubit is collapsed: the top
// qubit's pairs are one single run, which a division by whole runs would leave
// to one thread. The team is the statevector thread rule's for a streaming
// pass (detail::flat_work). The two sums are folded over fixed segments of
// pairs in segment order (detail::reduce_shares): the outcome is drawn against
// prob0 / total, so a sum whose last bits changed with the team could change a
// seeded outcome between a run on one thread and one on many.
// Rng = any UniformRandomBitGenerator: the thread's std::mt19937_64 for a
// MEASURE or RESET applied on its own, a shot's ShotRng inside a run.
template <class Rng>
static int sv_collapse_qubit(Statevector& sv, int qubit, Rng& rng, const char* ctx) {
    const size_t step = 1ULL << qubit;
    const size_t dim = sv.dim;
    double* __restrict__ rp = sv.real_parts;
    double* __restrict__ ip = sv.imag_parts;

    // Both halves are summed rather than taking the second as 1 - prob0, so the
    // draw is from the state's own normalised distribution and a state with no
    // norm is refused before the engine is touched.
    struct Halves {
        double prob0;
        double prob1;
    };
    const Halves h = detail::reduce_shares(
        dim / 2, detail::flat_work(dim), Halves{0.0, 0.0},
        [rp, ip, step, qubit](size_t b, size_t e) {
            Halves part{0.0, 0.0};
            auto add_run = [&part, rp, ip, step](size_t base, auto len) {
                const double* __restrict__ r0 = rp + base;
                const double* __restrict__ i0 = ip + base;
                const double* __restrict__ r1 = r0 + step;
                const double* __restrict__ i1 = i0 + step;
                double acc0 = 0.0;
                double acc1 = 0.0;
                #pragma omp simd reduction(+:acc0,acc1)
                for (size_t j = 0; j < len; ++j) {
                    acc0 += r0[j] * r0[j] + i0[j] * i0[j];
                    acc1 += r1[j] * r1[j] + i1[j] * i1[j];
                }
                part.prob0 += acc0;
                part.prob1 += acc1;
            };
            detail::sweep_pairs(b, e, qubit, add_run);
            return part;
        },
        [](Halves acc, Halves part) {
            return Halves{acc.prob0 + part.prob0, acc.prob1 + part.prob1};
        });
    const double prob0 = h.prob0;
    const double prob1 = h.prob1;
    const double total = prob0 + prob1;
    detail::require_norm_to_sample(std::sqrt(total), ctx);

    // prob0 / total is exactly 1 when prob1 is 0 and exactly 0 when prob0 is,
    // so the draw never picks an outcome of weight zero and p_out is positive.
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    const int outcome = (udist(rng) < prob0 / total) ? 0 : 1;
    const double p_out = (outcome == 0) ? prob0 : prob1;
    const double inv_norm = 1.0 / std::sqrt(p_out);
    const size_t keep_off = (outcome == 0) ? 0 : step;   // half that survives
    const size_t zero_off = step - keep_off;             // half that vanishes

    detail::for_each_share(dim / 2, detail::flat_work(dim), [=](size_t b, size_t e) {
        detail::sweep_pairs(b, e, qubit, [=](size_t base, auto len) {
            double* __restrict__ kr = rp + base + keep_off;
            double* __restrict__ ki = ip + base + keep_off;
            double* __restrict__ zr = rp + base + zero_off;
            double* __restrict__ zi = ip + base + zero_off;
            #pragma omp simd
            for (size_t j = 0; j < len; ++j) {
                kr[j] *= inv_norm;
                ki[j] *= inv_norm;
                zr[j] = 0.0;
                zi[j] = 0.0;
            }
        });
    });
    return outcome;
}

// Execute one trajectory: classical conditions are honoured against `clreg`,
// MEASURE collapses the state and records its outcome into `clreg`, and RESET
// collapses its qubit and flips a 1 back to 0. Every draw comes from `rng`:
// a RESET is handled here rather than by apply_instruction, whose RESET draws
// from the thread's own engine, which a shot thread never seeds.
// first = the instruction to start from: 0, or the end of a prefix a snapshot
// has already run.
// ctx = the public entry point a refused collapse names.
// runner = the run's observation harness, or null when nothing is watching.
// position = where the shot has reached, told which instruction is about to
//            execute; null outside run().
// An instruction that is skipped (a barrier, or a conditioned gate whose
// condition does not hold) still fires its anchors: the anchor names a point
// the run reached, and a caller watching every instruction wants to see the
// state at that point whether or not it changed.
template <class Rng>
static void sv_run_trajectory(StatevectorSimulator& sim, Statevector& sv,
                              const QuantumCircuit& circuit,
                              std::vector<int>& clreg, int n_clbits,
                              Rng& rng, std::size_t first,
                              const char* ctx,
                              detail::ObservationRunner* runner = nullptr,
                              detail::ShotPosition* position = nullptr) {
    using GT = Instruction::GateType;

    const StateView view(StateForm::Statevector, &sv, sv.n_qubits);
    if (runner) runner->at_start(view);

    int index = static_cast<int>(first) - 1;
    for (std::size_t i = first; i < circuit.instructions.size(); ++i) {
        const Instruction& inst = circuit.instructions[i];
        ++index;
        if (runner) runner->before_instruction(index, inst, view);
        if (position) position->at_instruction(index, &inst);

        bool skip = inst.type == GT::BARRIER;
        if (!skip && inst.has_condition) {
            const int cv = (inst.condition_clbit < n_clbits)
                           ? clreg[inst.condition_clbit] : 0;
            if (cv != inst.condition_value) skip = true;
        }

        if (!skip) {
            if (inst.type == GT::MEASURE) {
                const int qubit = inst.qubits[0];
                const int clbit = inst.clbits.empty() ? -1 : inst.clbits[0];
                const int outcome =
                    sv_collapse_qubit(sv, qubit, rng, ctx);
                if (clbit >= 0 && clbit < n_clbits) clreg[clbit] = outcome;
            } else if (inst.type == GT::RESET) {
                if (sv_collapse_qubit(sv, inst.qubits[0], rng, ctx) == 1)
                    gates::apply_x(sv, inst.qubits[0]);
            } else {
                sim.apply_instruction(sv, inst, {Validation::Ignore});
            }
        }

        if (runner) runner->after_instruction(index, inst, view);
    }

    if (runner) runner->at_end(view, index);
    if (position) position->leave_instructions();
}

// One sample of the whole register from `sv`'s own normalised distribution:
// the basis index drawn, bit q being qubit q. Refuses a state with no norm
// before the draw.
template <class Rng>
static std::size_t sv_sample_register(const Statevector& sv, Rng& rng) {
    const auto weight = [&sv](std::size_t i) {
        return sv.real_parts[i] * sv.real_parts[i] + sv.imag_parts[i] * sv.imag_parts[i];
    };
    double total = 0.0;
    for (std::size_t i = 0; i < sv.dim; ++i) total += weight(i);
    detail::require_norm_to_sample(std::sqrt(total), "StatevectorSimulator::run");
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    return detail::born_draw_linear(sv.dim, total, udist(rng), weight);
}

// True when no instruction (other than BARRIER) acts on a qubit after that
// qubit has been measured: the pre-measurement state is then deterministic and
// outcomes can be sampled from one forward pass instead of per-shot reruns.
static bool sv_measures_are_terminal(const QuantumCircuit& circuit) {
    std::vector<bool> measured(static_cast<size_t>(circuit.n_qubits), false);
    for (const auto& inst : circuit.instructions) {
        if (inst.type == Instruction::GateType::BARRIER) continue;
        for (int q : inst.qubits)
            if (q >= 0 && q < circuit.n_qubits &&
                measured[static_cast<size_t>(q)])
                return false;
        if (inst.type == Instruction::GateType::MEASURE)
            measured[static_cast<size_t>(inst.qubits[0])] = true;
    }
    return true;
}

// =============================================================================
// simulate_circuit
// =============================================================================

// The body of simulate_circuit, shared with eval_expectation so that each
// refusal names the entry point its caller actually called.
//
// Trajectory semantics (docs/api/simulators.md, Execution semantics):
// classical conditions are honoured against a local register and MEASURE
// outcomes are recorded into it (collapse drawn from the thread-local RNG).
// For circuits without measurement or conditioning this reduces to the plain
// forward pass.
//
// Both are public entries that do not pass through run(), so they own the
// checks run() makes before its first gate: the instruction pass, then the
// physical pre-flight. The trajectory below then applies under Ignore, the
// same division run() uses. Under Repair::Attempt a repaired copy is executed
// and the caller's circuit is left exactly as it was handed over;
// Repair::None binds straight to it and nothing is copied.
// A register over the statevector limit, refused by name before any state is
// sized, so the caller is told about the limit and the setting that lifts it
// rather than about memory.
static void check_qubit_limit(int n_qubits, QubitLimit limit, const char* entry_point) {
    const int ceiling = max_statevector_qubits(limit);
    if (n_qubits <= ceiling) return;
    std::string what = "the circuit has " + std::to_string(n_qubits) +
                       " qubits, over the statevector limit of " + std::to_string(ceiling);
    if (limit == QubitLimit::Enforce && n_qubits <= LIFTED_MAX_QUBITS) {
        what += "; Options::qubit_limit = QubitLimit::Lift raises it to " +
                std::to_string(LIFTED_MAX_QUBITS);
    }
    detail::raise<InvalidArgument>(entry_point, what);
}

static void sv_simulate(StatevectorSimulator& sim, Statevector& sv,
                        const QuantumCircuit& circuit_in, const char* ctx) {
    detail::preflight_instructions(circuit_in, ctx);
    std::optional<QuantumCircuit> repaired_storage =
        circuit_in.validated_physical();
    const QuantumCircuit& circuit =
        repaired_storage ? *repaired_storage : circuit_in;

    const int n_clbits =
        circuit.n_clbits > 0 ? circuit.n_clbits : circuit.n_qubits;
    std::vector<int> clreg(static_cast<size_t>(n_clbits), 0);
    sv_run_trajectory(sim, sv, circuit, clreg, n_clbits, sv_sim_rng, 0, ctx);
}

namespace {

// The memory the threading model's scratch state may use beside the `held`
// bytes a call already needs: what the call's memory cap leaves.
std::uint64_t sv_scratch_room(std::uint64_t max_memory_mb, std::uint64_t held) {
    const std::uint64_t cap = detail::resolve_memory_cap_bytes(max_memory_mb);
    return cap > held ? cap - held : 0;
}

}  // namespace

void StatevectorSimulator::simulate_circuit(
    Statevector& sv,
    const QuantumCircuit& circuit_in
) {
    const detail::ScopedThreadCap threads(options.max_parallel_threads,
                                          "StatevectorSimulator::simulate_circuit");
    const detail::ScopedParallelGrain grain(options.min_amplitudes_per_thread);
    detail::check_threading_costs("StatevectorSimulator::simulate_circuit", options.threading_costs);
    const detail::ScopedPlacement placement(options.thread_placement);
    const detail::ScopedTeamModel team_model(
        options.min_amplitudes_per_thread == 0, options.threading_costs,
        sv_scratch_room(options.max_memory_mb, detail::complex_bytes(sv.dim)));
    sv_simulate(*this, sv, circuit_in, "StatevectorSimulator::simulate_circuit");
}

// =============================================================================
// eval_expectation
// =============================================================================

double StatevectorSimulator::eval_expectation(
    const QuantumCircuit& circuit,
    const SparsePauliOp& observable
) {
    const detail::ScopedThreadCap threads(options.max_parallel_threads,
                                          "StatevectorSimulator::eval_expectation");
    const detail::ScopedParallelGrain grain(options.min_amplitudes_per_thread);
    if (circuit.n_qubits < 1) {
        detail::raise<InvalidArgument>("StatevectorSimulator::eval_expectation",
                                       "circuit must have at least 1 qubit");
    }
    detail::check_threading_costs("StatevectorSimulator::eval_expectation", options.threading_costs);
    check_qubit_limit(circuit.n_qubits, options.qubit_limit,
                      "StatevectorSimulator::eval_expectation");

    // Strict exact-evaluation rule (docs/api/simulators.md): an exact
    // expectation value is undefined for stochastic evolution. Circuits with
    // measurement or classical conditioning must be estimated from counts
    // (run() with shots > 0) instead of silently evaluating one trajectory.
    for (const auto& inst : circuit.instructions) {
        if (inst.type == Instruction::GateType::MEASURE ||
            inst.has_condition) {
            detail::raise<InvalidArgument>("StatevectorSimulator::eval_expectation",
                "circuit contains measurement or classically-conditioned "
                "instructions; the exact expectation of a stochastic trajectory is "
                "undefined. Use run() with shots > 0 and estimate from counts.");
        }
    }

    thread_local std::unique_ptr<Statevector> sv_work;
    if (!sv_work || sv_work->n_qubits != circuit.n_qubits) {
        // The one state this evaluation allocates, judged against the same cap
        // run() answers to. A state kept from the last call of this width is
        // reused and allocates nothing.
        (void)detail::require_memory_budget(
            detail::complex_bytes(detail::pow2_saturating(circuit.n_qubits)),
            options.max_memory_mb, "StatevectorSimulator::eval_expectation");
        sv_work.reset();
        sv_work = std::make_unique<Statevector>(circuit.n_qubits, options.qubit_limit);
    } else {
        sv_work->initialize();
    }

    const detail::ScopedPlacement placement(options.thread_placement);
    const detail::ScopedTeamModel team_model(
        options.min_amplitudes_per_thread == 0, options.threading_costs,
        sv_scratch_room(options.max_memory_mb, detail::complex_bytes(sv_work->dim)));
    sv_simulate(*this, *sv_work, circuit, "StatevectorSimulator::eval_expectation");
    return observable.expectation_value(*sv_work);
}

// =============================================================================
// run
// =============================================================================

// =============================================================================
// Gate fusion - fuse runs of small gates into dense k-qubit blocks
// =============================================================================
// At large n every gate application is a full sweep of 2^n amplitudes and
// the simulation is memory-bound: k gates on overlapping supports cost k
// sweeps but could cost one. This pre-pass merges consecutive FUSABLE gates
// while the union of their supports stays within Options::fusion_max_qubit,
// composes each block into a dense 2^k x 2^k unitary (by applying the member
// gates to basis columns through the simulator's own dispatch, so every gate
// type composes exactly), and emits it as an ordinary UNITARY instruction
// handled by the existing gates::apply_unitary kernel. Blocks with a single
// member emit the original instruction.
//
// Semantics are untouched by construction: MEASURE / RESET / BARRIER,
// classically-conditioned instructions, unresolved parameterised gates, and
// the structured ops (MCX / MCP / PERMUTATION, which already have fast
// native paths) are never fused; they flush the current block and pass
// through verbatim. The result is a plain QuantumCircuit, so all execution
// paths (including per-shot trajectories, which then reuse the fused plan
// across every shot) consume it unchanged.
//
// Which blocks are worth forming is decided by cost, at every size. A block
// replaces its members with one pass over the state, which pays when the
// members' passes cost more than the block's (below), and the block has to be
// composed first, which costs time once per plan. So a window of gates is
// fused only when its saving over every run of the plan exceeds the time to
// compose it: the plan is shared by every shot of a per-shot run, so a circuit
// run for many shots fuses far more readily than one run once, and a circuit
// too small for any block to repay its composition stays unfused (and is then
// bit-identical to the unfused path). Before the costs are measured, a bound
// on what any stretch could save is checked against what composing its
// members costs at least; when no stretch can pay, nothing is measured.
//
// Options::fusion_enable and fusion_max_qubit (Aer-parity names) limit what
// may fuse. Options::fusion_threshold, when set, names the fewest qubits at
// which fusion engages, and the plan is then the cheapest by pass costs alone
// (composition not weighed), as the caller asked for fusion at that size.
// Options::fusion_costs set fixes the pass costs and with them the plan: no
// time is read, so the plan depends on the circuit and the shot count only.
// =============================================================================

namespace {

constexpr int SV_FUSION_MAX_QUBIT_LIMIT = 6;  // block scratch is 2^k x 2^k; 6 -> 64x64
constexpr std::size_t SV_BYTES_PER_AMP = 16;  // SoA double re + im per amplitude

// Bounds for the calibration state's size. The fallback applies when the OS
// reports no L3 (containers, exotic platforms); the clamp guards the
// formula against garbage detection values.
constexpr std::size_t SV_FUSION_LLC_FALLBACK = std::size_t(32) << 20;  // 32 MiB
constexpr std::size_t SV_FUSION_LLC_MIN = std::size_t(1) << 20;        // 1 MiB
constexpr std::size_t SV_FUSION_LLC_MAX = std::size_t(1) << 30;        // 1 GiB

bool sv_gate_is_fusable(const Instruction& inst, int max_qubit) {
    using GT = Instruction::GateType;
    if (inst.has_condition) return false;
    switch (inst.type) {
        case GT::MEASURE: case GT::RESET: case GT::BARRIER:
        case GT::MCX: case GT::MCP: case GT::PERMUTATION:
        case GT::PARAM_RX: case GT::PARAM_RY: case GT::PARAM_RZ:
        case GT::PARAM_P: case GT::PARAM_U:
            return false;
        default:
            return static_cast<int>(inst.qubits.size()) <= max_qubit;
    }
}

// =============================================================================
// Fusion costs - measured once per process, or set by the caller
// =============================================================================
// The pre-pass weighs a block against the gates it replaces, so it needs what
// each costs on this machine, in units of one H gate's pass over the state.
// The passes are timed over a prefix of the run's own state, 2^m amplitudes:
// the whole state up to four LLC instances (the regime the run is in), four
// instances' worth beyond that (a pass that size is memory-bound, where every
// large run lives, and the measurement stays short), never under
// 2^kFusionCalibrationMinQubits (the smallest state on which every block
// width has distinct targets and a whole tile). Every time is the fastest of
// kFusionTimingRounds alternating stretches: interference (another process, a
// thread placed badly, a state about the size of the caches partly evicted)
// only ever slows a stretch down. H passes run first until the state has
// settled, since the fill divides the state among threads differently from a
// gate's sweep. Costs are rounded to quarter steps so that ordinary noise
// rarely changes one, and kept for the rest of the process, one entry per
// calibration, thread count, per-thread grain and m.
//
// Under Hybrid and OneThread, a dense k-qubit block's pass takes the longer
// of its arithmetic and an H pass over the prefix, since it reads and writes
// every amplitude once as H does; the two differ in the threads they time on.
//
//   Hybrid       the arithmetic on the run's threads, on a scratch state of
//                2^kFusionComputeQubits amplitudes per thread (each share in
//                its core's cache, so only arithmetic is timed, and whatever
//                the cores gain from more threads is in the time); the H pass,
//                the diagonal block and the controlled phase on the run's
//                threads over the prefix. A pass that moves a quarter of the
//                lines is close to a quarter of an H pass on many threads, but
//                not on one, where each line's latency rather than the
//                bandwidth bounds it.
//   OneThread    everything on one thread, the arithmetic on a scratch state
//                of 2^kFusionComputeQubits amplitudes. When the state does not
//                fit in cache, more threads spread a block's arithmetic while
//                the H pass stays bound by memory, so the one-thread cost is an
//                upper bound and the plan errs toward fusing less.
//   RunThreads   every kernel timed directly on the run's threads over the
//                prefix, in stretches of kFusionThoroughSeconds.
constexpr int kFusionCalibrationMinQubits = 9;
constexpr int kFusionComputeQubits = 13;           // 128 KiB of amplitudes
constexpr double kFusionTimingSeconds = 2e-3;      // Hybrid and OneThread stretches
constexpr double kFusionThoroughSeconds = 20e-3;   // RunThreads stretches
constexpr int kFusionTimingRounds = 7;
constexpr double kFusionSettleSeconds = 20e-3;     // H passes before the passes are timed
constexpr double kFusionCostStep = 0.25;

using FusionCosts = StatevectorSimulator::FusionCosts;
using FusionCalibration = StatevectorSimulator::FusionCalibration;

int sv_fusion_calibration_qubits(int n) {
    std::size_t llc = hw::llc_bytes();
    if (llc == 0) llc = SV_FUSION_LLC_FALLBACK;
    llc = std::clamp(llc, SV_FUSION_LLC_MIN, SV_FUSION_LLC_MAX);
    int m = 1;
    while ((SV_BYTES_PER_AMP << m) < 4 * llc) ++m;
    return std::max(kFusionCalibrationMinQubits, std::min(n, m));
}

// The fastest per-call time of each kernel over kFusionTimingRounds rounds.
template <class... F>
std::array<double, sizeof...(F)> sv_fastest(double seconds, F&... f) {
    return detail::fastest(kFusionTimingRounds, seconds, f...);
}

double sv_round_cost(double c) {
    return std::max(kFusionCostStep, std::round(c / kFusionCostStep) * kFusionCostStep);
}

// A block's pass, dense or diagonal, loads and stores every cache line once,
// as an H pass does, so it never costs less than one. A lower reading means
// the two passes were timed in different cache states, which happens on a
// state about the size of the last-level cache, where how much of it stays
// cached varies from moment to moment; a plan built on it fuses far more than
// pays (a QFT then runs about a quarter slower than unfused).
double sv_block_cost(double c) { return std::max(1.0, sv_round_cost(c)); }

using CalibrationKernels = detail::CalibrationKernels;

// The team a pass of the run's gets, for a measurement that times its arithmetic
// on that many threads: the team model's choice when one is in force (looked up
// without noting it in the execution report), else the grain rule's.
int sv_calibration_team(const detail::SvWork& work) {
    if (detail::TeamModel* model = detail::t_team_model) {
        const int modelled = model->team(work).threads;
        if (modelled > 0)
            return static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(modelled),
                                                          hw::available_threads()));
    }
    return detail::sv_team_grain(work.grain_work);
}

// Each dense block's arithmetic per amplitude, blocks from k = first_k to
// last_k, into per_amp[k - 1], timed on the team the block's pass over 2^m
// amplitudes would get (sized by its work: dim for the one- and two-qubit
// group sweep, dim * 2^k / 2 for the tiles, sv_dense.hpp), on a
// scratch state of 2^kFusionComputeQubits amplitudes per thread of that team,
// so every thread's share stays in its core's cache and no memory traffic is
// timed; never on more than 2^m, so that a pass short enough for its fixed
// costs (the team's start, the plan) to matter pays them as the run's does.
void sv_dense_compute(int m, int first_k, int last_k, double stretch, double* per_amp) {
    for (int k = first_k; k <= last_k; ++k) {
        const std::size_t dim = std::size_t{1} << m;
        const int team = sv_calibration_team(detail::dense_work(dim, k, dim << (k <= 2 ? 0 : k - 1)));
        detail::ScopedThreadCap cap(team, "StatevectorSimulator::run");
        const int q = std::min(
            m, kFusionComputeQubits +
                   static_cast<int>(std::bit_width(static_cast<unsigned>(team - 1))));
        Statevector small(q);
        const CalibrationKernels c{small.real_parts, small.imag_parts, q};
        c.fill();
        const std::vector<int> t = c.targets(k);
        const std::vector<Complex128> f = CalibrationKernels::dft(k);
        auto dense = [&] { detail::apply_dense(c.re, c.im, c.dim(), t, f); };
        per_amp[k - 1] = sv_fastest(stretch, dense)[0] / static_cast<double>(c.dim());
    }
}

// Measures the costs, the passes on re, im, 2^m amplitudes of scratch (their
// contents are overwritten): dense blocks from k = first_k to last_k, and the
// diagonal block and controlled phase when first_k is 1. Entries outside are
// left as in `costs`. *h_seconds is the time of one H pass over the 2^m
// amplitudes, the unit the costs are in.
FusionCosts sv_measure_fusion_costs(double* re, double* im, int m, int first_k, int last_k,
                                    FusionCalibration calibration, FusionCosts costs,
                                    double* h_seconds) {
    const bool direct = calibration == FusionCalibration::RunThreads;
    const double stretch = direct ? kFusionThoroughSeconds : kFusionTimingSeconds;
    const CalibrationKernels run{re, im, m};
    // Every pass changes its targets from call to call, as a circuit's gates do:
    // amplitudes then move between the cores of a team, which a repeated target
    // would not show and which weighs differently on a gate than on a block.
    unsigned h_calls = 0, cphase_calls = 0, diagonal_calls = 0;
    auto h = [&] { run.h_at(static_cast<int>(h_calls++ % static_cast<unsigned>(m))); };
    // A controlled phase on two qubits at kLaneBits or above (the case
    // costs.controlled_phase stands for): the lower qubit and the gap move.
    const int lo_count = m - 1 - detail::kLaneBits;
    auto cphase = [&] {
        const unsigned c = cphase_calls++;
        const int lo = detail::kLaneBits + static_cast<int>(c % static_cast<unsigned>(lo_count));
        const int hi = lo + 1 +
                       static_cast<int>((c / static_cast<unsigned>(lo_count)) %
                                        static_cast<unsigned>(m - 1 - lo));
        run.cphase_at(lo, hi);
    };
    const std::vector<Complex128> d = CalibrationKernels::phases(last_k);
    auto diagonal = [&] {
        detail::apply_dense(run.re, run.im, run.dim(),
                            detail::moving_targets(last_k, m, diagonal_calls++ % static_cast<unsigned>(m)), d);
    };

    // OneThread times everything on one thread, the others on the run's.
    // Hybrid and OneThread time the arithmetic first, then the passes over the
    // run's state.
    std::optional<detail::ScopedThreadCap> one_thread;
    if (calibration == FusionCalibration::OneThread)
        one_thread.emplace(1, "StatevectorSimulator::run");
    double dense_compute[detail::kDenseMaxQubits] = {};
    if (!direct) sv_dense_compute(m, first_k, last_k, stretch, dense_compute);
    run.fill();
    run.settle(kFusionSettleSeconds);
    const auto t = first_k == 1 ? sv_fastest(stretch, h, cphase, diagonal)
                                : std::array<double, 3>{sv_fastest(stretch, h)[0], 0.0, 0.0};
    const double h_pass = t[0];
    *h_seconds = h_pass;
    if (first_k == 1) {
        costs.controlled_phase = sv_round_cost(t[1] / h_pass);
        costs.diagonal = sv_block_cost(t[2] / h_pass);
    }

    for (int k = first_k; k <= last_k; ++k) {
        if (direct) {
            const std::vector<Complex128> f = CalibrationKernels::dft(k);
            unsigned dense_calls = 0;
            auto dense = [&] {
                detail::apply_dense(run.re, run.im, run.dim(),
                                    detail::moving_targets(k, m, dense_calls++ % static_cast<unsigned>(m)), f);
            };
            const auto pair = sv_fastest(stretch, h, dense);
            costs.dense[k - 1] = sv_block_cost(pair[1] / pair[0]);
        } else {
            const double h_per_amp = h_pass / static_cast<double>(run.dim());
            costs.dense[k - 1] =
                sv_round_cost(std::max(dense_compute[k - 1], h_per_amp) / h_per_amp);
        }
    }
    return costs;
}

std::mutex& sv_fusion_cost_mutex() {
    static std::mutex m;
    return m;
}

// A cache entry: the costs, the widest dense block measured so far (an
// entry is extended, never remeasured, when a run allows wider blocks), the
// time of one H pass over the calibration state in seconds (the unit the costs
// are in; 0 until measured), and a quick reading of it that decides whether
// the costs are worth measuring at all (0 until read).
struct CachedFusionCosts {
    FusionCosts costs;
    int widest = 0;
    double h_seconds = 0.0;
    double h_quick_seconds = 0.0;
};
using FusionCostKey = std::tuple<int, std::size_t, std::size_t, int, int>;
std::map<FusionCostKey, CachedFusionCosts>& sv_fusion_cost_cache() {
    static std::map<FusionCostKey, CachedFusionCosts> cache;
    return cache;
}

// What a calibration gives: the costs, and how long one H pass over a state of
// the run's size takes, which turns them into seconds.
struct FusionMeasure {
    FusionCosts costs;
    double h_seconds = 0.0;  // one H pass over 2^n amplitudes, n the run's qubits
};

// The cache entry's key and the size of its calibration state for a run of n
// qubits under the calling thread's limits. Under a team model the team the
// run's passes are pinned to (TeamModel::set_run_choice) is part of it: the
// passes are timed on that team, and every team the settling weighs prices
// its own plan.
FusionCostKey sv_fusion_key(int n, FusionCalibration calibration, int* m) {
    *m = sv_fusion_calibration_qubits(n);
    const std::size_t threads =
        calibration == FusionCalibration::OneThread ? 1 : hw::available_threads();
    int model = 0;
    if (const detail::TeamModel* tm = detail::t_team_model) {
        const detail::TeamChoice pinned = tm->run_choice();
        model = pinned.threads > 0 ? detail::encode_cell(pinned.threads, pinned.layout) : 1;
    }
    return {static_cast<int>(calibration), threads, detail::parallel_grain(), *m, model};
}

// Whether the costs for a run of n qubits, dense blocks up to max_k, are
// measured already under the calling thread's limits.
bool sv_fusion_costs_cached(int n, int max_k, FusionCalibration calibration) {
    int m = 0;
    const FusionCostKey key = sv_fusion_key(n, calibration, &m);
    std::lock_guard<std::mutex> lock(sv_fusion_cost_mutex());
    const auto it = sv_fusion_cost_cache().find(key);
    return it != sv_fusion_cost_cache().end() && it->second.widest >= max_k;
}

// Whether some H pass is on record for a run of n qubits under the calling
// thread's limits, so that sv_fusion_h_estimate times nothing.
bool sv_fusion_h_known(int n, FusionCalibration calibration) {
    int m = 0;
    const FusionCostKey key = sv_fusion_key(n, calibration, &m);
    std::lock_guard<std::mutex> lock(sv_fusion_cost_mutex());
    const auto it = sv_fusion_cost_cache().find(key);
    return it != sv_fusion_cost_cache().end() &&
           (it->second.h_seconds > 0.0 || it->second.h_quick_seconds > 0.0);
}

// Prices a plan on one thread while it lives, for a run whose shots go one to
// a thread: each block and each gate it replaces then run on that thread
// alone, whatever team the state's size would give a single walk. Under a team
// model the pin says so, and the model's own pin comes back at the end; without
// one, a thread cap does.
constexpr detail::TeamChoice kLoneThread{1, detail::TeamLayout::Packed};
class ScopedLoneThreadPricing {
public:
    explicit ScopedLoneThreadPricing(bool on) {
        if (!on) return;
        if (detail::t_team_model != nullptr) {
            model_ = detail::t_team_model;
            keep_ = model_->run_choice();
            model_->set_run_choice(kLoneThread);
        } else {
            cap_.emplace(1, "StatevectorSimulator::run");
        }
    }
    ~ScopedLoneThreadPricing() {
        if (model_ != nullptr) model_->set_run_choice(keep_);
    }
    ScopedLoneThreadPricing(const ScopedLoneThreadPricing&) = delete;
    ScopedLoneThreadPricing& operator=(const ScopedLoneThreadPricing&) = delete;

private:
    detail::TeamModel* model_ = nullptr;
    detail::TeamChoice keep_{};
    std::optional<detail::ScopedThreadCap> cap_;
};

// One H pass over a state of n qubits, from an H pass over 2^m amplitudes: the
// passes are bandwidth-bound where the state is large and the time is
// proportional to the amplitudes.
double sv_scale_h_seconds(double h_seconds, int m, int n) { return std::ldexp(h_seconds, n - m); }

// The costs for a state of n qubits under the calling thread's limits, dense
// blocks up to max_k qubits: the cached measurement, else measured now (only
// the widths the cache lacks) on scratch, 2^m amplitudes of re and im when
// the caller has that much to spare (null when it has not, and a scratch state
// is made). *used_buffer says whether re and im were overwritten. Holding the
// lock while measuring keeps a second caller from timing beside it and lets
// that caller reuse the result.
FusionMeasure sv_fusion_costs(int n, int max_k, FusionCalibration calibration, double* re,
                              double* im, bool* used_buffer = nullptr) {
    if (used_buffer != nullptr) *used_buffer = false;
    // The passes are timed on the teams the run's own passes get (the team
    // model's when one is in force, else the grain rule's), so a block is
    // priced against the H pass it replaces on the threads that will run both.
    int m = 0;
    const FusionCostKey key = sv_fusion_key(n, calibration, &m);
    std::lock_guard<std::mutex> lock(sv_fusion_cost_mutex());
    CachedFusionCosts& entry = sv_fusion_cost_cache()[key];
    if (entry.widest < max_k) {
        const int first_k = entry.widest + 1;
        if (re != nullptr && m <= n) {
            entry.costs = sv_measure_fusion_costs(re, im, m, first_k, max_k, calibration,
                                                  entry.costs, &entry.h_seconds);
            if (used_buffer != nullptr) *used_buffer = true;
        } else {
            Statevector scratch(m);
            entry.costs = sv_measure_fusion_costs(scratch.real_parts, scratch.imag_parts, m, first_k,
                                                  max_k, calibration, entry.costs,
                                                  &entry.h_seconds);
        }
        entry.widest = max_k;
    }
    return {entry.costs, sv_scale_h_seconds(entry.h_seconds, m, n)};
}

// How long one H pass over a state of n qubits takes, roughly: the cached
// measurement when there is one, else a short reading (two stretches of 0.2 ms
// at the same state size and on the same teams as the calibration). It only
// decides whether measuring the costs can pay, so it errs on no side but speed.
// *used_buffer says whether re and im were overwritten.
constexpr double kFusionQuickSeconds = 200e-6;
constexpr int kFusionQuickRounds = 2;
double sv_fusion_h_estimate(int n, FusionCalibration calibration, double* re, double* im,
                            bool* used_buffer) {
    *used_buffer = false;
    int m = 0;
    const FusionCostKey key = sv_fusion_key(n, calibration, &m);
    std::lock_guard<std::mutex> lock(sv_fusion_cost_mutex());
    CachedFusionCosts& entry = sv_fusion_cost_cache()[key];
    if (entry.h_seconds > 0.0) return sv_scale_h_seconds(entry.h_seconds, m, n);
    if (entry.h_quick_seconds <= 0.0) {
        auto read = [&](double* r, double* i) {
            const CalibrationKernels kernels{r, i, m};
            kernels.fill();
            auto h = [&] { kernels.h(); };
            return detail::fastest(kFusionQuickRounds, kFusionQuickSeconds, h)[0];
        };
        if (re != nullptr && m <= n) {
            entry.h_quick_seconds = read(re, im);
            *used_buffer = true;
        } else {
            Statevector scratch(m);
            entry.h_quick_seconds = read(scratch.real_parts, scratch.imag_parts);
        }
    }
    return sv_scale_h_seconds(entry.h_quick_seconds, m, n);
}

// Refuses a set Options::fusion_costs with a missing or meaningless entry.
void sv_check_fusion_costs(const FusionCosts& c, int max_qubit) {
    auto bad = [](double x) { return !(x > 0.0) || !std::isfinite(x); };
    std::string missing;
    for (int k = 1; k <= max_qubit; ++k)
        if (bad(c.dense[k - 1])) missing += " dense[" + std::to_string(k - 1) + "]";
    if (bad(c.diagonal)) missing += " diagonal";
    if (bad(c.controlled_phase)) missing += " controlled_phase";
    if (!missing.empty())
        detail::raise<InvalidArgument>("StatevectorSimulator::run",
            "Options::fusion_costs is set but these entries are not finite and positive:" +
                missing + " (leave every entry zero to have them measured)");
}

// =============================================================================
// Choosing the blocks - the cheapest plan over each stretch of fusable gates
// =============================================================================
// Within a stretch of consecutive fusable instructions, best[i] is the
// cheapest cost of running the first i, and each gate is reached by trying
// every window that ends at it: the window's gates as one block when their
// qubits fit in max_qubit, else not at all. A window of one gate keeps the
// gate as written, at its own cost; a longer one costs a diagonal block when
// every member is diagonal (a block of diagonal gates is diagonal), a dense
// block of its width otherwise. Ties keep the shorter window, so equal costs
// leave gates unfused. Windows are at most kFusionWindow gates, which bounds
// the work at O(gates * kFusionWindow) and never binds in practice: a block of
// a few qubits rarely gathers that many gates.
constexpr std::size_t kFusionWindow = 128;

bool sv_gate_is_diagonal(const Instruction& inst) {
    using GT = Instruction::GateType;
    switch (inst.type) {
        case GT::Z: case GT::S: case GT::SDG: case GT::T: case GT::TDG:
        case GT::RZ: case GT::P: case GT::U1:
        case GT::CZ: case GT::CRZ: case GT::CP: case GT::RZZ: case GT::CCZ:
            return true;
        case GT::UNITARY: {
            const std::vector<Complex128>& m = inst.matrix;
            const std::size_t n = std::size_t{1} << inst.qubits.size();
            return m.size() == n * n && detail::sv_dense_impl::is_diagonal(m, n);
        }
        default:
            return false;
    }
}

// A gate's own pass, in H passes. A controlled phase loads and stores only
// the cache lines holding an amplitude it changes: a quarter of them for two
// qubits at kLaneBits or above (the case costs.controlled_phase measures),
// twice as many for each qubit fewer up there, never more than all of them.
double sv_gate_cost(const Instruction& inst, bool diagonal, const FusionCosts& costs) {
    using GT = Instruction::GateType;
    switch (inst.type) {
        case GT::CZ: case GT::CP: case GT::CCZ: {
            int high = 0;
            for (int q : inst.qubits) high += q >= detail::kLaneBits;
            return std::min(1.0, std::ldexp(costs.controlled_phase, 2 - high));
        }
        case GT::UNITARY:
            if (diagonal) return costs.diagonal;
            if (inst.qubits.size() <= static_cast<std::size_t>(detail::kDenseMaxQubits))
                return costs.dense[inst.qubits.size() - 1];
            return 1.0;
        default:
            return 1.0;
    }
}

// The block unitary of `members`, applied in order, as one UNITARY
// instruction on the union of their qubits, local slot b addressing qubit
// support[b] in order of first appearance. Each gate is composed by applying
// it to every column of the block through the simulator's own dispatch, so
// every gate type composes exactly.
Instruction sv_compose_block(StatevectorSimulator& sim, const Instruction* members,
                             std::size_t count) {
    std::vector<int> support;
    for (std::size_t g = 0; g < count; ++g)
        for (int q : members[g].qubits)
            if (std::find(support.begin(), support.end(), q) == support.end())
                support.push_back(q);
    const int k = static_cast<int>(support.size());
    const std::size_t d = std::size_t{1} << k;
    std::vector<Complex128> colM(d * d, Complex128(0.0, 0.0));  // column-major
    for (std::size_t c = 0; c < d; ++c) colM[c * d + c] = Complex128(1.0, 0.0);

    const detail::ScopedWatchPause pause;
    Statevector col(k);
    for (std::size_t g = 0; g < count; ++g) {
        Instruction local = members[g];
        for (auto& q : local.qubits)
            q = static_cast<int>(std::find(support.begin(), support.end(), q) - support.begin());
        for (std::size_t c = 0; c < d; ++c) {
            for (std::size_t r = 0; r < d; ++r) {
                col.real_parts[r] = colM[c * d + r].real;
                col.imag_parts[r] = colM[c * d + r].imag;
            }
            sim.apply_instruction(col, local, {Validation::Ignore});
            for (std::size_t r = 0; r < d; ++r)
                colM[c * d + r] = Complex128(col.real_parts[r], col.imag_parts[r]);
        }
    }

    Instruction fused;
    fused.type = Instruction::GateType::UNITARY;
    fused.qubits = support;
    // The block is a product the library formed from matrices the pre-flight
    // already accepted, so it carries no caller declaration to check. Its
    // drift away from exact unitarity is the accumulated rounding of that
    // product, which is the library's own arithmetic.
    fused.validation = {Validation::Ignore, 0.0};
    std::vector<Complex128> rowM(d * d);
    for (std::size_t r = 0; r < d; ++r)
        for (std::size_t c = 0; c < d; ++c) rowM[r * d + c] = colM[c * d + r];
    fused.matrix = std::move(rowM);
    return fused;
}

// =============================================================================
// Composing a block - what it costs, and what the plan weighs it against
// =============================================================================
// A block's matrix is built by applying each member to every column of the
// block, so composing costs time, once per plan. FusionPricing says how much,
// in H passes of the run's state, so that a window's cost can include it: the
// member gates times the measured seconds per member at the window's width,
// over the seconds of one H pass and the number of times the plan runs.
struct FusionPricing {
    double h_seconds = 0.0;                     // one H pass over the run's state
    std::array<double, SV_FUSION_MAX_QUBIT_LIMIT + 1> compose_seconds{};  // per member, by width
};

// Seconds to compose one member into a block of `width` qubits (1 to 6), the
// fastest of a few stretches over a fixed mix of members (one- and two-qubit
// gates and a two-qubit matrix), measured the first time a width is asked and
// kept for the process. The block's own passes run on 2^width amplitudes, so
// they are timed on the grain rule's teams, the model set aside.
constexpr std::size_t kFusionComposeMembers = 8;
constexpr double kFusionComposeStretchSeconds = 200e-6;
constexpr int kFusionComposeRounds = 3;

Instruction sv_member(Instruction::GateType type, std::vector<int> qubits,
                      std::vector<double> params = {}) {
    Instruction inst;
    inst.type = type;
    inst.qubits = std::move(qubits);
    inst.params = std::move(params);
    return inst;
}

std::vector<Instruction> sv_compose_reference(int width) {
    using GT = Instruction::GateType;
    std::vector<Instruction> members;
    for (std::size_t g = 0; g < kFusionComposeMembers; ++g) {
        const int a = static_cast<int>(g % static_cast<std::size_t>(width));
        const int b = static_cast<int>((g + 1) % static_cast<std::size_t>(width));
        if (width == 1) {
            members.push_back(g % 2 == 0 ? sv_member(GT::H, {a}) : sv_member(GT::RZ, {a}, {0.3}));
            continue;
        }
        switch (g % 4) {
            case 0: members.push_back(sv_member(GT::H, {a})); break;
            case 1: members.push_back(sv_member(GT::CX, {a, b})); break;
            case 2: {
                Instruction u = sv_member(GT::UNITARY, {a, b});
                u.matrix = detail::CalibrationKernels::dft(2);
                u.validation = {Validation::Ignore, 0.0};
                members.push_back(std::move(u));
                break;
            }
            default: members.push_back(sv_member(GT::RZ, {a}, {0.3})); break;
        }
    }
    return members;
}

double sv_compose_seconds(StatevectorSimulator& sim, int width);

double sv_compose_seconds_measured(StatevectorSimulator& sim, int width) {
    const detail::ScopedGrainRule grain_rule;
    const std::vector<Instruction> members = sv_compose_reference(width);
    auto compose = [&] {
        const Instruction block = sv_compose_block(sim, members.data(), members.size());
        if (block.qubits.size() != static_cast<std::size_t>(width))
            detail::raise_internal("StatevectorSimulator::run",
                                   "the reference block for fusion pricing has " +
                                       std::to_string(block.qubits.size()) +
                                       " qubits, expected " + std::to_string(width));
    };
    return detail::fastest(kFusionComposeRounds, kFusionComposeStretchSeconds, compose)[0] /
           static_cast<double>(members.size());
}

double sv_compose_seconds(StatevectorSimulator& sim, int width) {
    static std::mutex mutex;
    static std::array<double, SV_FUSION_MAX_QUBIT_LIMIT + 1> seconds{};
    std::lock_guard<std::mutex> lock(mutex);
    double& slot = seconds[static_cast<std::size_t>(width)];
    if (slot <= 0.0) slot = sv_compose_seconds_measured(sim, width);
    return slot;
}

// The seconds per member at each width up to max_qubit (width 1 included).
FusionPricing sv_fusion_pricing(StatevectorSimulator& sim, double h_seconds, int max_qubit) {
    FusionPricing pricing;
    pricing.h_seconds = h_seconds;
    for (int w = 1; w <= max_qubit; ++w)
        pricing.compose_seconds[static_cast<std::size_t>(w)] = sv_compose_seconds(sim, w);
    return pricing;
}

// How many times the plan runs, for the stretches before the first MEASURE,
// RESET or conditioned instruction (`prefix`, which a per-shot run with prefix
// reuse runs once) and for the rest (`after`, once per shot on a per-shot run).
struct FusionRuns {
    double prefix = 1.0;
    double after = 1.0;
};

// The cheapest plan for the fusable stretch gates[0, len): the blocks as
// [first, last + 1) pairs in order. With `pricing`, composing a block is part of
// its cost, spread over `runs`.
using FusionBlocks = std::vector<std::pair<std::size_t, std::size_t>>;
FusionBlocks sv_plan_stretch(const Instruction* gates, std::size_t len, int max_qubit,
                             const FusionCosts& costs, const FusionPricing* pricing, double runs) {
    std::vector<char> diagonal(len);
    std::vector<double> own(len);
    for (std::size_t i = 0; i < len; ++i) {
        diagonal[i] = sv_gate_is_diagonal(gates[i]);
        own[i] = sv_gate_cost(gates[i], diagonal[i] != 0, costs);
    }
    std::vector<double> best(len + 1, 0.0);
    std::vector<std::size_t> from(len + 1, 0);
    for (std::size_t i = 0; i < len; ++i) {
        best[i + 1] = std::numeric_limits<double>::infinity();
        int support[detail::kDenseMaxQubits];
        int width = 0;
        bool all_diagonal = true;
        const std::size_t lowest = i + 1 > kFusionWindow ? i + 1 - kFusionWindow : 0;
        for (std::size_t j = i + 1; j-- > lowest;) {
            bool fits = true;
            for (int q : gates[j].qubits) {
                if (std::find(support, support + width, q) != support + width) continue;
                if (width == max_qubit) {
                    fits = false;
                    break;
                }
                support[width++] = q;
            }
            if (!fits) break;
            all_diagonal = all_diagonal && diagonal[j] != 0;
            double cost = j == i ? own[i]
                          : all_diagonal ? costs.diagonal
                                         : costs.dense[width - 1];
            if (pricing != nullptr && j != i)
                cost += static_cast<double>(i - j + 1) *
                        pricing->compose_seconds[static_cast<std::size_t>(width)] /
                        (pricing->h_seconds * runs);
            if (best[j] + cost < best[i + 1]) {
                best[i + 1] = best[j] + cost;
                from[i + 1] = j;
            }
        }
    }
    FusionBlocks blocks;
    for (std::size_t e = len; e > 0; e = from[e]) blocks.emplace_back(from[e], e);
    std::reverse(blocks.begin(), blocks.end());
    return blocks;
}

// Whether an instruction decides the rest of a per-shot run: what a shot does
// from here on can differ from shot to shot.
bool sv_instruction_branches(const Instruction& inst) {
    using GT = Instruction::GateType;
    return inst.type == GT::MEASURE || inst.type == GT::RESET || inst.has_condition;
}

// Whether any stretch of fusable gates holds two or more, the least a block
// needs.
bool sv_fusion_has_pair(const QuantumCircuit& circuit, int max_qubit) {
    std::size_t members = 0;
    for (const auto& inst : circuit.instructions) {
        if (sv_gate_is_fusable(inst, max_qubit)) {
            if (++members >= 2) return true;
        } else {
            members = 0;
        }
    }
    return false;
}

// The circuit with its stretches of fusable gates planned (see above), or
// nothing when no stretch gains a block: the circuit then runs as written and
// is not copied.
std::optional<QuantumCircuit> sv_fuse_circuit(StatevectorSimulator& sim,
                                              const QuantumCircuit& circuit, int max_qubit,
                                              const FusionCosts& costs,
                                              const FusionPricing* pricing,
                                              const FusionRuns& runs) {
    struct Stretch {
        std::size_t begin, end;  // instruction indices [begin, end)
        FusionBlocks blocks;
    };
    std::vector<Stretch> stretches;
    bool any_block = false;
    bool branched = false;
    const std::vector<Instruction>& all = circuit.instructions;
    for (std::size_t i = 0; i < all.size();) {
        if (!sv_gate_is_fusable(all[i], max_qubit)) {
            if (sv_instruction_branches(all[i])) branched = true;
            ++i;
            continue;
        }
        std::size_t end = i;
        while (end < all.size() && sv_gate_is_fusable(all[end], max_qubit)) ++end;
        Stretch st{i, end, {}};
        st.blocks = sv_plan_stretch(all.data() + i, end - i, max_qubit, costs, pricing,
                                    branched ? runs.after : runs.prefix);
        for (const auto& [b, e] : st.blocks) any_block = any_block || e - b > 1;
        stretches.push_back(std::move(st));
        i = end;
    }
    if (!any_block) return std::nullopt;

    QuantumCircuit out(circuit.n_qubits, circuit.n_clbits);
    out.name = circuit.name;
    // Composing a block applies member gates to columns of 2^k amplitudes, far
    // below any team's grain: the model is set aside so that those passes ask
    // it nothing.
    const detail::ScopedGrainRule grain_rule;
    std::size_t next = 0;
    for (const Stretch& st : stretches) {
        for (; next < st.begin; ++next) out.instructions.push_back(all[next]);
        for (const auto& [b, e] : st.blocks) {
            if (e - b == 1) out.instructions.push_back(all[st.begin + b]);
            else out.instructions.push_back(sv_compose_block(sim, all.data() + st.begin + b, e - b));
        }
        next = st.end;
    }
    for (; next < all.size(); ++next) out.instructions.push_back(all[next]);
    return out;
}

// Whether fusing could pay for any stretch of the circuit, from the least that
// composing costs and the most a block can save: every non-matrix gate costs at
// most one H pass and a block at least one, so fusing m members saves at most
// m - 1 passes, against m members composed at the cheapest width. A stretch
// holding a matrix gate has no such bound (its pass costs what its width does)
// and is taken to be able to pay. `margin` widens the bound, for the reading
// of the H pass behind it is a quick one.
constexpr double kFusionPruneMargin = 2.0;
bool sv_fusion_may_pay(StatevectorSimulator& sim, const QuantumCircuit& circuit, int max_qubit,
                       double h_seconds, const FusionRuns& runs) {
    const double cheapest = sv_compose_seconds(sim, 1);
    std::size_t members = 0;
    bool matrix = false;
    bool branched = false;
    auto stretch_can_pay = [&] {
        const bool pays = members >= 2 &&
            (matrix || static_cast<double>(members - 1) * h_seconds * kFusionPruneMargin *
                               (branched ? runs.after : runs.prefix) >
                           static_cast<double>(members) * cheapest);
        members = 0;
        matrix = false;
        return pays;
    };
    for (const auto& inst : circuit.instructions) {
        if (sv_gate_is_fusable(inst, max_qubit)) {
            ++members;
            matrix = matrix || inst.type == Instruction::GateType::UNITARY;
            continue;
        }
        if (stretch_can_pay()) return true;
        if (sv_instruction_branches(inst)) branched = true;
    }
    return stretch_can_pay();
}

// =============================================================================
// PhaseClock - partitions one run() into PhaseTimes
// =============================================================================
// Each charge() bills the time since the previous charge (or since
// construction) to one phase and starts the next interval at the same reading,
// so the phases tile the run with no gap: their sum is construction to the last
// charge. Off, it reads no clock and every call returns at once.
class PhaseClock {
public:
    using Clock = std::chrono::steady_clock;

    explicit PhaseClock(bool on) : on_(on) {
        if (on_) last_ = Clock::now();
    }

    // slot = the PhaseTimes field the interval just ended belongs to
    void charge(double PhaseTimes::*slot) {
        if (!on_) return;
        const Clock::time_point now = Clock::now();
        times_.*slot += std::chrono::duration<double>(now - last_).count();
        last_ = now;
    }

    std::optional<PhaseTimes> result() const {
        if (!on_) return std::nullopt;
        return times_;
    }

private:
    bool on_;
    Clock::time_point last_{};
    PhaseTimes times_{};
};

// =============================================================================
// SvPlan - the circuit a run executes: the fusion plan, built on the run's team
// =============================================================================
// The fusion part of run(), shared with the settling below, which builds one
// plan per team it weighs. Unset fusion costs are measured, when this process
// has not measured them for the run's team yet, on the working state before
// it is written: no memory beyond the state the budget already counts. A
// buffer measured on is no longer |0...0>, which used_buffer says, and the
// caller writes the initial state over it. Under the automatic rule a short
// reading of the H pass comes first: when no stretch could repay composing
// its blocks, nothing more is measured and the circuit runs as written.
struct SvPlan {
    std::optional<QuantumCircuit> fused;  // empty: the circuit runs as written
    bool used_buffer = false;
    double calibration_seconds = 0.0;     // spent measuring fusion costs; 0 when cached
    // What composed the plan, so the settling can compose it again as a run does.
    bool composed = false;
    FusionCosts costs;
    std::optional<FusionPricing> pricing;
};

//   fuse             = fusion is enabled and some stretch holds a pair
//   engagement_named = Options::fusion_threshold > 0
//   runs             = how often the plan's stretches run (FusionRuns)
//   lone_threads     = the run's shots go one to a thread, which prices the plan
//   work             = the run's working state, written only by measurements
SvPlan sv_build_plan(StatevectorSimulator& sim, const QuantumCircuit& circuit, bool fuse,
                     bool engagement_named, const FusionRuns& runs, bool lone_threads,
                     Statevector& work, PhaseClock& clock) {
    using Clock = std::chrono::steady_clock;
    const StatevectorSimulator::Options& options = sim.options;
    SvPlan out;
    FusionCosts fusion_costs = options.fusion_costs;
    std::optional<FusionPricing> pricing;
    if (fuse && fusion_costs.unset()) {
        const auto c0 = Clock::now();
        const ScopedLoneThreadPricing one_thread(lone_threads);
        // Sizing the shot team may have woken every thread just now, and
        // workers still spinning would slow the one thread being timed.
        std::optional<detail::LeftoverWorkers> leftover;
        const auto quiet = [&] {
            if (!lone_threads) return;
            if (!leftover) leftover.emplace();
            (void)leftover->clear_for(kLoneThread);
        };
        bool used = false;
        if (!engagement_named) {
            if (!sv_fusion_h_known(circuit.n_qubits, options.fusion_calibration)) quiet();
            const double h_estimate = sv_fusion_h_estimate(
                circuit.n_qubits, options.fusion_calibration, work.real_parts, work.imag_parts,
                &used);
            out.used_buffer = out.used_buffer || used;
            fuse = sv_fusion_may_pay(sim, circuit, options.fusion_max_qubit, h_estimate, runs);
        }
        if (fuse) {
            const bool cached = sv_fusion_costs_cached(circuit.n_qubits, options.fusion_max_qubit,
                                                       options.fusion_calibration);
            if (!cached) quiet();
            used = false;
            const FusionMeasure measure = sv_fusion_costs(
                circuit.n_qubits, options.fusion_max_qubit, options.fusion_calibration,
                work.real_parts, work.imag_parts, &used);
            out.used_buffer = out.used_buffer || used;
            fusion_costs = measure.costs;
            if (!engagement_named)
                pricing = sv_fusion_pricing(sim, measure.h_seconds, options.fusion_max_qubit);
            if (!cached)
                out.calibration_seconds = std::chrono::duration<double>(Clock::now() - c0).count();
        }
    }
    clock.charge(&PhaseTimes::setup);
    if (fuse) {
        out.fused = sv_fuse_circuit(sim, circuit, options.fusion_max_qubit, fusion_costs,
                                    pricing ? &*pricing : nullptr, runs);
        out.composed = true;
        out.costs = fusion_costs;
        out.pricing = pricing;
        clock.charge(&PhaseTimes::fusion);
    }
    return out;
}

// =============================================================================
// Settling - the run's team chosen on the circuit's own passes (team_settle.hpp)
// =============================================================================
// Each candidate team builds its plan on itself (its fusion costs timed on
// it), and each plan is timed on the working state in one of two ways:
//
//   whole    a plan whose walk is estimated at no more than SETTLE_WHOLE_SECONDS
//            is timed as a run spends it: its blocks composed again and every
//            pass walked, per call. A run composes its plan on every call, on
//            the calling thread, and that thread shares its core with the
//            team's waiting threads when the team fills a domain's SMT
//            siblings: on qv n14 composing took 0.59 ms beside a twelve-thread
//            team packed on one domain and 0.41 ms beside six, while the
//            passes differed by 0.03 ms. Timing the passes alone ranked the
//            two teams 2 percent apart, and the run differed by 1.4 times.
//   sampled  a longer plan, where composing is a small part of a run, is
//            sampled: up to SETTLE_WINDOWS windows spread evenly along the
//            plan, each of up to SETTLE_WINDOW_PASSES consecutive passes, so
//            that a pass meets the amplitudes where the pass before it left
//            them, as in the run. A state larger than SETTLE_MEMORY_OVER_LLC
//            times every L3 together has every pass bound by memory and
//            nothing carried in cache between passes, and a window is one
//            pass, so that a sample stays a few passes long. A call times
//            every window once; the time per call scaled by the plan's passes
//            over the sampled ones estimates one walk of the plan, so plans of
//            different lengths compare.
//
// The way is chosen once, from the sweep's candidate, and holds for every
// candidate, so that all are timed alike. A run sampled shot by shot weighs
// its passes as one walk of the plan.
//
// Each candidate's stretch length is fixed once (calls_to_fill, SETTLE_STRETCH
// seconds at least), then SETTLE_ROUNDS rounds time every candidate once, the
// order rotated from round to round so drift falls on all alike; the lowest
// median wins, the sweep's own choice on a tie.
//
// Before a candidate's plan is built (its fusion costs are timed there) and
// before each of its stretches, the workers its team leaves out are cleared
// out of its way (LeftoverWorkers). Left where a larger candidate put them,
// they spin on the team's cores for longer than a stretch lasts, and the
// smaller team is timed beside a load its runs do not have. They are moved to
// the L3 domains the team does not use where there are any. Where there are
// none (one domain, a team spread over all, no placement) they are waited out,
// and the candidates are then taken smallest team first in every round, so
// that a round waits once.
//
// An untimed call precedes every timed stretch of a state the caches hold: it
// moves the amplitudes into the team's caches from those of the team before
// it. Without it a stretch pays for that move or not by which team it follows,
// and the order decided between close candidates: on qft n18 and qv n18 twelve
// threads timed after six in the same domain beat them, and lost timed first.
// After a wait it also wakes the team's own workers.

bool sv_pass_over_state(const Instruction& inst) {
    using GT = Instruction::GateType;
    return inst.type != GT::MEASURE && inst.type != GT::RESET && inst.type != GT::BARRIER &&
           !inst.has_condition && inst.param_exprs.empty();
}

bool sv_state_memory_bound(int n) {
    return detail::settle_memory_bound(std::ldexp(static_cast<double>(SV_BYTES_PER_AMP), n));
}

// The instructions of `exec` that pass over the state.
std::vector<std::size_t> sv_state_passes(const QuantumCircuit& exec) {
    std::vector<std::size_t> passes;
    for (std::size_t i = 0; i < exec.instructions.size(); ++i)
        if (sv_pass_over_state(exec.instructions[i])) passes.push_back(i);
    return passes;
}

// What settling a run's key costs, for SettleRegistry::ticket, before any of
// it is spent: the candidates, how many of them still need fusion costs
// measured on their team, and the sample's length on the run's own circuit.
detail::SettleCostInputs sv_settle_cost(const QuantumCircuit& circuit,
                                        const std::vector<detail::TeamChoice>& candidates,
                                        bool measures_costs,
                                        const StatevectorSimulator::Options& options,
                                        detail::TeamModel& model) {
    detail::SettleCostInputs in =
        detail::settle_team_cost(candidates, sv_state_passes(circuit).size(),
                                 sv_state_memory_bound(circuit.n_qubits));
    if (measures_costs) {
        const detail::TeamChoice keep = model.run_choice();
        for (const detail::TeamChoice& c : candidates) {
            model.set_run_choice(c);
            if (!sv_fusion_costs_cached(circuit.n_qubits, options.fusion_max_qubit,
                                        options.fusion_calibration))
                ++in.uncalibrated;
        }
        model.set_run_choice(keep);
    }
    return in;
}

// The shapes (shot_split.hpp) worth weighing for a run of `circuit` sampled shot by
// shot, asked before its plan is built, since the plan is priced on the team
// its shots run on.
//   held = the bytes the run holds with one working state, a prefix snapshot
//          included
//   every = every shape timed, for a circuit weighed again
std::vector<detail::SplitShape> sv_split_contenders(const QuantumCircuit& circuit, int shots,
                                  const StatevectorSimulator::Options& options,
                                  std::uint64_t cap_bytes, std::uint64_t held,
                                  detail::TeamModel& model, bool every) {
    const std::size_t dim = std::size_t{1} << circuit.n_qubits;
    const detail::SvWork work = detail::gate_work(dim);
    detail::SplitQuery query;
    query.kind = detail::SplitKind::Statevector;
    query.sweep_qubits = model.sweep_qubits(work);
    query.state_bytes = detail::complex_bytes(dim);
    query.scratch_bytes = detail::complex_bytes(std::size_t{1} << query.sweep_qubits);
    query.room_bytes = cap_bytes > held ? cap_bytes - held : 0;
    query.named = detail::shot_threads_asked(options.max_parallel_shots);
    query.min_cached_states = options.shot_team_min_cached_states;
    query.chunks = detail::chunk_shots(shots).count;
    query.run_sweeps = static_cast<double>(shots) *
                       static_cast<double>(circuit.instructions.size()) / detail::SvSweep::kPasses;
    query.at_once = options.team_settling == TeamSettling::FirstCall;
    query.every = every;
    query.one_team_seconds = model.sweep_seconds(work);
    query.make_sweep = [m = query.sweep_qubits]() -> std::function<void()> {
        return [sweep = std::make_shared<detail::SvSweep>(m)] { (*sweep)(); };
    };
    return detail::split_contenders(query);
}

struct SettleOutcome {
    SvPlan plan;
    detail::TeamChoice winner;
    double calibration_seconds = 0.0;  // the dearest single calibration it made
};

// The instructions of `exec` before its first MEASURE, RESET or conditioned
// one: the stretch every shot shares.
std::size_t sv_prefix_end(const QuantumCircuit& exec) {
    using GT = Instruction::GateType;
    std::size_t end = 0;
    for (; end < exec.instructions.size(); ++end) {
        const Instruction& inst = exec.instructions[end];
        if (inst.type == GT::MEASURE || inst.type == GT::RESET || inst.has_condition) break;
    }
    return end;
}

// Copies `from`'s amplitudes into `to` (same width), split across a team by
// the streaming-pass rule; a shot thread capped to one runs it serially.
void sv_copy_amplitudes(Statevector& to, const Statevector& from) {
    double* tr = to.real_parts;
    double* ti = to.imag_parts;
    const double* fr = from.real_parts;
    const double* fi = from.imag_parts;
    detail::for_each_share(to.dim, detail::flat_work(to.dim),
                           [=](std::size_t b, std::size_t e) {
                               std::memcpy(tr + b, fr + b, (e - b) * sizeof(double));
                               std::memcpy(ti + b, fi + b, (e - b) * sizeof(double));
                           });
}

// How a run sampled shot by shot takes its shots, for a trial of one.
struct ShotTrial {
    const RunPlan* plan;
    int shots;
    int n_clbits;
    bool has_measure;
    bool reuse;  // each shot starts from a prefix snapshot
};

// Whether a shape runs its shots one to a thread, several at a time.
bool sv_lone_threads(const detail::SplitShape& shape) {
    return shape.workers > 1 && shape.threads == 1;
}

// How often a per-shot run's plan runs, as FusionRuns counts it, with `workers`
// shots side by side: a block composed once saves its passes in as many shots
// as one worker runs.
FusionRuns sv_shot_runs(int shots, int workers, bool prefix_once) {
    FusionRuns runs;
    runs.after = std::ceil(static_cast<double>(shots) / workers);
    runs.prefix = prefix_once ? 1.0 : runs.after;
    return runs;
}

// What settling a per-shot run's shape costs, for SettleRegistry::ticket, with
// the teams whose fusion costs are still to be measured.
detail::SettleCostInputs sv_split_cost(const QuantumCircuit& circuit,
                                       const std::vector<detail::SplitShape>& contenders,
                                       const detail::TeamChoice& one_team, bool measures_costs,
                                       const StatevectorSimulator::Options& options,
                                       detail::TeamModel& model) {
    detail::SettleCostInputs in =
        detail::settle_split_cost(contenders, circuit.instructions.size());
    std::set<int> uncalibrated;
    const detail::TeamChoice keep = model.run_choice();
    for (const detail::SplitShape& shape : contenders) {
        const detail::TeamChoice team =
            shape.split() ? detail::TeamChoice{shape.threads, detail::TeamLayout::Packed} : one_team;
        model.set_run_choice(team);
        const ScopedLoneThreadPricing one_thread(sv_lone_threads(shape));
        const detail::TeamChoice priced = model.run_choice();
        if (measures_costs && !sv_fusion_costs_cached(circuit.n_qubits, options.fusion_max_qubit,
                                                      options.fusion_calibration))
            uncalibrated.insert(detail::encode_cell(priced.threads, priced.layout));
    }
    model.set_run_choice(keep);
    in.uncalibrated = uncalibrated.size();
    return in;
}

struct SplitOutcome {
    SvPlan plan;
    detail::SplitShape shape;
    double calibration_seconds = 0.0;
};

// The team that runs a shape's prefix, and how often the plan's stretches run
// under it. {1, 1} and a named team of one thread each take the state size's
// own team. It prices the plan too, except where the shots go one to a thread
// (sv_lone_threads): sv_build_plan prices those on one.
void sv_pin_shape(const detail::SplitShape& shape, detail::TeamChoice one_team, int shots,
                  bool prefix_once, detail::TeamModel& model, FusionRuns& runs) {
    model.set_run_choice(shape.split()
                             ? detail::TeamChoice{shape.threads, detail::TeamLayout::Packed}
                             : one_team);
    runs = sv_shot_runs(shots, shape.workers, prefix_once);
}

// Settles a per-shot run's shape among `contenders`: each one's plan is built
// on its team, and whole shots of that plan (the restore, the passes after the
// prefix, the collapses) are timed on every worker at once, each worker with a
// state of its own. The outcomes drawn belong to the trial and are dropped. The
// median round counts, as in the settling above: a shot of a state that fills
// its cache varies from one to the next, and a run pays for the typical one.
// The shape that finishes the run's chunks first wins, the sweep's (the first) on a
// tie or when no trial finished: a shot that throws does so again in the run,
// which reports it. `held` is the shape a circuit weighed again is settled on
// (settle_pick). Shapes are taken fewest threads in all first, so that none
// is timed beside the waiting workers of a wider one. The trial's passes are
// noted in a view of the model, so the run's report counts its own only. The
// working state is overwritten (plan.used_buffer), and the model is left pinned
// for the winner.
SplitOutcome sv_settle_split(StatevectorSimulator& sim, const QuantumCircuit& circuit,
                             const std::vector<detail::SplitShape>& contenders,
                             detail::TeamChoice one_team, bool fuse, bool engagement_named,
                             const ShotTrial& trial, bool prefix_once, Statevector& work,
                             PhaseClock& clock, detail::TeamModel& model,
                             std::optional<std::size_t> held) {
    detail::TeamModel trial_model = model.worker_view();
    const detail::ScopedTrialModel in_force(trial_model);
    std::vector<SvPlan> plans(contenders.size());
    std::vector<detail::SettleRounds> rounds(contenders.size());
    SplitOutcome out;
    detail::LeftoverWorkers leftover;
    const int chunks = detail::chunk_shots(trial.shots).count;
    FusionRuns runs;
    for (const std::size_t i : detail::shapes_fewest_first(contenders, one_team)) {
        const detail::SplitShape shape = contenders[i];
        sv_pin_shape(shape, one_team, trial.shots, prefix_once, trial_model, runs);
        const detail::TeamChoice whole{detail::shape_threads(shape, one_team), detail::TeamLayout::Spread};
        leftover.clear_for(whole);
        plans[i] = sv_build_plan(sim, circuit, fuse, engagement_named, runs, sv_lone_threads(shape),
                                 work, clock);
        out.calibration_seconds = std::max(out.calibration_seconds, plans[i].calibration_seconds);
        const QuantumCircuit& exec = plans[i].fused ? *plans[i].fused : circuit;
        const std::size_t first = trial.reuse ? sv_prefix_end(exec) : 0;
        // Every amplitude the same finite value: what a shot copies.
        detail::CalibrationKernels{work.real_parts, work.imag_parts, circuit.n_qubits}.fill();
        const auto make_shot = [&]() -> std::function<void()> {
            auto state = std::make_shared<Statevector>(circuit.n_qubits, sim.options.qubit_limit);
            return [&, state, first, clreg = std::vector<int>(static_cast<std::size_t>(trial.n_clbits)),
                    rng = detail::prefix_stream(0, 0)]() mutable {
                if (trial.reuse)
                    sv_copy_amplitudes(*state, work);
                else
                    detail::apply_initial_state(*trial.plan, *state, "StatevectorSimulator::run");
                std::fill(clreg.begin(), clreg.end(), 0);
                sv_run_trajectory(sim, *state, exec, clreg, trial.n_clbits, rng, first,
                                  "StatevectorSimulator::run");
                if (!trial.has_measure) (void)sv_sample_register(*state, rng);
            };
        };
        rounds[i] = detail::settle_shape_seconds(shape, chunks, make_shot);
        leftover.ran(whole);
    }
    const std::size_t winner = detail::settle_pick(rounds, held);
    out.shape = contenders[winner];
    sv_pin_shape(out.shape, one_team, trial.shots, prefix_once, model, runs);
    out.plan = std::move(plans[winner]);
    out.plan.used_buffer = true;
    clock.charge(&PhaseTimes::setup);
    return out;
}

// Settles the run's team among `candidates` (the sweep's shortlist, its own
// choice first; `held` is the one a circuit weighed again is settled on) and
// leaves the model pinned to the winner, whose plan it returns. The trial's
// passes are noted in a view of the model, so the run's report counts its own
// only. The working state is overwritten (plan.used_buffer).
SettleOutcome sv_settle_team(StatevectorSimulator& sim, const QuantumCircuit& circuit,
                             const std::vector<detail::TeamChoice>& candidates, bool fuse,
                             bool engagement_named, const FusionRuns& runs, Statevector& work,
                             PhaseClock& clock, detail::TeamModel& model,
                             std::optional<std::size_t> held) {
    struct Candidate {
        detail::TeamChoice choice;
        SvPlan plan;
        detail::SettleSample sample;
    };
    detail::TeamModel trial_model = model.worker_view();
    const detail::ScopedTrialModel in_force(trial_model);
    std::vector<Candidate> cand(candidates.size());
    SettleOutcome out;
    const bool memory_bound = sv_state_memory_bound(circuit.n_qubits);
    detail::LeftoverWorkers leftover;
    for (const std::size_t i : detail::settle_order(candidates)) {
        cand[i].choice = candidates[i];
        trial_model.set_run_choice(candidates[i]);
        leftover.clear_for(candidates[i]);
        cand[i].plan = sv_build_plan(sim, circuit, fuse, engagement_named, runs, false, work, clock);
        leftover.ran(candidates[i]);
        out.calibration_seconds = std::max(out.calibration_seconds, cand[i].plan.calibration_seconds);
        cand[i].sample =
            detail::settle_sample(
                sv_state_passes(cand[i].plan.fused ? *cand[i].plan.fused : circuit), memory_bound);
    }

    std::size_t winner = held.value_or(0);
    const bool timed = std::all_of(cand.begin(), cand.end(),
                                   [](const Candidate& c) { return !c.sample.starts.empty(); });
    if (timed) {
        // Every amplitude the same finite value: no pass meets a denormal, and
        // the gates are unitary, so the values stay that size.
        const detail::CalibrationKernels fill{work.real_parts, work.imag_parts, circuit.n_qubits};
        std::size_t current = 0;
        bool whole = false;
        auto call = [&] {
            const Candidate& c = cand[current];
            const QuantumCircuit& exec = c.plan.fused ? *c.plan.fused : circuit;
            if (whole) {
                if (c.plan.composed) {
                    std::optional<QuantumCircuit> again = sv_fuse_circuit(
                        sim, circuit, sim.options.fusion_max_qubit, c.plan.costs,
                        c.plan.pricing ? &*c.plan.pricing : nullptr, runs);
                    (void)again;
                }
                for (const std::size_t i : c.sample.passes)
                    sim.apply_instruction(work, exec.instructions[i], {Validation::Ignore});
                return;
            }
            for (const std::size_t start : c.sample.starts)
                for (std::size_t j = 0; j < c.sample.length; ++j)
                    sim.apply_instruction(work, exec.instructions[c.sample.passes[start + j]],
                                          {Validation::Ignore});
        };
        // The way: one sampled call of the sweep's candidate, scaled to a walk.
        {
            using Clock = std::chrono::steady_clock;
            trial_model.set_run_choice(cand[0].choice);
            leftover.clear_for(cand[0].choice);
            fill.fill();
            call();
            const auto t0 = Clock::now();
            call();
            const double walk = std::chrono::duration<double>(Clock::now() - t0).count() *
                                cand[0].sample.scale;
            whole = walk <= detail::SETTLE_WHOLE_SECONDS;
            leftover.ran(cand[0].choice);
        }
        detail::SettleTrial trial;
        trial.select = [&](std::size_t i) {
            trial_model.set_run_choice(cand[i].choice);
            current = i;
        };
        trial.call = call;
        for (const Candidate& c : cand) trial.scale.push_back(whole ? 1.0 : c.sample.scale);
        trial.warm = !memory_bound;
        winner = detail::settle_rounds(candidates, trial, leftover, held);
    }
    model.set_run_choice(cand[winner].choice);
    // The runs that follow start without the other candidates' workers too.
    (void)detail::park_leftover_workers(cand[winner].choice);
    out.plan = std::move(cand[winner].plan);
    out.plan.used_buffer = out.plan.used_buffer || timed ||
                           std::any_of(cand.begin(), cand.end(),
                                       [](const Candidate& c) { return c.plan.used_buffer; });
    out.winner = cand[winner].choice;
    clock.charge(&PhaseTimes::setup);
    return out;
}

}  // namespace

// One shot's work for detail::shot_team, in one-qubit-gate amplitudes: the
// instructions it runs, each a pass over the state, and its restore.
static std::size_t sv_shot_work(std::size_t dim, std::size_t instructions) {
    const std::uint64_t passes = static_cast<std::uint64_t>(instructions);
    return static_cast<std::size_t>(detail::saturating_add(
        detail::saturating_mul(static_cast<std::uint64_t>(dim), passes),
        detail::flat_work(dim).grain_work));
}

// Every field of Options, for a failed run's record.
static void record_options(detail::FailureCollector& failure,
                           const StatevectorSimulator::Options& o) {
    using detail::option_value;
    failure.add_option("max_parallel_threads", option_value(o.max_parallel_threads));
    failure.add_option("min_amplitudes_per_thread", option_value(o.min_amplitudes_per_thread));
    failure.add_option("max_memory_mb", option_value(o.max_memory_mb));
    failure.add_option("qubit_limit", option_value(o.qubit_limit));
    failure.add_option("prefix_reuse", option_value(o.prefix_reuse));
    failure.add_option("max_parallel_shots", option_value(o.max_parallel_shots));
    failure.add_option("shot_memory", option_value(o.shot_memory));
    failure.add_option("shot_team_min_cached_states",
                       option_value(o.shot_team_min_cached_states));
    failure.add_option("shot_counting", option_value(o.shot_counting));
    failure.add_option("shot_counting_distinct_fraction",
                       option_value(o.shot_counting_distinct_fraction));
    failure.add_option("precision", option_value(o.precision));
    failure.add_option("zero_threshold", option_value(o.zero_threshold));
    failure.add_option("threshold", option_value(o.threshold));
    failure.add_option("fusion_enable", option_value(o.fusion_enable));
    failure.add_option("fusion_threshold", option_value(o.fusion_threshold));
    failure.add_option("fusion_max_qubit", option_value(o.fusion_max_qubit));
    {
        std::string costs = "unset";
        if (!o.fusion_costs.unset()) {
            costs = "dense=";
            for (int k = 0; k < 6; ++k)
                costs += (k ? "," : "") + option_value(o.fusion_costs.dense[k]);
            costs += " diagonal=" + option_value(o.fusion_costs.diagonal) +
                     " controlled_phase=" + option_value(o.fusion_costs.controlled_phase);
        }
        failure.add_option("fusion_costs", detail::json_escape(costs));
    }
    failure.add_option(
        "fusion_calibration",
        detail::json_escape(o.fusion_calibration == FusionCalibration::Hybrid      ? "Hybrid"
                            : o.fusion_calibration == FusionCalibration::OneThread ? "OneThread"
                                                                                   : "RunThreads"));
    failure.add_option("threading_costs", option_value(o.threading_costs));
    failure.add_option("thread_placement", option_value(o.thread_placement));
    failure.add_option("team_settling", option_value(o.team_settling));
    failure.add_option("record_phase_times", option_value(o.record_phase_times));
}

StatevectorSimulator::FusionCosts StatevectorSimulator::measured_fusion_costs(
    int n_qubits, FusionCalibration calibration) {
    if (n_qubits < 1)
        detail::raise<InvalidArgument>("StatevectorSimulator::measured_fusion_costs",
            "n_qubits must be at least 1, got " + std::to_string(n_qubits));
    return sv_fusion_costs(n_qubits, detail::kDenseMaxQubits, calibration, nullptr, nullptr).costs;
}

ThreadingCosts StatevectorSimulator::measured_threading_costs(bool measure_cold_regions,
                                                              std::uint64_t max_memory_mb) {
    using detail::ThreadingParts;
    const bool cold = measure_cold_regions || detail::threading_cold_regions_quick();
    return detail::measure_threading_costs(cold ? ThreadingParts::All | ThreadingParts::ColdRegions
                                                : ThreadingParts::All,
                                           detail::resolve_memory_cap_bytes(max_memory_mb));
}

StatevectorSimulator::Result StatevectorSimulator::run(
    const QuantumCircuit& circuit_in,
    int shots,
    uint64_t seed,
    const RunPlan& plan
) {
    PhaseClock clock(options.record_phase_times);
    ScopedWarningFlush flush_on_exit;
    Result result;

    // Declared outside the try block so the failure path can still reach them:
    // the collector, the harness, the working buffer, and the circuits an
    // instruction the collector names may belong to.
    detail::FailureCollector failure("StatevectorSimulator::run", "statevector",
                                     circuit_in, shots, plan);
    std::optional<detail::ObservationRunner> runner;
    // Declared before the try block so they outlive the run's scopes and the
    // report can read them; they end with the call, the team model first.
    std::optional<detail::ScopedPlacement> placement;
    std::optional<detail::ScopedTeamModel> team_model;
    // Reused across calls on this thread, which spares variational hot paths
    // (VQE, QAOA) calling run() thousands of times an aligned alloc and free
    // each.
    thread_local std::unique_ptr<Statevector> sv_work;
    std::optional<QuantumCircuit> repaired_storage;
    QuantumCircuit fused_storage;
    // A shot that failed on a thread of a shot team: its state, which the
    // record holds in place of the run's buffer.
    std::optional<FailedRun::State> adopted_state;

    try {
        detail::check_circuit_has_qubits(circuit_in.n_qubits,
                                         "StatevectorSimulator::run");
        // The widest register this run accepts, checked before anything is
        // sized from the width, so the refusal names the limit and how to lift
        // it rather than a memory figure.
        check_qubit_limit(circuit_in.n_qubits, options.qubit_limit, "StatevectorSimulator::run");
        // Every parallel region of the run below takes Options::
        // max_parallel_threads, and every gate kernel Options::
        // min_amplitudes_per_thread; the caller's own settings are back on
        // return.
        const detail::ScopedThreadCap threads(options.max_parallel_threads,
                                              "StatevectorSimulator::run");
        const detail::ScopedParallelGrain grain(options.min_amplitudes_per_thread);
        // What a run needs before its first gate: the working state, which is
        // handed over as Result::final_state, and, when it samples, the
        // sampler's arrays (block sums, one chunk of draws, the tally when it
        // is an array). The prefix snapshot the per-shot path may take is
        // judged on its own when the path is chosen, and skipped when the
        // working state and the snapshot together would not fit.
        const std::uint64_t dim_bound = detail::pow2_saturating(circuit_in.n_qubits);
        const std::uint64_t footprint = detail::saturating_add(
            detail::complex_bytes(dim_bound),
            shots > 0 ? detail::StateSampler::scratch_bytes(static_cast<std::size_t>(dim_bound),
                                                           static_cast<std::size_t>(shots))
                      : 0);
        const std::uint64_t cap_bytes = detail::require_memory_budget(
            footprint, options.max_memory_mb, "StatevectorSimulator::run");
        // Everything the instructions decide on their own, operand indices
        // first, before any state is touched, each refusal naming its
        // instruction.
        detail::preflight_instructions(circuit_in, "StatevectorSimulator::run");
        // Under Repair::Attempt a repaired copy is executed and the caller's
        // circuit is left exactly as it was handed over; Repair::None binds
        // straight to it and nothing is copied. Same shape as the fused-circuit
        // swap below, and it runs first so fusion consumes repaired matrices.
        repaired_storage = circuit_in.validated_physical();
        const QuantumCircuit& circuit =
            repaired_storage ? *repaired_storage : circuit_in;
        if (options.fusion_max_qubit < 2 ||
            options.fusion_max_qubit > SV_FUSION_MAX_QUBIT_LIMIT) {
            detail::raise<InvalidArgument>("StatevectorSimulator::run",
                "Options::fusion_max_qubit must be in [2, " +
                    std::to_string(SV_FUSION_MAX_QUBIT_LIMIT) + "], got " +
                    std::to_string(options.fusion_max_qubit));
        }
        if (options.fusion_threshold < 0) {
            detail::raise<InvalidArgument>("StatevectorSimulator::run",
                "Options::fusion_threshold must be >= 0 (0 = auto), got " +
                    std::to_string(options.fusion_threshold));
        }
        detail::check_require(options.max_parallel_shots >= 0, "StatevectorSimulator::run",
                              "Options::max_parallel_shots must be >= 0 (0 = automatic, "
                              "1 = serial), got " + std::to_string(options.max_parallel_shots));
        detail::check_shot_counting("StatevectorSimulator::run",
                                    options.shot_counting_distinct_fraction);
        if (!options.fusion_costs.unset())
            sv_check_fusion_costs(options.fusion_costs, options.fusion_max_qubit);
        detail::check_threading_costs("StatevectorSimulator::run", options.threading_costs);
        // The team model of the run (Options::min_amplitudes_per_thread = 0),
        // its scratch state for the memory-bound figures answering to what the
        // cap leaves beside the run's own buffers. The placement comes first:
        // the model's table is the placed one when placement is in force.
        placement.emplace(options.thread_placement);
        team_model.emplace(options.min_amplitudes_per_thread == 0, options.threading_costs,
                           sv_scratch_room(options.max_memory_mb, footprint));

        // Execution strategy (docs/api/simulators.md, Execution semantics),
        // which the fusion plan below is priced against: a per-shot run runs
        // the plan once per shot.
        //   1. Terminal-only measurements (no feedforward, nothing acting on
        //      a qubit after it was measured): ONE forward pass, then sample
        //      outcomes from the final state with the qubit -> clbit map.
        //      O(gates + shots) instead of O(shots * gates).
        //   2. Mid-circuit measurement, feedforward, or a RESET that can
        //      change the state, with shots > 0: per-shot trajectories (each
        //      collapse drawn independently).
        //   3. Otherwise (shots == 0, or no measurements): a single seeded
        //      trajectory; conditions honoured, MEASURE outcomes recorded.
        bool has_measure = false;
        bool has_condition = false;
        int n_clbits = circuit.n_clbits > 0 ? circuit.n_clbits : circuit.n_qubits;
        for (const auto& inst : circuit.instructions) {
            if (inst.type == Instruction::GateType::MEASURE) has_measure = true;
            if (inst.has_condition) has_condition = true;
        }
        // A RESET collapses its qubit, and one pass would collapse it once for
        // every shot. One on a qubit known to be |0> changes nothing and leaves
        // the one-pass path open (detail::trivial_resets).
        const bool has_reset = detail::has_nontrivial_reset(circuit, plan.initial);
        const bool terminal_only = has_measure && !has_condition && !has_reset &&
                                   sv_measures_are_terminal(circuit);
        // Whether the circuit's shape makes a run walk it shot by shot. With
        // shots == 0 that walk is taken once, and it is shot 0: a failure in
        // it names shot 0, as it does on every backend, while a single pass
        // that serves every shot names none.
        const bool walked_per_shot = (has_measure && !terminal_only) || has_reset;
        const bool per_shot = shots > 0 && walked_per_shot;

        // Gate fusion (see sv_fuse_circuit above). An observed run suppresses
        // it by default, so that anchors keep naming the instructions the
        // caller wrote; Options::Fusion::Keep opts back in and accepts that
        // anchors then bind to the fused circuit.
        const bool observed = !plan.observations.empty();
        bool fuse = options.fusion_enable &&
                    (!observed || plan.options.fusion == RunPlan::Options::Fusion::Keep) &&
                    circuit.n_qubits >= options.fusion_threshold;
        // A caller who names the engagement point (fusion_threshold > 0) gets
        // the plan that is cheapest by pass costs alone at and above it. Under
        // the automatic rule (0) every size is a candidate and composing a
        // block is part of its cost, spread over the runs of the plan.
        const bool engagement_named = options.fusion_threshold > 0;
        // A per-shot run with prefix reuse runs the stretch before its first
        // MEASURE, RESET or conditioned instruction once; everything after it
        // runs once per shot.
        FusionRuns fusion_runs;
        if (per_shot) {
            fusion_runs.after = static_cast<double>(shots);
            const bool prefix_once = shots > 1 && options.prefix_reuse != PrefixReuse::Off &&
                                     !observed;
            fusion_runs.prefix = prefix_once ? 1.0 : fusion_runs.after;
        }

        auto t_start = std::chrono::high_resolution_clock::now();

        if (fuse && !engagement_named) {
            fuse = sv_fusion_has_pair(circuit, options.fusion_max_qubit);
        }

        // What sizes the shot team (shot_loop.hpp) for shots of `instructions`
        // passes each: asked before the plan is built, to price it, and again
        // for the plan that runs.
        //   snapshot    = the run holds a prefix snapshot
        //   serial_only = an observer cannot follow the shots across threads
        // `split` is the shape the settling below may give the run.
        detail::SplitShape split;
        const std::uint64_t state_bytes = detail::complex_bytes(dim_bound);
        // Decided once per run: it reads the machine's available memory, which
        // takes tens of microseconds.
        std::optional<bool> snapshot_fits;
        const auto takes_snapshot = [&](bool watched) {
            if (watched || shots <= 1) return false;
            if (!snapshot_fits)
                snapshot_fits = detail::take_prefix_snapshot(
                    options.prefix_reuse, state_bytes, detail::saturating_mul(2, state_bytes),
                    options.max_memory_mb);
            return *snapshot_fits;
        };
        const auto shot_request = [&](std::size_t instructions, bool snapshot, bool serial_only) {
            detail::ShotTeamRequest request;
            request.entry_point = "StatevectorSimulator::run";
            request.modelled = options.min_amplitudes_per_thread == 0;
            request.costs = &options.threading_costs;
            request.key_bits = has_measure ? n_clbits : circuit.n_qubits;
            request.max_parallel_shots = options.max_parallel_shots;
            request.memory = options.shot_memory;
            request.min_cached_states = options.shot_team_min_cached_states;
            request.cap_bytes = cap_bytes;
            request.held_bytes = detail::saturating_add(footprint, snapshot ? state_bytes : 0);
            request.per_thread_bytes = state_bytes;
            request.work_per_shot = sv_shot_work(static_cast<std::size_t>(dim_bound), instructions);
            request.serial_only = serial_only;
            request.split = split;
            return request;
        };

        // Whether an observer keeps the shots on one thread, asked of the plan
        // before there is a runner. Asking makes clones, so the answer is kept
        // for whoever needs it next, the runner included.
        std::optional<const Observer*> first_uncloned;
        const auto one_walker = [&] {
            if (!observed) return false;
            if (!first_uncloned) first_uncloned = detail::first_uncloned(plan.observations);
            return *first_uncloned != nullptr;
        };

        // A shot team that the options and the cap rule out is refused before
        // anything is measured or settled. No refusal depends on the work, so
        // none is counted, and nothing is measured to answer. Whether a Hardware
        // run takes a snapshot is known once its state is allocated, so the
        // snapshot counts here under Manual only; the team that runs is asked
        // for again with it. The observers are asked only where a refusal can
        // depend on them: a named team that has to fit the cap.
        if (per_shot) {
            const bool has_to_fit = options.max_parallel_shots > 1 &&
                                    (options.shot_memory == ShotMemory::Exact ||
                                     options.shot_memory == ShotMemory::FixedShare) &&
                                    !detail::in_parallel_region();
            detail::ShotTeamRequest request = shot_request(
                0, options.prefix_reuse == PrefixReuse::Manual && takes_snapshot(observed),
                has_to_fit && one_walker());
            request.work_per_shot = 0;
            (void)detail::shot_team(request, detail::chunk_shots(shots));
        }

        // The run's team (see the team_settle.hpp header). Under the automatic
        // team every pass over the run's state, and the fusion calibration's
        // passes, run on one team: the state size's from the sweep, or the
        // team this circuit's structure was settled on. The fusion plan is
        // therefore priced on the team that runs it.
        TeamSettlingStatus settle_status = TeamSettlingStatus::GrainRule;
        int settle_candidates = 0;
        std::optional<detail::SettleKey> settle_key;
        detail::SettleTicket ticket;
        std::vector<detail::TeamChoice> shortlist;
        std::vector<detail::SplitShape> contenders;
        detail::TeamModel* const model = team_model ? team_model->model() : nullptr;
        if (model == nullptr) {
            settle_status = TeamSettlingStatus::GrainRule;
        } else if (!model->measured()) {
            settle_status = TeamSettlingStatus::PinnedCosts;
        } else if (detail::inside_parallel_region()) {
            settle_status = TeamSettlingStatus::InsideParallelRegion;
        } else {
            const detail::SvWork gate = detail::gate_work(std::size_t{1} << circuit.n_qubits);
            const bool adaptive = options.team_settling == TeamSettling::Adaptive;
            shortlist = model->shortlist(gate);
            // One candidate leaves an Adaptive circuit nothing to weigh, now or
            // later, on the word of a sweep a busy machine may have misled.
            if (adaptive && shortlist.size() == 1) shortlist = model->shortlist(gate, true);
            if (!shortlist.empty()) model->set_run_choice(shortlist.front());
            settle_candidates = static_cast<int>(shortlist.size());
            // A run whose shots may share the threads between them weighs its
            // shapes; the first contender is the sweep's.
            const bool shapes_vary = per_shot && shots > 1 &&
                                     detail::shot_threads_asked(options.max_parallel_shots) != 1;
            const std::uint64_t held =
                detail::saturating_add(footprint, detail::complex_bytes(dim_bound));
            if (shapes_vary && !shortlist.empty()) {
                contenders = sv_split_contenders(circuit, shots, options, cap_bytes, held, *model,
                                                 false);
                if (adaptive && contenders.size() == 1)
                    contenders = sv_split_contenders(circuit, shots, options, cap_bytes, held,
                                                     *model, true);
                if (!contenders.empty()) split = contenders.front();
                sv_pin_shape(split, shortlist.front(), shots, fusion_runs.prefix == 1.0, *model,
                             fusion_runs);
            }
            // The trial's workers hold a state each beside the run's own.
            const auto trial_fits = [&](const std::vector<detail::SplitShape>& weighed) {
                int widest = 1;
                for (const detail::SplitShape& s : weighed) widest = std::max(widest, s.workers);
                return detail::saturating_mul(static_cast<std::uint64_t>(widest),
                                              detail::complex_bytes(dim_bound)) <=
                       (cap_bytes > held ? cap_bytes - held : 0);
            };
            if (options.team_settling == TeamSettling::Off) {
                settle_status = TeamSettlingStatus::Off;
            } else if (shapes_vary && (contenders.size() < 2 || !trial_fits(contenders))) {
                settle_status = TeamSettlingStatus::ParallelShots;
            } else if (!shapes_vary && shortlist.size() < 2) {
                settle_status = TeamSettlingStatus::OneCandidate;
            } else {
                if (shapes_vary) settle_candidates = static_cast<int>(contenders.size());
                detail::SettleKeyBuilder kb;
                kb.add_structure(circuit);
                kb.add(static_cast<std::uint64_t>(shots));
                kb.add(per_shot ? 1 : 0);
                kb.add(static_cast<std::uint64_t>(options.max_parallel_shots));
                kb.add(static_cast<std::uint64_t>(options.shot_team_min_cached_states));
                kb.add(static_cast<std::uint64_t>(fusion_runs.prefix != fusion_runs.after ? 1 : 0));
                kb.add(fuse ? 1 : 0);
                kb.add(engagement_named ? 1 : 0);
                kb.add(static_cast<std::uint64_t>(options.fusion_max_qubit));
                kb.add(static_cast<std::uint64_t>(options.fusion_threshold));
                kb.add(static_cast<std::uint64_t>(options.fusion_calibration));
                kb.add(options.fusion_costs.unset() ? 0 : 1);
                kb.add(observed ? 1 : 0);
                kb.add(adaptive ? 1 : 0);
                kb.add(hw::available_threads());
                kb.add(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(model->table())));
                settle_key = kb.key();
                const bool measures_costs = fuse && options.fusion_costs.unset();
                ticket = detail::SettleRegistry::instance().ticket(
                    *settle_key, options.team_settling,
                    shapes_vary ? sv_split_cost(circuit, contenders, shortlist.front(),
                                                measures_costs, options, *model)
                                : sv_settle_cost(circuit, shortlist, measures_costs, options, *model));
                switch (ticket.step) {
                    case detail::SettleStep::UseSettled:
                        if (shapes_vary) {
                            split = {ticket.settled.workers, ticket.settled.team.threads};
                            sv_pin_shape(split, shortlist.front(), shots, fusion_runs.prefix == 1.0,
                                         *model, fusion_runs);
                        } else {
                            model->set_run_choice(ticket.settled.team);
                        }
                        settle_status = TeamSettlingStatus::Settled;
                        break;
                    case detail::SettleStep::Settle:
                        settle_status = TeamSettlingStatus::SettledNow;
                        if (!ticket.settled.known()) break;
                        // Weighed again: against every candidate of the sweep.
                        if (shapes_vary) {
                            std::vector<detail::SplitShape> every = sv_split_contenders(
                                circuit, shots, options, cap_bytes, held, *model, true);
                            if (trial_fits(every)) contenders = std::move(every);
                            settle_candidates = static_cast<int>(contenders.size());
                        } else {
                            shortlist = model->shortlist(gate, true);
                            settle_candidates = static_cast<int>(shortlist.size());
                        }
                        break;
                    case detail::SettleStep::Pending:
                        settle_status = TeamSettlingStatus::Pending;
                        break;
                    case detail::SettleStep::Busy:
                        settle_status = TeamSettlingStatus::Busy;
                        break;
                }
            }
        }

        // The team asked for before the plan is built. It stands for an
        // unobserved run that executes the circuit as written.
        std::optional<detail::ShotTeam> asked_team;

        bool fresh = false;
        if (!sv_work || sv_work->n_qubits != circuit.n_qubits) {
            sv_work = std::make_unique<Statevector>(circuit.n_qubits, options.qubit_limit);
            fresh = true;
        }
        // The plan: the settled winner's when this run settles, else built on
        // the team pinned above (sv_build_plan says what it measures, and on
        // what).
        SvPlan built;
        if (ticket.step == detail::SettleStep::Settle) {
            detail::SettleGuard guard(*settle_key);
            if (!contenders.empty()) {
                const bool prefix_once = fusion_runs.prefix == 1.0;
                const std::uint64_t state_bytes = detail::complex_bytes(dim_bound);
                const ShotTrial trial{&plan, shots, n_clbits, has_measure,
                                      prefix_once && detail::take_prefix_snapshot(
                                                         options.prefix_reuse, state_bytes,
                                                         detail::saturating_mul(2, state_bytes),
                                                         options.max_memory_mb)};
                SplitOutcome settled =
                    sv_settle_split(*this, circuit, contenders, shortlist.front(), fuse,
                                    engagement_named, trial, prefix_once, *sv_work, clock, *model,
                                    detail::settled_index(contenders, ticket.settled));
                split = settled.shape;
                settle_status =
                    guard.done({{split.threads, detail::TeamLayout::Packed}, split.workers});
                detail::SettleRegistry::instance().charge_calibration(*settle_key,
                                                                      settled.calibration_seconds);
                built = std::move(settled.plan);
            } else {
                SettleOutcome settled = sv_settle_team(*this, circuit, shortlist, fuse,
                                                       engagement_named, fusion_runs, *sv_work,
                                                       clock, *model,
                                                       detail::settled_index(shortlist, ticket.settled));
                settle_status = guard.done({settled.winner, 1});
                detail::SettleRegistry::instance().charge_calibration(*settle_key,
                                                                      settled.calibration_seconds);
                built = std::move(settled.plan);
            }
        } else {
            // The team the shots get, asked with the circuit as written: the
            // plan it prices can only take instructions away. Shots that go
            // one to a thread price the plan on one thread. Set costs are the
            // caller's, with nothing left to price.
            int lone_shots = 1;
            if (per_shot && fuse && options.fusion_costs.unset() && !split.split()) {
                const bool snapshot = takes_snapshot(observed);
                asked_team = detail::shot_team(
                    shot_request(circuit.instructions.size() -
                                     (snapshot ? sv_prefix_end(circuit) : 0),
                                 snapshot, one_walker()),
                    detail::chunk_shots(shots));
                lone_shots = asked_team->threads;
            }
            if (lone_shots > 1)
                fusion_runs = sv_shot_runs(shots, lone_shots, fusion_runs.prefix == 1.0);
            built = sv_build_plan(*this, circuit, fuse, engagement_named, fusion_runs,
                                  lone_shots > 1, *sv_work, clock);
            if (settle_key)
                detail::SettleRegistry::instance().charge_calibration(*settle_key,
                                                                      built.calibration_seconds);
        }
        if (built.used_buffer) fresh = false;
        // Writes |0...0> for the default plan, so a reused buffer is cleared on
        // the same call that seeds a supplied initial state. A buffer just
        // constructed already holds |0...0>, and clearing it again would be a
        // second full pass over the state for nothing.
        if (!fresh || !plan.initial.is_default())
            detail::apply_initial_state(plan, *sv_work, "StatevectorSimulator::run");
        // The calling thread's index salts every stream the run draws from (the
        // terminal sampler's engine below and the shot chunks' streams), so
        // parallel batches (e.g. Estimator::run_batch) running one seed on
        // several threads draw independently rather than repeating each
        // other. Outside a parallel region the index is 0, so the same `seed`
        // always gives the same streams.
        const uint64_t base_seed = (seed == 0)
            ? static_cast<uint64_t>(std::random_device{}())
            : seed;
        failure.set_seed(base_seed);
#ifdef _OPENMP
        const uint32_t tid = static_cast<uint32_t>(omp_get_thread_num());
#else
        const uint32_t tid = 0;
#endif
        std::seed_seq seq{
            static_cast<uint32_t>(base_seed),
            static_cast<uint32_t>(base_seed >> 32),
            tid
        };
        sv_sim_rng.seed(seq);

        // All three strategy paths below consume `exec`; the per-shot
        // trajectory path therefore builds the fused plan ONCE and reuses it
        // every shot. Strategy detection stays on the original circuit: fusion
        // preserves measures, conditions, and their ordering by construction,
        // so the classification is identical.
        const QuantumCircuit* exec = &circuit;
        if (built.fused) {
            fused_storage = std::move(*built.fused);
            exec = &fused_storage;
        }
        clock.charge(&PhaseTimes::setup);
        // The run's own time, from here to the end, is what a pending key is
        // charged (SettleRegistry::charge): the settling and the measurements
        // above are not the circuit's.
        const auto t_charged = std::chrono::steady_clock::now();

        // Anchors resolve against the circuit that actually executes, which is
        // the fused one when fusion survived the check above. This is where an
        // anchor that cannot fire stops the run, before any state is touched: a
        // plan that does not match its circuit is a mistake in the caller's
        // code, not a capability the backend lacks, so no response knob softens
        // it.
        runner.emplace(plan, *exec, StateForm::Statevector, "StatevectorSimulator::run");
        runner->set_bundle(&result.observations);
        // Everything the run allocates beyond that footprint is charged here
        // before it is allocated: the copies and conversions its observers take.
        detail::RunBudget budget(cap_bytes, footprint, "StatevectorSimulator::run");
        runner->set_budget(&budget);

        // Whether a path below has already summed |amp|^2 over the final state
        // and accepted the sum through require_norm_to_sample, which refuses a
        // sum that is not finite or not above epsilon. An accepted sum makes
        // the final-state check after the branches redundant: a NaN or
        // infinite amplitude makes the sum NaN or infinite, and a positive sum
        // needs a nonzero amplitude. The one-pass paths that sample set it;
        // the per-shot path samples each trajectory before its end, never the
        // state it hands back, so it leaves it unset.
        bool final_state_checked = false;

        if (per_shot) {
            // Per-shot trajectories: every shot restarts from the same state
            // and draws its own collapses. The shots are cut into chunks
            // (detail::chunk_shots) that depend on the shot count only; chunk c
            // draws from its own stream, seeded from the run's seed, the
            // calling thread's index and c, and a thread always runs a whole
            // chunk (detail::run_shot_chunks). The counts, the final state and
            // a failure's record are therefore the same whether one thread
            // runs every chunk or a team shares them.
            //
            // The stretch before the first MEASURE, RESET or conditioned
            // instruction is the same in every shot and draws nothing. When
            // Options::prefix_reuse allows, an unobserved run of more than one
            // shot runs it once into a snapshot every shot copies. The snapshot
            // lives only in this block, so it is gone before the run returns.
            using GT = Instruction::GateType;
            result.counts.clear();
            runner->begin_run(circuit.n_qubits, shots);
            const bool observed_run = runner->active();

            const bool reuse = takes_snapshot(observed_run);
            std::size_t prefix_end = 0;
            if (reuse) prefix_end = sv_prefix_end(*exec);

            // The team, sized before any shot runs, so a refusal comes before
            // the first gate. Every extra shot thread holds one more state.
            const detail::ShotChunks chunks = detail::chunk_shots(shots);
            if (first_uncloned) runner->set_first_uncloned(*first_uncloned);
            const detail::ShotTeamRequest request =
                shot_request(exec->instructions.size() - prefix_end, reuse,
                             observed_run && !runner->forkable());
            const detail::ShotTeam team = asked_team && !built.fused && !observed
                                              ? *asked_team
                                              : detail::shot_team(request, chunks);
            // Without its split (an observer that cannot fork, or memory for
            // one state only) the run takes the state size's own team.
            if (split.split() && team.kernel_threads <= 1) model->set_run_choice(shortlist.front());

            std::unique_ptr<Statevector> snapshot;
            if (reuse) {
                for (std::size_t i = 0; i < prefix_end; ++i) {
                    const Instruction& inst = exec->instructions[i];
                    failure.at_instruction(static_cast<int>(i), &inst);
                    if (inst.type != GT::BARRIER)
                        apply_instruction(*sv_work, inst, {Validation::Ignore});
                }
                failure.leave_instructions();
                snapshot = std::make_unique<Statevector>(circuit.n_qubits,
                                                         options.qubit_limit);
                sv_copy_amplitudes(*snapshot, *sv_work);
            }

            // One shot thread's work. Thread 0 is the calling thread and runs
            // on the run's own buffer; every other thread allocates its own,
            // on that thread, so its pages are first touched where they are
            // used. While a team runs, each thread's gates run on that thread
            // alone, or on the kernel threads of its split, and the phase clock, which tiles one
            // thread's time, is charged once for the whole loop.
            struct ShotWorker {
                StatevectorSimulator* sim;
                Statevector* sv;
                const Statevector* snapshot;
                const RunPlan* plan;
                const QuantumCircuit* exec;
                std::size_t first;
                int n_clbits;
                bool has_measure;
                int gate_threads;                      // 0 leaves the run's cap
                detail::ChunkObservers* observers;     // null when nothing is watched
                std::optional<detail::RunBudget> budget;  // a team thread's observers charge it
                PhaseClock* clock;                     // serial runs only
                std::vector<int> clreg;
                detail::ShotPosition pos;

                void restore() {
                    if (snapshot)
                        sv_copy_amplitudes(*sv, *snapshot);
                    else
                        detail::apply_initial_state(*plan, *sv, "StatevectorSimulator::run");
                }

                void run_chunk(int c, int first_shot, int n, ShotRng& rng,
                               detail::ShotCounts& counts, detail::ShotFailure& out) {
                    int shot = first_shot;
                    try {
                        const detail::ScopedThreadCap gates(gate_threads,
                                                            "StatevectorSimulator::run");
                        detail::ObservationRunner* const observing =
                            observers ? observers->begin_chunk(c, budget ? &*budget : nullptr)
                                      : nullptr;
                        for (; shot < first_shot + n; ++shot) {
                            pos.set_shot(shot);
                            restore();
                            clreg.assign(clreg.size(), 0);
                            if (observing) observing->begin_shot(shot, clreg);
                            sv_run_trajectory(*sim, *sv, *exec, clreg, n_clbits, rng, first,
                                              "StatevectorSimulator::run", observing, &pos);
                            if (clock) clock->charge(&PhaseTimes::evolution);

                            if (has_measure) {
                                counts.add(clreg);
                            } else {
                                // No MEASURE: the shot is one sample of the whole
                                // register from this trajectory's end state, as the
                                // single-pass path samples a circuit with no MEASURE.
                                counts.add_value(sv_sample_register(*sv, rng));
                            }
                            if (clock) clock->charge(&PhaseTimes::sampling);
                        }
                    } catch (...) {
                        out.shot = shot;
                        out.instruction = pos.instruction;
                        out.inst = pos.inst;
                        out.started = pos.started;
                        out.error = std::current_exception();
                        out.partial = std::move(counts);
                        out.state = std::move(*sv);
                    }
                }
            };

            Statevector* const run_buffer = sv_work.get();
            const Statevector* const snap = snapshot.get();
            const bool serial = team.threads <= 1;
            detail::ChunkObservers chunk_observers(&*runner, chunks.count, !serial);
            std::vector<std::unique_ptr<Statevector>> own(
                static_cast<std::size_t>(team.threads));
            detail::WorkerModels<detail::TeamModel> worker_models(
                model, {team.threads, team.kernel_threads});
            const auto make_worker = [&](int t) {
                worker_models.install(t, detail::t_team_model);
                Statevector* sv = run_buffer;
                if (t != 0) {
                    own[static_cast<std::size_t>(t)] =
                        std::make_unique<Statevector>(circuit.n_qubits, options.qubit_limit);
                    sv = own[static_cast<std::size_t>(t)].get();
                }
                return ShotWorker{this,
                                  sv,
                                  snap,
                                  &plan,
                                  exec,
                                  prefix_end,
                                  n_clbits,
                                  has_measure,
                                  serial ? 0 : team.kernel_threads,
                                  observed_run ? &chunk_observers : nullptr,
                                  detail::team_budget(!serial && observed_run, team,
                                                      cap_bytes, request.held_bytes,
                                                      state_bytes,
                                                      "StatevectorSimulator::run"),
                                  serial ? &clock : nullptr,
                                  std::vector<int>(static_cast<std::size_t>(n_clbits), 0),
                                  {}};
            };

            // A shot's key is its classical register, or with no MEASURE the
            // qubit register sampled from its end state.
            detail::OrderedCounts chunk_counts("StatevectorSimulator::run", chunks.count,
                                               has_measure ? n_clbits : circuit.n_qubits,
                                               options.shot_counting,
                                               options.shot_counting_distinct_fraction);
            detail::ChunkFailures chunk_failures(chunks.count);
            const int owner = detail::run_shot_chunks(chunks, team, base_seed, tid,
                                                      chunk_counts, chunk_failures,
                                                      make_worker);
            worker_models.fold();
            detail::report_shot_team(
                result.execution, team, options.threading_costs,
                1 + static_cast<int>(std::count_if(own.begin(), own.end(),
                                                   [](const auto& state) { return state != nullptr; })),
                serial ? static_cast<int>(hw::available_threads()) : team.kernel_threads);
            if (std::optional<detail::ShotFailure> failed = chunk_failures.take()) {
                // The serial record: the shots before the failing one, and that
                // shot's state, whichever thread ran it.
                result.counts = chunk_counts.take(std::move(failed->partial));
                failure.adopt_shot_failure(failed->shot, failed->instruction, failed->inst,
                                           failed->shot, failed->started);
                if (!std::holds_alternative<std::monostate>(failed->state))
                    adopted_state = std::move(failed->state);
                // The observers hold the firings of every shot before the
                // failing one and of the failing shot up to its instruction.
                chunk_observers.merge_through(failed->shot / chunks.chunk);
                std::rethrow_exception(failed->error);
            }
            result.counts = chunk_counts.take();
            chunk_observers.merge_through(chunks.count - 1);
            // The final state is the last shot's, held by the thread that ran
            // the last chunk; its buffer becomes the run's.
            if (owner != 0) std::swap(sv_work, own[static_cast<std::size_t>(owner)]);
            // The shots ran through the workers' positions, so the work is
            // marked here: a failure in the checks after the loop still leaves
            // a record, naming the last shot.
            failure.begin_work();
            failure.set_shot(shots - 1);
            failure.set_shots_completed(shots);
            if (!serial) clock.charge(&PhaseTimes::evolution);
        } else if (shots > 0 && terminal_only) {
            // Terminal-measurement fast path: a single evolution with MEASURE
            // skipped (the pre-measurement state is deterministic), then
            // multinomial sampling keyed by the qubit -> clbit mapping.
            // One evolution serves every shot here, because nothing before the
            // terminal measurements is stochastic, so the observers fire once
            // and that single firing describes all of them.
            const std::vector<int> no_clreg;
            const StateView view(StateForm::Statevector, sv_work.get(),
                                 sv_work->n_qubits);
            runner->begin_run(circuit.n_qubits, 1);
            runner->begin_shot(0, no_clreg);
            if (runner->active()) runner->at_start(view);

            int index = -1;
            for (const auto& inst : exec->instructions) {
                ++index;
                if (runner->active()) runner->before_instruction(index, inst, view);
                failure.at_instruction(index, &inst);
                if (inst.type != Instruction::GateType::MEASURE &&
                    inst.type != Instruction::GateType::BARRIER) {
                    apply_instruction(*sv_work, inst, {Validation::Ignore});
                }
                if (runner->active()) runner->after_instruction(index, inst, view);
            }
            if (runner->active()) runner->at_end(view, index);
            failure.leave_instructions();
            clock.charge(&PhaseTimes::evolution);

            std::vector<std::pair<int, int>> meas;  // (qubit, clbit)
            for (const auto& inst : exec->instructions)
                if (inst.type == Instruction::GateType::MEASURE)
                    meas.emplace_back(inst.qubits[0],
                                      inst.clbits.empty() ? inst.qubits[0]
                                                          : inst.clbits[0]);

            // The two-level sampler (sv_sampler.hpp), as in
            // Statevector::sample_counts, with clbit-mapped keys.
            const detail::StateSampler sampler(sv_work->real_parts, sv_work->imag_parts,
                                               sv_work->dim, static_cast<size_t>(shots));
            detail::require_norm_to_sample(std::sqrt(sampler.total()),
                                           "StatevectorSimulator::run");
            final_state_checked = true;
            // Sample with the per-call RNG seeded above from {seed, tid}:
            // identical seeds on DIFFERENT threads stay statistically
            // independent (B9_StatevectorRngParallelIndependence, relied on
            // by Estimator::run_batch), while single-threaded runs remain
            // reproducible (sv_sim_rng is reseeded deterministically per
            // call). A plain mt19937_64(seed) here would give every thread
            // the same stream.
            // The uniforms are taken in shot order from that one stream, and
            // only their resolution runs across threads.
            std::uniform_real_distribution<double> udist(0.0, 1.0);
            detail::sample_outcomes(
                sampler, static_cast<size_t>(shots), [&] { return udist(sv_sim_rng); },
                [&](std::uint64_t outcome, int count) {
                    std::string bits(n_clbits, '0');
                    for (const auto& [q, c] : meas) {
                        if (c < 0 || c >= n_clbits) continue;
                        if ((outcome >> q) & 1) bits[n_clbits - 1 - c] = '1';
                    }
                    result.counts[bits] += count;
                });
            failure.set_shots_completed(shots);
            clock.charge(&PhaseTimes::sampling);
        } else {
            // Single seeded trajectory (shots == 0 semantics; also the plain
            // forward pass for measurement-free circuits with shots > 0). It
            // is shot 0 of a one-chunk run and draws from chunk 0's stream.
            std::vector<int> clreg(n_clbits, 0);
            runner->begin_run(circuit.n_qubits, 1);
            if (walked_per_shot) failure.set_shot(0);
            runner->begin_shot(0, clreg);
            ShotRng rng = detail::chunk_stream(base_seed, tid, 0);
            sv_run_trajectory(*this, *sv_work, *exec, clreg, n_clbits,
                              rng, 0, "StatevectorSimulator::run",
                              runner->active() ? &*runner : nullptr, &failure.position());
            if (walked_per_shot) failure.shot_done();
            clock.charge(&PhaseTimes::evolution);
            if (shots > 0) {
                // sample_counts sums the whole state and refuses it through
                // require_norm_to_sample before it draws.
                result.counts = sv_work->sample_counts(shots, seed);
                final_state_checked = true;
                failure.set_shots_completed(shots);
            }
            clock.charge(&PhaseTimes::sampling);
        }

        // Flushes every labelled observer into result.observations. Runs before
        // the timer stops, since collecting what was observed is part of the
        // work the run was asked to do.
        runner->end_run();
        clock.charge(&PhaseTimes::evolution);

        auto t_end = std::chrono::high_resolution_clock::now();
        result.simulation_time_seconds =
            std::chrono::duration<double>(t_end - t_start).count();
        if (settle_key && (settle_status == TeamSettlingStatus::Pending ||
                           settle_status == TeamSettlingStatus::Busy ||
                           (settle_status == TeamSettlingStatus::Settled &&
                            options.team_settling == TeamSettling::Adaptive))) {
            double walks = 1.0;
            if (per_shot) walks = static_cast<double>(shots);
            detail::SettleRegistry::instance().charge(
                *settle_key,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_charged).count(),
                walks * static_cast<double>(exec->instructions.size()));
        }

        // The working buffer becomes Result::final_state: nothing is copied,
        // and the next run of this width on this thread allocates its own
        // buffer. Allocating costs that run one first touch of the state,
        // where a copy would cost this one a zero-filled allocation plus a
        // full read and write.
        //
        // The norm is not judged, because this is not a hand-over: these
        // amplitudes are the library's own output, and their norm carries
        // whatever rounding the circuit accumulated. Checking it would judge a
        // circuit's arithmetic against a caller's tolerance and could make
        // run() throw on a simulation that did nothing wrong.
        //
        // What it does refuse is no state at all: zero or non-finite, which
        // only a matrix let through under ValidationOptions Warn or Ignore can
        // produce. Returned, it would be taken for an answer. A run whose
        // sampler already accepted this state's norm (final_state_checked)
        // skips the scan, which is a full read of the state.
        if (!final_state_checked && !detail::state_is_finite_and_nonzero(*sv_work)) {
            detail::raise<RuntimeFailure>("StatevectorSimulator::run",
                "the final state is zero or not finite, so there is no state to return; "
                "a matrix let through by ValidationOptions Warn or Ignore can do this");
        }
        result.final_state = std::move(*sv_work);
        sv_work.reset();
        clock.charge(&PhaseTimes::final_copy);
        result.phase_times = clock.result();
        result.execution.threads_available = hw::available_threads();
        result.execution.parallel_grain = detail::parallel_grain();
        if (team_model) team_model->fill_report(result.execution);
        if (placement)
            placement->fill_report(result.execution, options.min_amplitudes_per_thread > 0,
                                   !options.threading_costs.unset());
        result.execution.team_settling = settle_status;
        result.execution.settling_candidates = settle_candidates;

    } catch (...) {
        // The failure path: whatever the run had computed goes into the
        // failed-run record, which fail() saves, puts in this thread's slot and
        // rethrows with. Nothing is caught to be converted; a failure before
        // the first instruction is rethrown untouched.
        FailedRun::State state;
        if (failure.work_started()) {
            try {
                std::vector<std::string> notes;
                if (runner) runner->flush_on_failure(notes);
                for (auto& text : notes) failure.note(std::move(text));
                record_options(failure, options);
            } catch (...) {
                // These allocate, and may fail under the memory pressure that
                // failed the run; the run's own failure is what the caller
                // must see.
            }
            if (adopted_state) {
                // A shot team's failing shot: its state is the record's. The
                // run's buffer may have been that state, so it is dropped
                // either way and the next run on this thread allocates a
                // fresh one.
                state = std::move(*adopted_state);
                sv_work.reset();
            } else if (sv_work) {
                // The buffer moves into the record, so the next run on this
                // thread allocates a fresh one.
                state = std::move(*sv_work);
                sv_work.reset();
            }
        }
        failure.fail(std::current_exception(), std::move(result.counts),
                     std::move(result.observations), std::move(state));
    }

    return result;
}

} // namespace lindblad
