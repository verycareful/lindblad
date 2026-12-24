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
#include "lindblad/observation.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Forward declarations
namespace lindblad {
class SparsePauliOp;
class NoiseModel;
}

namespace lindblad {

// =============================================================================
// StatevectorSimulator
// =============================================================================

class StatevectorSimulator {
public:
    // What the fusion pre-pass weighs when it decides which gates to merge,
    // each in units of one single-qubit gate's pass over the state: a pass of
    // a dense k-qubit block (entry k - 1), of a diagonal block of any width,
    // and of one CZ, CP or CCZ on qubits at 3 or above, which touch a quarter
    // of the state's cache lines (the pre-pass doubles it for each of a
    // gate's qubits fewer up there, up to 1). Any other gate costs 1. All zero
    // means unset.
    struct FusionCosts {
        double dense[6] = {};
        double diagonal = 0.0;
        double controlled_phase = 0.0;

        bool unset() const noexcept {
            for (double c : dense)
                if (c != 0.0) return false;
            return diagonal == 0.0 && controlled_phase == 0.0;
        }
    };

    // How unset fusion costs are measured (see Options::fusion_costs).
    //   Hybrid      each dense block's arithmetic timed on the run's own
    //               threads, on a small state held in the cores' caches, and
    //               weighed against the gate passes, timed on those threads
    //               over the run's state. Under half a second, once per
    //               process.
    //   OneThread   every timing on one thread. Steady and quick, but with
    //               many threads on a state larger than the caches it rates
    //               dense blocks dearer than they are, so the plan fuses less
    //               than it could.
    //   RunThreads  every kernel timed on the run's own threads over the run's
    //               state, in longer stretches: a few seconds for the first
    //               fused run, and it varies from run to run where a state
    //               about the size of the caches is partly evicted.
    enum class FusionCalibration { Hybrid, OneThread, RunThreads };

    struct Options {
        // The most OpenMP threads any parallel region of run(),
        // simulate_circuit() or eval_expectation() may use; 0 leaves OpenMP's
        // own choice (OMP_NUM_THREADS, else every core). The caller's setting
        // is restored when the call returns. apply_instruction, a one-gate
        // primitive, runs under the caller's setting. Negative values are
        // refused.
        int max_parallel_threads = 0;
        // How many threads each gate kernel and each pass over the state
        // starts. 0, the default, is automatic: the first time a kind of pass
        // (a gate, a diagonal gate, a dense block, a flat pass) meets a state
        // of a given size, the pass is timed on a scratch state of that size
        // at each team size the machine's topology suggests, with the gate
        // targets changing from pass to pass as a circuit's do, and the
        // fastest team is kept for the process. The scratch state is charged
        // to max_memory_mb beside the run's own buffers; a pass that cannot
        // be timed takes the grain rule. Result::execution reports what it
        // chose. A value k >= 1 selects the grain rule instead: a gate uses
        // min(threads available, 2^n / k) threads, and runs serially when that
        // is one; 1 threads every gate of 2 or more amplitudes. Applies for
        // the length of run(), simulate_circuit() and eval_expectation().
        std::size_t min_amplitudes_per_thread = 0;
        // The most memory a run may use, in MiB (2^20 bytes). 0, the default,
        // is automatic: the memory this machine reports available, or
        // FALLBACK_MEMORY_CAP_MB when it gives no coherent reading.
        // NO_MEMORY_CAP means no cap. A run needs one state (the working
        // buffer, handed over as Result::final_state) and, when it samples,
        // the sampler's arrays: a run needing more is refused before anything
        // is allocated, and every copy an observer takes is charged against
        // it while the run goes on. The prefix snapshot a run sampled shot by
        // shot may take is taken only when it fits beside the state.
        uint64_t max_memory_mb = 0;
        // The widest register a run accepts: 30 qubits under Enforce, 59 under
        // Lift (see QubitLimit in types.hpp). Lifting never bypasses
        // max_memory_mb.
        QubitLimit qubit_limit = QubitLimit::Enforce;
        // Whether a per-shot run keeps a snapshot of the stretch before its
        // first MEASURE, RESET or conditioned instruction; see PrefixReuse in
        // types.hpp. The snapshot is released before the result's copy is
        // made, so here it never raises the two-state peak.
        PrefixReuse prefix_reuse = PrefixReuse::Hardware;
        // How many threads a run sampled shot by shot (mid-circuit
        // measurement, feedforward, a RESET that can change the state) runs
        // its shots on: 0, the default, is automatic (the run's work decides,
        // as it does for a gate kernel's threads); 1 is serial; k >= 2 is at
        // most k. Each shot thread holds its own state beside the run's, and
        // shot_memory says how those states meet max_memory_mb. A shot's gates
        // run on its shot thread, or on a kernel team of their own where a few
        // shots at a time, each in its own L3 domain, run faster. A named team
        // is never more than max_parallel_threads allows. A run called from
        // inside a parallel region, or with an observer attached that cannot
        // be cloned (see Observer::clone), runs its shots on one thread.
        // Seeded counts and a failed run's record are the same whatever the
        // team. The final state is too, except that its last bits can differ
        // where the fusion plan is priced for the threads each shot has
        // (fusion on, fusion_costs unset). Negative values are refused.
        int max_parallel_shots = 0;
        // How the shot threads share the memory cap; see ShotMemory in
        // types.hpp.
        ShotMemory shot_memory = ShotMemory::Shrink;
        // How many of its working states must fit in one last-level cache
        // instance before an automatic team (max_parallel_shots = 0) puts a
        // run's shots across threads: 0 is SHOT_TEAM_MIN_CACHED_STATES; see
        // types.hpp. A smaller value moves the hand-over to wider registers,
        // a larger one to narrower. A named team (max_parallel_shots >= 2)
        // does not consult it, and counts are the same at any value.
        std::size_t shot_team_min_cached_states = 0;
        // How a run sampled shot by shot keeps its counts, and the Auto mode's
        // cutoff (0 = SHOT_COUNTING_DISTINCT_FRACTION, else in (0, 1]; other
        // values are refused); see ShotCounting in types.hpp. Counts are the
        // same in every mode.
        ShotCounting shot_counting = ShotCounting::Auto;
        double shot_counting_distinct_fraction = 0.0;
        int precision = 64;            // 32 or 64 bit
        bool zero_threshold = true;
        double threshold = 1e-10;

        // Gate fusion. Option names follow Qiskit Aer for API parity; the
        // default engagement rule is cost-based rather than Aer's flat qubit
        // count (see docs/api/simulators.md).
        bool fusion_enable = true;  // master switch for the fusion pre-pass
        int fusion_threshold = 0;   // min qubits to engage fusion; 0 = auto: every
                                    // size is a candidate, and a block forms only
                                    // where the passes it saves, over every run of
                                    // the plan, cost more than composing it
        int fusion_max_qubit = 5;   // max fused-block width, 2..6 (Aer default 5)
        // Unset (the default): measured on this machine the first time a run
        // fuses, once per process for each thread count and state size. The
        // measurement follows the machine's speed, so two runs can choose
        // different fusions and differ in the last bits of their results.
        // Set (every entry the run uses positive), it fixes the fusion plan,
        // and a seeded run gives the same bits every time;
        // measured_fusion_costs gives the values to set.
        FusionCosts fusion_costs;
        // How unset fusion_costs are measured.
        FusionCalibration fusion_calibration = FusionCalibration::Hybrid;

        // What a parallel region and a pass over a state cost on this
        // machine, at a handful of team sizes (ThreadingCosts in types.hpp).
        // Default constructed: none given, and the automatic team times the
        // passes itself. Set, every entry is checked at the start of each
        // call (finite and positive, one per team size) and a set that is not
        // coherent is refused; the automatic team is then decided from these
        // costs alone, and nothing is timed. A pass for which they hold no
        // figure takes the grain rule. measured_threading_costs gives a set
        // measured here.
        ThreadingCosts threading_costs;

        // Whether the automatic team also chooses where its threads run
        // (ThreadPlacement in types.hpp). Auto, the default, times each
        // kind of pass with its team packed into the fewest L3 domains and
        // spread evenly over them, keeps the faster with the team size, and
        // binds the team's threads to their domains while the pass runs;
        // the calling thread is back on its own mask when the call returns,
        // and OpenMP's worker threads stay bound for the next call until a
        // library region that is not placed uses them. It applies where the operating system allows binding
        // (Linux), the calling thread may run on two or more L3 domains, the
        // caller has not bound OpenMP's threads itself (OMP_PLACES,
        // OMP_PROC_BIND), min_amplitudes_per_thread is 0 and threading_costs
        // is unset; Result::execution.placement says which held. None leaves
        // every thread where the operating system puts it. The placement
        // changes no arithmetic: with the fusion plan fixed (fusion_costs set,
        // or fusion off) seeded counts and the final state are identical
        // either way. A measured fusion plan is timed under the run's
        // placement, as under its thread limit, so it can differ and the
        // results with it in the last bits.
        ThreadPlacement thread_placement = ThreadPlacement::Auto;

        // Whether the automatic team is settled per circuit on the circuit's
        // own passes (TeamSettling in types.hpp). Auto, the default and the
        // fastest, settles a circuit's team and fusion plan once the time spent
        // running circuits of its structure in this process repays the
        // settling; seeded results can then differ in the last bits from the
        // runs before it, and Result::execution.team_settling names the run
        // that settled. FirstCall settles at the first run of each structure,
        // so every run of it repeats the same bits, and pays the settling up
        // front. Off keeps the state size's team from the sweep. Adaptive is
        // Auto, with a settled circuit weighed again from time to time, for a
        // process that shares its machine. Applies where
        // the team is automatic: min_amplitudes_per_thread 0 and
        // threading_costs unset.
        TeamSettling team_settling = TeamSettling::Auto;

        // Whether run() reports where its time went, in Result::phase_times
        // (PhaseTimes in types.hpp). Off reads no clock for it; on reads a few
        // per run, plus two per shot in a run sampled shot by shot.
        bool record_phase_times = false;
    };

    struct Result {
        Statevector final_state;
        std::unordered_map<std::string, int> counts;  // if measured
        std::vector<double> expectation_values;        // if observables requested
        double simulation_time_seconds = 0.0;
        // Set only when Options::record_phase_times asked for it.
        std::optional<PhaseTimes> phase_times;

        // What the run was given and what it decided (ExecutionReport in
        // types.hpp). Filled on every run.
        ExecutionReport execution;

        // Whatever the run's labelled observers collected. Empty unless the
        // RunPlan attached observers carrying labels.
        ObservationBundle observations;

        Result() : final_state(1) {}
        Result(Result&&) = default;
        Result& operator=(Result&&) = default;
    };

    Options options;

    StatevectorSimulator() = default;
    explicit StatevectorSimulator(const Options& opts) : options(opts) {}

    // The fusion costs a run on n_qubits would measure with the calling
    // thread's current thread limit and the given calibration: measured now
    // unless this process already measured them. Copy them into
    // Options::fusion_costs to fix the fusion plan of later runs.
    static FusionCosts measured_fusion_costs(
        int n_qubits, FusionCalibration calibration = FusionCalibration::Hybrid);

    // The threading costs of the calling thread's current thread limit and
    // processors, measured now unless this process already measured them
    // (one measurement per thread limit, processors and block time). Takes
    // about a quarter of a second the first time: the memory-bound part
    // allocates and touches a scratch state larger than the L3 caches
    // together, and is left empty where that does not fit or the cache size is
    // unknown. The cold regions (a region after the team has slept) are
    // measured when asked for with measure_cold_regions, which waits the wait
    // policy's block time for every sample (seconds under libomp's default of
    // 200 ms), or when the block time is short enough that this is quick (a
    // passive wait policy); they stay empty when the block time is unknown or
    // infinite. A run never measures: copy the result into
    // Options::threading_costs to give it to later runs.
    // max_memory_mb is the cap the memory-bound scratch state must fit under,
    // as Options::max_memory_mb (0 = what the machine reports available,
    // NO_MEMORY_CAP = none); the part is left empty, with the reason in
    // ThreadingCosts::memory_bound_note, when it does not fit, and a later call
    // with more room measures it.
    static ThreadingCosts measured_threading_costs(bool measure_cold_regions = false,
                                                   std::uint64_t max_memory_mb = 0);

    // plan = the harness: where the run starts and what is watched while it
    // runs. Default constructed it starts at |0...0> and watches nothing, which
    // is the zero-overhead path. A plan carrying anchors suppresses gate
    // fusion, since an anchor names a position in the circuit the caller
    // handed over and fusion rewrites those positions away.
    Result run(
        const QuantumCircuit& circuit,
        int shots = 0,                              // 0 = no measurement sampling
        uint64_t seed = 0,
        const RunPlan& plan = {}
    );

    void simulate_circuit(
        Statevector& sv,
        const QuantumCircuit& circuit
    );

    // Run circuit into the thread-local working buffer and compute ⟨ψ|observable|ψ⟩
    // without allocating or populating Result::final_state. For the Estimator
    // ideal-path hot loop. Circuit must contain no MEASURE instructions.
    double eval_expectation(
        const QuantumCircuit& circuit,
        const SparsePauliOp& observable
    );

    // Dispatch one instruction. The two-argument form applies the
    // instruction's own ValidationOptions to its matrix, which is what a
    // caller driving instructions by hand wants. run() uses the three-argument
    // form with Validation::Ignore: its pre-flight has already checked every
    // matrix in the circuit once, and re-checking per shot would measure the
    // same unchanged matrix `shots` times.
    void apply_instruction(Statevector& sv, const Instruction& inst);
    void apply_instruction(Statevector& sv, const Instruction& inst,
                           ValidationOptions physical);
};

} // namespace lindblad
