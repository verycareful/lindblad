// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/observation.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/validation.hpp"
#include "lindblad/types.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace lindblad {

// Forward declarations
class QuantumCircuit;
class NoiseModel;
class SparsePauliOp;

// =============================================================================
// DensityMatrix — density operator ρ for mixed states
// =============================================================================

// The members are public, so a matrix can be assigned to `data`. Every method, and
// every function that takes a DensityMatrix, throws InvalidArgument before reading
// an entry when n_qubits is outside [0, 31], dim is not 2^n_qubits or data does not
// have dim * dim entries. Element access with operator() is the exception: it does
// not check.
class DensityMatrix {
public:
    int n_qubits;
    size_t dim;        // 2^n_qubits
    // density_matrix[i*dim + j] = rho_{ij}
    std::vector<Complex128> data;  // row-major, dim × dim

public:
    DensityMatrix();
    // |0...0><0...0|. Throws InvalidArgument when n_qubits is outside [0, 31].
    explicit DensityMatrix(int n_qubits);

    // Reset in place to |0...0><0...0| (reuses the existing allocation; used
    // for per-shot buffer reuse in the trajectory path).
    void initialize();

    // Initialise from pure state
    static DensityMatrix from_statevector(const Statevector& sv);

    // Properties
    double trace() const;
    double purity() const;  // Tr(rho^2)

    // Divide every entry by the trace, so Tr(rho) == 1. Throws when there is no
    // trace to divide out, which is a zero or non-finite matrix: those are the
    // two cases where the division produces garbage rather than a state.
    void normalize();

    // True when Tr(rho) is 1 to within atol. A predicate: it answers and does not
    // repair, and a non-finite matrix answers false. It throws only for a matrix of
    // the wrong size, as every method does.
    bool is_normalized(double atol = DEFAULT_PHYSICAL_ATOL) const;

    // Judge this matrix's normalization under a validation policy.
    // Repair::Attempt renormalizes in place; without it Warn reports and
    // leaves the matrix as it is, Throw raises, and Ignore measures nothing,
    // so opting out costs one branch rather than a full pass. A matrix with
    // nothing to divide out cannot be rescaled at all, so the response
    // decides that case too rather than the repair request forcing a throw.
    void check_normalized(ValidationOptions validation = {});

    // Checks trace==1 and Hermiticity only. Positive semi-definiteness is NOT verified
    // (full PSD check requires eigendecomposition and is O(4^N)).
    //
    // Judged at the framework tolerance, the same one every other
    // physical-validity check in the library uses, so that one number means one
    // thing across the whole validity family.
    bool is_valid(double atol = DEFAULT_PHYSICAL_ATOL) const;

    // Gate application: rho -> U.rho.U†
    // validation = policy and tolerance for the unitarity of U.
    void apply_gate(const std::vector<Complex128>& U,
                    const std::vector<int>& qubits,
                    ValidationOptions validation = {});

    // Apply a k-qubit channel given directly as its superoperator, in ONE
    // pass over rho (R.1.17). S is (4^k × 4^k) row-major, external
    // convention (bit b of every sub-index addresses qubits[b], LSB-first,
    // matching KrausChannel / apply_unitary):
    //   S[(r_out·2^k + c_out)·4^k + (r_in·2^k + c_in)]
    //   rho'_block = S · vec(rho_block)  per background pair.
    // For a Kraus channel {K_k}: S[(ro,co),(ri,ci)] = Σ_k K[ro,ri]·conj(K[co,ci]).
    // Trace preservation is checked under `validation`: the condition on a
    // superoperator is Σ_ro S[(ro,ro),(ri,ci)] = δ_ri,ci at every input pair.
    // apply_kraus() builds this superoperator internally and is the
    // preferred entry point when only the operators are at hand.
    void apply_channel_superop(const std::vector<Complex128>& S,
                               const std::vector<int>& qubits,
                               ValidationOptions validation = {});

    // Kraus channel: rho -> sum_k K_k.rho.K_k†
    void apply_kraus(
        const std::vector<std::vector<Complex128>>& kraus_ops,
        const std::vector<int>& qubits,
        ValidationOptions validation = {}
    );

    // Full-register basis permutation: rho -> P.rho.P† where full_perm[a] is
    // the image of basis index a (a bijection of [0, dim)). Applied by row/
    // column relabel, no dense matrix (used for MCX and PERMUTATION).
    void apply_permutation(const std::vector<int>& full_perm);

    // Diagonal multi-controlled phase: rho -> D.rho.D† where D multiplies
    // basis index a by exp(i*lambda) iff (a & mask) == mask (used for MCP).
    void apply_mcp_phase(size_t mask, double lambda);

    // Measurement probabilities
    std::vector<double> probabilities() const;
    // Tr(rho O) for a dense row-major O. Throws std::invalid_argument unless O
    // has dim * dim entries and is Hermitian to within DEFAULT_PHYSICAL_ATOL
    // entrywise: the trace of a non-Hermitian O is complex, and this returns
    // a real number.
    double expectation_value(const std::vector<Complex128>& hermitian_op) const;
    // Tr(rho H). Throws std::invalid_argument unless `hamiltonian` has at least
    // one term, every term is exactly n_qubits wide and written with I, X, Y
    // and Z, and the operator is Hermitian (the rules in operators.hpp).
    double expectation_value_sparse(const SparsePauliOp& hamiltonian) const;

    // Element access
    Complex128& operator()(size_t i, size_t j) { return data[i * dim + j]; }
    const Complex128& operator()(size_t i, size_t j) const { return data[i * dim + j]; }
};

// =============================================================================
// DensityMatrixSimulator
// =============================================================================

class DensityMatrixSimulator {
public:
    struct Options {
        // The most threads any parallel region of a run may use: the kernels
        // that multiply ρ by a gate or apply a channel, the permutation and
        // phase passes, and the reductions. 0, the default, leaves OpenMP's own
        // limit (OMP_NUM_THREADS, else every core) in force; k >= 1 caps it at
        // k for the length of the call, and the caller's setting is back on
        // return. Negative values are refused before the first gate.
        int max_parallel_threads = 0;
        // How a pass over ρ chooses its threads. 0, the default, is automatic:
        // every pass over a register takes the team in which a sweep of
        // passes ran fastest on this machine, timed once per process on a
        // scratch matrix of the register's width (at most as wide as the L3
        // caches hold) and kept; what each pass got is read from
        // Result::execution. A value above 0 is a grain: a pass
        // takes min(threads, elements of ρ it touches / grain) threads, so 1
        // puts every pass on every thread and a large value runs serially.
        // Seeded counts, the final state and every expectation value are
        // identical whichever rule or team runs. A DensityMatrix used with no
        // simulator around it keeps one fixed rule: every thread for a pass
        // touching at least 2^16 elements, one otherwise.
        std::size_t min_amplitudes_per_thread = 0;
        // The threading costs the automatic team decides from, in place of
        // measuring: set it from StatevectorSimulator::measured_threading_costs
        // (or by hand) to fix the decisions. A density-matrix pass is read as
        // the statevector pass of the same arithmetic per element (a ket or bra
        // multiply on k qubits as a dense block of k qubits, a channel on k
        // qubits as one of 2k, a phase as a diagonal), so a pinned decision
        // approximates the timed one. A set value that is not coherent is
        // refused before the first gate (see ThreadingCosts); it is not read
        // when min_amplitudes_per_thread is above 0.
        ThreadingCosts threading_costs;
        // Whether the automatic team also chooses where its threads run; see
        // StatevectorSimulator::Options::thread_placement. A width's passes are
        // timed under both layouts with the team sizes and share the fastest.
        ThreadPlacement thread_placement = ThreadPlacement::Auto;
        // Whether the automatic team is settled per circuit on the circuit's
        // own passes, and a run sampled shot by shot on whole shots of it
        // (TeamSettling in types.hpp). Auto, the default, settles a circuit
        // once the time spent running circuits of its structure in this
        // process repays the settling; FirstCall settles at the first run of
        // each structure; Off keeps the register width's team from the sweep;
        // Adaptive is Auto, with a settled circuit weighed again from time to
        // time, for a process that shares its machine.
        // Results are the same bits either way. Applies where the team is
        // automatic: min_amplitudes_per_thread 0 and threading_costs unset.
        // The team that samples a terminal circuit's final diagonal is settled
        // apart from it, on the circuit's runs as they come, under the same
        // option.
        TeamSettling team_settling = TeamSettling::Auto;
        // The most memory a run may use, in MiB (2^20 bytes). 0, the default,
        // is automatic: the memory this machine reports available, or
        // FALLBACK_MEMORY_CAP_MB when it gives no coherent reading.
        // NO_MEMORY_CAP means no cap. It caps the density matrices a run holds
        // at once, 16 * 4^n bytes each: one, and a second while a per-shot run
        // keeps its prefix snapshot. A run whose one matrix exceeds it is
        // refused before anything is allocated, and every copy an observer
        // takes is charged against it while the run goes on.
        uint64_t max_memory_mb = 0;
        // Whether a per-shot run keeps a snapshot of the stretch before its
        // first MEASURE or conditioned instruction; see PrefixReuse in
        // types.hpp. Here the snapshot is a second density matrix, so
        // Hardware and Manual take it only when that second one fits.
        PrefixReuse prefix_reuse = PrefixReuse::Hardware;
        // How many threads a run's shots run on: 0, the default, is automatic
        // (the run's work decides, as it does for a statevector gate kernel's
        // threads); 1 is serial; k >= 2 is at most k. It covers both loops a
        // run can walk shot by shot: trajectories (mid-circuit measurement,
        // feedforward), where each shot thread holds its own density matrix
        // beside the run's and shot_memory says how those matrices meet
        // max_memory_mb, and the sampling of terminal measurements, where a
        // shot thread holds only its counts. A trajectory's kernels run on its
        // shot thread, or on a kernel team of their own where a few shots at a
        // time, each in its own L3 domain, run faster. A named team is never
        // more than max_parallel_threads allows. A run called from inside a
        // parallel region, or with an observer attached that cannot be cloned
        // (see Observer::clone), runs its trajectories on one thread. Seeded counts, the final state and a failed run's record are
        // the same whatever the team. Negative values are refused.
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
        // The sampling of terminal measurements holds no per-thread state, so
        // this value never keeps it on one thread.
        std::size_t shot_team_min_cached_states = 0;
        // How a run sampled shot by shot keeps its counts, and the Auto mode's
        // cutoff (0 = SHOT_COUNTING_DISTINCT_FRACTION, else in (0, 1]; other
        // values are refused); see ShotCounting in types.hpp. Counts are the
        // same in every mode.
        ShotCounting shot_counting = ShotCounting::Auto;
        double shot_counting_distinct_fraction = 0.0;
    };

    Options options;

    DensityMatrixSimulator() = default;
    explicit DensityMatrixSimulator(const Options& opts) : options(opts) {}

    struct Result {
        DensityMatrix final_state;
        std::unordered_map<std::string, int> counts;
        double simulation_time_seconds = 0.0;

        // Whatever the run's labelled observers collected. Empty unless the
        // RunPlan attached observers carrying labels.
        ObservationBundle observations;

        // What the run was given: the threads it could start, the team rule
        // and, under the automatic one, the team each kind of pass took (the
        // classes Ket1 to Ket3, Bra1 to Bra3, Superop1 to Superop3, Permute,
        // Phase and Trace). parallel_grain is the option's value, 0 under the
        // automatic rule. Filled on every run.
        ExecutionReport execution;
    };

    // plan = the harness: where the run starts and what is watched while it
    // runs. An empty plan starts at |0><0| and watches nothing.
    Result run(
        const QuantumCircuit& circuit,
        const NoiseModel& noise_model,
        int shots = 1024,
        uint64_t seed = 0,
        const RunPlan& plan = {}
    );
};

} // namespace lindblad
