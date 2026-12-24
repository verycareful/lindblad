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
#include "lindblad/shot_rng.hpp"
#include "lindblad/types.hpp"

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace lindblad {

class QuantumCircuit;
class DensityMatrix;
class Statevector;

namespace detail { struct StateFileAccess; }

// =============================================================================
// StabilizerState — Tableau representation for Clifford circuits
// =============================================================================
//
// Aaronson-Gottesman (2004) tableau with word-packed row storage.
// Rows 0..N-1: destabilizers; rows N..2N-1: stabilizers.
// Columns 0..N-1: X part; columns N..2N-1: Z part.
// Phase bit stored separately per row in ph[] (0=+1, 1=-1).
//
// Each row's X/Z bits are packed into uint64_t words, plus one padding word so
// a 64-bit read starting anywhere inside the data can always touch the next
// word. The Z plane begins at bit N, which is generally mid-word, so lining the
// two planes up per qubit needs a read that spans the boundary.
// rowmult is word-level throughout: the X/Z merge is an XOR, and the phase is
// two popcounts over boolean combinations of the four planes rather than a
// per-qubit branch ladder.

class StabilizerState {
public:
    int n_qubits;

    explicit StabilizerState(int n_qubits);

    // Clifford gates
    void apply_h(int qubit);
    void apply_s(int qubit);
    void apply_sdg(int qubit);
    void apply_cx(int control, int target);
    void apply_x(int qubit);
    void apply_y(int qubit);
    void apply_z(int qubit);

    // Gates whose tableau action is a composition of the primitives above.
    // Each is ONE sweep over the 2N rows: a row's bits are read into locals
    // once, the composed updates run in registers, and the row is written back
    // once. Expressing them as calls to the primitives instead would traverse
    // the tableau once per primitive, and the traversal is what the sweep
    // costs. The compositions are:
    //   sx     = h . s . h            sxdg   = h . sdg . h
    //   cz     = h(a) . cx(b,a) . h(a)
    //   swap   = cx(a,b) . cx(b,a) . cx(a,b)
    //   cy     = sdg(b) . cx(a,b) . s(b)
    //   iswap  = cx(a,b) . s(b) . cx(b,a) . cx(a,b)
    //   ecr    = h(b) . s(a) . s(b) . h(b) . cx(a,b) . x(a)
    // sx and sxdg are small enough to carry closed-form bit and sign rules
    // instead. Global phase is not represented in the stabilizer formalism, so
    // these reproduce each gate up to phase, which is exact for measurement
    // outcomes and Pauli expectations.
    void apply_sx(int qubit);
    void apply_sxdg(int qubit);
    void apply_cz(int q1, int q2);
    void apply_swap(int q1, int q2);
    void apply_cy(int control, int target);
    void apply_iswap(int q1, int q2);
    void apply_ecr(int q1, int q2);

    // Measurement — returns 0 or 1.
    // rng is only consumed when the outcome is random (stabilizer has X-support on qubit).
    // The two overloads collapse identically and differ only in the engine the
    // random bit is drawn from; a run's shots draw from ShotRng.
    int measure(int qubit, bool random, std::mt19937_64& rng);
    int measure(int qubit, bool random, ShotRng& rng);

    // The computational-basis outcome distribution of a stabilizer state is
    // UNIFORM over a coset of a linear subspace of F_2^n, never anything more
    // complicated. `offset` is one point of that coset and `basis` spans the
    // directions along it, so every outcome is `offset` xor some subset-sum of
    // `basis`, each equally likely. Vectors are packed little-endian, qubit q in
    // bit q of word q/64.
    //
    // This is what makes sampling cheap: the shape is extracted once, and a
    // shot is then a draw of `dim` bits and a subset-sum, rather than a fresh
    // measurement pass over the tableau.
    struct OutcomeSlab {
        int n_qubits = 0;
        int dim = 0;                               // free dimension, support is 2^dim
        std::vector<uint64_t> offset;              // one point of the coset
        std::vector<std::vector<uint64_t>> basis;  // dim vectors, each words_per_vector long
    };

    // Words per packed outcome vector.
    int words_per_vector() const { return (n_qubits + 63) / 64; }

    // =========================================================================
    // Elimination — how outcome_slab reduces the stabilizer generators
    // =========================================================================
    // Plain is the DEFAULT. It multiplies a row into another only where the
    // pivot bit is actually set, which happens about half the time, so it costs
    // roughly N^2/4 multiplications.
    //
    // FourRussians clears a block of k pivot columns from each remaining row
    // with ONE multiplication, against a table of the products of every subset
    // of that block's pivots. The table costs 2^k multiplications no matter how
    // many rows are below it to amortise over, so the method pays only once N
    // is well above 2^k. At k = 6 and n = 160 that ratio is about 2.5, and the
    // block route measured slower across n = 20 to 160 (0.91x to 0.98x).
    //
    // It stays selectable because the crossover is a question of size, not of
    // correctness: both produce the same affine subspace, and the block route
    // is the asymptotically better one for a tableau large enough. Selecting it
    // emits a one-time note saying what it costs at ordinary sizes.
    enum class Elimination { Plain, FourRussians };

    // Extracts the outcome distribution. Does not modify the state: the
    // generators are copied into a local, plane-aligned buffer and the
    // elimination runs there.
    OutcomeSlab outcome_slab(Elimination method = Elimination::Plain) const;

    // Expectation of Pauli string (+1, -1, or 0). pauli[q] acts on qubit q.
    // Throws std::invalid_argument unless the string is n_qubits long and
    // written with I, X, Y and Z, uppercase.
    int expectation_pauli(const std::string& pauli) const;

    // Entanglement entropy across a cut, in bits, without leaving the tableau.
    //
    // For a stabilizer state the entropy of a region A is
    // rank_GF2(M_A) - |A|, where M_A is the n stabilizer generators restricted
    // to the X and Z columns of A. It is O(n * |A|^2) bit operations and always
    // lands on an integer, because a stabilizer state's reduced state is
    // maximally mixed on its support: the spectrum is flat, so every Renyi
    // order agrees with the von Neumann value.
    //
    // region = the qubits on one side of the cut, in any order, no repeats.
    // The answer is symmetric under swapping the two sides.
    double entanglement_entropy_bits(const std::vector<int>& region) const;

    // The same state written out as 2^n dense amplitudes.
    //
    // Costs 2^n complex entries against a tableau's O(n^2) bits, which is why
    // no evolution path calls it: it is the route by which a caller who wants
    // amplitudes from a Clifford run gets them, and the size question belongs
    // to that caller.
    //
    // Method: the stabilizer projector prod_s (I + g_s)/2 applied to one basis
    // state known to have nonzero overlap, which outcome_slab().offset
    // supplies, then normalised. Each g_s acting on a basis state |b> gives
    // (-1)^ph * i^popcount(x&z) * (-1)^(z.b) |b xor x>, the i factors being the
    // ones Y = iXZ carries in this tableau's convention. Intermediate terms are
    // held sparsely, so the working set is the state's own support (2^k for a
    // k-dimensional outcome slab) rather than 2^n.
    //
    // limit = the widest register accepted, as for any Statevector: 30 qubits
    // under Enforce, 59 under Lift. Checked before anything is allocated.
    Statevector to_statevector(QubitLimit limit = QubitLimit::Enforce) const;

    // =========================================================================
    // ColumnTableau - bit-sliced companion for the gate pass
    // =========================================================================
    //
    // StabilizerState stores a row at a time, so a gate touches one bit in each
    // of 2N rows: 2N strided accesses to do work that is only two columns wide.
    // ColumnTableau holds the same tableau transposed, one machine word per 64
    // rows of a column, which turns the same gate into a few word operations
    // over the two or four columns it acts on. The phases are packed the same
    // way, so the per-row sign update is a word operation too.
    //
    // Nothing else wants this orientation. rowmult, measure and the outcome
    // slab's elimination all work ALONG rows, which here is one bit per column,
    // exactly the access pattern this layout is built to avoid. So a run applies
    // its gates here, converts once with a blocked 64x64 bit transpose, and
    // every later stage reads the row-major state it already understands.
    class ColumnTableau {
    public:
        explicit ColumnTableau(int n_qubits);

        void apply_h(int qubit);
        void apply_s(int qubit);
        void apply_sdg(int qubit);
        void apply_x(int qubit);
        void apply_y(int qubit);
        void apply_z(int qubit);
        void apply_sx(int qubit);
        void apply_sxdg(int qubit);

        void apply_cx(int control, int target);
        void apply_cy(int control, int target);
        void apply_cz(int q1, int q2);
        void apply_swap(int q1, int q2);
        void apply_iswap(int q1, int q2);
        void apply_ecr(int q1, int q2);

        // Blocked bit transpose into the row-major representation.
        StabilizerState to_state() const;

        int n_qubits() const { return nq; }

    private:
        uint64_t* col(int c) {
            return &planes[static_cast<size_t>(c) * static_cast<size_t>(wpc)];
        }
        const uint64_t* col(int c) const {
            return &planes[static_cast<size_t>(c) * static_cast<size_t>(wpc)];
        }

        int nq;    // qubits
        int rows;  // 2 * nq: destabilizers then stabilizers, as in StabilizerState
        int wpc;   // words per column: ceil(rows / 64)
        int ncol;  // columns, rounded up to a multiple of 64 so a block gather
                   // never runs past the buffer
        std::vector<uint64_t> planes;  // ncol columns, wpc words each
        std::vector<uint64_t> phase;   // wpc words, one bit per row
    };

private:
    int              wpr;      // words per row: ceil(2*n_qubits / 64) + 1 padding
    int              num_rows; // normally 2*n_qubits; +1 during scratch measurement
    std::vector<uint64_t> tab; // flat row-major X/Z bits; row i at [i*wpr, (i+1)*wpr)
    std::vector<uint8_t>  ph;  // phase bit per row (0=+1, 1=-1)

    bool get_xz(int row, int col) const;
    uint64_t bits64(int row, int bitoff) const;  // 64 bits from an arbitrary offset
    void set_xz(int row, int col, bool v);
    void flip_xz(int row, int col);
    void xor_row(int dest, int src);  // word-level XOR of X/Z bits
    void copy_row(int dest, int src);
    void zero_row(int row);
    void push_scratch();
    void pop_scratch();

    void rowmult(int dest, int src);

    // measure() for either engine. Defined, and instantiated for both, in the
    // source file only.
    template <class Engine>
    int measure_with(int qubit, bool random, Engine& rng);

    // The failed-run state file writes and rebuilds the tableau's storage.
    friend struct detail::StateFileAccess;
};

// =============================================================================
// CliffordSimulator
// =============================================================================

class CliffordSimulator {
public:
    struct Options {
        // How terminal measurements are turned into shots.
        //
        // Slab reads the outcome distribution's affine subspace off the tableau
        // once, then draws each shot as a subset-sum of its free directions.
        // PerShot replays a measurement pass over a copy of the tableau for
        // every shot.
        //
        // The two sample the SAME distribution. They consume the random stream
        // differently, so a given seed produces different individual bitstrings
        // under each; counts agree in distribution, not shot for shot. PerShot
        // is kept because it is the independent reference the faster path is
        // checked against, and because it is what a caller pinning specific
        // seeded bitstrings depends on.
        //
        // Auto is the default and picks per circuit: the slab wherever it
        // applies, the per-shot route otherwise. It exists so an unset option
        // is distinguishable from a chosen one. Circuits with mid-circuit
        // measurement, feedforward or reset take the general path regardless of
        // what is selected, because the subspace shape describes a terminal
        // measurement of a FIXED state: once a measurement collapses the state
        // mid-circuit, each trajectory diverges and there is no single subspace
        // left to read. Selecting Slab explicitly for such a circuit is
        // therefore a request that cannot be met, and it emits a note saying
        // the per-shot route was taken instead rather than substituting in
        // silence.
        enum class Sampling { Auto, Slab, PerShot };

        Sampling sampling = Sampling::Auto;

        // How the slab's elimination is reduced. See StabilizerState::Elimination:
        // plain is faster at ordinary sizes, the block route is the
        // asymptotically better one and is kept for tableaux large enough to
        // repay its table.
        StabilizerState::Elimination elimination =
            StabilizerState::Elimination::Plain;

        // The most OpenMP threads the run may use; 0 leaves OpenMP's own choice
        // (OMP_NUM_THREADS, else every core). A tableau's gates run on one
        // thread, so what it caps is the shot loops, a named
        // max_parallel_shots included. The caller's setting is restored when
        // the call returns. Negative values are refused.
        int max_parallel_threads = 0;
        // The threading costs an automatic shot team is sized from, in place
        // of measuring this machine's: set it from StatevectorSimulator::
        // measured_threading_costs (or by hand) to fix the decision. A set
        // value that is not coherent is refused before the first gate (see
        // ThreadingCosts in types.hpp).
        ThreadingCosts threading_costs;

        // The most memory a run may use, in MiB (2^20 bytes). 0, the default,
        // is automatic: the memory this machine reports available, or
        // FALLBACK_MEMORY_CAP_MB when it gives no coherent reading.
        // NO_MEMORY_CAP means no cap. A run holds three tableau-sized buffers
        // (the tableau it evolves, the one its Result holds, and a working copy
        // or the sampling slab), checked before anything is allocated; every
        // conversion an observer asks for is charged against it while the run
        // goes on. At ordinary widths it never binds: it is here so every
        // backend answers to the same option.
        uint64_t max_memory_mb = 0;
        // Whether a per-shot run keeps a snapshot of the stretch before its
        // first MEASURE, RESET or conditioned instruction; see PrefixReuse in
        // types.hpp. The snapshot is one of the three tableaux a run is
        // checked for, so Hardware and Manual both take it.
        PrefixReuse prefix_reuse = PrefixReuse::Hardware;

        // How many threads a run's shots run on: 0, the default, is automatic
        // (the run's work decides, as it does for a statevector gate kernel's
        // threads); 1 is serial; k >= 2 is at most k, never more than
        // max_parallel_threads allows. It covers every loop a
        // run walks shot by shot: trajectories (mid-circuit measurement,
        // feedforward, reset), where each shot thread holds its own tableau
        // beside the run's three and shot_memory says how those tableaux meet
        // max_memory_mb; PerShot sampling, where each shot thread holds one
        // working copy; and Slab sampling, where a shot thread holds only its
        // outcome vector and counts. A run called from inside a parallel
        // region, or with an observer attached that cannot be cloned (see
        // Observer::clone), runs its trajectories on one thread; the sampling
        // of a terminal circuit fires no observer and is not held to one. Seeded counts, the final state and a failed run's record are the
        // same whatever the team. Negative values are refused.
        int max_parallel_shots = 0;
        // Whether the automatic team that samples a terminal circuit's final
        // state is settled per circuit on the circuit's own runs (TeamSettling in
        // types.hpp). Auto, the default, and FirstCall time each candidate team
        // on the runs as they come and keep the fastest; Off keeps the modelled
        // team; Adaptive is Auto, with a settled circuit's team searched again
        // from time to time, for a process that shares its machine. Counts are the
        // same either way. Applies where max_parallel_shots is 0 and
        // threading_costs unset; a run whose shots each evolve a state of
        // their own takes the modelled team.
        TeamSettling team_settling = TeamSettling::Auto;
        // How the shot threads share the memory cap; see ShotMemory in
        // types.hpp.
        ShotMemory shot_memory = ShotMemory::Shrink;
        // How many of its working states must fit in one last-level cache
        // instance before an automatic team (max_parallel_shots = 0) puts a
        // run's shots across threads: 0 is SHOT_TEAM_MIN_CACHED_STATES; see
        // types.hpp. A smaller value moves the hand-over to wider registers,
        // a larger one to narrower. A named team (max_parallel_shots >= 2)
        // does not consult it, and counts are the same at any value.
        // A Slab sampling thread holds only an outcome vector and a register,
        // so only a value far above the default keeps that sampling serial.
        std::size_t shot_team_min_cached_states = 0;
        // How a run sampled shot by shot keeps its counts, and the Auto mode's
        // cutoff (0 = SHOT_COUNTING_DISTINCT_FRACTION, else in (0, 1]; other
        // values are refused); see ShotCounting in types.hpp. Counts are the
        // same in every mode.
        ShotCounting shot_counting = ShotCounting::Auto;
        double shot_counting_distinct_fraction = 0.0;
    };

    Options options;

    CliffordSimulator() = default;
    explicit CliffordSimulator(const Options& opts) : options(opts) {}

    static bool is_clifford(const QuantumCircuit& circuit);

    struct Result {
        StabilizerState final_state;
        std::unordered_map<std::string, int> counts;
        double simulation_time_seconds = 0.0;

        // Whatever the run's labelled observers collected. Empty unless the
        // RunPlan attached observers carrying labels.
        ObservationBundle observations;

        // What the run was given and what it decided (ExecutionReport in
        // types.hpp): the thread limit and, for a run sampled shot by shot, its
        // shot team. A tableau's gates run on one thread, so team_rule is None
        // and kernel_teams empty. Filled on every run.
        ExecutionReport execution;

        Result(int n) : final_state(n) {}
        Result(Result&&) = default;
        Result& operator=(Result&&) = default;
    };

    // plan = the harness: where the run starts and what is watched while it
    // runs. An empty plan starts at |0...0> and watches nothing.
    //
    // A plan carrying observers, or a supplied initial state, runs the gate
    // pass on the row-major tableau rather than the bit-sliced one. The
    // bit-sliced layout is faster but is not a StabilizerState, so there is
    // nothing for an observer to read at an anchor. Sampling is unaffected: the
    // outcome slab still runs, so only the gate pass gives up its speed.
    Result run(const QuantumCircuit& circuit, int shots = 1024,
               uint64_t seed = 0, const RunPlan& plan = {});
};

} // namespace lindblad
