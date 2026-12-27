# Simulators API Deep Dive

The Simulators API provides four distinct quantum state backends, each optimized for different circuit classes and simulation goals. All simulators follow a common interface (`Result run(circuit, ...)`) and dispatch gate operations via the `Instruction` enum defined in the Circuit API.

A `run()` that fails throws; it never returns a failed `Result`. What the run had computed is kept in a failed-run record and, by default, saved to a folder the exception names. [Failures](failures.md) covers the exception types, every failure a run can meet, and the record.

## Architectural Overview

### Instruction Dispatch Pattern

All simulators implement instruction execution through a common switch/case pattern:

```cpp
void StatevectorSimulator::apply_instruction(Statevector& sv, const Instruction& inst) {
    switch (inst.type) {
        case GT::X:    gates::apply_x(sv, inst.qubits[0]); break;
        case GT::CX:   gates::apply_cx(sv, inst.qubits[0], inst.qubits[1]); break;
        case GT::RX:   gates::apply_rx(sv, inst.qubits[0], inst.params[0]); break;
        // ... 40+ gate types ...
    }
}
```

**Benefits**:
- Centralized gate application logic (reuses `gates::` namespace functions)
- Consistent handling of parameterized gates
- Stateless (no mutable simulator state during simulation)
- Easy to extend with new gate types

### Execution Flow

1. **Circuit validation**: Verify qubit indices, parameter counts
2. **State initialization**: Allocate and initialize state representation (SV, DM, tableau, or MPS)
3. **Instruction iteration**: Loop over `circuit.instructions` in order
4. **Gate dispatch**: Call appropriate `gates::apply_*` or `apply_gate` function
5. **Measurement handling**: see Execution Semantics below
6. **Result collection**: Extract final state and sampled bitstrings (if shots > 0)

### Checks Before the First Gate

Every backend's `run()` refuses, before any state is touched, everything the
circuit, the options and the run plan decide on their own. Each refusal throws
`lindblad::InvalidArgument` (a `std::invalid_argument`), or
`lindblad::OutOfRange` (a `std::out_of_range`) for an index, with a message that
opens with the entry point that refused and, when one instruction is at fault,
names it. Nothing has been computed yet, so nothing is lost and no failed-run
record is left.

- A circuit with no qubits, at every shot count including 0
  (`MPSSimulator::run: the circuit must have at least 1 qubit (got 0)`). A
  register of none has one state and one outcome, so there is nothing to
  simulate. A zero-qubit `MPSState` is still a valid object, the scalar one;
  only running a circuit over no qubits is refused.
- A register over the qubit limit (`qubit_limit`, see
  [QubitLimit](failures.md#qubitlimit)).
- An option out of range, and fixed buffers that exceed the memory cap (see
  [The memory cap](failures.md#the-memory-cap)).
- A qubit, classical-bit or condition-bit index out of range, as an
  `OutOfRange` naming the instruction, checked over the whole circuit before
  anything else. This closes the ingress paths that bypass the per-gate circuit
  builders (`compose` index remapping, `control`, the QASM parsers, transpiler
  passes, direct edits of `instructions`), so no out-of-range index reaches a
  kernel.
- One pass over the instructions: an unbound parameter, a gate naming the wrong
  number of qubits for its type (a `MEASURE` or `RESET` acts on exactly one) or
  a qubit twice, fewer parameters than its
  type reads, a parameter that is NaN or infinite, a `UNITARY` matrix of the
  wrong size, a `PERMUTATION` map that is not a bijection, and a gate the
  backend cannot apply (on MPS a dense fallback over the chain's limit, on
  Clifford a gate with no tableau form).
- The physical checks below, under their own policy.
- Where a run's shots go across threads, a shot team that cannot be had:
  `ShotMemory::Exact` with no team named, with more threads than the call may
  start, or for a team of two or more from inside a parallel region, and a named
  team whose states do not fit `max_memory_mb` under `Exact` or `FixedShare`.
  The MPS simulator can make only part of the memory check this early (see
  `shot_memory` under [MPSSimulator](#mpssimulator)).
- The run plan: anchors, labels, observers and the starting state, an MPS chain
  supplied with no norm included (see
  [Observation and the run harness](observation.md)).

Beneath these, the low-level apply-primitives (`gates::apply_*`,
`DensityMatrix::apply_gate` / `apply_kraus`, the `StabilizerState` gates, the MPS
gates, and the qudit apply-primitives) each validate independently: index bounds
throw `std::out_of_range`, and operand-structure violations (non-distinct qubits,
wrong matrix / Kraus / permutation size) throw `std::invalid_argument`. Direct
primitive callers therefore get the same guarantees as circuit callers.

### Physical Validity

A second pre-flight, `QuantumCircuit::validate_physical()`, checks that every
instruction carrying a caller-supplied matrix is unitary, under that
instruction's own policy. It runs beside the operand pre-flight and before gate
fusion, so a matrix is judged while it is still the caller's rather than after
it has been multiplied into a block. Because it has already judged every matrix,
execution applies instructions under `Validation::Ignore`: the per-shot
trajectory and the terminal-measurement pass would otherwise re-measure the same
unchanged matrix once per shot.

Kraus and superoperator entry points check trace preservation on the same terms.
Policies, tolerances, the warning channel, and what the library exempts as its
own arithmetic are documented in [validation.md](validation.md).

### Execution Semantics (frozen in R.1.12)

The statevector, density-matrix, and MPS simulators pick one of three
strategies:

- **Terminal-only measurements** (no classical conditioning, no RESET that can change the state, and nothing acts on a qubit after it is measured, the `measure_all` pattern): ONE forward pass with MEASURE skipped, then outcomes are sampled from the final state. Counts keys follow the qubit-to-clbit map of the measure instructions (`n_clbits` wide, clbit 0 rightmost); partial measurements key only the measured qubits. This replaces the per-shot re-execution used before R.1.12, which cost `shots` full evolutions for the most common circuit shape.
- **Mid-circuit measurement, feedforward, or a RESET that can change the state** with `shots > 0`: per-shot trajectories. Each shot starts from the initial state; each MEASURE and RESET collapse is drawn independently, conditions are evaluated against the per-shot classical register.
- **shots == 0**: a single seeded trajectory. Classical conditions are honoured and MEASURE outcomes are recorded along the way; `final_state` is one reproducible trajectory. (`eval_expectation` instead THROWS for measure/conditional circuits: the exact expectation of one random trajectory is undefined; estimate from counts with `shots > 0`.)

The MPS simulator collapses a qubit at the chain's orthogonality centre, where
the outcome's marginal is a read of one site and dividing that site by the
marginal's square root restores unit norm (see [Canonical Form](#canonical-form));
sampled MPS bitstrings use the project key convention (qubit 0 rightmost) at
every register width.

**RESET.** A RESET collapses its qubit, so one forward pass would collapse it
once for every shot. On the statevector, MPS and Clifford backends a RESET that
can change the state therefore sends a run shot by shot, like a mid-circuit
measurement. A RESET on a qubit known to be $|0\rangle$ cannot: the qubit is
known $|0\rangle$ when the initial state puts it there (every qubit under the
default state, those whose bit is 0 under a basis state, none under a supplied
state) and nothing has acted on it since, or when an unconditioned RESET has
just put it there. A conditioned RESET leaves a qubit known $|0\rangle$ only if
it already was. Such a RESET leaves the one-pass path open, so `reset q;` at
the top of a QASM file costs nothing. The density-matrix backend applies RESET
as a channel, which one pass describes exactly, and never samples shot by shot
on its account.

**A circuit with no MEASURE** is sampled on the whole register at `shots > 0`,
qubit $q$ at key position $q$ (qubit 0 rightmost), `n_qubits` wide, on every
backend. A circuit that runs shot by shot with no MEASURE (a RESET-only
circuit) draws one such sample from each shot's final state.

**The shared start of a per-shot run.** Everything before a circuit's first
MEASURE, RESET or conditioned instruction (on the density-matrix backend, first
MEASURE or conditioned instruction, since RESET and noise are channels there) is
the same in every shot and draws nothing. An unobserved run of more than one
shot computes it once and starts every shot from a copy, so the counts for a
seed are exactly those of a run that repeats it. `Options::prefix_reuse`
decides. On the statevector and density-matrix backends `PrefixReuse::Hardware`,
the default, takes the copy when the operating system reports at least twice its
size available and the run with it fits `max_memory_mb`, and `Manual` when it
fits `max_memory_mb`. On the MPS and Clifford backends both take it, since a
chain or a tableau is small beside the gates it saves. `Off` never does. An
observed run repeats the prefix in every shot, so each anchor fires once per
shot with that shot's index. On the MPS backend the profile figures count what
was performed: the shared start's splits once, each trajectory's own per shot.

**Shots across threads.** The statevector, density-matrix, Clifford and MPS
simulators run the shots of a run sampled shot by shot across a team of
threads. On the density-matrix backend that covers both of its shot loops: the
trajectories of a circuit with mid-circuit measurement or feedforward, and the
sampling of terminal measurements from the final matrix's diagonal. On the
Clifford backend it covers its three: the trajectories, `Slab` sampling and
`PerShot` sampling. On the MPS backend it covers its two: the trajectories and
the sequential sampling of terminal measurements from the final chain. The
shots are cut into at most
`SHOT_CHUNK_TARGET` (512, in `lindblad/types.hpp`) chunks of consecutive shots,
a cut that depends on the shot count alone. Each chunk draws from its own
`ShotRng` (xoshiro256**, in `lindblad/shot_rng.hpp`), started from the run's
seed and the chunk's index, and one thread always runs a whole chunk. A seeded
run therefore gives the same counts and, when it fails, the same record on any
number of threads, including one: every sum the run draws against is folded in a
fixed order, whatever the team. `final_state` is the same to rounding: the
statevector simulator's can differ in its last bits, because its
[fusion plan](#gate-fusion-r117) is priced for the threads each shot has, and is
the same bits when the plan is fixed (`fusion_costs` set, or fusion off). The
other simulators have no fusion plan, and theirs is the same bits. The record of a
failed run names the lowest-numbered failing shot, and its counts hold exactly
the shots before it, as a run on one thread would. A seed reproduces a run's
counts within one release of the library, not across releases.

A named team is never more than the threads the call may start:
`Options::max_parallel_threads`, else OpenMP's own limit. `ShotMemory::Exact`
above that limit is refused with `InvalidArgument`.

The team comes from `Options::max_parallel_shots` (0, automatic, by default),
`Options::shot_team_min_cached_states` and `Options::shot_memory`, each extra
thread holding a state of its own (a thread sampling terminal measurements
holds only its counts); while it runs, each thread runs its gates alone, or on a
kernel team of its own when the run is [split](#split-shot-loops). The
MPS simulator has no `shot_team_min_cached_states`: that margin weighs a shot
team against running every gate across threads, or against shots that stream
their state from memory, and an MPS shot is compute-bound with no threaded
kernels to trade it against, so its automatic team follows the work alone.

An automatic team (`max_parallel_shots = 0`) is the one that takes the least
time on the machine, from what the machine measures: the cost of starting a team
of each size, the gain of a team of each size (for shots that evolve a state each, what independent
threads gain; for terminal sampling, what a streaming pass gains, which stops
growing where memory does), the whole chunks a
team cannot divide evenly, and the cost of merging the chunks' counts in order,
which a run on one thread does not pay. The modelled team of terminal sampling
is at most the physical cores of one L3 cache instance, since its threads share
tables and one map of counts; the circuit's own runs then
[settle](#the-sampling-team) it. The first automatic run of a process
takes a few milliseconds to measure them. A run too small to fill two threads'
grains stays on one thread without measuring anything; a run whose caller set
`min_amplitudes_per_thread` takes the grain rule alone; and where the machine's
costs hold no figure, the grain rule decides. `Options::threading_costs`, when
set, replaces the measurement on every simulator (the merge is then priced as
free).

After a shot team ends, the OpenMP runtime keeps its idle threads spinning for a
while (libomp for 200 ms by default). A single-threaded stretch that follows
within that time, such as the next MPS run's evolution in a loop of short runs,
runs slower for it: on a 24-thread machine two short MPS terminal-sampling rows
took 26% to 28% longer back to back with the idle threads spinning than with
them asleep. `OMP_WAIT_POLICY=passive` (the standard
variable; libomp's `KMP_BLOCKTIME=0` is the same here) makes idle threads sleep
instead, at the price of a wake-up on each new region. It changes timing only,
never results. A run called from inside a parallel region
runs its shots on one thread, and so does a run with an observer attached that
does not split (a `CallbackObserver`, a `StateObserver`, or one you wrote
without a `clone()` of its own class); the other observers fire into a clone per chunk and are
folded back in shot order, so a watched run gives the same results on every
team (see [Observation](observation.md#observers-on-a-shot-team)). Sampling
terminal measurements fires no observer, since the observers fire once on the
single gate pass before it, so an observer does not hold that loop to one
thread.

Every sample and every collapse, on every backend, draws from the state's own
normalised distribution: each outcome's weight divided by the total. A state
short of unit norm (a truncated MPS chain, or a state a caller set under
`Validation::Ignore`) is therefore sampled as the state it holds, and an outcome
of probability zero is never drawn. A state with no norm, zero or non-finite, is
refused with `lindblad::RuntimeFailure` (a `std::runtime_error`) before anything
is drawn, on the threshold each state class's `normalize()` refuses at. The run
throws, and keeps what it had computed (see [Failures](failures.md)).

A run's final state is checked the same way before it is returned: the
statevector, density-matrix and MPS simulators raise `RuntimeFailure` rather
than hand back a state that is zero or not finite. Only a matrix let through by
`Validation::Warn` or `Validation::Ignore`, or an MPS starting chain with no
norm, can produce one.

### The run harness

Every `run()` takes a trailing `const RunPlan&` that defaults to empty. It
carries the state the run starts from and the observers watching it while it
runs, neither of which belongs in a circuit: a circuit describes physics, and
watching a simulation or substituting its state is not physics. An empty plan
starts at the all-zero state and watches nothing, so a caller who passes no plan
is unaffected.

```cpp
StatevectorSimulator::Result   run(circuit, shots, seed, plan);
DensityMatrixSimulator::Result run(circuit, noise_model, shots, seed, plan);
CliffordSimulator::Result      run(circuit, shots, seed, plan);
MPSSimulator::Result           run(circuit, max_bond_dim, shots, seed, plan);
```

Each `Result` carries an `observations` bundle holding whatever the run's
labelled observers collected, empty unless observers with labels were attached.

Two backends change execution strategy while a plan is watching, and both do so
to keep anchors meaning what they said:

- The statevector simulator suppresses gate fusion, since fusion rewrites
  instructions into blocks and renumbers the positions anchors name.
  `RunPlan::Options::Fusion::Keep` asks for fusion anyway, and anchors then bind
  to the fused circuit.
- The Clifford simulator runs its gate pass on the row-major tableau rather than
  the bit-sliced one, which is not a state an observer can be handed. Slab
  sampling is unaffected, so only the gate pass gives up its speed.

On strategies where one evolution serves every shot, observers fire once,
because that evolution describes all of them. On per-shot trajectory paths they
fire once per shot.

See [Observation and the run harness](observation.md) for anchors, the observer
catalogue, the conversion and cost policy, and the initial state.

## StatevectorSimulator

Exact simulation of pure quantum states using the aligned Statevector representation.

### State Representation

See [Statevector API](statevector.md) for full details. State stored as:
- Dual aligned arrays: `real_parts` and `imag_parts` (64-byte alignment for AVX-512)
- Structure-of-Arrays (SoA) layout enabling SIMD vectorization
- Complexity: $O(2^n)$ space for $n$ qubits

### Options

```cpp
struct Options {
    int max_parallel_threads = 0;  // 0 = auto (all cores)
    std::size_t min_amplitudes_per_thread = 0;  // 0 = automatic
    uint64_t max_memory_mb = 0;    // MiB; 0 = automatic
    QubitLimit qubit_limit = QubitLimit::Enforce;  // 30 qubits; Lift: 59
    PrefixReuse prefix_reuse = PrefixReuse::Hardware;
    int max_parallel_shots = 0;    // shot threads; 0 = automatic, 1 = serial
    ShotMemory shot_memory = ShotMemory::Shrink;
    std::size_t shot_team_min_cached_states = 0;  // 0 = default (8)
    ShotCounting shot_counting = ShotCounting::Auto;
    double shot_counting_distinct_fraction = 0;  // 0 = default (0.5)
    int precision = 64;            // 32 or 64 bit (not yet used)
    bool zero_threshold = true;
    double threshold = 1e-10;      // Unused; for API compatibility
    bool fusion_enable = true;     // master switch for gate fusion
    int fusion_threshold = 0;      // min qubits to engage fusion; 0 = auto
    int fusion_max_qubit = 5;      // max fused-block width, 2..6
    FusionCosts fusion_costs;      // unset = measured on this machine
    FusionCalibration fusion_calibration = FusionCalibration::Hybrid;
    ThreadingCosts threading_costs;   // unset = measured on this machine
    ThreadPlacement thread_placement = ThreadPlacement::Auto;
    TeamSettling team_settling = TeamSettling::Auto;
    bool record_phase_times = false;  // fill Result::phase_times
};
```

- **max_parallel_threads**: the most OpenMP threads any parallel region of
  `run()`, `simulate_circuit()` or `eval_expectation()` may use. 0 leaves
  OpenMP's own choice in force (`OMP_NUM_THREADS`, else every core). The cap
  holds for the length of the call and the caller's own setting is back when
  it returns, so parallel code around the call, and other threads running
  simulators side by side, keep theirs. `apply_instruction`, a one-gate
  primitive, runs under the caller's setting. A negative value is refused
  with `std::invalid_argument` before anything runs
- **min_amplitudes_per_thread**: how many threads each gate kernel and each
  other pass over the state starts. 0, the default, is automatic: the first
  time a state of a given size is met, a sweep of mixed passes (three
  one-qubit gates, a diagonal gate and a dense block of three qubits, with the
  targets changing from call to call as a circuit's do) is timed on a scratch
  state of that size at each team size the machine's topology suggests (1, 2,
  4, the cores and threads of one L3 instance, every physical core, every
  thread), each over stretches of at least 2 ms: shorter stretches let a team
  spread over both L3 domains rank first by noise at about 18 qubits, where
  circuits run on it two to three times slower than on one domain. A stretch
  covers the targets a whole number of times, since a gate on a high qubit
  costs a team spread over two L3 domains several times what one on a low qubit
  does; a state larger than the L3 caches together is timed one sweep at a
  time. The two fastest teams are then timed again against each other in five
  alternating rounds, and the one with the fastest stretch is kept for the rest
  of the process. Every pass of a run on a state of that size takes it: gates,
  diagonal gates, dense blocks of any width, the flat passes (a fill, a sum, a
  collapse, the sampler's block sums), the run's passes over smaller arrays,
  and the passes the fusion costs are timed on, so the fusion plan is priced
  on the team that runs it. `team_settling` can then replace it, per circuit,
  with a team timed on the circuit's own passes (see
  [Team Settling](#team-settling)). One team serves all passes
  because a circuit's passes follow one another on the same state: a pass on a
  team of another size, or spread over other L3 domains, finds the amplitudes
  in caches its threads do not share and has to move them first. A dense block
  on every thread between gates on the cores of one L3 instance runs four to
  five times slower than both on one team at 16 to 20 qubits, a cost no pass
  timed on its own can see. Timing sees what a model cannot: how far
  amplitudes move between cores at that state size, on the placement this
  process got, under the wait policy it runs with. A state larger than twice
  the L3 caches together is timed on a window of that size and every larger
  state shares its answer. The scratch state is charged to the run's memory
  cap beside the run's own buffers; where it does not fit, the pass takes the
  grain rule and the size is timed on a later call that has the room. The
  first run at each new size therefore costs about a tenth of a second up to
  a few tenths, once per process; Result::execution says
  what every pass chose. A value k >= 1 selects the grain rule instead: a
  one-qubit gate on an n-qubit state uses min(threads available, 2^n / k)
  threads and runs serially when that is one, and other passes count their
  amplitudes by their work relative to that gate (a fill, a sum, a collapse or
  the sampler's block sums at half, a permutation at twice, a dense k-qubit
  unitary at 2^(k-1) times); 1 threads every gate of two or more amplitudes.
  Where the automatic team has no figure for a pass (no kernel to time at that
  size, a figure missing from costs given in `threading_costs`), that pass takes
  the grain rule with `DEFAULT_MIN_AMPLITUDES_PER_THREAD` (2048, in
  `lindblad/types.hpp`). `Statevector::probabilities()` always runs on one
  thread. The setting holds for the length of `run()`, `simulate_circuit()` and
  `eval_expectation()`; the gate functions called directly use the grain rule
  with the default. The thread count both rules start from is the one
  `max_parallel_threads` allows
- **max_memory_mb**: the most memory a run may use, in MiB (2^20 bytes). 0,
  the default, is automatic: the memory the machine reports available, else
  4096 MiB; `NO_MEMORY_CAP` means no cap (see
  [The memory cap](failures.md#the-memory-cap)). A statevector run needs one
  state, the working buffer handed over as `Result::final_state` when the run
  ends ($16 \cdot 2^n$ bytes), plus the sampler's arrays when `shots > 0`
  (at most $12 \cdot 2^n$ bytes and 1 MiB of draws, and far less when there
  are fewer shots than amplitudes); the prefix snapshot a run sampled shot by
  shot may take is taken only when it fits beside the state. A run that needs
  more than the cap is refused with `InvalidArgument` before anything is allocated, naming what it
  needs, the cap and where the cap came from. The copies and conversions its
  observers take are checked against the same cap while the run goes on.
  Fixed-size bookkeeping is not counted
- **qubit_limit**: the widest register a run accepts: 30 qubits under
  `QubitLimit::Enforce` (the default), 59 under `QubitLimit::Lift`. A wider
  register is refused before anything is sized from it, and lifting never skips
  the memory check (see [QubitLimit](failures.md#qubitlimit))
- **prefix_reuse**: whether a per-shot run keeps a snapshot of the stretch
  before its first MEASURE, RESET or conditioned instruction and starts every
  shot from it rather than rerunning that stretch (`Hardware` by default, or
  `Manual`, or `Off`; see [Execution Semantics](#execution-semantics-frozen-in-r112)).
  The snapshot is released before the result's copy is made, so for this
  simulator it never raises the two-state peak
- **max_parallel_shots**: how many threads a run sampled shot by shot runs its
  shots on (see [Execution Semantics](#execution-semantics-frozen-in-r112)).
  `0`, the default, is automatic: the shots go across threads only when at
  least `SHOT_TEAM_MIN_CACHED_STATES` (8, in `lindblad/types.hpp`) states fit
  one last-level-cache instance, which is 18 qubits on a 32 MiB cache. Above
  that, each thread would stream its own state from memory, and the run takes
  its shots one after another with every gate threaded, or a few at a time, each
  on a kernel team ([split shot loops](#split-shot-loops)). The team then grows with the run's work, as
  a gate kernel's does. `1` is serial,
  with every gate threaded as usual; `k >= 2` is at most `k` threads, never more
  than the run has chunks nor than `max_parallel_threads` allows. The counts do
  not depend on it. A negative value is refused with `InvalidArgument`
- **shot_team_min_cached_states**: how many states must fit one last-level-cache
  instance before an automatic team (`max_parallel_shots = 0`) puts the shots
  across threads. `0`, the default, is `SHOT_TEAM_MIN_CACHED_STATES` (8). A
  smaller value moves the hand-over to wider registers (each halving admits one
  more qubit), a larger one to narrower ones. A named team
  (`max_parallel_shots >= 2`) does not consult it, and a value so large that no
  state fits keeps every automatic run from putting one shot on each thread
  (it may still split; `max_parallel_shots = 1` is what keeps shots serial). An automatic team is also cut to
  the states that fit the machine's caches together: in each last-level-cache
  instance, 75 percent of `hw::llc_bytes()` in states, and no more than the
  instance has processors for, summed over the instances. Past that the threads
  stream their states from memory and run slower than fewer. The cut assumes the
  operating system spreads the threads over the caches; threads pinned into
  one cache instance keep all their states in it. A named team is never cut. The counts do not depend on it
- **shot_memory**: how the shot threads' states meet `max_memory_mb`, each
  thread holding one state ($16 \cdot 2^n$ bytes) beside the run's own and the
  prefix snapshot. `ShotMemory::Shrink`, the default, runs as many threads as
  fit and never refuses a run that fits on one thread. `SerialIfShort` runs the
  whole team asked for or one thread. `Exact` runs exactly
  `max_parallel_shots` threads, which must then be set, and refuses the run with
  `InvalidArgument` before the first gate when their states do not fit.
  `FixedShare` splits what the cap leaves into one share per thread and refuses
  a named team whose share cannot hold a state; an automatic team takes only as
  many shares as hold one. Declared in `lindblad/types.hpp`
- **shot_counting**, **shot_counting_distinct_fraction**: how a run sampled
  shot by shot keeps its counts. The counts are the same in every mode; only
  the speed differs. Each chunk of shots is counted on its own thread and the
  chunks are merged in order on one, so on a team that merge is serial work. A
  register of up to 64 clbits can be counted under a 64-bit integer, which is
  cheap when outcomes repeat, but whose bitstring is then built when the run
  returns, on one thread, once per distinct outcome; a bitstring key costs a
  string per shot, built on the shot's own thread, and the merge builds none.
  `ShotCounting::Auto`, the default, chooses per chunk on each thread: when
  more than `shot_counting_distinct_fraction` of a chunk's shots were distinct
  outcomes, its counts go under bitstrings at once and the next chunk is
  counted under bitstrings, otherwise under integers. `Packed` counts under
  integers throughout, `PackedPerChunk` under integers within a chunk with
  each thread building its chunk's bitstrings as the chunk ends, and `Strings`
  under a bitstring for every shot. A register wider than 64 clbits is counted
  under bitstrings in every mode. `shot_counting_distinct_fraction = 0` selects
  the default, 0.5; any other value must lie in (0, 1], else the run is refused
  with `InvalidArgument` before the first gate. At 1, `Auto` counts as `Packed`.
  `Auto` is within 5% of the fastest of the four modes on most runs: measured on
  a 24-thread machine over statevector, density-matrix and Clifford runs with 16
  to 10^6 distinct outcomes, it was on 54 of 56 run and team pairs. On a team a
  chunk is judged by its own distinct outcomes, which overstates how distinct the
  whole run is, so a short run that repeats a few thousand outcomes can be
  counted under bitstrings when integers are faster (10^5 shots with 2413
  distinct outcomes on 24 threads took 11.8 ms under `Auto` and 9.2 ms under
  `Packed`); set `Packed` for such a run. Declared in `lindblad/types.hpp`
- **precision**: Reserved for future 32-bit float variants
- **zero_threshold**, **threshold**: Legacy fields; may be removed in future versions
- **fusion_enable**: Master switch for the gate-fusion pre-pass (see Gate Fusion below); `false` runs every circuit unfused
- **fusion_threshold**: Minimum circuit qubit count at which fusion engages. `0` (the default) lets cost decide at every size: a block forms only where the passes it saves, over every run of the plan, cost more than composing it (see [Gate Fusion](#gate-fusion-r117)). A positive value engages fusion from that width up and chooses the plan by the passes' costs alone, composing not weighed, as the caller asked for fusion at that size; below the width the circuit runs unfused. `run()` rejects negative values.
- **fusion_max_qubit**: Maximum width of a fused block in qubits, valid range 2 to 6. Follows the Qiskit Aer option name; Aer's default width (5) is also the default here.
- **fusion_costs**: What the fusion pre-pass weighs when it chooses blocks (see [Gate Fusion](#gate-fusion-r117)): the cost of a pass of a dense block on $k$ qubits (`dense[k - 1]`), of a diagonal block of any width (`diagonal`), and of one CZ, CP or CCZ whose qubits are at 3 or above (`controlled_phase`), each in units of one single-qubit gate's pass over the state. Left unset (every entry zero, the default), they are measured on this machine the first time a run fuses. Set, nothing is measured: the values are used as given, so they can come from an earlier measurement or from your own knowledge of the machine, and they fix the fusion plan, so a seeded run gives the same bits on every run. A set value must have every entry the run uses (`dense[0]` to `dense[fusion_max_qubit - 1]`, `diagonal`, `controlled_phase`) finite and positive, else `run()` throws `lindblad::InvalidArgument`.
- **fusion_calibration**: How unset `fusion_costs` are measured: `Hybrid` (the default), `OneThread` or `RunThreads`. `Hybrid` and `OneThread` take under half a second, once per process; `RunThreads` takes a few seconds the first time. See [Gate Fusion](#gate-fusion-r117) for what each measures and how they differ.
- **threading_costs**: what a parallel region and a pass over a state cost on this machine, at a handful of team sizes (`ThreadingCosts`, see [Threading Costs](#threading-costs)). Default constructed, none are given and the automatic team times the passes itself (see `min_amplitudes_per_thread`). Set, `run()`, `simulate_circuit()` and `eval_expectation()` check the whole set at their start (the team sizes ascending from 1, one finite positive entry per team size in every vector, `shared`, `memory_bound` and `cold_region_seconds` either whole or empty) and throw `lindblad::InvalidArgument` naming what is wrong; the automatic team is then decided from this set alone, the team that minimises a region's cost plus the pass's time at that size, and nothing is timed. With `min_amplitudes_per_thread` above 0 no decision reads the costs. `measured_threading_costs` returns a set measured on this machine.
- **thread_placement**: whether the automatic team also chooses where its threads run (`ThreadPlacement` in `lindblad/types.hpp`). `Auto`, the default, times each state size's sweep with its team packed into the fewest L3 domains and spread evenly over them, keeps the faster together with the team size, and binds the team's threads to their domains while the pass runs; see [Thread Placement](#thread-placement). `None` leaves every thread where the operating system puts it.
- **team_settling**: whether the automatic team is settled per circuit on the circuit's own passes (`TeamSettling` in `lindblad/types.hpp`; see [Team Settling](#team-settling)). `Auto`, the default and the fastest, settles a circuit once the time spent running circuits of its structure in the process repays the settling; seeded results can differ in the last bits between the runs before and after it. `FirstCall` settles at the first run of each structure, so every run of it repeats the same bits, and pays the settling up front. `Off` keeps the state size's team from the sweep. `Adaptive` settles as `Auto` does and weighs a settled circuit again from time to time, for a process that shares its machine. It applies where the team is automatic (`min_amplitudes_per_thread` 0, `threading_costs` unset); `Result::execution.team_settling` says what each run did.
- **record_phase_times**: whether `run()` reports where its wall-clock time
  went, in `Result::phase_times` (see [Phase Times](#phase-times)). `false`,
  the default, reads no clock for it

### Result Structure

```cpp
struct Result {
    Statevector final_state;                          // Full amplitude vector
    std::unordered_map<std::string, int> counts;      // Sampled bitstrings (if shots > 0)
    std::vector<double> expectation_values;           // Empty; use Estimator for expectations
    double simulation_time_seconds = 0.0;
    std::optional<PhaseTimes> phase_times;           // only when asked for
    ExecutionReport execution;                       // every run
    ObservationBundle observations;
};
```

**Fields**:
- **final_state**: Complete quantum state after circuit execution
- **counts**: Measurement outcome histogram; keys are bitstrings (e.g., "01"), values are occurrence counts
- **expectation_values**: Reserved for future use (currently not populated by simulator)
- **observations**: whatever the run's labelled observers collected, empty unless the `RunPlan` attached observers carrying labels. A run that fails flushes its observers into the failed-run record instead
- **simulation_time_seconds**: seconds from the end of option validation to
  the end of the run's evolution and sampling; it excludes the checks on the
  finished state and handing it over as `final_state`
- **phase_times**: where the run's time went, set only when
  `Options::record_phase_times` is `true` (see [Phase Times](#phase-times))
- **execution**: what the run was given and what it decided (see
  [Execution Report](#execution-report)); filled on every run

A run that fails throws rather than returning a `Result` (see [Failures](failures.md)), so a returned result is always an answer.

### Phase Times

With `Options::record_phase_times = true`, `Result::phase_times` holds a
`PhaseTimes` (declared in `lindblad/types.hpp`) splitting the run into five
phases, in seconds from `std::chrono::steady_clock`. The phases tile the run
from entry to the point its result is complete, with no gap and no overlap, so
`total()` is that whole span.

- **setup**: everything before the first instruction can run: validation,
  the checks before the first gate, the memory budget, a repaired copy of the
  circuit, the working state and its initial value, and RNG seeding
- **fusion**: the gate-fusion pre-pass, and exactly `0` when fusion does not
  engage (see [Gate Fusion](#gate-fusion-r117))
- **evolution**: applying the circuit to the state: the single forward pass,
  every shot's trajectory in a run sampled shot by shot (prefix snapshot,
  restores and collapses included), or the single seeded trajectory, together
  with the observation harness
- **sampling**: turning states into counts: the sampler's block sums, the
  draws, the bitstrings and the counts map. In a run sampled shot by shot on one
  thread, each shot's bitstring and count land here, which costs two clock
  reads per shot. When its shots run on several threads, the whole shot loop is
  charged to evolution and none of it here, since one clock cannot divide
  several threads' time
- **final_copy**: the checks on the finished state and handing it over as
  `final_state` (the working buffer is moved, not copied)

```cpp
#include "lindblad/simulators/statevector_sim.hpp"

using namespace lindblad;

StatevectorSimulator::Options opts;
opts.record_phase_times = true;
StatevectorSimulator sim(opts);

auto result = sim.run(circuit, /*shots=*/1024, /*seed=*/42);
const PhaseTimes& t = *result.phase_times;
// t.evolution / t.total() is the share spent applying gates
```

Left at `false`, a run reads no clock for this and `phase_times` is empty.

### Threading Costs

`ThreadingCosts` (declared in `lindblad/types.hpp`) holds what the machine charges for parallelism, measured on this machine or set by the caller. Every vector holds one entry per team size in `team_sizes`, which is ascending and starts at 1: the sizes 1, 2 and 4, the cores and the threads of one L3 instance, every physical core, and every thread the process may use, each only if it is at most the threads available. Where the topology cannot be detected, the machine counts as one domain of every thread available.

| Field | Meaning |
|---|---|
| `region_seconds` | one parallel region of that team, from the thread that starts it to its join, when it follows another within the wait policy's block time |
| `block_time_ms` | the wait policy's block time in milliseconds, unset when the runtime does not report it |
| `cold_region_seconds` | the same region after the team has slept; empty unless measured |
| `in_cache.streaming` | seconds per amplitude of a one-qubit pass over a state each of whose threads' share sits in its core's cache (about 128 KiB of amplitudes per thread) |
| `in_cache.diagonal` | the same for a controlled phase, which touches a quarter of the cache lines |
| `in_cache.dense[k - 1]` | the same for a dense block of k qubits, k = 1 to 6 |
| `shared.streaming`, `shared.diagonal`, `shared.dense[k - 1]` | the same passes with the targets changing from pass to pass, as a circuit's gates change them: each thread's share is re-mapped, so amplitudes move between cores, and between L3 instances once a team spans two |
| `memory_bound.streaming`, `memory_bound.diagonal` | the same two passes over a state larger than every L3 instance together |

Every pass figure has the region that started its team taken out (no more than half of the time measured), so a pass over A amplitudes at a team size costs the region's seconds plus A times the figure. A dense block's memory-bound pass is not rated separately: it is the longer of its dense pass and the memory-bound streaming pass, so `memory_bound.dense` stays empty. `shared` is empty when it was not measured, and a reader then falls back on `in_cache`. `memory_bound` is empty as a whole when it could not be measured, because no L3 size was detected, the operating system did not report room for the scratch state, or the memory cap of the run that asked left no room for it (the scratch state is twice the L3 caches' total size); there is then no memory-bound figure rather than a guessed one, and `memory_bound_note` says which. A later call with more room measures it.

```cpp
#include "lindblad/simulators/statevector_sim.hpp"
using namespace lindblad;

ThreadingCosts costs = StatevectorSimulator::measured_threading_costs();

StatevectorSimulator::Options opts;
opts.threading_costs = costs;   // fixes the costs of every later run
```

`static ThreadingCosts StatevectorSimulator::measured_threading_costs(bool measure_cold_regions = false, std::uint64_t max_memory_mb = 0)` returns the costs of the calling thread's current thread limit and processors, measuring them now unless this process already did. `max_memory_mb` is the cap the memory-bound scratch state must fit under, as in `Options::max_memory_mb`. The first call takes a few tenths of a second on a part with 12 cores and 24 threads (the region costs about 15 ms, the streaming and diagonal passes about 30 ms, the changing-target passes about 30 ms, the dense blocks about 150 ms, and the memory-bound passes about 60 ms, which includes allocating and touching the scratch state); fewer threads take less. A run does not measure them: they are for pinning, and for reading what the machine charges. A second call returns at once. The figures are the fastest of several alternating stretches, since interference only ever slows a stretch down.

`block_time_ms` is the wait policy's block time: how long an idle thread spins before it sleeps. LLVM's libomp reports it (200 ms by default, 0 under `OMP_WAIT_POLICY=passive`, the largest `int` when the threads never sleep); GNU's libgomp does not, and it is then unset. `region_seconds` is a region that follows another within that time. `cold_region_seconds` is a region after the team has slept, the median of seven samples, not the fastest, since a thread's wake-up varies from wake to wake and a run meets the typical cost. Every sample waits out the block time, so they are measured only when `measure_cold_regions` is `true`, which takes `team sizes x 7 x block time` (about 9 seconds at libomp's default), or when that wait is under a tenth of a second, as under a passive wait policy. They stay empty when the block time is unknown or infinite, since a measurement would have nothing to wait for. Under a passive wait policy a "warm" region is a cold one, and `block_time_ms` of 0 says so.

What a region costs depends on where the operating system places the threads. Without OpenMP binding a team of every thread can cost over ten times as much as with `OMP_PLACES=threads OMP_PROC_BIND=close`, and one process can read either, so a measurement taken at the largest team size varies from process to process. A team of every hardware thread shares a CPU with some other task in a third to a half of the repetitions on a lightly loaded desktop, and each shared CPU adds about 12 microseconds to the region, in steps; the figure is the fastest of several stretches taken together, so it does not show the steps. A team that spans two L3 instances also pays when a circuit's gate targets change (the `shared` figures), which depends on where its threads landed in the same way.

### Thread Placement

A team whose threads the operating system places on its own lands differently from one process to the next. A small team tends to be packed into one L3 domain and a large one split across them, and a pass over a state larger than one domain's L3 can run several times slower packed than spread, while one that fits a domain can run slower spread. On a part with two L3 domains of 32 MiB and 12 threads each, a 20-qubit statevector pass ran 2.2 times as long with six threads spread over both domains as with the six in one, and a 22-qubit one 5.4 times as long with twelve threads in one domain as spread; left to the operating system, the same twelve-thread run took between 127 and 312 ms from process to process.

With `thread_placement` at `Auto` the timing that chooses a state size's team (see `min_amplitudes_per_thread`) times every team size under two layouts, and the two fastest (team size, layout) pairs are timed again against each other as described there:

- **Packed**: the domains filled in order from the calling thread's first one, each up to the processors the calling thread may use in it, the team's thread numbers in contiguous blocks per domain.
- **Spread**: the threads divided as evenly over the domains as their processors allow, again in contiguous blocks.

Where the two coincide (a team of one, a team as large as every processor) one is timed. A team smaller than the processors of one domain is timed packed only: spread, it pays cross-domain traffic on every pass for no cache it can use, and on the same part it ran 2 to 6 times as long as packed on every circuit measured.

While the pass runs, each thread of its team is bound to one logical processor of its domain, by its place in the domain's block: one processor of each physical core first, then the cores' second hardware threads (`hw::core_processors`). The second hardware thread of the calling thread's own core comes last in its domain: between passes the calling thread does the run's serial work while the team's other threads wait by spinning, and a thread spinning on the same core slows it. On a quantum volume circuit of 14 qubits a team of eleven then ran in 0.69 ms, against 0.91 ms with that processor taken. It matters to a team with more threads than its domain has cores and fewer than it has processors, which is what a `max_parallel_threads` between the two can give; the sizes timed under no limit are not among them. Bound to the whole domain instead, two threads of a team can share a core while another core idles; on the part above, a twelve-thread team alternating gates and dense blocks then ran 1.6 to 2.8 times the sum of its parts, and binding one thread to each processor removed that. A thread beyond its domain's processors, and every thread when the cores cannot be read, is bound to the whole domain; `Result::execution.placement_per_core` says which happened. A thread compares its processor with the one it was last bound to and asks the operating system only when they differ, so consecutive passes placed alike cost no system call, in one run or across runs.

What a placed call leaves behind when it returns:

- The calling thread is back on the mask it had when the call began, so a thread started afterwards, which inherits that mask, is not confined to one processor.
- OpenMP's worker threads stay bound where the call put them, so the next run that wants them there binds nothing. Binding and restoring them on every run made a 14-qubit QFT on twelve threads take 0.221 ms against 0.189 ms, and an 18-qubit one 1.20 ms against 1.07. No two workers are left bound to the same processor: one that a later layout needs for another thread is released first. Workers that a small team leaves over are bound to the domains it does not use, one to a processor, or, where they outnumber those processors, each to a whole domain that they share.
- A region of the library that is not placed (a shot team, a run with `thread_placement` at `None`, the other simulators, an estimator batch, a qudit gate) releases the workers it uses to the calling thread's mask.
- A parallel region of your own is outside the library's reach: its workers run on the processors the last placed call left them on. Set `thread_placement` to `None` where that matters, or bind OpenMP's threads yourself (`OMP_PROC_BIND`), which placement leaves alone.
- A change of the calling thread's own mask takes effect at the next call, whether that call is placed or not: a worker the library released to the old mask is given the new one. A worker whose mask you set yourself after its release keeps it until a placed call binds it. To notice a change, a call without placement reads the calling thread's mask, only when it starts a team and only in a process where a placed call has bound workers before. A run, an expectation value and a batch read it once. Any other operation called on its own (a gate function, `Statevector::normalize` or `sample_counts`, a `DensityMatrix` method that changes the state) reads it for each of its passes that starts a team. A worker that something else moved between calls is bound again when it is found off the processor, or outside the domain, it was bound to.

A bound thread cannot leave a processor that another program is using. The operating system then alternates the two, a few milliseconds each, and the whole team waits for that thread at the end of every region: on the part above, one busy process on one of its cores took a 14-qubit QFT from 0.14 to 3.0 ms a run, against 0.15 ms unbound. A placed run therefore watches for it and gives way:

- About every 10 ms each bound thread reads how long it has waited for its processor. It counts as blocked when it has waited for a quarter of 50 ms or more, while in its team; a single short interruption does not count.
- A blocked team that fits one domain moves to the next domain, when the domains are alike (as many processors and cores, as large an L3), since it was timed on such a domain.
- When it cannot move, or is blocked again after moving, its threads are unbound and run where the operating system puts them, with the same teams as before.
- After a second it goes back to the domain it started on, and after twice as long each time it is blocked there again soon, up to 64 seconds. A move between domains rated equally fast (below) is for good.
- A thread that has just joined its team or changed processor is not judged for 50 ms, in which the operating system can move other threads away.

A team on every processor the call may use stays bound: it shares with whatever else runs, and would find no processor free unbound either. The same holds for a [split shot loop](#split-shot-loops) that uses them all.

Giving way can happen in the middle of a run and changes no result. `Result::execution` counts it (`placement_moves`, `placement_releases`) and reports `GaveWay` for a run that was unbound for any part of its length. What a calling thread has learnt holds for its later runs. Each calling thread starts on the domain whose processors the operating system rates fastest (`hw::processor_ratings`), since the chiplets of one part can differ: on the part above the second ran the same circuits 5 to 8 percent slower. Where the ratings are equal or not published it starts on the domain it is running in, and where the domains are not alike otherwise, on the first. Several processes therefore start on the same domain and then separate; more processes than domains run unbound most of the time. A team first timed while the machine is busy can be a poor choice for that size afterwards; see `Adaptive` under [Team Settling](#team-settling).

Placement applies only where all of these hold, and `Result::execution.placement` says which did not:

- the operating system lets a thread be bound (Linux; elsewhere the status is `Unavailable`), and the L3 domains could be read (`hw::llc_domains`), and the kernel reports how long a thread waits for a processor (`/proc/thread-self/schedstat`);
- the calling thread may run on two or more L3 domains (`OneDomain` otherwise: a process confined to one domain, by `taskset` or a cpuset, has nothing to choose);
- the caller has not bound OpenMP's threads itself with `OMP_PLACES` or `OMP_PROC_BIND` (`CallerBinding`: that binding is kept as it is);
- the call is not itself made from a thread of a parallel region (`InsideParallelRegion`);
- `min_amplitudes_per_thread` is 0 (`GrainRule` otherwise) and `threading_costs` is unset (`PinnedCosts` otherwise: those costs hold no figure for a layout);
- `thread_placement` is `Auto` (`Off` otherwise).

Placement changes no arithmetic: every thread computes the same share of the state whatever domain it runs in. With the fusion plan fixed (`fusion_costs` set, or fusion off), seeded counts and the final state are identical with and without it. A measured fusion plan is timed under the run's placement, as under its thread limit, so it can differ between the two and the results with it in the last bits. Timing both layouts doubles what the first run at each new size costs to measure; a placed table is kept apart from an unplaced one, so a process that runs with and without placement measures each once.

### Split Shot Loops

On the statevector and density-matrix simulators, a state
too large for shots to go one to a thread can still be small enough to sit in
one last-level cache. The run can then walk a few shots side by side, each on
the cores of one L3 domain with a kernel team of its own, so that no gate moves
amplitudes between domains. An automatic run weighs 1, 2, 4, ... shots per
domain, as many as have states that fit the domain's cache, each with one
thread per physical core or one per logical processor, against running every
gate on the whole team, and takes the fastest. A named team
(`max_parallel_shots = k`) of states that large gets as many kernel threads per
shot, from one up to its share of the machine, as run fastest. The total never
exceeds `max_parallel_threads`.

The choice is timed: the sweep of mixed gates that picks the single team runs on
every shot thread at once, and the figures are kept for the process. The timing
takes a few hundred milliseconds (most of it waiting for the idle threads of
earlier teams to sleep), so it is done only once the runs of that size have been
long enough to repay it (at the first run under `TeamSettling::FirstCall`); until then the shots run one after another, or one to a
thread for a named team.

The sweep is not the circuit, and where a state just fills one cache it can rank
the shapes wrong. The simulator therefore settles the shape on the circuit itself, as it settles a team ([team settling](#team-settling), and the
same `Options::team_settling`): each shape whose sweep time comes within twice
the best, at most four, runs whole shots of the circuit (on the statevector
simulator with the fusion plan the shape builds) on every shot thread at once, and the one with the lowest median is kept for
the circuit's structure for the process. The trial's outcomes are dropped, so
the counts do not change. It needs one more state per shot thread, and a run
without memory for them keeps the sweep's choice.

A split needs thread placement in force
([thread placement](#thread-placement)): a machine with one L3 domain, a
caller's own `OMP_PLACES` or `OMP_PROC_BIND`, `thread_placement` at `None`, a
set `min_amplitudes_per_thread` or `threading_costs`, and a call from inside a
parallel region all run without one. The shots beside the calling thread's run
on threads of their own that end with the run. `Result::execution` reports the
shape as `shot_threads` and `threads_per_shot`. Counts do not depend on it; the
final state can differ in its last bits, since the fusion plan is priced for the
threads each shot has. On a 24-thread part with two 32 MiB caches, automatic
runs sampled shot by shot ran 1.7 times to 2.5 times faster at 19 and 20 qubits,
level to 1.4 times faster at 21, and 1.3 times faster on a 10-qubit density
matrix, than one shot at a time.

### Team Settling

The team a state size gets comes from a sweep of mixed passes (see `min_amplitudes_per_thread`), and the sweep is not the circuit. On the circuits measured on a part with two L3 domains of 12 threads each, it ranked the circuit's fastest team second to fourth, and the fusion plan built on its team differed from the one the faster team builds. Settling weighs the sweep's candidates on the circuit itself and keeps the winner for the circuit's structure.

The statevector and density-matrix simulators settle. The steps below are the statevector's; the density matrix has no fusion plan, so its candidates all run the same passes (step 2 falls away), a short walk is timed from the run's starting state, and its results are the same bits whichever team wins. The Clifford and MPS simulators run a gate on one thread and have no such team to settle. Those two and the density-matrix simulator also settle the team that samples a finished state, in a way of its own ([The Sampling Team](#the-sampling-team)).

How a circuit is settled:

1. The candidates are the sweep's (team size, layout) pairs within twice the sweep's fastest time, at most four, the sweep's own choice first. With one candidate there is nothing to weigh (`OneCandidate`).
2. Each candidate builds the run's fusion plan on its own team: the fusion costs are measured on that team (once per team, then cached for the process), and the plan is composed from them.
3. Each plan is timed on the run's working state before the initial state is written, so settling takes no memory beyond the state the memory cap already counts. A plan whose walk takes about 20 ms or less is timed as a run spends it: its blocks composed again and every pass applied, per call. A longer plan is sampled: eight windows spread evenly along the plan, each of up to eight consecutive passes (one pass per window when the state is larger than twice every L3 together), the time scaled by the plan's passes over the sampled ones. Every candidate is timed the same way.
4. Each candidate's stretch lasts at least 2 ms; three rounds then time every candidate once, the order rotated from round to round, and the lowest median wins (the sweep's choice on a tie).

Before a candidate is timed, the OpenMP worker threads its team leaves out are moved to the L3 domains it does not use. A worker waits for its next region by spinning for a while (200 ms by default under LLVM's OpenMP runtime), and one left over from a larger candidate would otherwise spin on the second hardware thread of a core the smaller team works on: a quantum volume circuit of 14 qubits took 0.97 ms on six threads right after a run on twelve, and 0.73 ms with the leftover workers moved. Where there is nowhere to move them (a machine with one L3 domain, a team spread over every domain, a run that is not placed) settling waits until they sleep, as long as the OpenMP runtime says its threads spin; confined to one domain of that part, the 14-qubit circuit then settled at 0.67 ms, against 0.83 without the wait. A runtime that does not report that time (GCC's) is not waited for. An untimed call before each timed stretch moves the state into the team's caches, so the order the candidates are timed in does not decide between them. The same sharing is why a team that fills a domain's second hardware threads can lose to a smaller one: composing the fusion plan is serial work on the calling thread, and on that circuit it took 0.59 ms beside a spinning worker on the same core against 0.40 ms alone.

The winner is kept for every later run in the process of a circuit with the same structure: the same gates on the same qubits in the same order, the same conditions, the same shot count and execution path, the same fusion options (on the density matrix, the same noise channels on the same instructions), thread limit and team table. Angles and matrix entries are not part of it, so a variational loop that changes only its angles settles once. The plan itself is always built from the circuit being run, on the settled team. A settled structure is never forgotten; under `Adaptive` it is weighed again.

Every pass of a run, settled or not, runs on the run's one team: the passes over the state, the run's passes over smaller arrays (the sampler's, a reduction's partials) and the passes its fusion costs are timed on. A pass over a smaller array on that size's own team would switch teams between passes and move the amplitudes between the caches of the two teams' cores (qft n14 took 0.21 ms a run that way against 0.15 ms on one team).

`team_settling` chooses when:

- **Auto** (the default): a circuit runs on the sweep's team until the time spent running circuits of its structure in the process reaches what settling is estimated to cost (each candidate's timed stretches at the structure's last measured time per pass, plus a fusion calibration for each candidate whose costs are not yet measured), then settles once. This rent-or-buy rule never spends more than twice what the better of settling at once and never settling would have. The plan can change at the run that settles, and seeded results with it in the last bits: a fused block rounds differently from the gates it replaces. `Result::execution.team_settling` is `SettledNow` on that run.
- **FirstCall**: settles at the first run of each structure, so every run of it in the process has the same team and plan and repeats the same bits. Each new structure pays the settling once, up front.
- **Off**: every circuit keeps the sweep's team; its plan is still built on that team.
- **Adaptive**: settles as `Auto` does, then weighs the circuit again between runs, for a long-lived process whose machine is shared. A team chosen before another program took part of the machine, or while one had it, is replaced once a later weighing finds a faster one.

Under `Adaptive`, a settled circuit is weighed again when its runs since the last weighing have taken twenty times what that weighing cost, so the weighing takes about a twentieth of the time at most. The wait doubles each time the same team wins, and returns to its shortest when another team wins or when the runs have become slower: the mean run time was higher in every quarter of the last such stretch than in any quarter of the first one after the weighing. A settled team is replaced only by one whose slowest timed round is faster than its own fastest, so two teams that are level do not alternate. `Result::execution.team_settling` is `Kept` on a run that weighed the circuit again and kept its team, and `Switched` on one that changed it. Each run still has one team from its first gate to its last: a single long run is not adjusted while it runs. A circuit weighed again is timed on every team the sweep tried, not only the shortlist, since the sweep may itself have run on a busy machine; which domain a team runs on is not weighed: a run whose processors another program takes gives way by itself (see [Thread Placement](#thread-placement)). Seeded statevector results can change in the last bits at each `Switched` run, since the fusion plan follows the team; with `fusion_costs` set, a run that evolves its state once keeps its plan and its bits. Density-matrix results do not change. A circuit is settled under `Adaptive` separately from the other modes, so an `Adaptive` run never changes the team a `FirstCall` run repeats.

Measured on that part, settling took about 0.7 s at 13 to 18 qubits, 0.6 to 1.0 s at 21 qubits and about 10 s at 26 qubits, and under `Auto` it fired after 0.6 to 1.0 s of runs at 13 to 18 qubits and after three runs at 26 qubits. Where it waits for leftover workers it takes up to six waits more, 1.2 s at LLVM's default spin time (`KMP_BLOCKTIME`), and `Auto` counts them before it decides to settle. Confined to one domain, the 14- and 18-qubit circuits above settled after 2 to 6.5 s of runs. Settled, a QFT on 14 qubits ran in 0.152 ms against 0.221 ms on the sweep's team, a 14-qubit scaling circuit in 0.183 against 0.242 ms, a 12-qubit Grover search in 270 against 322 ms, and a 26-qubit scaling circuit in 2420 against 2597 ms. On twelve physical cores in two domains, a quantum volume circuit settled at 0.67 ms on six threads against 0.92 ms on twelve at 14 qubits, and at 4.2 against 4.7 ms at 18 qubits; an 18-qubit QFT settled at 1.02 against 1.14 ms.

What settling does not see:

- A run sampled shot by shot whose shots may run on a team of threads (`max_parallel_shots` other than 1, more than one shot) settles how its threads are [split](#split-shot-loops) between shots and gates, on whole shots of the circuit. It is not settled (`ParallelShots`) where there are no two shapes to weigh: the shots go one to a thread, no split was timed close to the best or none has been timed yet, or the memory cap leaves no room for the trial's states.
- The calling thread's bind at the start of a call and its restore at the end are outside the timing, a few microseconds a call on that part. The workers stay bound from call to call (see [Thread Placement](#thread-placement)).
- It applies only where the team is automatic: `min_amplitudes_per_thread` 0 (`GrainRule` otherwise) and `threading_costs` unset (`PinnedCosts`), and not in a run called from a thread of a parallel region (`InsideParallelRegion`).

#### The Sampling Team

A circuit with terminal measurements evolves one state and draws every shot from it. On the Clifford, MPS and density-matrix simulators those draws run on a shot team, and which team is fastest depends on the circuit in ways the shot model does not see: one thread for a Clifford circuit on 80 qubits, four for another on 20. The counts are the same on every team, so the circuit's own runs find it and no run is spent on a trial:

1. The search starts at the modelled team. Runs take that team, then the smaller candidate sizes (1, 2, 4, the cores and the threads of one L3 instance, all cores, all threads) one after another, then the larger ones.
2. Each size is timed over three rounds of at least 10 ms, on whole runs, so that what a team's waiting threads cost the next run's gates is counted too. A size half again slower than the best in its first round is left at once, and a direction ends at a size more than a tenth slower than the best. One thread is tried in any case when its run would take about 10 ms at most, since it starts no team and merges nothing.
3. The size with the lowest median is kept for every later run in the process of a circuit with the same structure and shot count.

A run does not count while the threads of a wider team may still be spinning: after the first run, and after each step to a smaller size, the runs of the next 200 ms or so (LLVM's default) take the candidate team without being timed. The first two runs on a wider team, which start its threads, are not timed either, nor is a run beside another one of the same circuit, or a density-matrix run whose gates have not settled their own team. A program that runs a circuit a few times and ends therefore keeps the modelled team throughout.

`team_settling` is the option here too. `Auto` and `FirstCall` act alike, `Off` keeps the modelled team, and `Adaptive` searches again from the settled team when the runs since have taken twenty times what the last search took, by the rules above. A named team (`max_parallel_shots` other than 0) or `threading_costs` leaves nothing to settle. `Result::execution` reports it as `sampling_threads`, `sampling_settling` and `sampling_candidates`.

### Execution Report

`Result::execution` is an `ExecutionReport` (declared in `lindblad/types.hpp`), filled on every run of every simulator, and handed on as `BackendResult::execution` by `LocalBackend`, from values the run already holds, so asking costs nothing. It is the account of what the run was given and what it decided.

- **threads_available**: the most threads a parallel region of the run could start: OpenMP's limit for the calling thread when the run began, which `OMP_NUM_THREADS` and `Options::max_parallel_threads` both set.
- **parallel_grain**: the amplitudes each thread must get before a gate kernel of the run goes parallel under the grain rule (`Options::min_amplitudes_per_thread`, or its default; the grain a pass without a figure falls back on when the team is automatic).
- **threading_costs**: set when a decision of the run was made from threading costs, which is when `Options::threading_costs` was set, with the costs it used; empty when none was.
- **team_rule**: `TeamRule::Auto` when `min_amplitudes_per_thread` was 0, `TeamRule::Grain` when it was set, `TeamRule::None` on the Clifford and MPS simulators, whose gates run on one thread.
- **kernel_teams**: filled under the automatic rule only; with `min_amplitudes_per_thread` set, and on the Clifford and MPS simulators, it is empty. One `KernelTeamUse` per pass class the run met (`Gate`, `Diagonal`, `Dense1` to `Dense6`, in that order): `decisions` (how many times a pass asked for a team), `min_team` and `max_team` (the smallest and largest team chosen), `histogram` (how many decisions got each team size, indexed by team size), `grain_fallbacks` (how many of the decisions had no figure and took the grain rule), and `packed` and `spread` (how many of the decisions placed their team packed into the fewest L3 domains or spread over them; the rest ran unplaced). The passes timed to [settle](#team-settling) the run's team are not counted, but the run that settles clears its state before it knows the winner, so that one pass can show another team; those timed to measure fusion costs on a run that settles nothing are.
- **placement**: a `PlacementStatus`: `Placed` when the run's teams were placed as their timing chose, `GaveWay` when they were unbound for some or all of the run because other work held their processors, otherwise why they were not placed (`Off`, `GrainRule`, `PinnedCosts`, `CallerBinding`, `OneDomain`, `InsideParallelRegion`, `Unavailable`; see [Thread Placement](#thread-placement)). `Unsupported` on the Clifford and MPS simulators.
- **placement_moves**, **placement_releases**: how many times the run moved its teams to another L3 domain, and how many times it unbound them, because other work held a thread's processor (see [Thread Placement](#thread-placement)).
- **placement_failures**: binds and releases the operating system refused during the run. The threads concerned ran on as they were, and the next run asks again.
- **placement_per_core**: `true` when the run's placed threads were bound one to a logical processor, physical cores before their second hardware threads; `false` when the cores could not be read and each placed thread was bound to its whole domain, and whenever `placement` is not `Placed`. A pass that runs serially is a decision of one thread. A run called from a shot loop's own thread starts no team and records nothing.
- **team_settling**: a `TeamSettlingStatus`: `SettledNow` when this run settled its circuit's team before its first gate, `Settled` when an earlier run had, `Kept` or `Switched` when this run weighed a settled circuit again under `TeamSettling::Adaptive` and kept or changed its team, `Pending` when the circuit's runs have not yet repaid settling under `TeamSettling::Auto`, `Busy` when another thread was settling the same circuit, and otherwise why nothing is settled (`OneCandidate`, `ParallelShots`, `Off`, `GrainRule`, `PinnedCosts`, `InsideParallelRegion`; see [Team Settling](#team-settling)). `Unsupported` on the Clifford and MPS simulators.
- **shot_threads**, **threads_per_shot**: how many threads walked the shots of a run sampled shot by shot, and the most kernel threads each shot could use. 1 and `threads_available` for shots one after another, the team and 1 for one shot per thread, both above 1 for a [split shot loop](#split-shot-loops), 0 and 0 for a run that evolved its state once.
- **settling_candidates**: how many (team, layout) pairs the settling weighs for the run's state size: the sweep's within twice its fastest, at most four. 0 where there is no automatic measured team.
- **sampling_threads**, **sampling_settling**, **sampling_candidates**: the team that drew the shots of a run sampled from one finished state on the Clifford, MPS and density-matrix simulators, how it was chosen (a `TeamSettlingStatus`: `Pending` while the circuit's runs are being timed, `SettledNow`, `Kept` or `Switched` on the run that ended the search, `Settled` afterwards, `NamedTeam` when `max_parallel_shots` named it, `OneCandidate` when the run's work or memory leaves one thread), and how many sizes the search chooses among (see [The Sampling Team](#the-sampling-team)). 0, `Unsupported` and 0 for any other run.

### Workflow

**For exact state inspection** (no measurement):

```cpp
StatevectorSimulator sim;
auto result = sim.run(circuit, 0);  // shots=0: no sampling
Statevector state = result.final_state;
```

**For measured sampled outcomes**:

```cpp
auto result = sim.run(circuit, 1024, 42);  // shots=1024, seed=42
std::unordered_map<std::string, int> counts = result.counts;
// E.g., {"00": 256, "11": 768}
```

**Workflow summary**:
1. User calls `run(circuit, shots, seed)`
2. Create Statevector initialized to $|0\cdots0\rangle$
3. Iterate over circuit instructions, calling `apply_instruction`
4. If shots > 0, sample the counts with the block sampler `Statevector::sample_counts` uses
5. Return Result with the final state (the working state itself, not a copy) and counts

### Fast Expectation Values

For variational inner loops, `StatevectorSimulator::eval_expectation(circuit, observable)` simulates the circuit and computes the expectation value in-place, bypassing the `Result` struct and avoiding an $O(2^n)$ allocation of the final state vector. This is used by the `Estimator` ideal path.

`eval_expectation` makes the checks `run()` makes before its first gate, under its own name: the instruction pass, the qubit limit, and the memory cap for the one state it allocates. A state kept from the previous call of the same width on the same thread is reused, and allocates nothing. `simulate_circuit` evolves a state you allocated, so it allocates no state of its own and the cap has no footprint to refuse; it makes the instruction pass.

### Gate Fusion (R.1.17)

Where it pays, `run()` executes a fused equivalent of the circuit. Consecutive fusable gates may be merged into blocks of at most `fusion_max_qubit` qubits; each block is composed into one $2^k \times 2^k$ unitary (by applying the member gates to basis columns through the simulator's own dispatch, so every gate type composes exactly) and applied as a single `apply_unitary` pass.

Which gates merge is decided by cost. Within each stretch of fusable gates, `run()` picks the plan with the lowest total cost over every way of splitting the stretch into consecutive blocks that fit the width limit, using `Options::fusion_costs`:

- a gate left on its own costs its own pass: 1 for most gates, `dense` or `diagonal` for a `UNITARY` instruction, and for CZ, CP and CCZ the share of the state's cache lines it loads and stores: `controlled_phase` when two of its qubits are at 3 or above (a quarter of the lines), twice that for each qubit fewer up there, never more than 1;
- a block of diagonal gates (Z, S, S†, T, T†, RZ, P, U1, CZ, CP, CRZ, RZZ, CCZ, or a diagonal `UNITARY`) is diagonal itself and costs `diagonal`, about one pass at any width;
- any other block costs `dense[k - 1]` for its width $k$;
- composing a block takes time, once per plan, and counts as part of its cost: the measured seconds per member gate at the block's width, times the members, in units of one single-qubit gate's pass over the state, divided by how many times the plan runs (once, or once per shot of one shot thread for the part of a per-shot circuit after its first measurement, reset or conditioned instruction; the part before it runs once when the prefix is reused). A circuit run for many shots therefore fuses more readily than one run once, and a circuit too small for any block to repay its composition runs unfused and is then bit-identical to the unfused path;
- when two plans cost the same, the one with fewer merged gates wins, so equal costs leave gates as written.

A block of two gates is therefore merged only when one pass of the block, with its share of the composing, is cheaper than the two gates' passes. A long run of controlled phases, as in a QFT, becomes a few diagonal blocks, each one complex multiply per amplitude.

**Measured costs.** How much a dense block costs relative to a single-qubit gate depends on the machine (its arithmetic rate against its memory bandwidth) and on how many threads the run uses, so unset `fusion_costs` are measured, the first time a run could fuse, on a prefix of the run's own state before its initial state is written (no memory beyond the state the budget already counts). Every pass changes its targets from call to call, as a circuit's gates do, and runs on the threads the run's own passes get (the automatic team, or the grain rule's under a set `min_amplitudes_per_thread`). Where the shots of a run go one to a thread, those passes run on one thread each, so every pass is timed on one, in every calibration mode, and composing a block is spread over the shots one thread runs. The prefix is the whole state up to four last-level-cache instances, and four instances' worth beyond that. Every time taken is the fastest of seven short stretches, and every cost is rounded to quarter steps. The result is kept for the rest of the process, one entry per calibration mode, thread count and state size class. `Options::fusion_calibration` chooses how:

- `Hybrid` (the default) times each dense block's arithmetic on the team the block's own pass would get, on a scratch state small enough for every thread's share to stay in its core's cache (never larger than the run's state, so a short pass pays its fixed costs as the run's does), and takes the longer of that and a single-qubit gate's pass. The gate passes, the diagonal block and the controlled phase are timed on the run's threads over the run's state. Only the arithmetic is timed away from the run's memory, so the measurement is short (under half a second) and follows the run's threads: on a state much larger than the caches, a dense block costs barely more than one gate, because its arithmetic spreads over the threads while every pass waits on memory.
- `OneThread` times everything on one thread. It is the steadiest from run to run, but on many threads and a state larger than the caches it rates dense blocks and controlled phases dearer than they are, so the plan fuses less than it could rather than more.
- `RunThreads` times every kernel directly on the run's threads over the run's state, in longer stretches, and takes a few seconds the first time.

Before measuring anything else, a short reading of one gate's pass and the least that composing a member costs are set against the most any stretch of the circuit could save (a block costs at least one pass, so fusing $m$ gates of the ordinary kinds saves at most $m - 1$); when no stretch can repay its composing, nothing more is measured and the circuit runs as written. A stretch holding a matrix gate has no such bound and goes on to the measurement. The first measurement for each state size takes a quarter of a second or so and is kept for the rest of the process.

A state about the size of the last-level cache times unevenly in every mode, since how much of it stays in cache varies from run to run; the measured costs there can differ between processes. A measured block cost, dense or diagonal, is never below 1: a block's pass loads and stores every cache line once, as a single-qubit gate's does, so a lower reading can only come from the two passes meeting different cache states, and a plan built on it would fuse far more than pays.

Because the measurement follows the machine's speed, two runs can choose different fusions and their results can then differ in the last bits. Setting `fusion_costs` fixes the plan; `measured_fusion_costs` returns the values to set:

```cpp
#include "lindblad/simulators/statevector_sim.hpp"

using lindblad::StatevectorSimulator;

// Measure once (or reuse this process's measurement), then pin it.
StatevectorSimulator::Options opts;
opts.fusion_costs = StatevectorSimulator::measured_fusion_costs(24);
StatevectorSimulator sim(opts);  // every run of sim fuses the same way
```

`static FusionCosts measured_fusion_costs(int n_qubits, FusionCalibration calibration = FusionCalibration::Hybrid)` returns the costs a run on `n_qubits` would measure under the calling thread's current thread limit, measuring them on a scratch state unless this process already did. It throws `lindblad::InvalidArgument` when `n_qubits` is below 1.

**Engagement.** Under the default `fusion_threshold` of 0 every circuit size is a candidate and cost decides, as above. `fusion_threshold` set to a positive width engages fusion from that width up and picks the plan by the passes' costs alone: composing is then not weighed, which can outweigh the gain for a state of a few thousand amplitudes. Set `fusion_costs` (all entries finite and positive) and nothing is timed: the plan follows those costs and the circuit alone, composing is not weighed (it is a time, and the costs carry none), so the plan does not depend on the machine's speed or the shot count. `fusion_enable = false` disables the pre-pass entirely. An observed run is not fused unless its plan sets `Fusion::Keep`. Only `run()` fuses: `simulate_circuit()` and `eval_expectation()` apply the circuit as written.

Semantics are untouched by construction: `MEASURE` / `RESET` / `BARRIER`, classically-conditioned instructions, unresolved parameterised gates, and the structured ops (`MCX` / `MCP` / `PERMUTATION`, which already have fast native paths) are never fused; they end the stretch and pass through verbatim. Single-gate blocks emit the original instruction. The fused plan is built once per `run()` and, on the per-shot trajectory path, reused across every shot.

### Complexity Analysis

- **Time**: $O(2^n k)$ where $k$ = number of instructions; $O(2^{2k})$ for $k$-qubit gates
- **Space**: $O(2^n)$ for statevector
- **Parallelization**: each gate and each pass over the state runs on a team of
  OpenMP threads: under the default (`min_amplitudes_per_thread` of 0) the
  state size's measured team, or the team the circuit was settled on (see
  [Team Settling](#team-settling)), or with `threading_costs` set the team that
  costs least by those costs; under a set value the grain rule (at least that many amplitudes per thread, counting
  a pass that does less per amplitude than a one-qubit gate at half its size),
  and never more threads than `max_parallel_threads` allows. A pass whose team
  is one thread runs serially
- **Measurement**: $O(2^n + \text{shots} \cdot (\log(2^n / b) + b))$ to sample,
  where $b \leq 1024$ is the sampler's block width (block sums, then a binary
  search and a walk through one block per shot)

### Use Cases

- Exact simulation of small-medium circuits (5–20 qubits, depth < 1000)
- Reference implementation for validation
- Analysis of quantum state properties (amplitudes, entanglement)
- Gradient computation via parameter-shift rule (used by Estimator)

### Limitations

- Exponential memory: 2 GB per 28 qubits (double precision), 1 GB per 27 qubits
- No noise support (use DensityMatrixSimulator for noisy circuits)
- Clifford-only circuits require stabilizer tableau (CliffordSimulator is more efficient)

## DensityMatrixSimulator

Exact simulation of mixed quantum states with integrated Kraus operator noise application.

### State Representation: DensityMatrix

```cpp
class DensityMatrix {
    int n_qubits;
    size_t dim;  // 2^n_qubits
    std::vector<Complex128> data;  // row-major, dim × dim matrix
};
```

**Properties**:
- Stores full density matrix $\rho$ in row-major order: `data[i*dim + j]` = $\rho_{ij}$
- Valid states satisfy: $\text{Tr}(\rho) = 1$ and $\rho = \rho^\dagger$ (Hermitian)
- Purity: $\gamma = \text{Tr}(\rho^2) \in [0, 1]$; $\gamma = 1$ iff pure, $\gamma = 1/2^n$ iff maximally mixed
- Complexity: $O(4^n)$ space for $n$ qubits

**Validity and normalization**:

- `DensityMatrix(n_qubits)` throws `lindblad::InvalidArgument` when `n_qubits` is
  outside [0, 31]
- `trace()` returns $\text{Tr}(\rho)$, `purity()` returns $\text{Tr}(\rho^2)$
- `is_valid(atol)` checks trace and Hermiticity, at the framework tolerance. An
  imaginary part on the diagonal counts against Hermiticity, and a matrix with an
  entry that is not finite is not valid at any tolerance.
  Positive semi-definiteness is NOT verified: a full check needs an
  eigendecomposition and is $O(4^n)$
- `normalize()` divides every entry by the trace. It throws when there is no
  trace to divide out, a zero or non-finite matrix, rather than returning the
  matrix unchanged
- `is_normalized(atol)` is a predicate over $\text{Tr}(\rho) = 1$ alone: it
  answers false for a matrix with bad values and does not repair it
- `check_normalized(validation)` applies a validation policy, with
  `Repair::Attempt` renormalizing in place
- The fields are public, so a mixed state is supplied by assigning `data`. Every
  method, every `QuantumInfo` function that takes a `DensityMatrix` and a run that
  starts from one throw `lindblad::InvalidArgument` when `n_qubits` is outside
  [0, 31], `dim` is not `2^n_qubits` or `data` does not hold `dim * dim` entries.
  Access to one entry, `rho(i, j)`, does not check

### Density Matrix Initialization

Pure state conversion:
$$\rho = |\psi\rangle\langle\psi| \quad \Rightarrow \quad \rho_{ij} = \psi_i \cdot \overline{\psi_j}$$

Initial state $|0\rangle$ gives:

$$\rho = \begin{bmatrix} 1 & 0 & \cdots & 0 \cr 0 & 0 & \cdots & 0 \cr \vdots & \vdots & \ddots & \vdots \cr 0 & 0 & \cdots & 0 \end{bmatrix}$$

### Gate Application: Localized Tensor Operation

Gate application $\rho \to U \rho U^\dagger$ uses **localized tensor operations** on target qubits only, avoiding the $O(4^n)$ branch-per-element loop.

**Algorithm**:

1. **Sort targets** and compute offset masks: `sub_offsets[s]` maps sub-index $s$ to target qubit positions
2. **Enumerate background indices** (non-target qubits): $2^{n-k}$ distinct background configurations
3. **For each background** configuration and **each column** of the density matrix:
   - Read 2D sub-vector (dimension $2^k \times 2^k$)
   - Apply $U$ matrix multiplication (left multiply): row update
4. **For each row** and **each background** configuration:
   - Read 2D sub-vector
   - Apply $U^\dagger$ matrix multiplication (right multiply): column update

**Code Structure**:

```cpp
void DensityMatrix::apply_gate(const std::vector<Complex128>& U,
                                const std::vector<int>& qubits) {
    int k = qubits.size();
    size_t sub_dim = 1ULL << k;
    std::vector<size_t> sub_offsets(sub_dim);  // Precompute target offsets
    std::vector<size_t> bg_indices(dim >> k);  // Precompute background indices
    std::vector<Complex128> scratch(sub_dim);  // Scratch buffer: O(2^k)

    // Left multiply: rho = U * rho (row update)
    for (size_t bg : bg_indices)
        for (size_t col = 0; col < dim; ++col)
            // Read, apply, write using scratch buffer
            
    // Right multiply: rho = rho * U† (column update)
    for (size_t row = 0; row < dim; ++row)
        for (size_t bg : bg_indices)
            // Read, apply, write using scratch buffer
}
```

**Complexity**: $O(4^n \cdot 2^k)$ for $k$-qubit gate; $O(2^k)$ scratch memory per thread

**Benefits**: 
- Avoids expensive allocations per gate
- Sequential memory access patterns (amenable to SIMD, though not vectorized in current code)
- No full-matrix copy overhead

### Kraus Operator Application

For noise channels with $m$ Kraus operators $\lbrace K_1, \ldots, K_m \rbrace$ satisfying $\sum_i K_i^\dagger K_i = I$:

$$\rho \to \sum_{i=1}^{m} K_i \rho K_i^\dagger$$

**Implementation**: `apply_gate` computes `rho = U rho U†` as an in-place ket
multiply plus a row-local bra multiply, parallel over background groups and
rows. All passes multiply small groups of entries, four groups at a time in
vector registers, and hold up to 64 entries of a group on the stack: gates and
channels on up to three qubits, and gates on up to six, use no heap buffer
inside the pass. `apply_kraus` fuses the **whole channel into one superoperator** and
applies it in a **single pass** over $\rho$:

$$S_{(r_o c_o),(r_i c_i)} = \sum_k K_k[r_o, r_i] \cdot \overline{K_k[c_o, c_i]}, \qquad \text{vec}(\rho'_{\text{block}}) = S \cdot \text{vec}(\rho_{\text{block}})$$

per background pair, identity elsewhere. Every $\rho$ element is read and
written exactly once regardless of the operator count $m$ — previously each
operator cost a ket sweep, a bra sweep, and an accumulate pass plus two
$4^n$ scratch allocations per call, so a 16-operator two-qubit depolarizing
channel swept the full matrix ~48 times per noisy gate. The superoperator is
at most $4^k \times 4^k$ ($16 \times 16$ for the 1–2 qubit channels noise
models attach) and costs $O(m \cdot 16^k)$ to build, negligible next to one
sweep. `apply_channel_superop(S, qubits)` exposes the single-pass path
directly for callers that already hold a superoperator (external LSB-first
convention, matching `KrausChannel`; trace preservation is the caller's
responsibility).

**Complexity**: $O(4^n \cdot 4^k)$ per channel — independent of $m$.

The `DensityMatrixSimulator` also pre-resolves each instruction **once per
circuit** into a plan: gate matrices, and every attached channel fused into
its superoperator with its stride tables, so per-shot trajectory execution
pays zero per-call setup. One density-matrix buffer is reused across shots,
and the structured `MCX`/`MCP`/`PERMUTATION` ops apply as a full-register
row/column relabel or diagonal phase (no dense matrix).

### DensityMatrixSimulator Options

```cpp
struct Options {
    int max_parallel_threads = 0;                      // 0 = auto (all cores)
    std::size_t min_amplitudes_per_thread = 0;         // 0 = automatic
    ThreadingCosts threading_costs;                    // unset = measured on this machine
    ThreadPlacement thread_placement = ThreadPlacement::Auto;
    TeamSettling team_settling = TeamSettling::Auto;
    uint64_t max_memory_mb = 0;                        // MiB; 0 = automatic
    PrefixReuse prefix_reuse = PrefixReuse::Hardware;
    int max_parallel_shots = 0;                        // shot threads; 0 = automatic, 1 = serial
    ShotMemory shot_memory = ShotMemory::Shrink;
    std::size_t shot_team_min_cached_states = 0;       // 0 = default (8)
    ShotCounting shot_counting = ShotCounting::Auto;
    double shot_counting_distinct_fraction = 0;        // 0 = default (0.5)
};
```

- **max_parallel_threads**: the most OpenMP threads any parallel region of
  `run()` may use, as for the statevector simulator: 0 leaves OpenMP's own
  choice in force (`OMP_NUM_THREADS`, else every core), the cap holds for the
  length of the call and the caller's setting is back when it returns. A
  negative value is refused with `std::invalid_argument` before the first gate
- **min_amplitudes_per_thread**: how many threads each pass over the matrix
  starts; see [Threading](#threading). 0, the default, is automatic; a value
  above 0 is the grain rule
- **threading_costs**: costs the automatic team decides from instead of
  measuring, as for the statevector simulator (`ThreadingCosts`, see
  [Threading Costs](#threading-costs)). A set value that is not coherent is
  refused with `lindblad::InvalidArgument` before the first gate, and it is not
  read when `min_amplitudes_per_thread` is above 0
- **thread_placement**: whether the automatic team also chooses where its
  threads run, as for the statevector simulator (see
  [Thread Placement](#thread-placement)). A register width's sweep is timed at
  each team size packed and spread, the two fastest pairs are timed again
  against each other, and every pass class of that width shares the winner
- **team_settling**: whether the automatic team is settled per circuit on the
  circuit's own passes, and a run sampled shot by shot on whole shots of it,
  as for the statevector simulator (see [Team Settling](#team-settling)).
  `Auto`, the default, settles once the runs repay it, `FirstCall` at the first
  run of each structure, `Off` keeps the register width's team, and `Adaptive`
  weighs a settled circuit again from time to time. The results are the same
  bits under all four. The team that samples the final diagonal follows the same
  option (see [The Sampling Team](#the-sampling-team))
- **max_memory_mb**: the most memory a run may use, in MiB (2^20 bytes). 0,
  the default, is automatic: the memory the machine reports available, else
  4096 MiB; `NO_MEMORY_CAP` means no cap (see
  [The memory cap](failures.md#the-memory-cap)). It caps the density matrices
  a run holds at once, $16 \cdot 4^n$ bytes each. A run holds one, and a run
  whose one matrix exceeds the cap is refused with `InvalidArgument` before
  anything is allocated, naming what it needs and the cap. The copies and
  conversions its observers take are checked against the same cap while the
  run goes on. Fixed-size bookkeeping is not counted
- **prefix_reuse**: whether a per-shot run keeps a snapshot of the stretch
  before its first MEASURE or conditioned instruction (RESET and noise are
  channels here, so they do not end it) and starts every shot from it. Here
  the snapshot is a second density matrix for the length of the shot loop, so
  `Hardware` takes it only when the machine reports at least twice its size
  available and the run with it still fits `max_memory_mb`, and `Manual` only
  when it fits `max_memory_mb`
- **max_parallel_shots**: how many threads a run's shots run on (see
  [Execution Semantics](#execution-semantics-frozen-in-r112)), as for the
  statevector simulator. `0`, the default, is automatic. For trajectories the
  shots go across threads only when at least `SHOT_TEAM_MIN_CACHED_STATES`
  density matrices fit one last-level-cache instance, which is 9 qubits on a
  32 MiB cache, and the team then grows with the run's work. Terminal sampling
  holds no matrix per thread, so its team grows with the shot count alone. `1`
  is serial, with every kernel threaded as usual; `k >= 2` is at most `k`
  threads, never more than the run has chunks nor than `max_parallel_threads`
  allows. The counts do not depend on it.
  A negative value is refused with `InvalidArgument`
- **shot_team_min_cached_states**: the margin of the automatic trajectory team,
  as for the statevector simulator: how many density matrices must fit one
  last-level-cache instance (`0` is `SHOT_TEAM_MIN_CACHED_STATES`, 8). Terminal
  sampling holds no matrix per thread, so no value keeps it on one thread
- **shot_memory**: how the trajectory threads' matrices meet `max_memory_mb`,
  each thread holding one density matrix ($16 \cdot 4^n$ bytes) beside the
  run's own and the prefix snapshot. The modes are those of the statevector
  simulator: `Shrink` (the default), `SerialIfShort`, `Exact` and `FixedShare`.
  Terminal sampling needs no memory per thread, so no mode limits its team. A
  team that cannot be had is refused with `InvalidArgument` before the first
  gate, for trajectories and for terminal sampling
- **shot_counting**, **shot_counting_distinct_fraction**: how the counts of
  trajectories and of terminal sampling are kept, with the modes and the
  cutoff of the statevector simulator. The counts are the same in every mode

### Threading

A run starts a parallel region for each pass over the matrix: the ket and bra multiplications of a gate (`Ket1` to `Ket3`, `Bra1` to `Bra3`, by the gate's qubits, wider gates rated as 3), a channel applied as one superoperator pass (`Superop1` to `Superop3`), a full-register permutation (`Permute`), a multi-controlled phase (`Phase`), and the trace against a Pauli string that `expectation_value_sparse` takes (`Trace`). How many threads each starts depends on `Options::min_amplitudes_per_thread`:

- **0, automatic** (the default). The first time a register of a given width is met, a sweep of the passes a noisy circuit runs (the ket and bra multiplies of a one-qubit gate and of a two-qubit gate and the superoperator pass of a channel on each, with the targets changing from call to call as a circuit's do) is timed on a scratch matrix of that width at each team size the machine's topology suggests (1, 2, 4, the cores and threads of one L3 instance, every physical core, every thread). The two fastest teams are then timed again against each other in five alternating rounds, and the one with the fastest stretch is kept for the rest of the process. Every pass of that width takes it. One team serves all passes because a circuit's passes follow one another on the same matrix: a pass that finds it partitioned differently from the pass before reads rows another core holds, and a matrix that fits the cores' private caches at the full team runs several times slower once its passes alternate between team sizes, which a team chosen for each pass from that pass alone cannot see. Timing stops after two team sizes in a row that are slower than the fastest so far, so a register too small to pay for a region is settled after the sizes 1, 2 and 4. A register whose matrix is larger than the L3 caches hold together shares the team of the widest one that fits. The scratch matrix is charged to the run's memory cap beside the run's own matrix; where it does not fit, the pass takes the fixed rule and the width is timed on a later call that has the room. The first run at a new width costs about 15 to 30 ms for registers up to 8 qubits and about 300 ms at 10 qubits, once per process. A team is never larger than the pass's loop, and never larger than `max_parallel_threads` allows. The team a width gets can differ from process to process on a machine whose threads are not bound to cores, since where the operating system places a team changes what each size costs.
- **A value k above 0, the grain rule.** A pass takes min(threads available, elements of the matrix it touches / k) threads and runs serially when that is one; a ket or bra multiply touches the rows or columns of its background groups, a channel pass its sub-blocks, a permutation or a phase every entry, and a trace 16 entries per row. 1 threads every pass.
- **The fixed rule** is what a `DensityMatrix` used with no simulator around it takes, and what a pass without a figure falls back on: every thread for a pass touching at least 2^16 entries, one for a smaller one.

With `threading_costs` set nothing is timed, and the team is decided for each pass class. Each pass is read as the statevector pass of the same arithmetic per element, and the statevector's model of region and pass costs picks the team: a ket or bra multiply on k qubits is a dense block of k qubits, a channel on k qubits one of 2k qubits, a phase a diagonal, a permutation a one-qubit pass of twice the work, and the trace a one-qubit pass of four times the work over one entry per row. This is an approximation: the one place a decision rests on a figure not timed on the pass's own kernel.

Results do not depend on the team. A pass writes each entry from one thread, and the trace is a sum in fixed segments (a number of segments that depends on the register's width alone, partials folded in segment order), so a run's final matrix, counts and expectation values have the same bits on one thread and on every thread, under every rule. `expectation_value_sparse` is that sum; a reduction clause would have left its order to the OpenMP runtime.

`Result::execution` is an `ExecutionReport`, as for the statevector simulator, filled on every run: `threads_available`, `team_rule` (`Auto` or `Grain`), `parallel_grain` (the option's value, 0 under the automatic rule), and under the automatic rule one `KernelTeamUse` per pass class the run met, in the order above, with its decisions, the smallest and largest team chosen, the histogram of teams and `grain_fallbacks`, the decisions that took the fixed rule because the cell had no figure. With `min_amplitudes_per_thread` set there are none, and the passes timed to settle the team are not counted. A pass that runs serially is a decision of one thread. While a trajectory run's shots go one to a thread, each thread's passes run on that thread alone and record nothing; in a [split shot loop](#split-shot-loops) every shot thread's passes are counted. `shot_threads` and `threads_per_shot` give the shape, as for the statevector simulator. Each class also counts the decisions placed `packed` and `spread`, and the report carries `placement`, `placement_moves`, `placement_releases` and `placement_failures` as for the statevector simulator (see [Thread Placement](#thread-placement)), and `team_settling` and `settling_candidates` (see [Team Settling](#team-settling)).

### DensityMatrixSimulator Workflow

```cpp
DensityMatrixSimulator sim;
NoiseModel noise_model;
noise_model.add_quantum_error(
    lindblad::NoiseChannels::depolarizing(0.001), "cx", {0, 1});

auto result = sim.run(circuit, noise_model, 1024);  // shots=1024
```

**Execution Steps**:
1. Initialize $\rho = |0\rangle\langle 0|$ (dim $\times$ dim)
2. For each instruction in circuit:
   - If noise is attached and any errors have `after_gate = false`: apply those Kraus channels **before** the unitary via `apply_kraus`
   - Apply gate via `apply_gate` (Hamiltonian evolution)
   - If noise is attached and any errors have `after_gate = true`: apply those Kraus channels **after** the unitary via `apply_kraus`
3. Sample measurement outcomes via spectral decomposition of marginal density matrices
4. Return counts and final state

### Expectation Values

**Hermitian operator expectation** (e.g., Pauli observable):

$$\langle O \rangle = \text{Tr}(\rho O)$$

```cpp
double DensityMatrix::expectation_value(const std::vector<Complex128>& hermitian_op) const {
    double exp = 0.0;
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            exp += (data[i*dim + j] * hermitian_op[j*dim + i]).real;
    return exp;
}
```

It throws `std::invalid_argument` unless the operator has `dim * dim` entries
and is Hermitian to within `DEFAULT_PHYSICAL_ATOL` entrywise: the trace of a
non-Hermitian operator is complex, and the function returns a real number.
Both checks cost O(dim^2), the same as the trace.

**SparsePauliOp expectation** (specialized for sparse Pauli strings):

`expectation_value_sparse` applies the operator rules in
[operators.md](operators.md#width-rule): at least one term, every term exactly
`n_qubits` wide and written with `I`, `X`, `Y` and `Z`, and a Hermitian
operator.

Extracts diagonal terms of Pauli strings using bit masks; computes traces without full matrix multiplication, summing the rows in fixed segments so that the value has the same bits whatever team computes it:

$$\langle P \rangle = 2^{-n} \text{Tr}(P_0 \rho) \quad \text{where} \quad P_0 \text{ is diagonal Pauli}$$

**Complexity**: $O(4^n)$ for dense operator, $O(4^n \cdot m)$ where $m$ = number of Pauli terms

### Complexity Analysis

- **Time per gate**: $O(4^n \cdot 2^k)$ for $k$-qubit gate
- **Space**: $O(4^n)$ for density matrix + $O(2^k)$ scratch per gate
- **Noise overhead**: Factor of $m$ for $m$ Kraus operators

### Use Cases

- Noisy simulation (with Kraus operators from `NoiseModel`)
- Analysis of mixed state properties (purity, entanglement)
- Validation of noise models
- Circuits up to 10–12 qubits (exponential storage in pure states impractical)

### Limitations

- 16 GB per 10 qubits (complex128); impractical beyond ~11 qubits
- Slower than statevector for pure-state circuits (overhead of full density matrix)
- No advantage over statevector without noise

## CliffordSimulator

Efficient exact simulation of Clifford circuits using stabilizer tableau representation.

The supported gate set is $\lbrace H, S, S^\dagger, \sqrt{X}, \sqrt{X}^\dagger, X, Y, Z, CX, CY, CZ, SWAP, iSWAP, ECR \rbrace$, together with $P$, $RX$, $RY$, $RZ$, $RXX$, $RYY$, $RZZ$ and $RZX$ at multiples of $\pi/2$, which are the angles at which those rotations are Clifford.

Global phase is not represented in the stabilizer formalism, so the backend reproduces each gate up to phase. That is exact for measurement outcomes and Pauli expectations, which is everything this backend reports.

### State Representation: StabilizerState

**Tableau**: $2N \times (2N+1)$ binary matrix representing stabilizers and destabilizers:

| Rows | Columns $0$ to $2N-1$ | Column $2N$ |
|---|---|---|
| $0$ to $N-1$ | the $N$ destabilizers | their phase bits |
| $N$ to $2N-1$ | the $N$ stabilizers | their phase bits |

Each row represents a Pauli operator as:
- Columns $0$ to $N-1$: X-part (1 = X or Y component present)
- Columns $N$ to $2N-1$: Z-part (1 = Z or Y component present)
- Column $2N$: phase bit (0 = $+1$, 1 = $-1$)

**Invariant**: All stabilizers commute pairwise; destabilizers anti-commute with corresponding stabilizers.

**Complexity**: $O(N^2)$ space for $N$ qubits (dense binary matrix)

### Clifford Gate Application

Each gate updates the tableau via row operations:

**Hadamard** ($H$): Swap X and Z parts
- For all rows: `(row.x, row.z) = (row.z, row.x)`

**S-gate**, $S = \text{diag}(1, i)$: Updates Z component
- For each row: If `row.x[i] = 1`, XOR with `row.z`

**CNOT** (control=i, target=j): Coupled row operations
- If row has `x[j] = 1`, XOR with `x[i]`
- If row has `x[i] = 1`, XOR with `z[j]`
- Conditionally update phase

**Pauli gates** (X, Y, Z): Update phase based on row anticommutation

### Measurement

**In Clifford simulation**, measurement of qubit $j$:
1. Find a destabilizer row with `x[j] = 1` (must exist for non-trivial state)
2. Invert via Gaussian elimination to convert to stabilizer
3. Measure outcome: randomly 0 or 1 (if deterministic, derived from phase)
4. Project state onto measurement outcome via controlled row operations

**Complexity**: $O(N^2)$ per measurement (row operations)

### Expectation Value: Pauli String

$$\langle \prod_i P_i^{q_i} \rangle = \pm 1 \text{ or } 0 \text{ (indeterminate)}$$

Check if the Pauli string commutes with all stabilizers:
- If yes, expectation is deterministic ($\pm 1$)
- If no, measurement outcome is random (expectation $= 0$)

**Complexity**: $O(N^2)$ per expectation query

### Workflow

```cpp
CliffordSimulator sim;
auto result = sim.run(clifford_circuit, 1024);  // Must be Clifford-only
```

**Terminal-measurement fast path (R.1.13, audit F-19)**: when there is no
feedforward, no `RESET`, and nothing acts on a qubit after it is measured, the
pre-measurement stabilizer state is deterministic. The gate pass then runs
ONCE and each shot samples measurements from a copy of the tableau, instead of
re-applying every gate per shot. Circuits with mid-circuit measurement,
feedforward, or reset use the general per-shot trajectory path.

**Use Cases**:
- Verification of Clifford circuits (error correction, stabilizer codes)
- Analysis of stabilizer codes (exact marginal probabilities)
- Research into Clifford-only gates and measurement outcomes

### Use Cases & Limitations

**Strengths**:
- Polynomial space and time, $O(N^2)$, for Clifford circuits
- Exact for arbitrarily large systems (limited by RAM, not exponential scaling)
- Ideal for stabilizer codes and error correction benchmarks

**Limitations**:
- Only the Clifford gate set above; $T$ and $T^\dagger$ are outside it
- Parameterized rotations are accepted only at multiples of $\pi/2$. That
  covers the one-qubit `p`, `rx`, `ry`, `rz` and the two-qubit Ising rotations
  `rxx`, `ryy`, `rzz`, `rzx`, which the tableau runs as `cx . s . cx` on the
  ZZ axis conjugated by the single-qubit Cliffords that rotate Z into X or Y
- A gate outside the set throws rather than being applied approximately

**Is-Clifford Check**:

`CliffordSimulator::is_clifford` reports whether a circuit can take the tableau
path. The automatic backend selection calls it, so a circuit that fails the
check runs on another simulator rather than failing.

```cpp
QuantumCircuit qc(2);
qc.h(0).sx(1).ecr(0, 1).rz(PI_2, 0);
bool ok = CliffordSimulator::is_clifford(qc);   // true
```

A direct call to `run()` bypasses that check, and an unsupported gate throws
there rather than being skipped.

### Options

```cpp
CliffordSimulator sim;
sim.options.sampling = CliffordSimulator::Options::Sampling::Auto;
sim.options.elimination = StabilizerState::Elimination::Plain;
sim.options.max_parallel_threads = 0;  // 0 = OpenMP's own limit
sim.options.threading_costs = {};  // unset = measured on this machine
sim.options.max_memory_mb = 0;  // MiB; 0 = automatic
sim.options.prefix_reuse = PrefixReuse::Hardware;
sim.options.max_parallel_shots = 0;  // shot threads; 0 = automatic, 1 = serial
sim.options.team_settling = TeamSettling::Auto;  // the sampling team
sim.options.shot_memory = ShotMemory::Shrink;
sim.options.shot_team_min_cached_states = 0;  // 0 = default (8)
sim.options.shot_counting = ShotCounting::Auto;
sim.options.shot_counting_distinct_fraction = 0;  // 0 = default (0.5)
```

`max_memory_mb` is the memory cap every backend answers to (see
[The memory cap](failures.md#the-memory-cap)). A Clifford run holds three
tableau-sized buffers, the tableau it evolves, the one its `Result` holds, and a
working copy or the sampling slab, and a run whose three exceed the cap is
refused before any is allocated. At ordinary widths it never binds. A
conversion an observer asks for, a dense statevector of $16 \cdot 2^n$ bytes,
is checked against it while the run goes on.

`max_parallel_threads` is the most OpenMP threads the run may use, as for the
statevector simulator. A tableau's gates run on one thread, so what it caps is
the shot loops. A negative value is refused with `InvalidArgument`.

`threading_costs` is what an automatic shot team is sized from in place of
measuring the machine (`ThreadingCosts`, see
[Threading Costs](#threading-costs)). A set value that is not coherent is
refused with `InvalidArgument` before the first gate.

`prefix_reuse` is whether a per-shot run evolves the stretch before its first
MEASURE, RESET or conditioned instruction once, into a tableau every shot
copies. That tableau is one of the three the run is checked for, so `Hardware`
(the default) and `Manual` both take it; `Off` reruns the stretch in every shot.
The counts are the same.

`team_settling` says whether the automatic team that samples a terminal circuit
is settled on the circuit's own runs (see
[The Sampling Team](#the-sampling-team)). Counts do not depend on it.

`max_parallel_shots` is how many threads a run's shots run on (see
[Execution Semantics](#execution-semantics-frozen-in-r112)), as for the
statevector simulator: `0`, the default, is automatic, `1` is serial, and
`k >= 2` is at most `k` threads, never more than the run has chunks nor than
`max_parallel_threads` allows. A tableau
is small beside a last-level cache, so the automatic team grows with the run's
work alone. The counts and `final_state` do not depend on it. A negative value
is refused with `InvalidArgument`.

`shot_team_min_cached_states` is the margin of the automatic team, as for the
statevector simulator (`0` is `SHOT_TEAM_MIN_CACHED_STATES`, 8). A tableau is
small beside a last-level cache, so it moves the hand-over only for a register
wide enough that the tableaux no longer fit.

`shot_memory` is how the shot threads meet `max_memory_mb`, with the modes of
the statevector simulator: `Shrink` (the default), `SerialIfShort`, `Exact` and
`FixedShare`. Beside the run's three buffers, a trajectory thread holds one
tableau of its own (two for a circuit with no MEASURE, whose sample is drawn
from a copy of the trajectory's end state), and a `PerShot` thread holds one
working copy. A `Slab` thread holds only its outcome vector, so no mode limits
that team in practice. A team that cannot be had is refused with
`InvalidArgument` before the first gate.

`shot_counting` and `shot_counting_distinct_fraction` are how the counts of
trajectories, `PerShot` and `Slab` sampling are kept, with the modes and the
cutoff of the statevector simulator. `Slab` sampling of a wide random state is
where they matter most: nearly every outcome is distinct, so `Auto` counts it
under bitstrings built on the shot threads. The counts are the same in every
mode.

A gate with no tableau form, or a rotation that is not a multiple of $\pi/2$,
is refused with `InvalidArgument` before the first gate, through the same
classification `is_clifford()` uses, so the circuits automatic dispatch sends
here are exactly the ones `run()` accepts.

`sampling` chooses how terminal measurements become shots. `Slab` reads the
outcome distribution's affine subspace off the tableau once and draws each shot
as a subset-sum of its free directions. `PerShot` replays a measurement pass
over a copy of the tableau for every shot. `Auto`, the default, picks the slab
wherever it applies and the per-shot route otherwise.

Both sample the same distribution. They consume the random stream differently,
so a given seed produces different individual bitstrings under each; counts
agree in distribution, not shot for shot.

Circuits with mid-circuit measurement, feedforward or a RESET that can change
the state take the per-shot route regardless of what is selected, because the
subspace describes a terminal measurement of a fixed state: once a collapse
happens mid-circuit, each trajectory diverges and there is no single subspace
left to read. A RESET on a qubit known to be $|0\rangle$ changes nothing and
keeps the terminal route (see
[Execution Semantics](#execution-semantics-frozen-in-r112)). Selecting `Slab`
explicitly for such a circuit emits a note saying the per-shot route was used
instead. `Auto` asked for nothing and stays silent.

A circuit with no MEASURE is sampled on the whole register, qubit $q$ at key
position $q$, `n_qubits` wide, as every backend samples such a circuit: through
the slab, or per shot, whichever `sampling` selects.

`elimination` chooses how that subspace is extracted. `Plain`, the default,
multiplies a row into another only where the pivot bit is set. `FourRussians`
clears a block of pivot columns from each row with one multiplication against a
table of subset products; it is asymptotically better and slower at ordinary
sizes, since the table costs $2^k$ multiplications regardless of how many rows
remain to amortise it over. Selecting it emits a one-time note.

### Outcome Distribution

A stabilizer state's computational-basis outcomes are uniform over a coset of a
linear subspace of $\mathbb{F}_2^n$. `StabilizerState::outcome_slab()` returns
that shape: one point of the coset in `offset`, and the directions along it in
`basis`. Every outcome is `offset` combined with some subset of `basis`, each
equally likely.

```cpp
StabilizerState state = result.final_state;
auto slab = state.outcome_slab();
// slab.dim free directions, so the support has 2^slab.dim outcomes
```

## MPSSimulator

Approximate simulation of arbitrary circuits using Matrix Product State (MPS) representation, enabling simulation of larger systems at the cost of controlled truncation error.

```cpp
#include "lindblad/simulators/mps_sim.hpp"  // MPSSimulator, MPSState, MPSTensor
```

Everything is in namespace `lindblad`. `CanonicalForm`, `SVDMethod` and
`MPS_DEFAULT_CUTOFF` are declared in `lindblad/types.hpp`, which this header
includes.

### State Representation: MPSState

An MPS decomposes an $n$-qubit state as:

$$|\psi\rangle = \sum_{s_0, \ldots, s_{n-1}} M_0^{s_0} \cdot M_1^{s_1} \cdots M_{n-1}^{s_{n-1}} |s_0, \ldots, s_{n-1}\rangle$$

where each $M_i^{s_i}$ is a $(\chi \times \chi)$ matrix (bond dimension $\chi$) and $s_i \in \lbrace 0, 1 \rbrace$ is the physical index.

**Data Structure**:

```cpp
struct MPSTensor {
    int bond_left, bond_right;
    // shape: (bond_left, physical_dim=2, bond_right)
    std::vector<Complex128> data;
    
    Complex128& operator()(int left, int phys, int right) {
        return data[left * 2 * bond_right + phys * bond_right + right];
    }
};

class MPSState {
public:
    int n_qubits;
    int max_bond_dim;    // chi parameter
    double cutoff;       // max fraction of weight truncation may discard
    SVDMethod svd_method = SVDMethod::BDC;            // bond-split kernel
    SvdRejection svd_rejection = SvdRejection::Fix;   // what a rejected factorisation gets
    bool svd_accept_gram = false;                     // whether the Gram rung exists
    SvdReport svd_report = SvdReport::Warn;           // how a fix is reported
    CanonicalForm canonical_form = CanonicalForm::Always;  // when a split moves the centre first

    MPSState(int n_qubits, int max_bond_dim = 64,
             double cutoff = MPS_DEFAULT_CUTOFF);

    const std::vector<MPSTensor>& tensors() const;   // read-only
    void set_tensors(std::vector<MPSTensor> sites);  // validated replacement
    std::pair<int, int> open_span() const;
    void canonicalize(int site);
    // gates, norm, measurement, profile: below
};
```

The site tensors are private. Reading them through `tensors()` is free;
replacing the chain goes through `set_tensors()`, because every operation relies
on the chain's open span (next section) and a direct write would falsify it.

**Norm and normalization**:

- `norm_sq()` contracts the transfer matrix over the open span only, since the
  sites outside it contract to the identity: at a single-site centre it is that
  site's squared Frobenius norm, $O(\chi^2)$, and with the span open over the
  whole chain $O(n \cdot \chi^3)$. There is no flat amplitude array to sweep,
  so this is the only way to read the norm without materialising the state
- `normalize()` rescales the first site of the open span, which is exact because
  the norm is multilinear in the tensors; a site outside the span would lose its
  orthonormality if it were scaled. It throws when there is no norm to divide
  out, a zero or non-finite state, rather than returning the state unchanged
- `is_normalized(atol)` answers without repairing or throwing
- `check_normalized(validation)` applies a policy, with `Repair::Attempt`
  renormalizing. Under `Ignore` with `Repair::None` the contraction does not run
  at all, which matters more here than on the dense classes because this
  measurement is the most expensive of any state type in the library

**SVD kernel**: `svd_method` (declared in `lindblad/types.hpp`, shared with
the qudit MPS) selects the factorisation every bond split asks for first. Four
kernels from two providers; the values name algorithms, prefixed by provider
only where both offer the same one:

| Value | Provider | Method | Accuracy promise |
|---|---|---|---|
| `BDC` (default) | autonne | Householder bidiagonalisation, Gu-Eisenstat divide and conquer | absolute: `abs(s_i - s_i(true)) <= 64 * max(rows, cols) * eps * s_max` |
| `Jacobi` | autonne | one-sided cyclic Jacobi | relative, on every singular value down to a column floor of `2^-500` |
| `EigenBDC` | Eigen | `BDCSVD` | Eigen's |
| `EigenJacobi` | Eigen | `JacobiSVD` | Eigen's |

`BDC` is the default because a bond split truncates on weight, which is what
an absolute bound serves, and because its cost is `O(n^3)` with a constant the
spectrum barely moves: on a 128x128 decaying spectrum it is 2.7x faster than
`Jacobi` and no faster on a flat one. `Jacobi` resolves the tail of a graded
spectrum that an absolute bound treats as noise, and is the ladder's first
rescue (below), so it is the choice when the tail matters more than the
clock. Selecting either Jacobi kernel emits a one-time note per MPS layer to
the warning channel that it is the slower algorithm, and selecting `EigenBDC`
emits one saying it is in force, since it is not the default either. Every kernel is available in every build, so the public API does not
change shape with the build configuration.

The autonne kernels are compiled under strict IEEE arithmetic by their own build,
and the Eigen kernels run in a translation unit compiled the same way, since
Eigen's entry guards do not survive `-ffast-math`. All four are held to the same verification
described below. Kernels do not agree bit for bit, so a state truncated under
one differs in its last digits from the same state truncated under another.
The selection reaches every split the chain performs, the rebuild from dense
amplitudes included, so `svd_time_ns()` under a selected kernel is that
kernel's time throughout.

The autonne revision is fetched at a release tag; override it with
`-DLINDBLAD_AUTONNE_GIT_TAG=<tag or commit>`, or point
`-DLINDBLAD_AUTONNE_REPOSITORY` at a local clone to build without network.

**Verified truncation**: the SVD output is not trusted blindly. A third-party
SVD can return a corrupt factorisation on degenerate rank-deficient input (the
class of two-site tensors Shor-style circuits produce), in failure shapes
ranging from NaN singular vectors to a wrong-but-finite kept vector. Every
truncation therefore: selects the kept singular values by bit-level-finite
comparison (immune to ordering corruption), verifies the kept factorisation
against the Frobenius identity `‖M − U·S·V†‖²_F = Σ(discarded σ²)`, and treats a
factorisation that fails, or a kernel that declines the block and returns
nothing, as a rejection.

What a rejection gets is set by three fields:

| Field | Values | Default |
|---|---|---|
| `svd_rejection` | `SvdRejection::Fix`, `Throw`, `Ignore` | `Fix` |
| `svd_accept_gram` | `bool` | `false` |
| `svd_report` | `SvdReport::Warn`, `Silent` | `Warn` |

- **`Fix`** repairs it down a ladder: autonne's `Jacobi` (an independent road to
  the same factorisation, skipped when it was the selected kernel), then, only
  with `svd_accept_gram` on, a Gram-matrix eigendecomposition sharing no code
  with either SVD. Every candidate is verified the same way, so a repaired split
  is as trustworthy as one the kernel got right. A split no permitted rung
  repairs throws `RuntimeFailure` rather than continuing with a corrupt tensor.
- **`Throw`** ends the run with `RuntimeFailure` at the first rejection, for a
  caller who would rather stop than take a tensor from a kernel they did not
  name. `svd_report` is never read.
- **`Ignore`** uses a rejected factorisation as it is. The state built from it
  is **unverified**, and both fidelity figures are withdrawn. A kernel that returned nothing still leaves
  nothing to use, so that case descends the same ladder as `Fix`, and the first
  rung to produce a factorisation is used whether or not it verifies. A
  non-finite entry carried into the chain is refused where every state's is: at
  a collapse or a sample, and in the final state. `svd_report` is never read.
- **`svd_accept_gram`** is off by default because forming $M^\dagger M$ squares
  the condition number, so the Gram route drops singular values below its
  validity floor (see the rebuild section below).
- **`svd_report`**, read only under `Fix`: `Warn` emits one warning per rung
  taken, naming the layer, the block shape, the kernel and what verification
  found, so a run rescued on every bond reads as one; `Silent` emits none. Every
  fix is counted either way.

> **Warning:** `SvdRejection::Ignore` reports nothing: no exception, no warning and
> no note that it is in force. Amplitudes, counts and expectation values can all be
> wrong. Only `ignored_rejection_count()` above zero and the empty fidelity figures
> tell.

Each other setting that is not its default emits a short one-time note per MPS
layer saying it is in force. `MPSSimulator::Options` carries the same fields, with
`svd_method` and `canonical_form`, and copies them onto every chain it builds.

That identity is an equality for a true truncated SVD, so the allowance above
the discarded weight is only the backward error a stable SVD is entitled to.
The bound is stated in the amplitude domain,
`‖M − U·S·V†‖_F ≤ sqrt(Σ discarded σ²) + c·N·eps·‖M‖_F` with `N` the larger
matrix dimension, and applied by squaring the right-hand side whole.

Both halves earn their place. Sizing the backward-error term tightly matters
because a factorisation can reconstruct its input to a few parts in `10⁸`,
which is nowhere near backward-stable yet is orders away from producing a NaN;
a looser gate accepts it, and the resulting state carries a norm error while
its Schmidt directions stay exact, which no downstream check would catch.
Keeping the bound in the amplitude domain matters because squaring it termwise
would drop the cross term. Under heavy truncation the residual and the discarded
weight are two large nearly-equal quantities arrived at by different routes, so
their difference carries first-order rounding, and a purely squared bound would
reject sound factorisations there. The cross term vanishes as the discarded
weight does, so a bond that truncated nothing still faces the strict bound.

`max_verify_residual_excess()` reports what the gate actually admitted.
`truncation_error()` counts the weight truncation chose to drop, meaning the
directions the weight budget or the bond cap rejected, and is committed only
after verification. The verification costs roughly one extra rank-slice matrix
multiply per two-qubit gate.

`truncation_error()` accumulates across every split, so it grows with the
number of splits a run performs and two runs are comparable only when they
perform the same ones. Each term is the absolute weight its split threw away. A
split taken in canonical gauge discards that weight from the state, whose norm
its block then carries, so on a chain with no collapse, no normalisation and no
absorbed profile the total equals how far `norm_sq()` has fallen since the chain
was built, to rounding. Under `CanonicalForm::Auto` the splits that run in place
contribute weight at their blocks' rounding level instead.

It is a weight, not a fidelity. How close the chain is to the state an
untruncated run would hold is what `fidelity_estimate()` and
`fidelity_lower_bound()` report (see [Fidelity Figures](#fidelity-figures)), and
those are the figures to compare one bond cap against another with.

The reconstruction residual that decides whether a factorisation is accepted is
computed in a translation unit compiled under strict IEEE floating-point, whichever
kernel produced it. The residual subtracts two nearly identical matrices, and one
computed too small would admit exactly the factorisations the check exists to
reject.

**Ladder observability**. A rescued split is reported through the warning
channel and is otherwise indistinguishable from a clean one, since both yield valid
tensors. The counters on `MPSState` are the record of how often it happened
and what it cost:

- `svd_call_count()`: bond splits performed, one per call into the truncation
  routine. This is the denominator; a rescue count means nothing without it.
- `jacobi_rescue_count()`: splits where the selected kernel's factorisation
  failed verification and autonne's `Jacobi` produced the accepted slice.
- `gram_fallback_count()`: splits where the Gram route produced the slice,
  after the selected kernel and the Jacobi rescue both failed. A rung is
  counted when it produced the split, because a split no permitted rung
  produces throws.
- `ignored_rejection_count()`: splits `SvdRejection::Ignore` used unverified.
  The rung that produced each is counted as well, and one such split withdraws
  both fidelity figures.
- `floor_rejected_weight()`: the Gram route's own cost, summed over the splits
  it rescued: singular weight below its validity floor (see the rebuild section
  below). It is not truncation and is kept out of `truncation_error()` and
  `fidelity_estimate()`; `fidelity_lower_bound()` counts it, so the bound stays
  a bound. Zero unless some split took the Gram rung.
- `max_verify_residual_excess()`: the worst factorisation error verification
  accepted, as a fraction of $\lVert M \rVert_F^2$, maximised over splits. The Frobenius
  identity holds with equality for a true truncated SVD, so this reports the
  excess over that ideal rather than the raw residual, and a healthy run sits
  near the square of machine epsilon. It says how close a run came to being
  rescued, and how much error the accepted route let through when it was not.
  Under `SvdRejection::Ignore` it also covers the splits used unverified, and
  reads infinite when one of them could not be measured.
- `svd_time_ns()`: nanoseconds spent in the truncation routine, over the same
  splits `svd_call_count()` counts. The interval covers the factorisation, the
  verification deciding whether to accept it, and any Gram rescue verification
  forced, and stops before this layer copies the factors into its own storage
  convention. It is therefore an upper bound on what a faster SVD kernel could
  remove rather than an estimate of it: verification costs roughly one extra
  rank-slice matrix multiply per split and survives any change of kernel, as
  does a rescue. A split that threw contributes nothing, having no result to
  profile.

A run with both rescue counts at zero never distrusted its kernel. A nonzero
count is not an error: it is the containment working.

The warning channel reports every rescue, and collapses identical messages the
way it collapses every repeated warning (see the
[validation reference](validation.md)): the
first occurrence of a message is delivered at once, and later identical ones
arrive as a single repeat count at the next `flush_warnings()`.
`MPSSimulator::run()` flushes when it returns. A caller driving an `MPSState` or
a `QuditMPS` directly calls `flush_warnings()` to receive the counts. Rescues of
blocks with the same layer, shape and cause produce identical messages, so the
number of warning lines is not the number of rescues; `jacobi_rescue_count()`
and `gram_fallback_count()` are.

A rescue warning under `Fix` needs no action from a caller. The tensor that
continues has passed verification, and a split no permitted rung can serve
throws instead of continuing. The warning matters only to someone developing the
kernel that declined (autonne or Eigen) or Lindblad itself. Under the default `BDC`, some
blocks are declined and served by the `Jacobi` rung, mostly from qudit chains
at `d = 3`, and which blocks depends on the compiler.

Every figure covers every split the chain has taken, including those from
`rebuild_from_statevector` below. They describe the state rather than the route
that produced it, so a chain rebuilt part way through a run still carries what
the gates before the rebuild cost.

**Folding one chain's figures into another**.

```cpp
void MPSState::absorb_profile(const MPSState& other);
```

Adds `other`'s tallies to this chain's and takes the larger of the two worst
residuals. The tensors, the register width, the cap, the cutoff and the
kernel selection are untouched, so afterwards the chain reports splits it did
not itself perform, exactly as one chain performing both sets would have.

It is what makes the figures on the chain `MPSSimulator::run` returns cover
every split the run performed on every path. Mid-circuit measurement,
feedforward or a RESET that can change the state, at nonzero shots,
re-simulates per shot, each trajectory on a chain of its own; each trajectory
absorbs the figures the run has gathered so far and becomes the returned chain,
so what comes back is the last trajectory in every respect, carrying the totals
of all of them. An unobserved run of several shots computes the stretch before
the first MEASURE, RESET or conditioned instruction once (see
[Execution Semantics](#execution-semantics-frozen-in-r112)), and its splits are
counted once, as performed. `truncation_error()` read there is
everything the run discarded rather than the returned tensors' own history,
which is the accumulate-rather-than-reset contract above applied across
trajectories. So `svd_time_ns()` against the run's wall clock is the share bond
splitting took of the whole run, whichever path it ran on.

**Rebuilding a chain from dense amplitudes**.

```cpp
void MPSState::rebuild_from_statevector(const Statevector& sv);
```

The inverse of `to_statevector()`: replaces the chain with the factorisation of
`sv` by sequential SVD, one truncated split per bond, keeping this state's qubit
count, bond cap and cutoff. It is the route every dense fallback takes, and the
route a supplied initial state is factorised through.

The bond cap still applies, so a state needing more bonds than the cap holds is
truncated rather than refused: that is what running at this cap means, and the
discarded weight is added to `truncation_error()`. Throws
`std::invalid_argument` when `sv` does not cover the same number of qubits as the
chain.

Weight the Gram route's validity floor rejected is reported separately from
`truncation_error()`, as `floor_rejected_weight()`, because it is not
truncation. Forming the Gram matrix
squares the condition number, so a singular value that is exactly zero in the
input returns at the scale of the square root of machine epsilon and carries
weight that was never in the matrix. Counting that as truncation error would
report a bond which discarded nothing as having lost something. The floor is
`sqrt(c·n·eps)·σ_max` with `n` the Gram dimension and `c` the same slack the
verification grants: the top of the band the eigensolver's own error bound
lets a null direction return in, so noise cannot pass as a direction, and a
real singular value below it is one the route could not have resolved. Because
the route cannot tell the two apart, `fidelity_lower_bound()` counts the
floored weight as removed while `fidelity_estimate()` does not. The route is a
rung only when `svd_accept_gram` is on.

The counters accumulate over the state's lifetime and are not reset by gate
application. Reconstruction from a statevector runs the ladder like any other
split, through the kernel `svd_method` selects, and advances every counter.

**Complexity**:
- **Space**: $O(n \cdot \chi^2)$ where $\chi$ = max bond dimension (typically 16–256)
- **Time per gate**: $O(\chi^2)$ for single-qubit, $O(\chi^3)$ for two-qubit (the
  contraction and the SVD of a $2\chi \times 2\chi$ block), plus $O(\chi^3)$ per
  step whenever the orthogonality centre moves first
- **Accuracy**: Controlled by $\chi$ and `cutoff`; larger $\chi$ = more accurate

**Truncation rule**. `cutoff` is the maximum fraction of total weight
$\sum \sigma^2$ that a bond truncation may discard. It is not a magnitude
threshold: a bare singular value is never compared against it. Truncation keeps
the largest $k \le \chi$ singular values such that the discarded weight stays
within `cutoff` of the total.

A magnitude threshold asks a question whose answer depends on the scale of the
matrix and on how the target rounded its way there, so the same state could
carry a different bond dimension on a different CPU. A weight fraction is
scale-free and bounds the physical error directly. Note it is a ceiling rather
than a quota: where a spectrum has a clean gap between real content and
numerical noise, nothing extra is discarded and the retained bond dimension is
unchanged.

The default, `MPS_DEFAULT_CUTOFF` (`1e-16`, in `lindblad/types.hpp`), sits at
the relative accuracy to which a double-precision sum of weights is known. At
that value a split removes exact rank deficiency and weight its block's own
total cannot distinguish from rounding, and does not compress; a caller who
wants compression raises it. The qudit layer's `svd_cutoff` means the same thing
and has the same default.

### Canonical Form

A bond split truncates on the singular values of a two-site block, and those
are the state's Schmidt coefficients only when the chain is in mixed canonical
form centred on the block: every site to its left left-orthonormal, every site
to its right right-orthonormal. In any other gauge the block's spectrum is
weighted by the rest of the chain, so a cap or a cutoff applied to it keeps and
drops the wrong directions, and the weight it reports discarding is not a
fraction of the state.

**The open span**. Each chain keeps two site indices, reported by `open_span()`
as `{lo, hi}`:

- every site left of `lo` is left-orthonormal: reshaped as a
  $(2\chi_L) \times \chi_R$ matrix $A$, $A^\dagger A = I$
- every site right of `hi` is right-orthonormal: reshaped as a
  $\chi_L \times (2\chi_R)$ matrix $A$, $A A^\dagger = I$
- the sites in between carry no guarantee

`{c, c}` is mixed canonical form centred on `c`: the whole norm sits in site
`c`, and a two-site block at `c` holds the Schmidt coefficients at its bond. A
new chain is `|0...0>` with its centre on site 0.

**Moving the centre**. The centre moves by a thin QR of a site (rightward, the
$R$ factor multiplied into the next site) or a thin LQ (leftward, the $L$ factor
multiplied into the previous one). Both are exact and never truncate, so moving
the centre changes the gauge and never the state, and neither touches the
truncation total, the fidelity figures or the SVD counters. A bond wider than
the rank its neighbouring site can carry is trimmed to that rank on the way,
which is also lossless.

```cpp
void canonicalize(int site);           // centre to `site`; open_span() becomes {site, site}
std::pair<int, int> open_span() const;
```

**When a split moves the centre first**. `canonical_form`, shared with the
qudit MPS and declared in `lindblad/types.hpp`:

- `CanonicalForm::Always` (default): before every split, so every truncation
  acts on Schmidt coefficients and the bond dimensions do not depend on whether
  the cap is binding
- `CanonicalForm::Auto`: only before a split that can discard real weight,
  meaning one whose block's rank bound $\min(2\chi_L, 2\chi_R)$ exceeds
  `max_bond_dim` so the cap can bind, and every split once `cutoff` is above
  `MPS_DEFAULT_CUTOFF`. Any other split runs where the chain stands and skips
  the QR steps. Its truncation is still sound, since it drops only exact rank
  deficiency (the same in every gauge) and weight below the resolution of its
  block's total, but it keeps too much: a direction that is rounding noise in
  the state can carry real weight in a block weighted by an uncentred
  environment, and survives the cutoff there

That surplus is why `Always` is the default. The bonds `Auto` keeps grow wider
than the state needs, and the extra rank costs more in every later split than
the QR steps saved. On a 16-qubit brickwork at a cap that truncates nothing,
`Auto` ends with a middle bond of 256 where `Always` ends with 143, at the same
fidelity to $10^{-14}$, and takes 1.9x as long. Where the cap binds (the
24-qubit brickwork at $\chi$ = 8 to 64) the two agree to within a few percent.
`Auto` stays selectable for a workload that measures otherwise.

Either way, a split sends its singular values toward the block the chain
touches next, so a SWAP chain finds the centre already in place at each step.

Measurement, reset and terminal sampling move the centre under both policies,
because each reads one site's marginals and that is a local read only at the
centre. Reads that do not move it (`probabilities_single`, `norm_sq`, the bond
spectrum behind the entropy observer) contract only the open span, so they are
cheapest with the centre where they look.

**Replacing the chain**.

```cpp
const std::vector<MPSTensor>& tensors() const;
void set_tensors(std::vector<MPSTensor> sites);
```

`set_tensors` validates before replacing anything: the count must equal
`n_qubits`, every bond must be at least 1 with the two outer ones exactly 1,
neighbouring bonds must agree, each data array must hold
`bond_left * 2 * bond_right` entries, and every entry must be finite. It throws
`std::invalid_argument` naming the first violation and leaves the state as it
was. Nothing is assumed about a chain built by hand, so the open span becomes
the whole chain, and the first operation that needs the centre pays the QR
steps to find it. The fidelity figures reset to exact, since the chain handed in
is what later truncation is measured against; assigning a whole `MPSState`
instead keeps them. The SVD counters and `truncation_error()` are untouched.

### Fidelity Figures

```cpp
std::optional<double> fidelity_estimate() const;
std::optional<double> fidelity_lower_bound() const;
```

Both answer how close the chain is to the state an untruncated run would hold,
as a fidelity $|\langle \text{exact} | \text{chain} \rangle|^2$ between the two
normalised states. Each split $k$ contributes its discarded fraction
$\varepsilon_k = \text{discarded}_k / (\text{kept}_k + \text{discarded}_k)$,
which for a split in canonical gauge is the fraction of the state it removed.

- `fidelity_estimate()` is $\prod_k (1 - \varepsilon_k)$, the standard figure
  (Zhou, Stoudenmire and Waintal, Phys. Rev. X 10, 041038, 2020), accurate in
  practice. It is **not a bound**: the true fidelity can lie on either side of
  it. Two rotations by $a$, each followed by a truncation back onto $|0\rangle$,
  keep $\cos^2 a$ per split, so the product is $\cos^4 a \approx 1 - 2a^2$,
  while the true fidelity is $\cos^2 2a \approx 1 - 4a^2$
- `fidelity_lower_bound()` is $\max(0, 1 - \Delta^2/2)^2$ with
  $\Delta = \sum_k \delta_k$ and $\delta_k = \sqrt{2 - 2\sqrt{1 - \varepsilon_k}}$,
  the exact distance a split moves the normalised state. Gates between splits
  are unitary and move both states alike, so by the triangle inequality the
  exact and truncated states are within $\Delta$. When every split is canonical
  the true fidelity cannot fall below the bound (the last rule below covers
  `CanonicalForm::Auto`). On the example above it is $1 - 4a^2$ to leading order

Rules:

- Both read 1 on a new chain and after `set_tensors()`. Both describe normalised
  states, so `normalize()` changes neither
- Both are **empty** once a measurement or reset has collapsed the chain
  (`measure_qubit`, `measure_sequential`, or a MEASURE or RESET in a run), and
  stay empty: projection renormalises the exact and the truncated state by
  different factors, so neither figure describes the pair afterwards. On the
  per-shot path of `MPSSimulator::run` the returned chain has collapsed, so both
  are empty there
- Both are **empty** once a gate that is not unitary has been applied, and stay
  empty: the bound is derived for unitary gates between splits (see
  [Unchecked Gates](#unchecked-gates) for how the chain knows)
- `rebuild_from_statevector` counts its splits like any other; they are
  canonical by construction
- Both are **empty** once `SvdRejection::Ignore` has used a factorisation that
  failed verification, and stay empty: they describe truncation, and that
  split's error is not truncation
- Weight the Gram route's floor rejected counts toward the bound, which treats
  it as removed, and not toward the estimate
- `absorb_profile` does not fold them: they describe the returned tensors' own
  history, where `truncation_error()` describes the run's splits
- A split `CanonicalForm::Auto` runs in place contributes its fraction of the
  block rather than of the state; by the rule above that fraction is at most
  `MPS_DEFAULT_CUTOFF`. Under `CanonicalForm::Always` every split is canonical
  and the bound is rigorous throughout

### Loss Limit

A chain that needs more bonds than `max_bond_dim` allows is truncated, and its
counts move away from the exact ones. The **loss** of a chain is the estimated
share of the state its splits have discarded,
$1 - \prod_k (1 - \varepsilon_k)$, from 0 (nothing) to 1. Read it with
`MPSState::discarded_share()`. It is $1 -$ `fidelity_estimate()` while that figure
exists, and it stays defined after a collapse, where it still says how much
truncation took.

`MPSSimulator::Options` limits it:

```cpp
double max_loss = MPS_LOSS_DEFAULT;               // 0.01
LossResponse loss_response = LossResponse::Warn;  // Throw, Warn or Ignore
```

- `max_loss` is any value in $[0, 1]$. Three are named: `MPS_LOSS_STRICT`
  ($10^{-6}$), `MPS_LOSS_DEFAULT` (0.01) and `MPS_LOSS_LENIENT` (0.1). A value
  outside the range, NaN included, is refused with `InvalidArgument` before the
  first gate. A loss equal to the limit is accepted, and 1 accepts any loss
- `LossResponse::Throw` stops the run at the instruction that passed the limit,
  with `RuntimeFailure`; the partial run is kept as for any failure during a run
- `LossResponse::Warn` (default) finishes the run and then emits one warning with
  the loss and the limit
- `LossResponse::Ignore` says nothing, however much was discarded

> **Warning:** under `LossResponse::Ignore` the counts can be badly wrong with no
> exception, no warning and no note that the setting is on. The only trace is
> `Result::loss`, so read it before you trust the answer.

Whatever the response, the result carries the figures:

- `Result::loss`: the largest loss of any chain the run evolved
- `Result::shots_over_max_loss`: how many shots had a loss over `max_loss`

Rules:

- Where one pass serves every shot, all shots share its loss, so the count is 0 or
  the number of shots. With `shots == 0` the run's one chain counts as 1
- Where every shot evolves a chain (mid-circuit measurement, feedforward, reset),
  the run is judged by its worst shot. One bad shot in a thousand is enough to
  warn, and the count says how many there were. `Throw` names the lowest-numbered
  shot over the limit, whatever the team
- What seeding the run from a wider state discards counts, and a chain given as
  the starting state brings its own loss
- The loss is an estimate and not a bound. The limit is not compared with
  `fidelity_lower_bound()`, which reaches 0 on circuits whose counts are still
  nearly all right

### Gate Application via SVD

**Single-qubit gate on site $i$**: the 2x2 matrix is contracted into the
physical index of $M_i$. No SVD and no bond change, and the open span is left as
it is, because a unitary on the physical index preserves both
orthonormalities. A matrix that is not unitary on a site outside the open span
widens the span over that site instead (see [Unchecked Gates](#unchecked-gates)).

**Two-qubit gate on sites $(i, i+1)$** (adjacent):

1. When `canonical_form` calls for it (see [Canonical Form](#canonical-form)),
   move the orthogonality centre onto the pair first
2. Contract tensors: `M_i @ bond @ M_{i+1}` → rank-4 tensor. The contraction is
   a single zero-copy Eigen GEMM: the MPSTensor data is already contiguous
   row-major in the needed $(\text{bond}_L \cdot 2) \times \chi$ and
   $\chi \times (2 \cdot \text{bond}_R)$ shapes.
3. Apply $U$ gate to physical indices
4. Reshape to matrix and perform SVD (backend per `svd_method`): $U = L \cdot S \cdot R^\dagger$
5. Truncate singular values: keep only $\chi$ largest with sum $\geq (1 - \text{cutoff})$
6. Absorb $S$ toward the block the chain touches next and keep the isometry on
   the other side: $M_i = L$, $M_{i+1} = S R^\dagger$ by default, and the mirror
   image inside a SWAP chain moving left. The site holding $S$ joins the open
   span, and the isometry leaves it when nothing beyond it was in the span
7. Update bond dimension, the truncation total and the fidelity figures

**Non-adjacent gates**: Apply SWAPs to move gates adjacent, then apply gate, then SWAP back. Each split sends its singular values toward the next block, so when splits move the centre it is already in place at each step.

**Arbitrary `UNITARY` gates** (R.1.10.7 — direct tensor dispatch for 1q and 2q):

- **1-qubit UNITARY**: contracts the 2x2 matrix directly into one site tensor
  via `MPSState::apply_single_qubit_gate`. No SVD, no full statevector
  conversion. Memory cost is bounded by the bond dimension and independent
  of `n_qubits`.
- **2-qubit UNITARY**: contracts the 4x4 matrix into the two-site tensor via
  `apply_two_qubit_gate`, followed by a truncated SVD bounded by `max_bond_dim`
  and `cutoff`. Non-adjacent qubit pairs are handled by the existing swap
  network. `apply_two_qubit_gate` takes its matrix in the project convention,
  as `apply_unitary` does: bit 0 of the row and column index is the first
  qubit argument. The circuit's matrix is therefore passed as it stands, and
  the primitive bit-reverses it once into the MSB-first order its two-site
  contraction reads.
- **3+ qubit UNITARY**: falls back to the statevector path —
  `to_statevector()` → `gates::apply_unitary` → `rebuild_from_statevector`. The
  rebuild is a sequential SVD, one truncated split per bond, and the weight each
  split discards is added to `truncation_error()` rather than replacing it, so
  the figure covers everything the chain has lost rather than only the last
  thing that lost it. The fallback
  is bounded by the chain's dense limit, `qubit_limit`: 25 qubits under
  `QubitLimit::Enforce`, 31 under `QubitLimit::Lift`. A wider register is
  refused before the first gate, naming the offending UNITARY, its width and
  the limit, and each fallback is checked against the run's memory cap before
  it allocates. Decompose >2q unitaries into 1q/2q factors for wider
  registers.

### Unchecked Gates

Every read of the chain (the norm, a marginal, a measurement, a sample) is taken
at the orthogonality centre, trusting every site outside the open span to be
orthonormal, and the [fidelity figures](#fidelity-figures) are derived for
unitary gates between splits. Both rest on each gate being unitary, so after
every gate the chain needs to know whether the matrix it applied is unitary to
`DEFAULT_PHYSICAL_ATOL`. When it is not:

- a single-qubit gate on a site outside the open span widens the span over that
  site, so the next move of the centre sweeps it and later reads are correct
- any gate empties the fidelity figures

The matrix is applied exactly as given either way, and nothing is reported:
this is the chain keeping its own records, not a judgement of the operand.

Where the answer comes from depends on the policy the matrix arrived under:

| Policy | Where the answer comes from |
|---|---|
| `Throw`, `Warn`, or any `Repair::Attempt` | the policy's own measurement (the repaired matrix, when it repaired) |
| `Ignore` with `Repair::None` | the chain's `unchecked_gates` setting |

```cpp
enum class UncheckedGates { Track, AssumeUnitary };

UncheckedGates MPSState::unchecked_gates = UncheckedGates::Track;
UncheckedGates QuditMPS::unchecked_gates = UncheckedGates::Track;
UncheckedGates MPSSimulator::Options::unchecked_gates = UncheckedGates::Track;
```

- `Track` (the default) measures the matrix for the chain's records. The caller
  asked for the operand not to be judged, not for later reads to be wrong
- `AssumeUnitary` measures nothing and takes the matrix to be unitary. It is the
  cheapest route, for a caller who knows their matrices are unitary; if one is
  not, the chain's reads and fidelity figures come out wrong, and choosing this
  setting accepts that

`MPSSimulator` copies its setting onto every chain a run builds. Inside a run
the gates the simulator builds itself (named gates, the decompositions of
three-qubit gates, a RESET's flip) are unitary by construction and are never
measured, and a circuit's own `unitary()` matrix is judged for the records under
its instruction's policy, as the table above says. A collapse is not a gate: the
projection onto an outcome empties the fidelity figures under either setting.

### Measurement

Every measurement reads a qubit at the orthogonality centre, where its raw
marginals $\langle\psi|P_k|\psi\rangle$ are the squared norms of its site's two
physical slices. Every draw is from those marginals divided by their sum, the
chain's own normalised distribution, so a chain whose norm truncation has
lowered is measured as the state it holds. A chain with no norm, zero or
non-finite, is refused with `std::runtime_error` before anything is drawn, on
the threshold `normalize()` refuses at, so the caller's generator is left as it
was.

**One qubit**.

```cpp
int MPSState::measure_qubit(int qubit, std::mt19937_64& rng);
```

Moves the centre to `qubit`, draws one uniform from `rng`, and collapses the
chain onto the outcome (returned as 0 or 1): the other slice is zeroed and the
site divided by the square root of the outcome's marginal, which leaves the
state with unit norm and `open_span()` at `{qubit, qubit}`. A MEASURE in a run
and the first half of a RESET are this call. Throws `std::out_of_range` for a
qubit outside the register, and `std::runtime_error` for a chain with no norm.
The fidelity figures become empty.

**Sequential measurement** (`measure_sequential(rng)`), physically realistic:

1. Move the centre to qubit 0
2. Measure it as above, collapsing the chain onto the outcome
3. Step the centre one site right by a QR and repeat for qubit 1, 2, ...

A full bitstring costs $O(N \cdot \chi^3)$ with no environments, draws one
uniform per qubit, and is returned with qubit 0 as the rightmost character. A
chain with no norm is refused before the first draw.

**Terminal sampling**. With the centre on qubit 0, every other site is
right-orthonormal, so the environment right of any qubit is the identity and a
shot needs only a row vector $v$ on the bond left of the current qubit: $w_p =
v A_q[p]$, the outcome drawn from $|w_0|^2$ and $|w_1|^2$, then $v \leftarrow
w_{\text{out}} / |w_{\text{out}}|$. When the run samples this way (see
[Choosing the Sampling Path](#choosing-the-sampling-path)), it moves the centre
of the returned chain to qubit 0 once (a gauge change: the state is unchanged)
and samples every shot read-only from it at $O(N \cdot \chi^2)$ per shot, with
nothing precomputed and nothing copied. `MPSSimulator::run` refuses a chain with
no norm before either sampling path draws.

### Choosing the Sampling Path

Terminal sampling has two paths that draw from the same distribution, the
chain's own normalised one, $|a_k|^2$ divided by `norm_sq()`, so `MPSSimulator::run`
picks whichever is cheaper for the chain it holds and the shots requested. For a
truncated chain, whose `norm_sq()` sits below 1 by what the splits discarded,
both paths still draw that distribution. Both costs follow from the bond profile, so the
choice is made before either runs:

- **Dense**: contract the chain into $2^n$ amplitudes once
  (`to_statevector()`), then draw every shot from them at almost no cost. The
  contraction costs about $\sum_q 2^{q+1} \chi_L(q) \chi_R(q)$
  multiply-accumulates.
- **MPS sampler**: the vector walk above, about $\sum_q \chi_L(q) \chi_R(q)$
  units of work per shot.

The dense path is chosen when its contraction costs no more than
`shots` walks, with one unit of walk weighted at 1.8 multiply-accumulates (the
measured ratio: 2.1 ns against 1.2 ns, medians over brickwork circuits at
$n$ = 14 to 24 and $\chi$ = 8 to 64). Small registers at high shot counts go
dense; wide registers and low shot counts go through the sampler. On an
8-layer brickwork at $\chi$ = 64 the break-even is about 400 shots at 16
qubits and about 3900 at 20.

The dense path also allocates the $2^n$ amplitudes, where the sampler's memory
follows the bond dimension, so it is taken only while those amplitudes (16
bytes each) fit in one last-level cache instance, as reported by
`hw::llc_bytes()` (4 MiB when detection reports none). On a part with 32 MiB of
L3 per instance that allows $n \le 21$. Wider registers always use the
sampler, whatever the shot count.

`to_statevector()` and every dense fallback stop at the chain's dense limit,
`max_mps_dense_qubits(qubit_limit)`: 25 qubits (about 512 MiB of amplitudes)
under `QubitLimit::Enforce`, 31 under `QubitLimit::Lift`. The limit under `Lift`
is lower than the statevector's because the fallback rebuilds the chain by
factorising a $2 \times 2^{n-1}$ block, and the factorisation takes its
dimensions as `int`. The dense sampling path stays within 25 qubits whatever
the limit, since it only chooses between two samplers.

### Measurement Normalization

A collapse happens at the centre, where the site carries the state's whole norm.
The squared norm of the kept slice is therefore the outcome's raw marginal, and
dividing that one site by its square root renormalises the whole state. Every
later qubit's marginals are then conditional on the outcomes before it, because
the chain has already collapsed onto them.

### Conversion to Exact Statevector

For small systems, convert back to statevector via boundary contraction:

```cpp
Statevector MPSState::to_statevector() const {
    // Contract all tensors: M_0 @ M_1 @ ... @ M_{n-1}
    // O(n * chi^3) time, O(2^n) space
    // Throws past the chain's dense limit: 25 qubits, or 31 under QubitLimit::Lift
}
```

### Workflow

```cpp
#include "lindblad/simulators/mps_sim.hpp"

#include <cstdio>

using namespace lindblad;

// `circuit` is any QuantumCircuit ending in terminal measurements.
MPSSimulator sim;  // options.canonical_form = Always, options.svd_method = BDC
auto result = sim.run(circuit, /*max_bond_dim=*/64, /*shots=*/1024, /*seed=*/42);

// result.counts holds the bitstrings (qubit 0 rightmost). The chain behind
// them is result.final_state; what the bond cap cost it, as fidelities against
// the untruncated state, is empty only when a mid-circuit measurement collapsed
// the chain.
const MPSState& chain = result.final_state;
if (const auto bound = chain.fidelity_lower_bound()) {
    std::printf("fidelity >= %.6f (estimate %.6f), max bond %d\n", *bound,
                *chain.fidelity_estimate(), chain.current_max_bond_dim());
}
```

`MPSSimulator` takes nothing but its `Options`: the chain is built inside
`run()`, and the register width comes from the circuit. Note the argument
order, `run(circuit, max_bond_dim, shots, seed)`, which differs from the other
simulators' `run(circuit, shots, seed)`.

### Use Cases

- Approximate simulation of large-scale circuits (20–40+ qubits)
- Research into entanglement dynamics and scaling
- Benchmarking approximate methods against classical baselines
- Analysis of weakly-entangled states (shallow circuits, product states)

### Limitations

- Approximate: truncation error grows with depth and entanglement
- Non-trivial configuration (choosing $\chi$, `cutoff` for target accuracy)
- Slower than statevector for small systems (overhead of SVD)
- Two-qubit gates require adjacency (need SWAPs for non-local gates)
- **Known accuracy gap at scale (targeted R.1.13.2)**: some high-entanglement
  circuits lose accuracy even when the bond dimension is theoretically exact for
  the register size. Concretely, Shor's 13-qubit period-finding circuit for
  $N = 15$ does not recover the order on the MPS backend at `max_bond_dim = 64`
  (which is the *exact* bond dimension for any 13-qubit state, since the maximum
  Schmidt rank across any cut is $2^6 = 64$), whereas the statevector backend
  does. The wide-`PERMUTATION` oracle fallback is verified exact at 4 and 8
  qubits, so this is a scale-specific defect under investigation, not a
  truncation limit. Until it is fixed, use the statevector or density-matrix
  backend for exact results on deep, highly-entangling circuits.

### Parameters

- **max_bond_dim** ($\chi$): Controls truncation; typical range 16–512
  - Larger $\chi$ = more accurate but slower and more memory
  - $\chi = 2^n$ recovers exact simulation
  - Must be at least 1. `MPSState` and `MPSSimulator::run` reject a smaller
    value with `std::invalid_argument`: a retained rank of zero keeps no
    singular values at all, and left unchecked it reaches the truncation step
    indistinguishable from a numerically corrupt spectrum. Note that
    `MPSSimulator::run(circuit, max_bond_dim, shots, seed)` takes the bond
    dimension where `StatevectorSimulator::run(circuit, shots, seed)` takes the
    shot count
- **cutoff**: the fraction of total singular weight ($\sum \sigma^2$) a bond
  split may discard; default `MPS_DEFAULT_CUTOFF` (`1e-16`) on `MPSState`
  - A weight fraction, not a magnitude threshold: no bare singular value is
    compared against it, so the same state carries the same bond dimension on
    every CPU
  - The budget is a ceiling: on a spectrum with nothing between the noise and
    the budget, nothing extra is discarded
- **svd_method** (`SVDMethod`, default `BDC`): the kernel every bond split asks
  for first; `Jacobi`, `EigenBDC` and `EigenJacobi` are selectable (see the
  kernel table under `MPSState`). Set on `MPSSimulator::options` for `run()` or on an
  `MPSState` driven directly
- **svd_rejection** (`SvdRejection`, default `Fix`): what a factorisation the
  verify rung rejects gets: repaired down the ladder (`Fix`), the end of the run
  (`Throw`), or used as it is, unverified and with nothing reported (`Ignore`)
- **svd_accept_gram** (`bool`, default `false`): whether the Gram route is the
  ladder's last rung
- **svd_report** (`SvdReport`, default `Warn`): whether a fix is
  reported, one warning per rung (identical warnings collapse into a repeat
  count), or only counted (`Silent`)
- **canonical_form** (`CanonicalForm`, default `Always`): which bond splits
  first move the orthogonality centre onto their block; `Auto` moves it only
  where truncation can bind (see [Canonical Form](#canonical-form)). Set on `MPSSimulator::options` for
  `run()` or on an `MPSState` driven directly
- **max_loss** (`double`, default `MPS_LOSS_DEFAULT`, 0.01) and **loss_response**
  (`LossResponse`, default `Warn`): how much of the state truncation may discard,
  and what happens past it (see [Loss Limit](#loss-limit)). Set on
  `MPSSimulator::options`
- **qubit_limit** (`QubitLimit`, default `Enforce`): the chain's dense limit,
  25 qubits under `Enforce` and 31 under `Lift`, which a gate over three or
  more qubits, `MCX` with more than two controls, `MCP`, `PERMUTATION` and
  `to_statevector()` need (see [QubitLimit](failures.md#qubitlimit)). Set on
  `MPSSimulator::options` for `run()`, which copies it onto every chain it builds, or on
  an `MPSState` driven directly
- **max_parallel_threads** (`int`, default `0`, OpenMP's own limit): the most
  OpenMP threads the run may use. A chain's gates run on one thread, so what it
  caps is the shot loops. A negative value is refused with `InvalidArgument`
- **threading_costs** (`ThreadingCosts`, default unset): what an automatic shot
  team is sized from in place of measuring the machine (see
  [Threading Costs](#threading-costs)). A set value that is not coherent is
  refused with `InvalidArgument` before the first gate
- **prefix_reuse** (`PrefixReuse`, default `Hardware`): whether a per-shot run
  evolves the stretch before its first MEASURE, RESET or conditioned instruction
  once, into a chain every shot copies. A chain is small beside the gates it
  saves, so `Hardware` and `Manual` both take it; `Off` reruns the stretch in
  every shot, with the same counts, and the profile then counts its splits once
  per shot
- **max_memory_mb** (`uint64_t`, default `0`, automatic): the run's memory cap
  (see [The memory cap](failures.md#the-memory-cap)). An MPS run has no fixed
  footprint to refuse up front; every two-site update, dense fallback, dense
  sampling pass and observer conversion is checked against the cap before it
  allocates, and going over raises `RuntimeFailure` naming the shot and
  instruction
- **max_parallel_shots** (`int`, default `0`, automatic): how many threads a
  run's shots run on (see [Execution Semantics](#execution-semantics-frozen-in-r112)).
  `1` is serial and `k >= 2` is at most `k` threads, never more than the run has
  chunks of shots nor than `max_parallel_threads` allows. It covers the trajectories of a circuit with mid-circuit
  measurement, feedforward or a RESET, where every shot evolves a chain of its
  own, and the sequential sampling of terminal measurements, where every thread
  reads the one final chain. Automatic grows the team with the run's work, a
  shot's arithmetic times the shots, and starts as soon as a few shots of tens
  of microseconds each are enough to pay for the threads. Measured on a
  24-thread machine, a team of 2 already won at 2 shots of 170 microseconds, and
  trajectory runs of 32 or more shots were 5 to 16 times faster on 24 threads
  than on one. An observer that cannot be cloned (see
  [Observation](observation.md#observers-on-a-shot-team)), or a call from inside
  a parallel region, keeps the trajectories on one thread;
  sampling terminal measurements fires no observer and is not held to one.
  Seeded counts, the returned chain's tensors, its profile tallies and a failed
  run's record are the same whatever the team. A negative value is refused with
  `InvalidArgument`
- **team_settling** (`TeamSettling`, default `Auto`): whether the automatic team
  that samples terminal measurements is settled on the circuit's own runs (see
  [The Sampling Team](#the-sampling-team)). Counts do not depend on it
- **shot_memory** (`ShotMemory`, default `Shrink`): how the shot threads meet
  `max_memory_mb`. A chain grows during a shot, so a trajectory thread is sized
  for the widest chain its bond cap allows: the bond left of site $i$ is at most
  $\min(\chi, 2^i, 2^{n-i})$, plus the larger of one two-site update at the
  widest bonds and, when the shot's gates take the dense fallback, that
  fallback's peak. That bound is what `Shrink` (the default), `SerialIfShort`,
  `Exact` and `FixedShare` measure against the cap, as for the statevector
  simulator, so no run that fits on one thread is refused because of the team.
  The bound is generous for a chain that stays narrow: under a tight cap the team
  can be smaller than the run could have held. A sampling thread holds three
  vectors of the bond dimension and its register. A team that cannot be had is
  refused with `InvalidArgument`. Before the first gate: `Exact` with no team
  named, over the threads the call may start, or for a team of two or more
  inside a parallel region, and an `Exact` or `FixedShare` trajectory team that
  does not fit even when the chain its shots start from is counted as empty.
  Later, leaving a failed-run record: an `Exact` or `FixedShare` team that only
  the size of an evolved chain rules out, since that size is not known until its
  gates have run. For trajectories it is the chain that `prefix_reuse` evolves up to the first MEASURE, RESET or
  conditioned instruction, and with `Off`, one shot or an observed run there is
  none, so the whole check comes before the first gate. For terminal
  measurements it is the final chain, which the sampling threads share
- **shot_counting**, **shot_counting_distinct_fraction**: how a run sampled
  shot by shot keeps its counts, with the modes and the cutoff of the
  statevector simulator (see [Options](#options)). The counts are the same in
  every mode. A fraction that is not 0 and not in (0, 1] is refused with
  `InvalidArgument` before the first gate

## Simulator Selection Guide

| Circuit Property | Simulator | Notes |
|---|---|---|
| Small, pure, arbitrary gates | **Statevector** | Exact, fast, limited to ~25 qubits |
| Clifford-only, any size | **Clifford** | Polynomial scaling, exact |
| Noisy execution | **DensityMatrix** | Integrates Kraus operators, ~10 qubits max |
| Large-scale, weakly-entangled | **MPS** | Approximate, ~30+ qubits, configure $\chi$ carefully |
| Default/Hybrid | **Auto-dispatch** | Detect circuit properties, pick best simulator |

## Integration with Primitives

- **Estimator** uses `StatevectorSimulator` for ideal zero-shot circuits; automatically routes to `DensityMatrixSimulator` when `options.noise_model` is non-ideal or `options.shots > 0`. See [Estimator API](estimator.md) for the routing rules.
- **Sampler** routes to appropriate simulator based on `NoiseModel` (density matrix if noise present)
- **MAQAOA** supports both statevector (direct evolution) and density matrix (noisy path)

## See Also

- [Failures](failures.md): what a failed run throws and keeps
- [Gates API](gates.md) — Gate implementation details and optimization
- [Statevector API](statevector.md) — Aligned memory layout and measurement
- [Operators API](operators.md) — Pauli string and sparse operator representations
- [Noise API](noise.md) — Kraus channels and NoiseModel construction
- [Estimator API](estimator.md) — Expectation value computation using simulators
- [Sampler API](sampler.md) — Bitstring sampling via simulator backends
