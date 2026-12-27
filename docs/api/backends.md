# LocalBackend API Deep Dive

This page documents the public `lindblad::backends::LocalBackend` API for executing quantum circuits on local simulators.

## Header and Namespace

- Header: `include/lindblad/backends/local_backend.hpp`
- Namespace: `lindblad::backends`

## Overview

`LocalBackend` provides a unified, high-level interface to all local quantum simulators (Statevector, DensityMatrix, Clifford, MPS). It automatically selects the optimal simulator based on circuit properties and configuration, simplifying execution workflows.

## `BackendResult`

Unified result type returned by `run()` and `run_batch()`.

Fields:

- `counts`: bitstring → count histogram (executed shots)
- `simulation_time_seconds`: wall-clock execution time
- `backend_name`: the backend's own name, always `"lindblad_local_simulator"`
- `simulator`: the `SimType` that ran, never `AUTO`; `to_string` gives its name
- `shots`: number of samples collected
- `loss`: on MPS, the estimated share of the state truncation discarded, from 0
  to 1, in the worst shot where each evolves a state of its own; 0 on the other
  simulators, which discard nothing (see [Loss Limit](simulators.md#loss-limit))
- `shots_over_max_loss`: how many shots lost more than `Config::max_loss`
- `fidelity_estimate`, `fidelity_lower_bound` (`std::optional<double>`): the
  final chain's [fidelity figures](simulators.md#fidelity-figures). Empty when the
  simulator was not MPS, and on MPS after a mid-circuit measurement, a reset or a
  gate that is not unitary; `loss` still counts there
- `execution`: the `ExecutionReport` of the simulator the run reached (see
  [Execution Report](simulators.md#execution-report))

A run that fails throws rather than returning a result (see
[Failures](failures.md)), so every result `run()` returns is an answer.

## `SimType` Enum

Simulator backend selection:

```cpp
enum class SimType {
    STATEVECTOR,    // Pure-state O(2^n) simulation
    DENSITY_MATRIX, // Mixed-state O(4^n) with Kraus noise
    CLIFFORD,       // Stabilizer tableau O(n^2) for Clifford circuits
    MPS,            // Approximate O(n*chi^2) for large n
    AUTO            // Auto-select (default)
};
```

**How `AUTO` selects**, under `AutoSelect::ExactFirst`, the default and only value
of `Config::auto_select`:

- If the noise model is not ideal (`NoiseModel::is_ideal()` is false) → `DENSITY_MATRIX`
- Else if the tableau can run every instruction (`CliffordSimulator::is_clifford`,
  which accepts rotations by multiples of π/2) → `CLIFFORD`
- Else if the register is within the statevector's qubit limit (`qubit_limit`: 30
  by default) and the run fits the memory cap (`max_memory_mb`) → `STATEVECTOR`
- Else → `MPS`

The statevector is exact and MPS may truncate, so `AUTO` never approximates an
answer it could compute. The price is time: the statevector's cost doubles with
every qubit, so a shallow circuit on a wide register can be much faster on MPS.
Name `SimType::MPS` for those.

With `max_memory_mb = 0` the cap is the memory available when the run starts.
Near that size the same circuit can go to either simulator on different runs;
`BackendResult::simulator` says which one ran, and a fixed `max_memory_mb` fixes
the choice.

## `Config` Structure

Configuration parameters for `LocalBackend`.

Fields and defaults:

- `simulator = SimType::AUTO`: which backend to use
- `auto_select = AutoSelect::ExactFirst`: how `AUTO` chooses (above)
- `max_parallel_threads = 0`: the most OpenMP threads a run may use, on
  whichever backend it reaches; 0 leaves OpenMP's own choice
  (`OMP_NUM_THREADS`, else every core). The caller's setting is back when the
  run returns. A negative value is refused with `std::invalid_argument`
- `min_amplitudes_per_thread = 0`: how many threads each pass over the state
  starts, on the statevector and density-matrix backends (0 is automatic; see
  `StatevectorSimulator::Options::min_amplitudes_per_thread` and
  `DensityMatrixSimulator::Options::min_amplitudes_per_thread`). The other
  backends have no passes of this kind
- `thread_placement = ThreadPlacement::Auto`: whether the statevector and
  density-matrix backends bind their teams' threads to L3 domains (see
  `StatevectorSimulator::Options::thread_placement`)
- `team_settling = TeamSettling::Auto`: whether the statevector and
  density-matrix backends settle their automatic team per circuit on the
  circuit's own passes (see [Team Settling](simulators.md#team-settling)), and
  the density-matrix, Clifford and MPS backends the team that samples a finished
  state (see [The Sampling Team](simulators.md#the-sampling-team))
- `threading_costs` (`ThreadingCosts`, unset): the costs the automatic teams
  are decided from, on whichever backend the run reaches; unset, each measures
  what it needs (see [Threading Costs](simulators.md#threading-costs))
- `max_memory_mb = 0`: the most memory a run may use, in MiB (2^20 bytes); 0
  is automatic, the memory the machine reports available (see
  [The memory cap](failures.md#the-memory-cap)). Passed to whichever backend
  the run reaches
- `max_parallel_shots = 0`, `shot_memory = ShotMemory::Shrink`: how many
  threads a run sampled shot by shot runs its shots on, and how their states
  share `max_memory_mb`. Passed to the statevector, density-matrix, Clifford
  and MPS simulators (see the statevector [Options](simulators.md#options) and the
  [density-matrix options](simulators.md#densitymatrixsimulator-options)). A
  negative `max_parallel_shots` is refused with `InvalidArgument` whichever
  backend the run would reach
- `shot_team_min_cached_states = 0`: how many states must fit one
  last-level-cache instance before an automatic shot team goes across threads;
  0 is the library's value (8). Passed to the statevector, density-matrix and
  Clifford simulators (see the statevector [Options](simulators.md#options));
  the MPS simulator does not consult it, since its shots are compute-bound and
  it has no threaded kernels to trade a shot team against
- `shot_counting = ShotCounting::Auto`, `shot_counting_distinct_fraction = 0`:
  how a run sampled shot by shot keeps its counts, passed to the statevector,
  density-matrix, Clifford and MPS simulators (see the statevector
  [Options](simulators.md#options)). The counts
  are the same in every mode. A fraction that is not 0 and not in (0, 1] is
  refused with `InvalidArgument` whichever backend the run would reach
- `prefix_reuse = PrefixReuse::Hardware`: whether a per-shot run keeps a
  snapshot of the stretch its shots share, on whichever backend the run reaches
- `fusion_enable = true`, `fusion_threshold = 0`, `fusion_max_qubit = 5`,
  `fusion_costs` (unset), `fusion_calibration = Hybrid`: the statevector
  backend's gate fusion (see the statevector [Options](simulators.md#options)).
  Setting `fusion_costs` fixes the fusion plan, so a seeded run repeats the same
  bits in every process
- `mps_bond_dim = 64`: bond dimension for MPS simulator
- `max_loss = MPS_LOSS_DEFAULT` (0.01), `loss_response = LossResponse::Warn`: the
  largest share of the state an MPS run may discard, and what happens past it (see
  [Loss Limit](simulators.md#loss-limit)). Under `LossResponse::Ignore` nothing is
  reported and the counts can be badly wrong: check `BackendResult::loss`. A `max_loss` outside $[0, 1]$ is refused
  with `InvalidArgument` whichever backend the run would reach
- `qubit_limit = QubitLimit::Enforce`: passed to the statevector simulator (30
  qubits, or 59 under `QubitLimit::Lift`) and to the MPS simulator's dense
  fallback (25, or 31 under `Lift`); `max_qubits()` follows it (see
  [QubitLimit](failures.md#qubitlimit))

## Construction

### Default Constructor

```cpp
LocalBackend();
```

Creates a backend with default `Config` (AUTO simulator selection).

### Explicit Configuration

```cpp
explicit LocalBackend(const Config& cfg);
```

Stores the provided `Config`.

## Methods

### `run()`

Execute a single circuit.

Signature:

```cpp
BackendResult run(
    const QuantumCircuit& circuit,
    int shots = 1024,
    uint64_t seed = 0
);
```

Parameters:

- `circuit`: the quantum circuit to execute
- `shots`: number of measurement samples (default 1024)
- `seed`: RNG seed for reproducibility (default 0)

Returns:

- `BackendResult` with measurement counts and execution metadata

Behavior:

1. Select simulator based on `config.simulator`
2. Apply `noise_model` if configured
3. Execute circuit for `shots` samples
4. Return counts histogram and timing

Exceptions:

- A run that fails throws the exception of the backend it reached, which
  `run()` does not catch: `lindblad::InvalidArgument` for anything refused
  before the first gate, `lindblad::RuntimeFailure` for a failure met while
  running, and so on (see [Failures](failures.md)). A failure after the first
  gate leaves its record in this thread's slot, where `take_failed_run()`
  hands it back.
- A dispatcher that reaches no simulator type raises `lindblad::InternalError`.

### `run_batch()`

Execute multiple circuits (for parallel/batch execution patterns).

Signature:

```cpp
std::vector<BackendResult> run_batch(
    const std::vector<QuantumCircuit>& circuits,
    int shots = 1024,
    uint64_t seed = 0
);
```

Parameters:

- `circuits`: vector of quantum circuits
- `shots`: samples per circuit (default 1024)
- `seed`: RNG seed, the same for every circuit (0 draws a fresh one for each)

Returns:

- Vector of `BackendResult`, one per circuit

Behavior:

- Runs the circuits one after another, each with the whole of
  `max_parallel_threads`
- Gives each circuit the result `run()` gives it with the same shots and seed
- Returns results in same order as input

## Properties

### `name()`

```cpp
std::string name() const;
```

Returns: `"lindblad_local_simulator"`

### `version()`

```cpp
std::string version() const;
```

Returns the build version string derived from the CMake `LINDBLAD_VERSION_LABEL` compile definition (e.g. `"1.1.34.0"`). The value tracks `LINDBLAD_VERSION_LABEL` in `CMakeLists.txt` and cannot drift from the project version.

### `max_qubits()`

```cpp
int max_qubits() const;
```

Returns: `max_statevector_qubits(config.qubit_limit)`: `30` under
`QubitLimit::Enforce` (the default), `59` under `QubitLimit::Lift`. The widest
register the statevector backend accepts.

Note: For larger systems or approximate solutions, use `SimType::MPS` with bond dimension tuning.

## Public Members

### `config`

```cpp
Config config;
```

Mutable configuration accessible after construction. Changes take effect on next `run()` or `run_batch()` call.

### `noise_model`

```cpp
NoiseModel noise_model;
```

Mutable noise model. When non-empty (with gate/readout channels), automatically switches to `DENSITY_MATRIX` if `SimType::AUTO` is configured.

## Usage Examples

### Basic Statevector Execution

```cpp
lindblad::backends::LocalBackend backend;
backend.config.simulator = lindblad::backends::LocalBackend::SimType::STATEVECTOR;

lindblad::QuantumCircuit qc(2);
qc.h(0).cx(0, 1);

auto result = backend.run(qc, 1024);
for (const auto& [bitstring, count] : result.counts) {
    std::cout << bitstring << ": " << count << "\n";
}
```

### Noisy Simulation with Density Matrix

```cpp
lindblad::backends::LocalBackend backend;
backend.noise_model.add_quantum_error(
    lindblad::NoiseChannels::amplitude_damping(0.01), "h");
backend.noise_model.add_quantum_error(
    lindblad::NoiseChannels::amplitude_damping(0.01), "cx");

lindblad::QuantumCircuit qc(3);
qc.h(0).h(1).h(2);
qc.cx(0, 1).cx(1, 2);

// AUTO will select DENSITY_MATRIX due to noise_model
auto result = backend.run(qc, 512);
```

### Large System with MPS

```cpp
lindblad::backends::LocalBackend::Config cfg;
cfg.simulator = lindblad::backends::LocalBackend::SimType::MPS;
cfg.mps_bond_dim = 128;

lindblad::backends::LocalBackend backend(cfg);

lindblad::QuantumCircuit qc(20);  // Large circuit
// ... build circuit ...

auto result = backend.run(qc, 100);  // Fewer shots for MPS
std::cout << "Simulation time: " << result.simulation_time_seconds << "s\n";
std::cout << "Share of the state discarded: " << result.loss << "\n";
```

### Batch Execution

```cpp
lindblad::backends::LocalBackend backend;

std::vector<lindblad::QuantumCircuit> circuits;
for (int i = 0; i < 10; i++) {
    lindblad::QuantumCircuit qc(5);
    qc.h(0).cx(0, 1).cx(1, 2);
    circuits.push_back(qc);
}

auto results = backend.run_batch(circuits, 512);  // throws if any circuit fails
for (size_t i = 0; i < results.size(); ++i) {
    std::cout << "Circuit " << i << ": " << results[i].counts.size()
              << " distinct outcomes\n";
}
```

## Workflow Patterns

### 1. Ideal Statevector Inspection (Reference Implementation)

```cpp
backend.config.simulator = SimType::STATEVECTOR;
auto result = backend.run(circuit, 0);  // shots=0 → final state inspection
```

### 2. Noisy NISQ Simulation

```cpp
backend.noise_model = NoiseModel::realistic_ibm_5q();
backend.config.simulator = SimType::AUTO;  // Will use DENSITY_MATRIX
auto result = backend.run(circuit, 2048);
```

### 3. Approximate Large-Scale

```cpp
backend.config.simulator = SimType::MPS;
backend.config.mps_bond_dim = 64;
auto result = backend.run(circuit_20q, 100);
```

### 4. Algorithm Iteration

```cpp
for (int layer = 0; layer < num_layers; ++layer) {
    circuit_dynamic.add_layer(...);
    auto result = backend.run(circuit_dynamic, 1024);
    // Analyze, adjust parameters
}
```

## Performance Considerations

**Simulator Selection Guide**:

| Scenario | Recommended SimType | Reason |
|----------|-------------------|--------|
| n ≤ 20, noisy | DENSITY_MATRIX | Exact mixed-state, Kraus integration |
| n ≤ 10, Clifford only | CLIFFORD | Polynomial O(n^2), fast |
| fits the memory, any depth | STATEVECTOR | Exact; what AUTO picks |
| wide and shallow, or too wide for the memory | MPS | Fast while the bonds stay small; check `loss` |

**Thread Scaling**:

- `max_parallel_threads = 0` (default): OpenMP's own limit (`OMP_NUM_THREADS`,
  else every core)
- `max_parallel_threads = 1`: single-threaded
- `max_parallel_threads = N`: limit to N threads

**Memory Requirements**:

- Statevector: ~16 · 2^n MB (complex128)
- DensityMatrix: ~64 · 2^n MB (complex128)
- Clifford: ~1 · n^2 MB (integer tableau)
- MPS: ~256 · n · chi^2 MB (chi=bond dimension)

## Compatibility

**Requires**:

- [Circuit API](circuit.md) — quantum circuit construction
- [Noise API](noise.md) — noise model integration
- [Simulators API](simulators.md) — underlying backends

**Used by**:

- [Estimator API](estimator.md) — can use LocalBackend for execution
- [Sampler API](sampler.md) — can delegate to LocalBackend
- Algorithm classes (QAOA, VQE, etc.) — for circuit execution

## See Also

- [Simulators API](simulators.md) — Detailed documentation of individual backends (Statevector, DensityMatrix, Clifford, MPS)
- [Circuit API](circuit.md) — Quantum circuit construction and manipulation
- [Noise API](noise.md) — Kraus operators, noise channels, thermal models
- [Sampler API](sampler.md) — Bitstring sampling primitive (uses LocalBackend internally)
- [Estimator API](estimator.md) — Expectation value computation (uses LocalBackend internally)
