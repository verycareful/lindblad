# API Overview

This document summarizes the primary public interfaces declared under `include/lindblad/`.

## Namespaces and Header Conventions

- Primary namespace: `lindblad`
- Algorithm namespace: `lindblad::algorithms`
- Public headers are organized by subsystem and intended to be included selectively.

## Circuit Construction

Header: `include/lindblad/circuit.hpp`

Primary types:

- `Instruction`: normalized gate operation record
- `QuantumCircuit`: circuit container and fluent builder

Key capabilities:

- Add single-, two-, and three-qubit gates
- Add custom unitaries
- Add measure/reset/barrier operations
- Use symbolic parameters and later bind values with `assign_parameters`
- Export/import OpenQASM 2.0 and OpenQASM 3.0; symbolic QASM 3 angles via
  `ParamExpr` are resolved later with `bind_parameters`

Deep dives: [docs/api/circuit.md](api/circuit.md), [docs/api/qasm.md](api/qasm.md), [docs/api/visualisation.md](api/visualisation.md)

### Minimal example

```cpp
#include "lindblad/circuit.hpp"

lindblad::QuantumCircuit bell(2, 2, "bell");
bell.h(0).cx(0, 1).measure(0, 0).measure(1, 1);
```

## Simulators

Headers:

- `include/lindblad/simulators/statevector_sim.hpp`
- `include/lindblad/simulators/density_matrix_sim.hpp`
- `include/lindblad/simulators/clifford_sim.hpp`
- `include/lindblad/simulators/mps_sim.hpp`

Simulator classes and state representations:

- **StatevectorSimulator**: Exact pure-state simulation, $O(2^n)$ space, optimal for 5–25 qubits
- **DensityMatrixSimulator** + **DensityMatrix**: Mixed-state with Kraus noise, $O(4^n)$ space, noisy circuits up to ~10 qubits
- **CliffordSimulator** + **StabilizerState**: Polynomial-time Clifford circuits via stabilizer tableau, unbounded system size
- **MPSSimulator** + **MPSState**: Approximate large-system simulation, $O(n\chi^2)$ space, tunable bond dimension $\chi$; kept in canonical form (`CanonicalForm` in `lindblad/types.hpp`) so truncation acts on Schmidt coefficients, with a fidelity estimate and lower bound on the result

All simulators follow common interface: `Result run(circuit, params)`. A run
that fails throws rather than returning a `Result` (see [Failures](#failures)).

Deep dive: [docs/api/simulators.md](api/simulators.md)

Mathematical constants (`PI`, `INV_SQRT2`, ...) live in one header for the whole
library: [docs/api/constants.md](api/constants.md)

The statevector simulator derives its gate-fusion engagement point from the
machine's last-level cache size rather than a hardcoded width:
[docs/api/hw-info.md](api/hw-info.md)

Every simulator chooses its own threads by default (for the gate kernels, the
shots, or both) and reports what a run was given in `Result::execution`:
[docs/api/simulators.md](api/simulators.md)

### Minimal examples

**Exact statevector**:

```cpp
#include "lindblad/simulators/statevector_sim.hpp"

StatevectorSimulator sim;
auto result = sim.run(circuit, 1024);  // 1024 shots
```

**Noisy via density matrix**:

```cpp
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/noise.hpp"

DensityMatrixSimulator sim;
NoiseModel noise = NoiseModel::from_t1_t2(n_qubits, t1, t2, gate_time);
auto result = sim.run(circuit, noise, 1024);
```

## Transpiler

Headers:

- `include/lindblad/transpiler.hpp`
- `include/lindblad/dag.hpp`

Transpiler classes and types:

- **CouplingMap**: Hardware topology (linear, grid, heavy-hex, all-to-all); connectivity queries and shortest-path
- **DAGCircuit**: Directed acyclic graph representation; dependency analysis and topological operations
- **TranspilationPass**: Abstract pass interface; concrete implementations for layout, routing, optimization
- **PassManager**: Orchestrate pass sequence; preset managers for optimization levels 0–3
- **Layout passes**: TrivialLayout, SabreLayout (heuristic distance minimization)
- **Routing passes**: SabreSwap (greedy with lookahead), StochasticSwap (multi-trial)
- **Basis passes**: BasisTranslator (gate decomposition into hardware-native basis)
- **Optimization passes**: Optimize1qGates (ZYZ consolidation), ConsolidateBlocks (KAK decomposition), CXCancellation, CommutativeCancellation, RemoveDiagonalGatesBeforeMeasure, RemoveResetInZeroState
- **Scheduling passes**: ASAPSchedule, ALAPSchedule (timing assignment)

High-level entry point: `transpile(circuit, coupling_map, basis_gates, optimization_level)`

Every pass runs over `DAGCircuit`, the graph form of a circuit in which two
gates are independent exactly when no path joins them.

Deep dives: [docs/api/transpiler.md](api/transpiler.md), [docs/api/dag.md](api/dag.md)

### Minimal example

**Transpile for a linear 5-qubit hardware**:

```cpp
#include "lindblad/transpiler.hpp"

lindblad::QuantumCircuit circuit = ...;
lindblad::CouplingMap coupling = lindblad::CouplingMap::linear(5);
lindblad::QuantumCircuit optimized = lindblad::transpile(circuit, coupling, {"cx", "u3", "rz"}, 2);
```

## Backends

Header: `include/lindblad/backends/local_backend.hpp`

Backend abstraction:

- **LocalBackend**: Unified simulator wrapper with AUTO selection heuristic
- **BackendResult**: Unified result type with counts, timing, the simulator that ran, and what MPS truncation discarded
- **SimType**: Simulator selection enum (STATEVECTOR, DENSITY_MATRIX, CLIFFORD, MPS, AUTO)
- **Config**: Configuration struct with thread/memory limits and bond dimension

Key features:

- AUTO selects by noise and circuit, preferring the exact statevector while it fits the qubit limit and the memory; MPS runs beyond that
- An MPS run that discards more than `max_loss` of the state warns, throws or stays silent, as `loss_response` says
- Transparent integration with noise models (switches to DENSITY_MATRIX when noise configured)
- Thread and memory limits for resource-constrained environments
- Batch execution with parallel circuit distribution
- Timing and metadata tracking

Deep dive: [docs/api/backends.md](api/backends.md)

### Minimal example

**Basic execution with AUTO selection**:

```cpp
#include "lindblad/backends/local_backend.hpp"

lindblad::backends::LocalBackend backend;
lindblad::QuantumCircuit circuit = ...;

auto result = backend.run(circuit, 1024);  // AUTO selects best simulator
for (const auto& [bitstring, count] : result.counts) {
    std::cout << bitstring << ": " << count << "\n";
}
```

## Failures

Headers:

- `include/lindblad/errors.hpp`
- `include/lindblad/failed_run.hpp`

What a failed run throws and keeps:

- **InvalidArgument**, **OutOfRange**, **RuntimeFailure**, **InternalError**:
  the exception types, each also its standard counterpart
  (`std::invalid_argument`, `std::out_of_range`, `std::runtime_error`,
  `std::logic_error`), sharing the `Error` base with the entry point, the
  failing instruction (`FailurePoint`) and the folder a failed run was saved to
- **FailedRun**: everything a run had computed when it failed: counts,
  observations, the state, the circuit, the options, where it failed
- **take_failed_run()**: this thread's most recent failed run
- **load_failed_run(folder)**: a saved run read back, every file checked
  against its CRC-32C
- **QubitLimit**, **NO_MEMORY_CAP**: the qubit ceilings and the memory cap
  (`include/lindblad/types.hpp`)

Everything the circuit, the options and the run plan decide on their own is
refused before the first gate; a failure after it throws and keeps the partial
run, saved by default to a folder the exception names.

Deep dive: [docs/api/failures.md](api/failures.md)

## Noise

Header: `include/lindblad/noise.hpp`

Core abstractions:

- `KrausChannel`
- `NoiseChannels` factory-style channel construction
- `NoiseModel` for attaching errors to operations, with a lossless JSON round
  trip (`to_json`, `from_json`)

Noise models are consumed by primitives and simulator paths that support noisy execution.

Deep dive: [docs/api/noise.md](api/noise.md)

## Quantum Information

Header: `include/lindblad/operators.hpp`

Includes:

- Pauli string/operator representations
- Sparse Pauli operators used for Hamiltonians
- Operator algebra helpers and metrics support

Deep dive: [docs/api/operators.md](api/operators.md)

## Matrix Decompositions

Namespace: `lindblad::linalg`

Header: `include/lindblad/linalg.hpp`

`svd`, `qr` and `eigh` of a dense real or complex matrix, each with a stated error
bound.

Deep dive: [docs/api/linalg.md](api/linalg.md)

## Gate Analysis

Header: `include/lindblad/gate_analysis.hpp`

Functions in `lindblad::QuantumInfo`:

- `kak_decomposition`, `weyl_coordinates` and `makhlin_invariants` of a two-qubit gate
- `pauli_transfer_matrix`: how a gate moves the Pauli strings
- `choi_state`: a gate on n qubits as a state on 2n
- `operator_schmidt`: a matrix as a sum of products across a split of its qubits
- `entangling_power`: how much a gate entangles product states, on average
- `concurrence_canonical_decomposition` and `concurrence_spectrum`: the counterpart of the
  KAK decomposition on any number of qubits
- `locally_equivalent`: whether two gates differ only by one-qubit gates, and by which
- `random_unitary` and `random_local_unitary`: Haar draws, seeded

Deep dive: [docs/api/gate-analysis.md](api/gate-analysis.md)

## State Analysis

Header: `include/lindblad/state_analysis.hpp`

Functions in `lindblad::QuantumInfo`:

- `schmidt_decomposition` of a pure state across a split of its qubits
- `three_tangle` of a pure state on three qubits
- `standard_form`: one representative of a state up to one-qubit gates
- `local_unitary_equivalence`: whether two states differ only by one-qubit gates, and by
  which

Deep dive: [docs/api/state-analysis.md](api/state-analysis.md)

## Transpiler

Header: `include/lindblad/transpiler.hpp`

Contains structures for:

- Coupling map constraints
- Layout and routing utilities
- Optimization passes and pass manager orchestration

Use transpiler interfaces before simulation when target constraints or optimization are required.

## Gates

Namespace: `lindblad::gates`

Header: `include/lindblad/gates.hpp`

Gate operations on `Statevector`:

- **Single-qubit gates**: Pauli (X, Y, Z), Hadamard, phase gates (S, T), sqrt-X, rotations (RX, RY, RZ, P), general unitary (U)
- **Two-qubit gates**: Controlled gates (CX, CY, CZ, CH), swap operations (SWAP, iSWAP), controlled rotations (CRX, CRY, CRZ, CP, CU), Ising interactions (RXX, RYY, RZZ, RZX), echoed cross-resonance (ECR)
- **Three-qubit gates**: Toffoli (CCX), CCZ, Fredkin (CSWAP), Margolus (RCCX)
- **N-qubit unitary**: Arbitrary unitary matrices via `apply_unitary`
- **Multi-controlled and permutation (R.1.13)**: `MCX` (multi-controlled X),
  `MCP` (multi-controlled phase), and `PERMUTATION` (basis-index map) applied
  natively without a dense matrix; used by Grover's diffusion and Shor's
  modular multiplication. See [gates API](api/gates.md).

Performance features:

- SIMD vectorization with 64-byte alignment for AVX-512
- OpenMP teams sized to each pass over the state: by the work each thread gets, and inside a
  simulator run by what this machine is measured to do with the pass
- Cache-optimized loop structure for two-qubit gates (hi/lo step decomposition)
- Specialized diagonal paths for phase gates (RZ, P, CZ, CP, RZZ)

Deep dive: [docs/api/gates.md](api/gates.md)

## Primitives

Header: `include/lindblad/primitives.hpp`

Primitive APIs:

- `Estimator`: expectation value computation
- `Sampler`: bitstring sampling

These APIs decouple algorithm logic from backend implementation details.

Deep dives: [docs/api/estimator.md](api/estimator.md), [docs/api/sampler.md](api/sampler.md)

## Problem Representations and Dispatch

Headers:

- `include/lindblad/ising.hpp`
- `include/lindblad/dispatch.hpp`

Main types:

- `lindblad::IsingHamiltonian`
- `lindblad::SoftDispatchResult`

`IsingHamiltonian` is the native QUBO/Ising conversion layer used by optimization algorithms.
`SoftDispatchResult` turns sampled bitstring counts into soft assignments and rounded dispatch outputs.

Deep dives: [docs/api/ising.md](api/ising.md), [docs/api/dispatch.md](api/dispatch.md)

## Algorithms

Header: `include/lindblad/algorithms.hpp`

Main classes:

- `algorithms::VQE`
- `algorithms::QAOA`
- `algorithms::MAQAOA`
- `algorithms::QPE`
- `algorithms::Grover`
- `algorithms::DeutschJozsa`
- `algorithms::BernsteinVazirani`
- `algorithms::RecursiveBernsteinVazirani`
- `algorithms::ProbabilisticBernsteinVazirani`
- `algorithms::Simon`
- `algorithms::QuditBernsteinVazirani`
- `algorithms::QuditDeutschJozsa`
- `algorithms::QuditGrover`
- `algorithms::QuditPhaseEstimation`
- `algorithms::QuditSimon`
- `algorithms::Shor`

Detailed usage notes for these algorithms live under the family pages in [docs/algorithms/](algorithms/).

Deep dives: [docs/api/vqe.md](api/vqe.md), [docs/api/qaoa.md](api/qaoa.md), [docs/api/maqaoa.md](api/maqaoa.md), [docs/api/qpe.md](api/qpe.md), [docs/api/grover.md](api/grover.md), [docs/api/deutsch-jozsa.md](api/deutsch-jozsa.md), [docs/api/bernstein-vazirani.md](api/bernstein-vazirani.md), [docs/api/simon.md](api/simon.md), [docs/api/shor.md](api/shor.md), [docs/api/qudit-simulators.md](api/qudit-simulators.md)

Variational algorithms use `Estimator`/`Sampler` and optimizer settings in their `Options` structures.

## Backend Integration

Header: `include/lindblad/backends/local_backend.hpp`

Provides local backend abstraction to execute circuits while selecting simulator strategy.

## API Stability Notes

- Keep new API additions in headers under `include/lindblad/` and maintain backward compatibility where possible.
- Prefer extending option/result structures over breaking method signatures.
