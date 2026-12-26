# Noise API Deep Dive

This page documents the public noise API in `lindblad/noise.hpp`.

## Header and Namespace

- Header: `include/lindblad/noise.hpp`
- Namespace: `lindblad`

## `KrausChannel`

Represents a channel as a list of Kraus operators.

Fields:

- `operators`: list of flattened matrices (dimension depends on `n_qubits`)
- `n_qubits`: number of qubits the channel acts on
- Multi-qubit operator matrices follow the project-wide qubits[0]-is-LSB convention (`docs/Architecture.md`, Conventions): bit i of the matrix index is the state of the i-th targeted qubit. The density-matrix backend bridges to its internal addressing automatically.

Helpers:

- `is_valid(atol)`: checks whether sum_k K_k^dagger K_k is identity. This
  answers the question on demand; `DensityMatrix::apply_kraus` enforces the
  same condition on every call under its `ValidationOptions`, at the same
  default tolerance (see [validation.md](validation.md)). A channel with an entry that
  is not finite is not valid at any tolerance
- A channel with no operators is rejected by `apply_kraus`, `is_valid` and
  `trace_preserving_error` before anything else, as a malformed argument rather
  than as invalid physics. Sum over no operators is the zero matrix, so an empty
  set would fuse to an all-zero superoperator and drive the trace to zero. The rejection does not consult
  `ValidationOptions` and cannot be suppressed by `Validation::Ignore`
- `trace_preserving_error()`: Frobenius norm of the trace-preserving error
- `is_valid` and `trace_preserving_error` throw `lindblad::InvalidArgument` when the
  channel has no operators, or when an operator does not hold $4^n$ entries for $n$ = `n_qubits`

## `NoiseChannels`

Factory functions that build common `KrausChannel` instances:

- `depolarizing(p, n_qubits = 1)`
  - General n-qubit Pauli twirl: total error probability p is split uniformly over the 4^n - 1 non-identity Paulis
  - `n_qubits` must be in [1, 6] (the operator count is 4^n; wider registers should compose per-qubit channels); out-of-range sizes and p outside [0, 1] throw
- `amplitude_damping(gamma)`
- `phase_damping(lambda)`
- `thermal_relaxation(T1, T2, gate_time, excited_state_population = 0.0)`
  - Validates `T2 <= 2*T1` and `T1`, `T2` > 0; `gate_time` must be >= 0
  - Clamps excited-state population into [0, 1]
  - Coherences decay by exactly `exp(-t/T2)` (fixed in R.1.12: the pure-dephasing factor previously decayed at half the requested rate for T2 < 2*T1)
- `pauli(px, py, pz)`
  - Validates `px + py + pz <= 1`
- `bit_flip(p)`
- `phase_flip(p)`
- `bit_phase_flip(p)`
- `reset(p0, p1)`
- `coherent_unitary(theta, phi, lambda)`

Input validation notes:

- Most channels do not validate that probabilities are in [0, 1]
- Negative values can produce `sqrt` of a negative number
- `pauli` only checks the sum against 1; it does not clamp negative inputs

## `ReadoutError`

Stores classical assignment error probabilities:

- `prob_meas_0_prep_1` = P(measure 0 | prepared 1)
- `prob_meas_1_prep_0` = P(measure 1 | prepared 0)

Helper:

- `assignment_matrix()` returns the 2x2 assignment matrix

## `NoiseModel`

Attaches noise channels to gate names and qubit patterns.

### Gate errors

- `add_quantum_error(error, gate_name, qubits = {}, after_gate = true)`
  - Adds a `GateError` for the gate name
  - `qubits` empty means all-qubit application
  - `after_gate` defaults to `true` (Kraus channel applied **after** the gate
    unitary). Pass `false` to apply it **before**. Both orderings are honoured
    by `DensityMatrixSimulator`. (R.1.10.7 fixed a silent override that forced
    `after_gate = true` regardless of caller intent.)
- `add_all_qubit_quantum_error(error, gate_name, after_gate = true)` is a
  convenience wrapper forwarding to `add_quantum_error` with an empty qubit
  list. Same `after_gate` semantics.
- `errors_for_gate(gate_name, qubits)`
  - Returns errors with empty `qubits` or an exact qubit list match
  - The qubit list match is order-sensitive

### Readout errors

- `add_readout_error(error, qubit)` stores a readout error per qubit
- The density-matrix simulator applies readout errors to every sampled
  MEASURE outcome: the recorded classical bit is flipped with the qubit's
  conditional probability from the confusion matrix
  (`prob_meas_1_prep_0` when the true outcome is 0, `prob_meas_0_prep_1`
  when it is 1)
- The quantum state is unaffected: on the per-shot path the density matrix
  stays collapsed to the true outcome and only the classical record (and any
  feedforward that reads it) sees the noisy bit
- Flips are drawn from the run's seeded RNG, so seeded runs are reproducible
  and ideal models consume no extra draws
- Circuits without MEASURE instructions (legacy full-register sampling) do
  not apply readout errors: there is no readout to corrupt
- The statevector, MPS, and Clifford backends do not apply readout errors;
  route noisy-readout workloads through `DensityMatrixSimulator` (this is
  what `Estimator`/`Sampler`/`LocalBackend` AUTO already do for any
  non-ideal model)

### Other helpers

- `is_ideal()` returns true when there are no gate or readout errors
- `from_t1_t2(t1, t2, gate_times, gate_qubits)` builds per-gate, per-qubit
  thermal relaxation errors
  - Validates matching lengths and `T2 <= 2*T1` per qubit
  - If a gate is missing from `gate_qubits`, it applies to all qubits
  - Adds one error per (gate, qubit) pair

### JSON

```cpp
std::string to_json() const;
static NoiseModel from_json(const std::string& json);
```

A lossless round trip, in the style of `QuantumCircuit::to_json()`:

- every channel's Kraus operators at full double precision (17 significant
  digits), each operator its $(2^n)^2$ entries in storage order as
  `[real, imag]` pairs, with the channel's width, its qubits and whether it acts
  before or after the gate
- every readout error, and the noisy-gate list in its stored order
- gate names and readout qubits written sorted, so the same model always
  produces the same text

```text
{"format":"lindblad.noise_model","version":1,
 "basis_gate_errors":[{"gate":"cx","errors":[{"qubits":[0,1],"after_gate":true,
   "channel":{"n_qubits":2,"operators":[[[1,0],[0,0],...],...]}}]}],
 "readout_errors":[{"qubit":0,"prob_meas_0_prep_1":0.01,"prob_meas_1_prep_0":0.02}],
 "noisy_gates":["cx"]}
```

`from_json` restores the members exactly as they were written, without running
`add_quantum_error`'s checks again. It throws `lindblad::InvalidArgument` (a
`std::invalid_argument`) for a document of another format or version, a channel
width outside [1, 31], or an operator whose length does not match its channel's
width. A document that is not well-formed JSON throws the reader's
`std::runtime_error`, as `QuantumCircuit::from_json` does. A failed
density-matrix run saves its noise model this way (see
[Failures](failures.md)).

## Example

```cpp
#include "lindblad/noise.hpp"

using namespace lindblad;

int main() {
    NoiseModel model;
    auto ch = NoiseChannels::depolarizing(0.01);
    model.add_quantum_error(ch, "cx");

    if (model.is_ideal()) return 1;
    return 0;
}
```

## Testing Notes

Relevant tests live in:

- [tests/test_noise.cpp](../../tests/test_noise.cpp)

## Related Pages

- [docs/APIOverview.md](../APIOverview.md)
- [docs/api/failures.md](failures.md)
