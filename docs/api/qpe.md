# QPE API Deep Dive

This page documents the public `lindblad::algorithms::QPE` API in detail.

## Header and Namespace

- Header: `include/lindblad/algorithms.hpp`
- Namespace: `lindblad::algorithms`

## Class Overview

`QPE` builds a phase-estimation circuit from a provided unitary circuit and returns a phase estimate derived from sampled measurements.

## `build_circuit`

Signature:

```cpp
static QuantumCircuit build_circuit(
    const QuantumCircuit& unitary,
    int num_eval_qubits
);
```

Behavior (verified against `src/algorithms/qpe.cpp`):

- Allocates `num_eval_qubits + unitary.n_qubits` total qubits
- Applies Hadamards to the evaluation register
- Builds controlled $U^{2^k}$ by explicitly constructing the unitary matrix
- Applies the inverse QFT on the evaluation qubits (controlled phase rotations + H)

Implementation details:

- The unitary matrix is built by simulating `unitary` on each basis vector
- $U^{2^k}$ is formed by repeated matrix multiplication
- Controlled unitary is embedded into a `UNITARY` instruction on `{k} ∪ target_qubits`
- The CU matrix uses the **LSB convention**: `targets[0]` (= control qubit `k`)
  maps to bit 0 of the subspace index. Even indices have ctrl=0 (identity block);
  odd indices have ctrl=1 (U^power block)

## `estimate_phase`

Signature:

```cpp
static double estimate_phase(
    const QuantumCircuit& unitary,
    int num_eval_qubits,
    int shots = 1024,
    uint64_t seed = 0
);
```

Behavior:

- Builds the QPE circuit
- Measures all qubits
- Selects the most frequent measurement bitstring
- Reads the rightmost `num_eval_qubits` characters of the bitstring as the eval register in LSB-at-qubit-0 convention (eval qubit q contributes bit q to the QPE integer m)
- Returns $m / 2^t$, where $t$ is `num_eval_qubits`

The most-frequent-bitstring strategy is correct when the target register holds a single eigenstate of `unitary` — the QPE Fourier state then has a single peak. Callers that pass a superposition of eigenstates (Shor-style `|1⟩ = (1/√r) Σ |u_s⟩`) should iterate `result.counts` in descending frequency instead, as `Shor::find_order` does. Single-eigenstate inputs are the standard QPE assumption.

## Example

```cpp
#include "lindblad/algorithms.hpp"

using namespace lindblad;
using namespace lindblad::algorithms;

int main() {
    QuantumCircuit unitary(1);
    unitary.rz(M_PI / 2.0, 0);

    double phase = QPE::estimate_phase(unitary, 4, 2048, 7);
    return (phase > 0.0) ? 0 : 1;
}
```

## Notes and Preconditions

- `unitary` must be a valid unitary circuit; the matrix is reconstructed via simulation
- The full circuit measures all qubits, but only the evaluation register bits are used to extract the phase
- Precision depends on `num_eval_qubits`

## QuditPhaseEstimation

Declared in `include/lindblad/algorithms.hpp`. Implemented in `src/algorithms/qpe.cpp`.

### Result struct

```cpp
struct Result {
    std::vector<int> phase_digits;   // m clock digits in little-endian base d
    double phase_estimate;            // φ = Σ_j digit_j / d^{j+1} ∈ [0, 1)
    int m;                            // number of clock qudits
    int d;                            // qudit dimension
    double loss = 0.0;                // largest share of the state an MPS chain discarded
};
```

### estimate

```cpp
static Result estimate(
    int m, int d,
    const std::vector<Complex128>& U,          // d×d row-major unitary
    const std::vector<Complex128>& eigenstate,  // d-element normalised amplitude vector
    uint64_t seed = 0,
    QuditBackend backend = QuditBackend::STATEVECTOR,
    const QuditNoiseModel* noise = nullptr,
    const QuditMPSOptions& mps_options = {}
);
```

- `backend`: the simulator; `noise` is applied on `DENSITY_MATRIX` only
- `mps_options`: bond cap and loss limit of the chains built on
  `QuditBackend::MPS`. By default a call that discards more than 1% of the state
  warns; see [Chain options](qudit-simulators.md#chain-options-for-the-algorithms)

Runs the qudit QPE circuit and measures once. Single-shot — deterministic when `eigenstate` is an exact eigenstate of `U`.

**Throws** `std::invalid_argument` if `d < 2`, `m < 1`, `U.size() != d*d`, or `eigenstate.size() != d`.

Also throws `InvalidArgument` (a `std::invalid_argument`) if `mps_options` holds a bond cap below 1 or a `max_loss` outside $[0, 1]$, on every backend, and `RuntimeFailure` under `LossResponse::Throw` when a chain passes the limit.

## Related Pages

- [docs/algorithms/qpe.md](../algorithms/qpe.md)
- [docs/APIOverview.md](../APIOverview.md)
